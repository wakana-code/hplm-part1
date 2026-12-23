import copy
from itertools import chain

import torch
import torch.nn as nn
import torch.nn.functional as F

from ..config import HPLMConfig
from ..data.dataset import HierBatch
from ..losses import chunked_ce, latent_loss, vicreg_loss
from .layers import FSQ, AttnPool, RMSNorm, Transformer, self_attn_mask
from .noise import corrupt_tokens, span_mask

# トレーナーで層ごとの学習率倍率を決めるための対応表
LEVEL_PREFIXES = {
    1: ("embed.", "encoder."),
    2: ("sent_pool.", "decoder.", "null_ctx", "null_para"),
    3: ("sent_ctx.", "sent_aux."),
    4: ("para_pool.", "para_ctx.", "para_aux.", "para_cond_proj."),
}


def param_level(name: str) -> int:
    for lvl, prefixes in LEVEL_PREFIXES.items():
        if name.startswith(prefixes):
            return lvl
    return 0


def _scatter(flat, mask):
    out = flat.new_zeros(*mask.shape, *flat.shape[1:])
    out[mask] = flat
    return out


# ---------------------------------------------------------------------------
# L1: トークン役割エンコーダ
# ---------------------------------------------------------------------------
class TokenEncoder(nn.Module):
    def __init__(self, cfg, embed):
        super().__init__()
        d = cfg.d_model
        self.embed = embed
        self.tf = Transformer(cfg, cfg.enc_layers)
        self.mlm_transform = nn.Sequential(nn.Linear(d, d), nn.GELU(), RMSNorm(d))

    def forward(self, tokens, valid):
        return self.tf(self.embed(tokens), self_attn_mask(valid, causal=False))


# ---------------------------------------------------------------------------
# L2: 文スロットへの圧縮と文の生成
# ---------------------------------------------------------------------------
class SentencePool(nn.Module):
    def __init__(self, cfg):
        super().__init__()
        self.pool = AttnPool(cfg, cfg.n_sent_slots, cfg.pool_layers)
        self.fsq = FSQ(cfg.d_model, cfg.fsq_levels)
        self.code_norm = RMSNorm(cfg.d_model)

    def forward(self, h, valid):
        z = self.pool(h, valid)
        code_vec, codes = self.fsq(z[:, 0])
        z = torch.cat([self.code_norm(code_vec).unsqueeze(1), z[:, 1:]], dim=1)
        return z, codes


class SentenceDecoder(nn.Module):
    def __init__(self, cfg, embed):
        super().__init__()
        self.embed = embed
        self.tf = Transformer(cfg, cfg.dec_layers, cross=True)
        self.mem_pos = nn.Parameter(torch.randn(cfg.n_sent_slots + 2, cfg.d_model) * 0.02)

    def forward(self, tail, tail_valid, inp, inp_valid, memory):
        T = tail.shape[1]
        x = self.embed(torch.cat([tail, inp], dim=1))
        valid = torch.cat([tail_valid, inp_valid], dim=1)
        h = self.tf(x, self_attn_mask(valid, causal=True), mem=memory + self.mem_pos)
        return h[:, T:]


# ---------------------------------------------------------------------------
# L3 / L4: 潜在列の因果Transformer
# ---------------------------------------------------------------------------
class LatentContext(nn.Module):
    """位置 j の出力は 0..j-1 のユニットのみを見て、ユニット j のスロットを予測する"""

    def __init__(self, cfg, n_slots, n_layers, n_group_pos=0):
        super().__init__()
        d = cfg.d_model
        self.n_slots = n_slots
        self.in_proj = nn.Linear(n_slots * d, d, bias=False)
        self.start = nn.Parameter(torch.randn(d) * 0.02)
        self.group_pos = nn.Embedding(n_group_pos, d) if n_group_pos else None
        self.tf = Transformer(cfg, n_layers)
        self.head = nn.Sequential(nn.Linear(d, 2 * d), nn.GELU(), nn.Linear(2 * d, n_slots * d))
        self.out_norm = RMSNorm(d)

    def forward(self, x, mask, cond=None, group_pos=None):
        B, N = mask.shape
        d = x.shape[-1]
        prev = self.in_proj(x.flatten(2))
        h = torch.cat([self.start.to(prev.dtype).expand(B, 1, d), prev[:, :-1]], dim=1)
        if cond is not None:
            h = h + cond
        if self.group_pos is not None and group_pos is not None:
            h = h + self.group_pos(group_pos.clamp(max=self.group_pos.num_embeddings - 1))
        o = self.tf(h, self_attn_mask(mask, causal=True))
        pred = self.out_norm(self.head(o).view(B, N, self.n_slots, d))
        return o, pred


class ParagraphPool(nn.Module):
    def __init__(self, cfg):
        super().__init__()
        self.pos = nn.Embedding(cfg.max_sents_per_para, cfg.d_model)
        self.slot_id = nn.Parameter(torch.randn(cfg.n_sent_slots, cfg.d_model) * 0.02)
        self.pool = AttnPool(cfg, cfg.n_para_slots, cfg.pool_layers)

    def forward(self, z, b: HierBatch):
        B, S, K, d = z.shape
        P, M = b.para_sent_idx.shape[1:]
        pos = b.pos_in_para.clamp(max=self.pos.num_embeddings - 1)
        zp = z + self.pos(pos)[:, :, None] + self.slot_id
        idx = b.para_sent_idx.reshape(B, P * M, 1, 1).expand(B, P * M, K, d)
        g = torch.gather(zp, 1, idx).reshape(B, P, M * K, d)
        valid = b.para_sent_mask[..., None].expand(B, P, M, K).reshape(B, P, M * K)
        pm = b.para_mask
        return _scatter(self.pool(g[pm], valid[pm]), pm)


# ---------------------------------------------------------------------------
# 上位階層の「穴埋め」と「順序判定」
# ---------------------------------------------------------------------------
class DiscourseAux(nn.Module):
    def __init__(self, cfg, n_slots):
        super().__init__()
        d = cfg.d_model
        self.n_slots = n_slots
        self.in_proj = nn.Linear(n_slots * d, d, bias=False)
        self.mask_emb = nn.Parameter(torch.randn(d) * 0.02)
        self.tf = Transformer(cfg, cfg.aux_layers)
        self.infill_head = nn.Sequential(nn.Linear(d, 2 * d), nn.GELU(), nn.Linear(2 * d, n_slots * d))
        self.infill_norm = RMSNorm(d)
        self.order_head = nn.Linear(d, 1)

    def forward(self, x, mask, target, cfg):
        B, N = mask.shape
        d = x.shape[-1]
        dev = x.device
        h = self.in_proj(x.flatten(2))

        # 順序判定: 隣接する2ユニットを確率 swap_prob で入れ替える
        lengths = mask.sum(1)
        do_swap = (torch.rand(B, device=dev) < cfg.swap_prob) & (lengths >= 2)
        i = (torch.rand(B, device=dev) * (lengths - 1).clamp(min=1)).long()
        perm = torch.arange(N, device=dev).repeat(B, 1)
        swapped = torch.zeros(B, N, dtype=torch.bool, device=dev)
        bi = do_swap.nonzero(as_tuple=True)[0]
        ii = i[bi]
        perm[bi, ii] = ii + 1
        perm[bi, ii + 1] = ii
        swapped[bi, ii] = True
        swapped[bi, ii + 1] = True
        h = h.gather(1, perm[..., None].expand_as(h))

        # 穴埋め: 入れ替えていない位置からマスク
        infill = (torch.rand(B, N, device=dev) < cfg.infill_prob) & mask & ~swapped
        h = torch.where(infill[..., None], self.mask_emb.to(h.dtype).expand_as(h), h)
        o = self.tf(h, self_attn_mask(mask, causal=False))

        # 系列レベルの判定（位置ごとのロジットの logsumexp = 多インスタンス学習）
        pos_logit = self.order_head(o).squeeze(-1).float().masked_fill(~mask, float("-inf"))
        seq_logit = pos_logit.logsumexp(-1)
        order_loss = F.binary_cross_entropy_with_logits(seq_logit, do_swap.float())
        order_acc = ((seq_logit > 0) == do_swap).float().mean().detach()

        infill_loss = None
        if infill.sum() >= 2:
            pred = self.infill_norm(self.infill_head(o[infill]).view(-1, self.n_slots, d))
            infill_loss = latent_loss(pred, target[infill], cfg.infonce_temp)
        return infill_loss, order_loss, order_acc


# ---------------------------------------------------------------------------
# HPLM
# ---------------------------------------------------------------------------
class HPLM(nn.Module):
    def __init__(self, cfg: HPLMConfig):
        super().__init__()
        self.cfg = cfg
        d = cfg.d_model
        self.embed = nn.Embedding(cfg.vocab_size, d)
        self.encoder = TokenEncoder(cfg, self.embed)                       # L1
        self.sent_pool = SentencePool(cfg)                                 # L2 上り
        self.decoder = SentenceDecoder(cfg, self.embed)                    # L2 下り
        self.sent_ctx = LatentContext(cfg, cfg.n_sent_slots, cfg.sctx_layers, cfg.max_sents_per_para)  # L3
        self.para_pool = ParagraphPool(cfg)                                # L4 上り
        self.para_ctx = LatentContext(cfg, cfg.n_para_slots, cfg.pctx_layers)                         # L4
        self.sent_aux = DiscourseAux(cfg, cfg.n_sent_slots)
        self.para_aux = DiscourseAux(cfg, cfg.n_para_slots)
        self.para_cond_proj = nn.Linear(d, d)
        self.null_ctx = nn.Parameter(torch.zeros(d))
        self.null_para = nn.Parameter(torch.zeros(d))
        self.apply(self._init_weights)

        # EMA ターゲット（潜在予測の正解を出す。勾配は流さない）
        self.target = copy.deepcopy(nn.ModuleDict({
            "encoder": self.encoder,
            "sent_pool": self.sent_pool,
            "para_pool": self.para_pool,
        }))
        self.target.requires_grad_(False)
        n_online = sum(1 for _ in self._online_params())
        assert n_online == sum(1 for _ in self.target.parameters())

    @staticmethod
    def _init_weights(m):
        if isinstance(m, nn.Linear):
            nn.init.normal_(m.weight, std=0.02)
            if m.bias is not None:
                nn.init.zeros_(m.bias)
        elif isinstance(m, nn.Embedding):
            nn.init.normal_(m.weight, std=0.02)

    def _online_params(self):
        return chain(self.encoder.parameters(), self.sent_pool.parameters(), self.para_pool.parameters())

    @torch.no_grad()
    def update_ema(self, decay=None):
        decay = self.cfg.ema_decay if decay is None else decay
        for pt, po in zip(self.target.parameters(), self._online_params()):
            pt.lerp_(po.detach(), 1.0 - decay)

    def _slot_noise(self, z):
        if not self.training:
            return z
        z = z + torch.randn_like(z) * self.cfg.slot_noise_std
        return F.dropout(z, self.cfg.slot_dropout, training=True)

    def _decode(self, tok, tvalid, tail, tail_valid, memory):
        """トークンごとの CE と、そのトークンが属する文の行番号を返す"""
        N = tok.shape[0]
        bos = tok.new_full((N, 1), self.cfg.bos_id)
        inp = torch.cat([bos, tok[:, :-1]], dim=1)
        inp_valid = torch.cat([tvalid.new_ones(N, 1), tvalid[:, :-1]], dim=1)
        h = self.decoder(tail, tail_valid, inp, inp_valid, memory)
        ce = chunked_ce(h[tvalid], self.embed.weight, tok[tvalid])
        rows = torch.arange(N, device=tok.device)[:, None].expand_as(tok)[tvalid]
        return ce, rows

    def forward(self, b: HierBatch, phase: int, ss_ratio: float = 0.0):
        """
        phase: 1=トークン役割, 2=文の組み立て, 3=文の並び, 4=段落の並び, 5=統合
        ss_ratio: デコーダ条件に予測スロット ẑ を使う割合（scheduled sampling）
        Returns: (losses: dict[str, Tensor], metrics: dict[str, float|Tensor])
        """
        cfg = self.cfg
        losses, met = {}, {}
        sm = b.sent_mask
        tok, tvalid = b.sent_tokens[sm], b.tok_mask[sm]

        # ---------------- L1: 穴埋め（全フェーズでリプレイ） ----------------
        mtok, mtgt = span_mask(tok, tvalid, cfg)
        sel = mtgt.ne(-100)
        if sel.any():
            h = self.encoder(mtok, tvalid)
            ce = chunked_ce(self.encoder.mlm_transform(h[sel]), self.embed.weight, mtgt[sel])
            losses["mlm"] = ce.mean()
            met["mlm_ppl"] = losses["mlm"].detach().exp()
        if phase == 1:
            return losses, met

        # ---------------- L2: 文スロット ----------------
        if phase == 2 and self.training:
            etok, evalid = corrupt_tokens(tok, tvalid, cfg)
        else:
            etok, evalid = tok, tvalid
        z_flat, codes = self.sent_pool(self.encoder(etok, evalid), evalid)
        met["code_usage"] = codes.unique().numel() / self.sent_pool.fsq.codebook_size
        losses["vicreg"] = vicreg_loss(z_flat, cfg.vicreg_gamma)
        z_cond = self._slot_noise(z_flat)
        tail, tail_valid = b.prev_tail[sm], b.tail_mask[sm]

        if phase == 2:
            N = z_flat.shape[0]
            mem = torch.cat([
                z_cond,
                self.null_ctx.to(z_cond.dtype).expand(N, 1, -1),
                self.null_para.to(z_cond.dtype).expand(N, 1, -1),
            ], dim=1)
            ce, _ = self._decode(tok, tvalid, tail, tail_valid, mem)
            losses["ae"] = ce.mean()
            met["ae_ppl"] = losses["ae"].detach().exp()
            return losses, met

        B, S = sm.shape
        z = _scatter(z_flat, sm)
        with torch.no_grad():
            zt_flat, _ = self.target["sent_pool"](self.target["encoder"](tok, tvalid), tvalid)
            zt = _scatter(zt_flat, sm)

        # ---------------- L4: 段落の並び ----------------
        if phase >= 4:
            p = self.para_pool(z, b)
            o_p, p_hat = self.para_ctx(p, b.para_mask)
            with torch.no_grad():
                pt = self.target["para_pool"](zt, b)
            psel = b.para_mask.clone()
            psel[:, 0] = False
            if psel.any():
                losses["para_lat"] = latent_loss(p_hat[psel], pt[psel], cfg.infonce_temp)
            inf, order, acc = self.para_aux(p, b.para_mask, pt, cfg)
            if inf is not None:
                losses["para_infill"] = inf
            losses["para_order"] = order
            met["para_order_acc"] = acc
            pc = self.para_cond_proj(o_p)
            para_cond = torch.gather(pc, 1, b.sent_para[..., None].expand(B, S, pc.shape[-1]))
        else:
            para_cond = self.null_para.expand(B, S, -1)

        # ---------------- L3: 文の並び ----------------
        o_s, z_hat = self.sent_ctx(z, sm, cond=para_cond, group_pos=b.pos_in_para)
        lsel = sm.clone()
        lsel[:, 0] = False
        if lsel.any():
            losses["sent_lat"] = latent_loss(z_hat[lsel], zt[lsel], cfg.infonce_temp)
        inf, order, acc = self.sent_aux(z, sm, zt, cfg)
        if inf is not None:
            losses["sent_infill"] = inf
        losses["sent_order"] = order
        met["sent_order_acc"] = acc

        # ---------------- 予測スロットから文を生成 ----------------
        use_pred = (torch.rand(B, S, device=sm.device) < ss_ratio) & sm
        cond = torch.where(use_pred[..., None, None], z_hat.to(z.dtype), _scatter(z_cond, sm))
        dt = cond.dtype
        mem = torch.cat([cond, o_s[:, :, None].to(dt), para_cond[:, :, None].to(dt)], dim=2)[sm]
        ce, rows = self._decode(tok, tvalid, tail, tail_valid, mem)
        flag = use_pred[sm][rows]
        if flag.any():
            losses["tok"] = ce[flag].mean()
            met["tok_ppl"] = losses["tok"].detach().exp()
        if (~flag).any():
            losses["ae"] = ce[~flag].mean()
            met["ae_ppl"] = losses["ae"].detach().exp()
        return losses, met
