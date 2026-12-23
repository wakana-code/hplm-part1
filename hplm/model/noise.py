import torch
import torch.nn.functional as F


def span_mask(tok, valid, cfg):
    """スパンマスキング（L1の穴埋め）。80% <mask> / 10% ランダム / 10% そのまま"""
    N, L = tok.shape
    dev = tok.device
    k = cfg.mlm_span
    start = (torch.rand(N, L, device=dev) < cfg.mlm_prob / k) & valid
    m = F.max_pool1d(F.pad(start.float()[:, None], (k - 1, 0)), kernel_size=k, stride=1)
    m = m[:, 0].bool() & valid
    target = torch.where(m, tok, torch.full_like(tok, -100))
    r = torch.rand(N, L, device=dev)
    rand_tok = torch.randint(cfg.n_special, cfg.vocab_size, (N, L), device=dev)
    out = torch.where(m & (r < 0.8), torch.full_like(tok, cfg.mask_id), tok)
    out = torch.where(m & (r >= 0.8) & (r < 0.9), rand_tok, out)
    return out, target


def corrupt_tokens(tok, valid, cfg):
    """L2のデノイジング: 削除・置換・マスク・局所シャッフル（文末トークンは保護）"""
    N, L = tok.shape
    dev = tok.device
    is_end = (tok == cfg.s_end_id) | (tok == cfg.p_end_id)
    noisable = valid & ~is_end
    r = torch.rand(N, L, device=dev)
    a = cfg.noise_del
    b = a + cfg.noise_rep
    c = b + cfg.noise_mask
    new_valid = valid & ~((r < a) & noisable)
    empty = ~new_valid.any(-1)
    new_valid[empty] = valid[empty]
    rand_tok = torch.randint(cfg.n_special, cfg.vocab_size, (N, L), device=dev)
    out = torch.where((r >= a) & (r < b) & noisable, rand_tok, tok)
    out = torch.where((r >= b) & (r < c) & noisable, torch.full_like(tok, cfg.mask_id), out)
    key = torch.arange(L, device=dev).float()[None] + torch.rand(N, L, device=dev) * cfg.noise_shuffle
    key = key.masked_fill(is_end, 1e6)
    key = key.masked_fill(~new_valid, float("inf"))
    perm = key.argsort(dim=-1)
    return out.gather(1, perm), new_valid.gather(1, perm)
