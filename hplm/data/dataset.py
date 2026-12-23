import json
import random
from dataclasses import dataclass, fields
from functools import partial
from pathlib import Path

import torch
from torch.utils.data import DataLoader, IterableDataset, get_worker_info

from .segment import segment_document


# ---------------------------------------------------------------------------
# 文書 -> 文トークン列
# ---------------------------------------------------------------------------
def split_long(ids: list[int], max_len: int, break_ids) -> list[list[int]]:
    """長すぎる文を「、」「,」などの位置で節に分割。なければ強制分割"""
    out = []
    while len(ids) > max_len:
        cut = None
        for k in range(max_len - 1, max_len // 2 - 1, -1):
            if ids[k] in break_ids:
                cut = k + 1
                break
        if cut is None:
            cut = max_len
        out.append(ids[:cut])
        ids = ids[cut:]
    if ids:
        out.append(ids)
    return out


def encode_document(text: str, tok, cfg, para_mode: str = "auto"):
    """
    Returns:
      sents: 各文のトークン列（末尾は <s_end>、段落最後の文は <p_end>）
      paras: 各文の段落ID（文書内の通し番号）
      poss:  各文の段落内位置
    """
    body_max = cfg.max_sent_len - 1
    M = cfg.max_sents_per_para
    sents, paras, poss = [], [], []
    pid = 0
    for para in segment_document(text, para_mode):
        pieces = []
        for s in para:
            ids = tok.encode(s)
            if ids:
                pieces.extend(split_long(ids, body_max, tok.soft_break_ids))
        for g in range(0, len(pieces), M):
            group = pieces[g:g + M]
            for k, ids in enumerate(group):
                end = tok.p_end_id if k == len(group) - 1 else tok.s_end_id
                sents.append(ids + [end])
                paras.append(pid)
                poss.append(k)
            pid += 1
    return sents, paras, poss


def make_chunks(sents, paras, poss, cfg) -> list[dict]:
    """文書をチャンクに分割。上限に達したらなるべく段落境界で切る"""
    n = len(sents)
    T = cfg.prev_tail_len
    chunks, start = [], 0
    while start < n:
        end, n_par, last_boundary = start + 1, 1, None
        while end < n and end - start < cfg.max_sents:
            if paras[end] != paras[end - 1]:
                if n_par == cfg.max_paras:
                    break
                n_par += 1
                last_boundary = end
            end += 1
        mid_paragraph = end < n and paras[end] == paras[end - 1]
        if mid_paragraph and last_boundary is not None and last_boundary - start >= cfg.max_sents // 2:
            end = last_boundary
        base = paras[start]
        chunks.append({
            "sents": sents[start:end],
            "para": [p - base for p in paras[start:end]],
            "pos": poss[start:end],
            "tails": [sents[j - 1][-T:] if j > 0 else [] for j in range(start, end)],
        })
        start = end
    return chunks


# ---------------------------------------------------------------------------
# HierBatch
# ---------------------------------------------------------------------------
@dataclass
class HierBatch:
    sent_tokens: torch.Tensor     # [B,S,L] long
    tok_mask: torch.Tensor        # [B,S,L] bool
    sent_mask: torch.Tensor       # [B,S]   bool
    prev_tail: torch.Tensor       # [B,S,T] long（左詰めパディング）
    tail_mask: torch.Tensor       # [B,S,T] bool
    sent_para: torch.Tensor       # [B,S]   long  チャンク内の段落index
    pos_in_para: torch.Tensor     # [B,S]   long  段落内位置
    para_mask: torch.Tensor       # [B,P]   bool
    para_sent_idx: torch.Tensor   # [B,P,M] long  段落 -> 文index
    para_sent_mask: torch.Tensor  # [B,P,M] bool

    def _map(self, fn):
        return HierBatch(**{f.name: fn(getattr(self, f.name)) for f in fields(self)})

    def to(self, device):
        return self._map(lambda t: t.to(device, non_blocking=True))

    def pin_memory(self):
        return self._map(lambda t: t.pin_memory())


def collate_hier(chunks: list[dict], cfg) -> HierBatch:
    B = len(chunks)
    S = max(len(c["sents"]) for c in chunks)
    L = max(len(s) for c in chunks for s in c["sents"])
    T = cfg.prev_tail_len
    P = max(c["para"][-1] for c in chunks) + 1
    M = cfg.max_sents_per_para

    sent_tokens = torch.full((B, S, L), cfg.pad_id, dtype=torch.long)
    tok_mask = torch.zeros(B, S, L, dtype=torch.bool)
    sent_mask = torch.zeros(B, S, dtype=torch.bool)
    prev_tail = torch.full((B, S, T), cfg.pad_id, dtype=torch.long)
    tail_mask = torch.zeros(B, S, T, dtype=torch.bool)
    sent_para = torch.zeros(B, S, dtype=torch.long)
    pos_in_para = torch.zeros(B, S, dtype=torch.long)
    para_mask = torch.zeros(B, P, dtype=torch.bool)
    para_sent_idx = torch.zeros(B, P, M, dtype=torch.long)
    para_sent_mask = torch.zeros(B, P, M, dtype=torch.bool)

    for b, c in enumerate(chunks):
        counts = [0] * P
        for j, (ids, p, pos, tail) in enumerate(zip(c["sents"], c["para"], c["pos"], c["tails"])):
            sent_tokens[b, j, :len(ids)] = torch.tensor(ids)
            tok_mask[b, j, :len(ids)] = True
            sent_mask[b, j] = True
            if tail:
                prev_tail[b, j, T - len(tail):] = torch.tensor(tail)
                tail_mask[b, j, T - len(tail):] = True
            sent_para[b, j] = p
            pos_in_para[b, j] = pos
            para_mask[b, p] = True
            k = counts[p]
            counts[p] += 1
            para_sent_idx[b, p, k] = j
            para_sent_mask[b, p, k] = True
    return HierBatch(
        sent_tokens, tok_mask, sent_mask, prev_tail, tail_mask,
        sent_para, pos_in_para, para_mask, para_sent_idx, para_sent_mask,
    )


# ---------------------------------------------------------------------------
# ストリーミングデータセット
# ---------------------------------------------------------------------------
def iter_texts(path, text_key: str = "text"):
    path = Path(path)
    if path.suffix in (".jsonl", ".json"):
        with open(path, encoding="utf-8") as f:
            for line in f:
                line = line.strip()
                if not line:
                    continue
                t = json.loads(line).get(text_key)
                if t:
                    yield t
    else:
        yield path.read_text(encoding="utf-8")


class HierTextDataset(IterableDataset):
    def __init__(
        self, files, tokenizer, cfg, text_key="text", para_mode="auto",
        shuffle_buffer=2048, seed=0, min_sents=2, rank=0, world_size=1, infinite=True,
    ):
        super().__init__()
        self.files = [str(f) for f in files]
        self.tok = tokenizer
        self.cfg = cfg
        self.text_key = text_key
        self.para_mode = para_mode
        self.shuffle_buffer = shuffle_buffer
        self.seed = seed
        self.min_sents = min_sents
        self.rank = rank
        self.world_size = world_size
        self.infinite = infinite

    def _docs(self, shard, nshards, epoch):
        files = self.files[:]
        random.Random(self.seed + epoch).shuffle(files)
        if len(files) >= nshards:
            for path in files[shard::nshards]:
                yield from iter_texts(path, self.text_key)
        else:
            k = 0
            for path in files:
                for text in iter_texts(path, self.text_key):
                    if k % nshards == shard:
                        yield text
                    k += 1

    def __iter__(self):
        info = get_worker_info()
        wid, nw = (info.id, info.num_workers) if info else (0, 1)
        shard = self.rank * nw + wid
        nshards = self.world_size * nw
        rng = random.Random(self.seed * 1000 + shard)
        buf, epoch = [], 0
        while True:
            for text in self._docs(shard, nshards, epoch):
                sents, paras, poss = encode_document(text, self.tok, self.cfg, self.para_mode)
                for ch in make_chunks(sents, paras, poss, self.cfg):
                    if len(ch["sents"]) < self.min_sents:
                        continue
                    if len(buf) < self.shuffle_buffer:
                        buf.append(ch)
                        continue
                    k = rng.randrange(len(buf))
                    yield buf[k]
                    buf[k] = ch
            epoch += 1
            if not self.infinite:
                break
        rng.shuffle(buf)
        yield from buf


def make_loader(files, tokenizer, cfg, batch_size, num_workers=4, **kw):
    ds = HierTextDataset(files, tokenizer, cfg, **kw)
    return DataLoader(
        ds,
        batch_size=batch_size,
        num_workers=num_workers,
        collate_fn=partial(collate_hier, cfg=cfg),
        pin_memory=True,
        persistent_workers=num_workers > 0,
    )
