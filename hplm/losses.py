import torch
import torch.nn.functional as F
from torch.utils.checkpoint import checkpoint

# フェーズごとの損失の重み（設計書 §4 の λ）
PHASE_WEIGHTS = {
    1: {"mlm": 1.0},
    2: {"ae": 1.0, "mlm": 0.1, "vicreg": 0.04},
    3: {"tok": 1.0, "ae": 0.3, "sent_lat": 0.5, "sent_infill": 0.3, "sent_order": 0.1,
        "mlm": 0.1, "vicreg": 0.04},
    4: {"tok": 1.0, "ae": 0.3, "sent_lat": 0.5, "sent_infill": 0.2, "sent_order": 0.1,
        "para_lat": 0.5, "para_infill": 0.3, "para_order": 0.1, "mlm": 0.1, "vicreg": 0.04},
    5: {"tok": 1.0, "ae": 0.3, "sent_lat": 0.5, "sent_infill": 0.2, "sent_order": 0.1,
        "para_lat": 0.3, "para_infill": 0.2, "para_order": 0.1, "mlm": 0.1, "vicreg": 0.04},
}


def total_loss(losses: dict, phase: int, overrides: dict | None = None):
    w = dict(PHASE_WEIGHTS[phase])
    if overrides:
        w.update(overrides)
    total = None
    for k, v in losses.items():
        if w.get(k, 0.0) > 0:
            total = w[k] * v if total is None else total + w[k] * v
    return total


def _ce_chunk(h, weight, y):
    return F.cross_entropy((h @ weight.t()).float(), y, reduction="none")


def chunked_ce(h, weight, y, chunk: int = 8192):
    """語彙 48k のロジットを一度に保持しないよう、チャンク単位で再計算する CE"""
    if h.shape[0] == 0:
        return h.new_zeros(0, dtype=torch.float32)
    outs = []
    use_ckpt = torch.is_grad_enabled() and h.requires_grad
    for i in range(0, h.shape[0], chunk):
        hi, yi = h[i:i + chunk], y[i:i + chunk]
        if use_ckpt:
            outs.append(checkpoint(_ce_chunk, hi, weight, yi, use_reentrant=False))
        else:
            outs.append(_ce_chunk(hi, weight, yi))
    return torch.cat(outs)


def latent_loss(pred, target, temp: float = 0.07):
    """
    pred, target: [N, K, d]
    コサイン距離（近さ）+ InfoNCE（バッチ内の他の文・段落との区別）
    """
    N = pred.shape[0]
    if N == 0:
        return pred.sum() * 0.0
    target = target.detach().float()
    pred = pred.float()
    cos = (1.0 - F.cosine_similarity(pred, target, dim=-1)).mean()
    if N < 2:
        return cos
    p = F.normalize(pred.flatten(1), dim=-1)
    t = F.normalize(target.flatten(1), dim=-1)
    logits = p @ t.t() / temp
    nce = F.cross_entropy(logits, torch.arange(N, device=pred.device))
    return cos + nce


def vicreg_loss(z, gamma: float = 0.5):
    """表現崩壊を防ぐ分散・共分散正則化。z: [N, K, d]"""
    N, K, d = z.shape
    if N < 2:
        return z.sum() * 0.0
    z = z.float()
    total = 0.0
    for k in range(K):
        x = z[:, k] - z[:, k].mean(0)
        std = torch.sqrt(x.var(0) + 1e-4)
        var_loss = F.relu(gamma - std).mean()
        cov = (x.t() @ x) / (N - 1)
        off = cov - torch.diag(torch.diag(cov))
        cov_loss = off.pow(2).sum() / d
        total = total + var_loss + cov_loss
    return total / K
