```

#### FILE: hplm/config.py
```python
from dataclasses import dataclass


@dataclass
class HPLMConfig:
    # ---- 語彙と特殊トークン（tokenizer.py の ID 配置と一致させる） ----
    vocab_size: int = 48000
    pad_id: int = 0
    unk_id: int = 1
    bos_id: int = 2
    eos_id: int = 3
    s_end_id: int = 4
    p_end_id: int = 5
    mask_id: int = 6
    n_special: int = 7

    # ---- 幅 ----
    d_model: int = 512
    n_heads: int = 8
    mlp_ratio: float = 8 / 3
    dropout: float = 0.0

    # ---- 深さ ----
    enc_layers: int = 4      # L1 E_tok
    dec_layers: int = 6      # L2 D_tok
    sctx_layers: int = 6     # L3 S_ctx
    pctx_layers: int = 4     # L4 P_ctx
    aux_layers: int = 2      # 穴埋め・順序判定用の双方向ヘッド
    pool_layers: int = 2     # Attention Pooling の層数

    # ---- スロット ----
    n_sent_slots: int = 4
    n_para_slots: int = 8
    fsq_levels: tuple = (8, 5, 5, 5)   # 文型コード: 8*5*5*5 = 1000 種類

    # ---- 構造の上限 ----
    max_sent_len: int = 64       # 終端トークンを含む
    prev_tail_len: int = 32      # デコーダに見せる直前の文の末尾
    max_sents: int = 64          # 1チャンクあたりの文数
    max_sents_per_para: int = 16
    max_paras: int = 32          # 1チャンクあたりの段落数

    # ---- L1: MLM ----
    mlm_prob: float = 0.15
    mlm_span: int = 3

    # ---- L2: デノイジングとボトルネック ----
    noise_del: float = 0.05
    noise_rep: float = 0.05
    noise_mask: float = 0.05
    noise_shuffle: float = 3.0   # 局所シャッフルの幅
    slot_noise_std: float = 0.1
    slot_dropout: float = 0.1

    # ---- 潜在予測 ----
    ema_decay: float = 0.996
    infonce_temp: float = 0.07
    vicreg_gamma: float = 0.5
    infill_prob: float = 0.15
    swap_prob: float = 0.5

    grad_checkpoint: bool = False

    @classmethod
    def tiny(cls, **kw):
        p = dict(
            d_model=64, n_heads=4, enc_layers=2, dec_layers=2, sctx_layers=2,
            pctx_layers=2, aux_layers=1, pool_layers=1, n_sent_slots=2,
            n_para_slots=2, fsq_levels=(4, 4), max_sent_len=32, prev_tail_len=8,
            max_sents=8, max_sents_per_para=4, max_paras=4,
        )
        p.update(kw)
        return cls(**p)

    @classmethod
    def small(cls, **kw):
        return cls(**kw)

    @classmethod
    def base(cls, **kw):
        p = dict(
            d_model=1024, n_heads=16, enc_layers=8, dec_layers=12, sctx_layers=16,
            pctx_layers=8, aux_layers=3, max_sents=256, max_paras=64,
        )
        p.update(kw)
        return cls(**p)

    @classmethod
    def large(cls, **kw):
        p = dict(
            d_model=2048, n_heads=16, enc_layers=12, dec_layers=20, sctx_layers=24,
            pctx_layers=12, aux_layers=4, max_sents=256, max_paras=128,
            grad_checkpoint=True,
        )
        p.update(kw)
        return cls(**p)
