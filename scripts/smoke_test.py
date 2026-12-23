import torch

from hplm.config import HPLMConfig
from hplm.data.dataset import collate_hier, encode_document, make_chunks
from hplm.data.tokenizer import CharTokenizer
from hplm.losses import total_loss
from hplm.model.hplm import HPLM, _scatter

TEXTS = [
    "吾輩は猫である。名前はまだ無い。どこで生れたかとんと見当がつかぬ。\n"
    "何でも薄暗いじめじめした所でニャーニャー泣いていた事だけは記憶している。"
    "吾輩はここで始めて人間というものを見た。しかもあとで聞くとそれは書生という人間中で一番獰悪な種族であったそうだ。\n"
    "この書生というのは時々我々を捕えて煮て食うという話である。しかしその当時は何という考もなかったから別段恐しいとも思わなかった。\n"
    "ただ彼の掌に載せられてスーと持ち上げられた時何だかフワフワした感じがあったばかりである。「これは何だ。」と彼は言った。",
    "Language models predict text. They learn from large corpora.\n\n"
    "Hierarchical models add structure. Sentences become latent slots, e.g. vectors. "
    "Paragraphs are built from sentences.\n\n"
    "Dr. Smith tested the idea. It worked surprisingly well! Was it luck? Nobody knows.",
]


def build_batch(tok, cfg):
    chunks = []
    for t in TEXTS:
        s, p, q = encode_document(t, tok, cfg)
        chunks += [c for c in make_chunks(s, p, q, cfg) if len(c["sents"]) >= 2]
    return collate_hier(chunks, cfg)


@torch.no_grad()
def check_causality(model, b):
    """未来の文・段落を変えても、過去の位置の予測が変わらないことを確認"""
    model.eval()
    sm = b.sent_mask
    tok, tv = b.sent_tokens[sm], b.tok_mask[sm]
    z = _scatter(model.sent_pool(model.encoder(tok, tv), tv)[0], sm)
    o1, _ = model.sent_ctx(z, sm, group_pos=b.pos_in_para)
    last = int(sm[0].sum()) - 1
    z2 = z.clone()
    z2[0, last] += torch.randn_like(z2[0, last])
    o2, _ = model.sent_ctx(z2, sm, group_pos=b.pos_in_para)
    assert torch.allclose(o1[0, :last + 1], o2[0, :last + 1], atol=1e-5), "sentence ctx leaks future"

    p = model.para_pool(z, b)
    q1, _ = model.para_ctx(p, b.para_mask)
    lastp = int(b.para_mask[0].sum()) - 1
    p2 = p.clone()
    p2[0, lastp] += torch.randn_like(p2[0, lastp])
    q2, _ = model.para_ctx(p2, b.para_mask)
    assert torch.allclose(q1[0, :lastp + 1], q2[0, :lastp + 1], atol=1e-5), "paragraph ctx leaks future"
    print("causality: OK")


def main():
    torch.manual_seed(0)
    tok = CharTokenizer(TEXTS)
    cfg = HPLMConfig.tiny(vocab_size=tok.vocab_size)
    b = build_batch(tok, cfg)
    print({k: tuple(v.shape) for k, v in b.__dict__.items()})

    model = HPLM(cfg)
    for name, child in model.named_children():
        n = sum(p.numel() for p in child.parameters())
        print(f"  {name:16s} {n:>10,d}")
    opt = torch.optim.AdamW([p for p in model.parameters() if p.requires_grad], lr=1e-3)

    for phase, ss in [(1, 0.0), (2, 0.0), (3, 0.5), (4, 0.5), (5, 0.8)]:
        model.train()
        for _ in range(5):
            losses, met = model(b, phase, ss)
            loss = total_loss(losses, phase)
            assert loss is not None and torch.isfinite(loss), (phase, losses)
            opt.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
            model.update_ema()
        shown = {k: round(float(v), 3) for k, v in {**losses, **met}.items()}
        print(f"phase {phase}: total={loss.item():.3f} {shown}")

    check_causality(model, b)
    print("ALL OK")


if __name__ == "__main__":
    main()
