import argparse
from pathlib import Path

from hplm.data.dataset import iter_texts
from hplm.data.tokenizer import HPLMTokenizer, train_sentencepiece, write_sentence_corpus


def roundrobin_texts(paths, text_key):
    """複数言語・複数コーパスが偏らないよう交互に取り出す"""
    iters = [iter_texts(p, text_key) for p in paths]
    while iters:
        alive = []
        for it in iters:
            try:
                yield next(it)
                alive.append(it)
            except StopIteration:
                pass
        iters = alive


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--inputs", nargs="+", required=True)
    ap.add_argument("--out", default="tokenizer/hplm")
    ap.add_argument("--vocab_size", type=int, default=48000)
    ap.add_argument("--max_lines", type=int, default=20_000_000)
    ap.add_argument("--text_key", default="text")
    args = ap.parse_args()

    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    corpus = out.parent / (out.name + ".corpus.txt")
    n = write_sentence_corpus(roundrobin_texts(args.inputs, args.text_key), corpus, args.max_lines)
    print(f"corpus lines: {n}")
    train_sentencepiece(corpus, out, args.vocab_size)

    tok = HPLMTokenizer(str(out) + ".model")
    sample = "吾輩は猫である。名前はまだ無い。This is a test, isn't it?"
    ids = tok.encode(sample)
    print(f"vocab={tok.vocab_size} soft_breaks={len(tok.soft_break_ids)}")
    print(ids)
    print(tok.decode(ids + [tok.p_end_id]))


if __name__ == "__main__":
    main()
