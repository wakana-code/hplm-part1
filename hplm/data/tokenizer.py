from pathlib import Path

import sentencepiece as spm

from .segment import segment_document

SPECIAL_PIECES = ["<s_end>", "<p_end>", "<mask>"]
SOFT_BREAK_CHARS = ("、", "，", ",", ";", "；", ":", "：")


def write_sentence_corpus(texts, out_path, max_lines: int = 20_000_000) -> int:
    """SentencePiece 学習用に 1行1文 のコーパスを書き出す"""
    n = 0
    with open(out_path, "w", encoding="utf-8") as f:
        for text in texts:
            for para in segment_document(text):
                for s in para:
                    f.write(s.replace("\n", " ") + "\n")
                    n += 1
                    if n >= max_lines:
                        return n
    return n


def train_sentencepiece(
    corpus_path,
    model_prefix,
    vocab_size: int = 48000,
    input_sentence_size: int = 10_000_000,
    character_coverage: float = 0.9995,
    num_threads: int = 16,
):
    spm.SentencePieceTrainer.train(
        input=str(corpus_path),
        model_prefix=str(model_prefix),
        vocab_size=vocab_size,
        model_type="unigram",
        character_coverage=character_coverage,
        byte_fallback=True,
        split_digits=True,
        pad_id=0, unk_id=1, bos_id=2, eos_id=3,
        pad_piece="<pad>", unk_piece="<unk>", bos_piece="<bos>", eos_piece="<eos>",
        user_defined_symbols=SPECIAL_PIECES,
        input_sentence_size=input_sentence_size,
        shuffle_input_sentence=True,
        max_sentence_length=8192,
        num_threads=num_threads,
    )


def _join_sentence(prev: str, s: str) -> str:
    if prev and s and prev[-1].isascii() and not prev.endswith("\n") and s[0].isascii():
        return prev + " " + s
    return prev + s


class HPLMTokenizer:
    def __init__(self, model_path):
        self.model_path = str(model_path)
        self._load()

    def _load(self):
        self.sp = spm.SentencePieceProcessor(model_file=self.model_path)
        self.vocab_size = self.sp.get_piece_size()
        self.pad_id, self.unk_id, self.bos_id, self.eos_id = 0, 1, 2, 3
        self.s_end_id = self.sp.piece_to_id("<s_end>")
        self.p_end_id = self.sp.piece_to_id("<p_end>")
        self.mask_id = self.sp.piece_to_id("<mask>")
        self.n_special = 7
        actual = (
            self.sp.pad_id(), self.sp.unk_id(), self.sp.bos_id(), self.sp.eos_id(),
            self.s_end_id, self.p_end_id, self.mask_id,
        )
        if actual != (0, 1, 2, 3, 4, 5, 6):
            raise ValueError(f"special token ids mismatch: {actual}")
        self.soft_break_ids = frozenset(
            i for i in range(self.vocab_size)
            if self.sp.id_to_piece(i).endswith(SOFT_BREAK_CHARS)
        )

    def __getstate__(self):
        return {"model_path": self.model_path}

    def __setstate__(self, state):
        self.model_path = state["model_path"]
        self._load()

    def encode(self, text: str) -> list[int]:
        return self.sp.encode(text, out_type=int)

    def decode(self, ids) -> str:
        out, buf = "", []
        for i in ids:
            i = int(i)
            if i in (self.s_end_id, self.p_end_id):
                out = _join_sentence(out, self.sp.decode(buf))
                buf = []
                if i == self.p_end_id:
                    out += "\n\n"
            elif i >= self.n_special or i == self.unk_id:
                buf.append(i)
        return _join_sentence(out, self.sp.decode(buf))


class CharTokenizer:
    """テスト用の文字単位トークナイザ（HPLMTokenizer と同じインターフェース）"""

    def __init__(self, texts):
        chars = sorted({c for t in texts for c in t if not c.isspace()} | {" "})
        self.itos = ["<pad>", "<unk>", "<bos>", "<eos>"] + SPECIAL_PIECES + chars
        self.stoi = {c: i for i, c in enumerate(self.itos)}
        self.vocab_size = len(self.itos)
        self.pad_id, self.unk_id, self.bos_id, self.eos_id = 0, 1, 2, 3
        self.s_end_id, self.p_end_id, self.mask_id = 4, 5, 6
        self.n_special = 7
        self.soft_break_ids = frozenset(self.stoi[c] for c in SOFT_BREAK_CHARS if c in self.stoi)

    def encode(self, text: str) -> list[int]:
        return [self.stoi.get(c, self.unk_id) for c in text]

    def decode(self, ids) -> str:
        out = []
        for i in ids:
            i = int(i)
            if i == self.p_end_id:
                out.append("\n\n")
            elif i >= self.n_special:
                out.append(self.itos[i])
        return "".join(out)
