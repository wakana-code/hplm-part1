```

#### FILE: hplm/data/segment.py
```python
import re

SENT_END = set("。．！？!?")
CLOSERS = set("」』）)】〕］]\"'”’")
# 「…。」と言った / 「…！」って  のように閉じ括弧の直後に文が続くケース
CONTINUATION = set("とっ")
EN_ABBREV = {
    "mr", "mrs", "ms", "dr", "prof", "st", "vs", "etc", "e.g", "i.e",
    "fig", "no", "vol", "jr", "sr", "inc", "ltd", "co", "u.s", "approx",
}
_PARA_BLANK = re.compile(r"\n[ \t\u3000]*\n+")


def _is_sentence_period(text: str, i: int) -> bool:
    """英語の '.' が文末かどうか（略語・イニシャル・小数を除外）"""
    nxt = text[i + 1] if i + 1 < len(text) else " "
    if not (nxt.isspace() or nxt in CLOSERS):
        return False
    j = i
    while j > 0 and not text[j - 1].isspace():
        j -= 1
    word = text[j:i].lower().strip("\"'(")
    if word in EN_ABBREV:
        return False
    if len(word) == 1 and word.isalpha():
        return False
    return True


def split_sentences(paragraph: str) -> list[str]:
    sents, buf = [], []
    i, n = 0, len(paragraph)
    while i < n:
        c = paragraph[i]
        buf.append(c)
        is_end = c in SENT_END or (c == "." and _is_sentence_period(paragraph, i))
        if is_end:
            j = i + 1
            while j < n and (paragraph[j] in SENT_END or paragraph[j] in CLOSERS):
                buf.append(paragraph[j])
                j += 1
            closed = j > i + 1 and paragraph[j - 1] in CLOSERS
            if closed and j < n and paragraph[j] in CONTINUATION:
                i = j
                continue
            s = "".join(buf).strip()
            if s:
                sents.append(s)
            buf = []
            i = j
            continue
        i += 1
    s = "".join(buf).strip()
    if s:
        sents.append(s)
    return sents


def _join_lines(lines: list[str]) -> str:
    out = ""
    for line in lines:
        line = line.strip()
        if not line:
            continue
        if out and out[-1].isascii() and line[0].isascii():
            out += " "
        out += line
    return out


def split_paragraphs(text: str, mode: str = "auto") -> list[str]:
    """
    mode:
      "blank"   空行で段落を区切る（英語Web・書籍系）
      "newline" 改行1つで段落を区切る（日本語Wikipedia・青空文庫系）
      "auto"    空行があれば blank、なければ newline
    """
    text = text.replace("\r\n", "\n").replace("\r", "\n")
    if mode == "auto":
        mode = "blank" if _PARA_BLANK.search(text) else "newline"
    if mode == "blank":
        paras = [_join_lines(b.split("\n")) for b in _PARA_BLANK.split(text)]
    else:
        paras = [line.strip() for line in text.split("\n")]
    return [p for p in paras if p]


def segment_document(text: str, mode: str = "auto") -> list[list[str]]:
    """文書 -> 段落のリスト -> 文のリスト"""
    out = []
    for p in split_paragraphs(text, mode):
        sents = split_sentences(p)
        if sents:
            out.append(sents)
    return out
