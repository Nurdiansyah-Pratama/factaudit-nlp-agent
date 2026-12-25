"""Indonesian text preprocessing, slang normalization, word vocabulary, and subword n-gram encoder."""

from __future__ import annotations

import hashlib
import re
from collections import Counter
from typing import Iterable, List, Sequence, Tuple


SLANG_MAP = {
    "gmn": "bagaimana",
    "gimana": "bagaimana",
    "gmna": "bagaimana",
    "yg": "yang",
    "dg": "dengan",
    "dgn": "dengan",
    "gk": "tidak",
    "ga": "tidak",
    "gak": "tidak",
    "ngga": "tidak",
    "nggak": "tidak",
    "tdk": "tidak",
    "blm": "belum",
    "sdh": "sudah",
    "udh": "sudah",
    "udah": "sudah",
    "bgt": "sangat",
    "bngt": "sangat",
    "bs": "bisa",
    "bsa": "bisa",
    "klo": "kalau",
    "kl": "kalau",
    "krn": "karena",
    "karna": "karena",
    "utk": "untuk",
    "u": "kamu",
    "km": "kamu",
    "lo": "kamu",
    "lu": "kamu",
    "gw": "saya",
    "gue": "saya",
    "aku": "saya",
    "sy": "saya",
    "tq": "terima kasih",
    "thx": "terima kasih",
    "makasih": "terima kasih",
    "mksh": "terima kasih",
    "trims": "terima kasih",
    "hoax": "hoaks",
    "hoaxs": "hoaks",
    "nyebar": "menyebar",
    "sbg": "sebagai",
    "spt": "seperti",
    "jd": "jadi",
    "jdi": "jadi",
    "sm": "sama",
    "dr": "dari",
    "tp": "tetapi",
    "tapi": "tetapi",
    "apaan": "apa",
    "siapaan": "siapa",
    "bener": "benar",
    "bner": "benar",
    "beneran": "benar",
    "cek": "periksa",
    "ngecek": "periksa",
    "wr": "",
    "wb": "",
}


class IndonesianDLPreprocessor:
    """Clean and normalize Indonesian text (including informal/slang expressions)."""

    def __init__(self, slang_map: dict[str, str] | None = None) -> None:
        self.slang_map = dict(SLANG_MAP if slang_map is None else slang_map)
        self._url_re = re.compile(r"https?://\S+|www\.\S+", re.IGNORECASE)
        self._non_alnum_re = re.compile(r"[^a-z0-9\s]")
        self._space_re = re.compile(r"\s+")

    def clean_text(self, text: str) -> str:
        if not text:
            return ""
        s = text.lower().strip()
        s = self._url_re.sub(" ", s)
        s = s.replace("-", " ").replace("_", " ").replace("/", " ")
        s = self._non_alnum_re.sub(" ", s)
        tokens: List[str] = []
        for tok in self._space_re.split(s):
            if not tok:
                continue
            mapped = self.slang_map.get(tok, tok)
            if mapped:
                tokens.extend(mapped.split())
        return " ".join(tokens)

    def tokenize(self, text: str) -> List[str]:
        cleaned = self.clean_text(text)
        return cleaned.split() if cleaned else []

    def char_ngrams(self, text: str, n_min: int = 3, n_max: int = 5) -> List[str]:
        cleaned = self.clean_text(text)
        if not cleaned:
            return []
        ngrams: List[str] = []
        for tok in cleaned.split():
            padded = f"<{tok}>"
            for n in range(n_min, n_max + 1):
                if len(padded) >= n:
                    for i in range(len(padded) - n + 1):
                        ngrams.append(padded[i : i + n])
        return ngrams


class Vocabulary:
    """Word-level vocabulary with <PAD>=0 and <UNK>=1 plus subword vocabulary for Indonesian morphology."""

    PAD_TOKEN = "<PAD>"
    UNK_TOKEN = "<UNK>"
    PAD_IDX = 0
    UNK_IDX = 1

    def __init__(
        self,
        token_to_idx: dict[str, int] | None = None,
        ngram_to_idx: dict[str, int] | None = None,
    ) -> None:
        if token_to_idx is None:
            self.token_to_idx = {self.PAD_TOKEN: self.PAD_IDX, self.UNK_TOKEN: self.UNK_IDX}
        else:
            self.token_to_idx = dict(token_to_idx)
        self.idx_to_token = {v: k for k, v in self.token_to_idx.items()}
        self.ngram_to_idx = dict(ngram_to_idx or {self.PAD_TOKEN: 0, self.UNK_TOKEN: 1})

    def __len__(self) -> int:
        return len(self.token_to_idx)

    @property
    def ngram_vocab_size(self) -> int:
        return len(self.ngram_to_idx)

    @classmethod
    def build(
        cls,
        tokenized_texts: Iterable[Sequence[str]],
        ngram_lists: Iterable[Sequence[str]] | None = None,
        min_freq: int = 1,
    ) -> "Vocabulary":
        counts: Counter[str] = Counter()
        for toks in tokenized_texts:
            counts.update(toks)
        token_to_idx = {cls.PAD_TOKEN: cls.PAD_IDX, cls.UNK_TOKEN: cls.UNK_IDX}
        for tok, freq in sorted(counts.items(), key=lambda x: (-x[1], x[0])):
            if freq >= min_freq and tok not in token_to_idx:
                token_to_idx[tok] = len(token_to_idx)

        ngram_to_idx = {cls.PAD_TOKEN: 0, cls.UNK_TOKEN: 1}
        if ngram_lists is not None:
            ng_counts: Counter[str] = Counter()
            for ngs in ngram_lists:
                ng_counts.update(ngs)
            for ng, freq in sorted(ng_counts.items(), key=lambda x: (-x[1], x[0])):
                if freq >= 1 and ng not in ngram_to_idx:
                    ngram_to_idx[ng] = len(ngram_to_idx)
        return cls(token_to_idx, ngram_to_idx)

    def encode(self, tokens: Sequence[str], max_len: int = 24) -> Tuple[List[int], int]:
        ids = [self.token_to_idx.get(t, self.UNK_IDX) for t in tokens[:max_len]]
        real_len = max(1, len(ids))
        if not ids:
            ids = [self.UNK_IDX]
        if len(ids) < max_len:
            ids = ids + [self.PAD_IDX] * (max_len - len(ids))
        return ids, real_len

    def encode_ngrams(self, ngrams: Sequence[str], max_ngrams: int = 96) -> List[int]:
        ids = [self.ngram_to_idx.get(ng, self.UNK_IDX) for ng in ngrams[:max_ngrams]]
        if not ids:
            ids = [self.UNK_IDX]
        if len(ids) < max_ngrams:
            ids = ids + [self.PAD_IDX] * (max_ngrams - len(ids))
        return ids

    def in_vocab_coverage(self, tokens: Sequence[str]) -> float:
        if not tokens:
            return 0.0
        known = sum(1 for t in tokens if t in self.token_to_idx and t not in (self.PAD_TOKEN, self.UNK_TOKEN))
        return known / len(tokens)

    def to_dict(self) -> dict:
        return {"token_to_idx": dict(self.token_to_idx), "ngram_to_idx": dict(self.ngram_to_idx)}

    @classmethod
    def from_dict(cls, d: dict) -> "Vocabulary":
        if "token_to_idx" in d:
            return cls(d["token_to_idx"], d.get("ngram_to_idx"))
        return cls(d)
