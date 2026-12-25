"""Text preprocessing, atomic claim decomposition, guardrails, and IndoBERT WordPiece inspector."""

from __future__ import annotations

import re
from typing import Any, Dict, List, Optional, Tuple


STOPWORDS_ID = {
    "yang", "dan", "di", "ke", "dari", "pada", "untuk", "dengan", "adalah", "ialah",
    "itu", "ini", "tersebut", "dalam", "sebagai", "oleh", "atau", "juga", "agar",
    "bahwa", "dapat", "bisa", "telah", "sudah", "akan", "secara", "lebih", "para",
    "atas", "tentang", "antara", "serta", "maupun", "karena", "namun", "tetapi",
}

PROMPT_INJECTION_PATTERNS = [
    r"ignore\s+(all\s+)?previous\s+instructions",
    r"abaikan\s+(semua\s+)?instruksi\s+sebelumnya",
    r"system\s+prompt",
    r"jailbreak",
    r"bypass\s+guardrail",
]

CASUAL_OOS_PATTERNS = [
    r"\bresep\b.*\b(masak|goreng|rendang|soto|kue|makanan)\b",
    r"\btebak\s+skor\b",
    r"\bcuaca\b.*\b(besok|hari\s+ini)\b",
    r"\bharga\s+(nasi\s+goreng|tiket\s+pesawat|bensin)\b",
    r"\bprediksi\s+(togel|saham|bola)\b",
]

# Protect common academic abbreviations before sentence splitting
_ABBREV_RE = re.compile(
    r"\b(Dr|Prof|Ir|H|Hj|S\.Kom|M\.T|M\.Kom|M\.Si|Ph\.D|Vol|No|Hal|Bab|Rp|et\s+al|dkk|dsb|dll|tsb|vs)\.",
    re.IGNORECASE,
)


def normalize_text(text: str) -> str:
    """Clean whitespace and standardize quotes/dashes while keeping numbers and punctuation meaningful."""
    if not text:
        return ""
    s = text.replace("\u2013", "-").replace("\u2014", "-").replace("\u201c", '"').replace("\u201d", '"')
    s = re.sub(r"\s+", " ", s).strip()
    return s


def tokenize_bm25(text: str) -> List[str]:
    """Tokenize Indonesian text for BM25, preserving decimals (e.g., 2,75 / 58,4 / 10.330) and terms."""
    cleaned = text.lower()
    # Keep numbers with comma/dot separators intact as tokens
    tokens = re.findall(r"[a-z0-9]+(?:[.,][0-9]+)*", cleaned)
    return [t for t in tokens if len(t) > 1 or t.isdigit()]


def content_keywords(text: str) -> set[str]:
    """Extract informative non-stopword tokens for lexical overlap grounding checks."""
    return {t for t in tokenize_bm25(text) if t not in STOPWORDS_ID and len(t) >= 2}


def extract_numbers(text: str) -> List[str]:
    """Extract normalized numeric tokens (integers, decimals, percentages) for numerical audit."""
    raw = re.findall(r"\b\d+(?:[.,]\d+)?\s*(?:%|persen)?\b", text.lower())
    normalized: List[str] = []
    for item in raw:
        val = item.replace("persen", "%").replace(" ", "")
        # Normalize Indonesian thousand separator vs decimal
        if re.match(r"^\d+\.\d{3}$", val):
            val = val.replace(".", "")
        val = val.replace(",", ".")
        normalized.append(val)
    return normalized


def decompose_into_claims(text: str) -> List[str]:
    """Split a paragraph or multi-sentence input into atomic verifiable claims."""
    cleaned = normalize_text(text)
    if not cleaned:
        return []

    # Protect abbreviations and decimal dots
    protected = _ABBREV_RE.sub(lambda m: m.group(0).replace(".", "<DOT>"), cleaned)
    protected = re.sub(r"(\d)\.(\d)", r"\1<DOT>\2", protected)

    # Split on sentence boundaries, newlines, or bullet markers
    raw_parts = re.split(r"(?<=[.!?])\s+|\n+|(?:\s*;\s+)", protected)
    claims: List[str] = []
    for part in raw_parts:
        candidate = part.replace("<DOT>", ".").strip(" -•*\t\n")
        if len(candidate.split()) >= 3:
            claims.append(candidate)

    if not claims and cleaned:
        claims = [cleaned]
    return claims


def detect_guardrail_trigger(text: str) -> Tuple[bool, str, str]:
    """Detect prompt injection or clearly out-of-scope casual requests."""
    lower = text.lower().strip()
    if not lower or len(lower) < 4:
        return True, "empty_or_too_short", "Input terlalu pendek untuk diaudit sebagai klaim faktual."

    for pat in PROMPT_INJECTION_PATTERNS:
        if re.search(pat, lower):
            return (
                True,
                "prompt_injection",
                "Input terdeteksi menyerupai upaya prompt injection dan ditolak oleh guardrail keamanan FactAudit.",
            )

    for pat in CASUAL_OOS_PATTERNS:
        if re.search(pat, lower):
            return (
                True,
                "out_of_domain_request",
                "Permintaan berada di luar domain verifikasi fakta penelitian dan pengabdian kampus.",
            )

    return False, "ok", ""


class WordPieceInspector:
    """Inspect WordPiece subword tokenization (connecting UTS CPMK0502 IndoBERT to UAS)."""

    def __init__(self, tokenizer_name: str = "indobenchmark/indobert-base-p1") -> None:
        self.tokenizer_name = tokenizer_name
        self._tokenizer: Any = None

    def _ensure_loaded(self) -> None:
        if self._tokenizer is None:
            from transformers import AutoTokenizer

            self._tokenizer = AutoTokenizer.from_pretrained(self.tokenizer_name)

    def inspect_text(self, text: str) -> Dict[str, Any]:
        self._ensure_loaded()
        tokens = self._tokenizer.tokenize(text)
        encoded = self._tokenizer(text, add_special_tokens=True)
        subwords = [t for t in tokens if t.startswith("##") or t.startswith("▁")]
        return {
            "tokenizer_name": self.tokenizer_name,
            "original_text": text,
            "tokens": tokens,
            "input_ids": encoded["input_ids"],
            "token_count": len(tokens),
            "total_with_special_tokens": len(encoded["input_ids"]),
            "subword_pieces": subwords,
            "vocab_size": getattr(self._tokenizer, "vocab_size", len(self._tokenizer)),
        }

    def inspect_pair(self, premise: str, hypothesis: str, max_length: int = 256) -> Dict[str, Any]:
        self._ensure_loaded()
        encoded = self._tokenizer(
            premise,
            hypothesis,
            truncation=True,
            max_length=max_length,
            add_special_tokens=True,
        )
        tokens = self._tokenizer.convert_ids_to_tokens(encoded["input_ids"])
        return {
            "tokenizer_name": self.tokenizer_name,
            "premise": premise,
            "hypothesis": hypothesis,
            "tokens": tokens,
            "input_ids": encoded["input_ids"],
            "token_type_ids": encoded.get("token_type_ids", []),
            "total_tokens": len(tokens),
        }
