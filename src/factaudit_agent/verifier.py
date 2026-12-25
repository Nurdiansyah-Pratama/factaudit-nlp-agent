"""Pre-trained Indonesian NLI Transformer Verifier + Classical ML Baseline for Comparison."""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, List, Optional

import numpy as np
import torch
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline

from .preprocessing import extract_numbers


CANONICAL_LABELS = ("SUPPORTED", "REFUTED", "NOT ENOUGH INFORMATION")


def _map_raw_nli_label(raw_label: str) -> str:
    low = raw_label.lower().strip()
    if "entail" in low or "support" in low:
        return "SUPPORTED"
    if "contra" in low or "refut" in low:
        return "REFUTED"
    return "NOT ENOUGH INFORMATION"


@dataclass
class NLIVerdict:
    label: str  # SUPPORTED | REFUTED | NOT ENOUGH INFORMATION
    confidence: float
    probabilities: Dict[str, float]
    model_name: str
    numerical_note: str = ""


class TransformerNLIVerifier:
    """Pre-trained Indonesian/Multilingual NLI Transformer for Claim-Evidence Verification."""

    def __init__(
        self,
        model_name: str = "LazarusNLP/indobert-lite-base-p1-indonli-multilingual-nli-distil-mdeberta",
        max_length: int = 384,
    ) -> None:
        self.model_name = model_name
        self.max_length = max_length
        self._tokenizer: Any = None
        self._model: Any = None
        self._id2canonical: Dict[int, str] = {}

    def load(self) -> None:
        if self._model is not None:
            return
        from transformers import AutoModelForSequenceClassification, AutoTokenizer

        self._tokenizer = AutoTokenizer.from_pretrained(self.model_name)
        self._model = AutoModelForSequenceClassification.from_pretrained(self.model_name)
        self._model.eval()
        raw_id2label = getattr(self._model.config, "id2label", {})
        self._id2canonical = {int(k): _map_raw_nli_label(str(v)) for k, v in raw_id2label.items()}

    def verify(self, evidence: str, claim: str) -> NLIVerdict:
        """Verify hypothesis (claim) against premise (evidence)."""
        self.load()
        inputs = self._tokenizer(
            evidence,
            claim,
            return_tensors="pt",
            truncation=True,
            max_length=self.max_length,
        )
        with torch.no_grad():
            logits = self._model(**inputs).logits
            probs_t = torch.softmax(logits, dim=-1).squeeze(0)

        probs_map: Dict[str, float] = {lbl: 0.0 for lbl in CANONICAL_LABELS}
        for idx, p in enumerate(probs_t.tolist()):
            canon = self._id2canonical.get(idx, "NOT ENOUGH INFORMATION")
            probs_map[canon] = round(probs_map.get(canon, 0.0) + float(p), 4)

        best_label = max(probs_map.items(), key=lambda x: x[1])[0]
        best_conf = probs_map[best_label]

        # Audit numerical consistency as transparent supplementary note
        c_nums = extract_numbers(claim)
        e_nums = extract_numbers(evidence)
        num_note = ""
        if c_nums and e_nums:
            missing_nums = [x for x in c_nums if x not in e_nums]
            if missing_nums:
                num_note = (
                    f"Catatan angka: klaim menyebut {c_nums}, sedangkan bukti memuat {e_nums} "
                    f"(angka tidak cocok: {missing_nums})."
                )
            else:
                num_note = f"Angka pada klaim ({c_nums}) konsisten dengan bukti."

        return NLIVerdict(
            label=best_label,
            confidence=round(best_conf, 4),
            probabilities=probs_map,
            model_name=self.model_name,
            numerical_note=num_note,
        )


class BaselineMLVerifier:
    """Classical ML NLI Baseline (TF-IDF + LogisticRegression + Lexical/Negation Features) for comparison."""

    NEGATION_WORDS = {"tidak", "bukan", "tanpa", "belum", "jangan", "mustahil", "gagal", "menurunkan"}

    def __init__(self, pairs_path: Path) -> None:
        self.pairs_path = Path(pairs_path)
        self.model_name = "Baseline_ML_TFIDF_LogReg"
        self._vectorizer = TfidfVectorizer(ngram_range=(1, 2), max_features=3000)
        self._clf = LogisticRegression(max_iter=1000, C=1.5, class_weight="balanced")
        self._fitted = False

    def _featurize(self, evidence: str, claim: str) -> str:
        e_toks = set(evidence.lower().split())
        c_toks = set(claim.lower().split())
        overlap = len(e_toks & c_toks) / max(1, len(c_toks))
        neg_mismatch = int(bool(c_toks & self.NEGATION_WORDS) != bool(e_toks & self.NEGATION_WORDS))
        e_nums = set(extract_numbers(evidence))
        c_nums = set(extract_numbers(claim))
        num_mismatch = int(bool(c_nums and e_nums and not c_nums.issubset(e_nums)))
        flags = (
            f" __ov_{'high' if overlap >= 0.45 else 'mid' if overlap >= 0.25 else 'low'} "
            f"__neg_{neg_mismatch} __num_{num_mismatch}"
        )
        return f"{claim} [SEP] {evidence}{flags}"

    def fit(self) -> None:
        if self._fitted:
            return
        raw = json.loads(self.pairs_path.read_text(encoding="utf-8"))
        texts: List[str] = []
        labels: List[str] = []
        for item in raw.get("pairs", []):
            texts.append(self._featurize(item["evidence"], item["claim"]))
            labels.append(_map_raw_nli_label(item["label"]))
        x = self._vectorizer.fit_transform(texts)
        self._clf.fit(x, labels)
        self._fitted = True

    def verify(self, evidence: str, claim: str) -> NLIVerdict:
        self.fit()
        x = self._vectorizer.transform([self._featurize(evidence, claim)])
        probs = self._clf.predict_proba(x)[0]
        probs_map: Dict[str, float] = {lbl: 0.0 for lbl in CANONICAL_LABELS}
        for cls_name, p in zip(self._clf.classes_, probs):
            probs_map[str(cls_name)] = round(float(p), 4)
        best_label = max(probs_map.items(), key=lambda x: x[1])[0]
        return NLIVerdict(
            label=best_label,
            confidence=round(probs_map[best_label], 4),
            probabilities=probs_map,
            model_name=self.model_name,
        )
