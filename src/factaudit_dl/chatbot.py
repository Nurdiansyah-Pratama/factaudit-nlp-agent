"""Inference wrapper for FactAudit Deep Learning Chatbot (PyTorch DeepSubwordNeuralNet + BiGRU Attention)."""

from __future__ import annotations

import math
import random
from dataclasses import dataclass, field
from pathlib import Path
from typing import Dict, List, Tuple

import joblib
import torch

from .model import BiGRUAttentionIntentClassifier, DeepSubwordNeuralNet, EmbeddingMLPClassifier
from .preprocessing import IndonesianDLPreprocessor, Vocabulary


OOS_FALLBACK_MESSAGE = (
    "Maaf, pertanyaan tersebut berada di luar cakupan domain FactAudit (verifikasi fakta & NLI). "
    "Saya dapat membantu menjelaskan konsep entailment/contradiction/neutral, tips cek fakta & kredibilitas sumber, "
    "atau mengaudit klaim penelitian/pengabdian secara langsung."
)


@dataclass
class DLReply:
    user_text: str
    cleaned_text: str
    intent: str
    confidence: float
    entropy_ratio: float
    vocab_coverage: float
    is_fallback: bool
    response: str
    top_attention_tokens: List[Tuple[str, float]] = field(default_factory=list)


class FactAuditDLChatbot:
    """Deep Learning Intent Chatbot for FactAudit (PyTorch)."""

    def __init__(
        self,
        checkpoint_path: Path,
        deterministic: bool = True,
        seed: int = 42,
    ) -> None:
        ckpt_path = Path(checkpoint_path)
        ckpt = torch.load(ckpt_path, map_location="cpu", weights_only=False)
        self.model_name: str = ckpt["model_name"]
        self.vocab = Vocabulary.from_dict(ckpt["vocab"])
        self.classes: List[str] = list(ckpt["classes"])
        self.responses: Dict[str, List[str]] = ckpt["responses"]
        self.cfg: dict = ckpt["config"]
        self.prep = IndonesianDLPreprocessor()
        self.deterministic = deterministic
        self._rng = random.Random(seed)
        self.vectorizer = None
        self.attn_model = None

        if self.model_name == "DeepSubword_NeuralNet_PyTorch":
            self.model = DeepSubwordNeuralNet(
                input_dim=ckpt["input_dim"],
                num_classes=len(self.classes),
                hidden_dim=192,
                dropout=0.35,
            )
            self.model.load_state_dict(ckpt["state_dict"])
            vec_path = ckpt_path.parent / ckpt["vectorizer_path"]
            self.vectorizer = joblib.load(vec_path)
            if "bigru_state_dict" in ckpt:
                self.attn_model = BiGRUAttentionIntentClassifier(
                    vocab_size=len(self.vocab),
                    num_classes=len(self.classes),
                    embed_dim=self.cfg["embed_dim"],
                    hidden_dim=self.cfg["hidden_dim"],
                    num_layers=self.cfg["num_layers"],
                    dropout=self.cfg["dropout"],
                    ngram_vocab_size=self.vocab.ngram_vocab_size,
                )
                self.attn_model.load_state_dict(ckpt["bigru_state_dict"])
                self.attn_model.eval()
        elif "BiGRU" in self.model_name:
            self.model = BiGRUAttentionIntentClassifier(
                vocab_size=len(self.vocab),
                num_classes=len(self.classes),
                embed_dim=self.cfg["embed_dim"],
                hidden_dim=self.cfg["hidden_dim"],
                num_layers=self.cfg["num_layers"],
                dropout=self.cfg["dropout"],
                ngram_vocab_size=self.vocab.ngram_vocab_size,
            )
            self.model.load_state_dict(ckpt["state_dict"])
        else:
            self.model = EmbeddingMLPClassifier(
                vocab_size=len(self.vocab),
                num_classes=len(self.classes),
                embed_dim=self.cfg["embed_dim"],
                hidden_dim=self.cfg["hidden_dim"] * 2,
                dropout=self.cfg["dropout"],
                ngram_vocab_size=self.vocab.ngram_vocab_size,
            )
            self.model.load_state_dict(ckpt["state_dict"])
        self.model.eval()

    def reply(self, text: str) -> DLReply:
        cleaned = self.prep.clean_text(text)
        toks = cleaned.split() if cleaned else []
        cov = self.vocab.in_vocab_coverage(toks)
        max_len = self.cfg.get("max_len", 24)
        max_ngrams = self.cfg.get("max_ngrams", 96)
        ids, _ = self.vocab.encode(toks, max_len=max_len)
        ng_ids = self.vocab.encode_ngrams(self.prep.char_ngrams(text), max_ngrams=max_ngrams)

        with torch.no_grad():
            if self.model_name == "DeepSubword_NeuralNet_PyTorch" and self.vectorizer is not None:
                x_feat = torch.tensor(self.vectorizer.transform([cleaned]).toarray(), dtype=torch.float32)
                logits = self.model(x_feat)
                if self.attn_model is not None:
                    _, attn = self.attn_model(
                        torch.tensor([ids], dtype=torch.long),
                        torch.tensor([ng_ids], dtype=torch.long),
                    )
                    attn_list = attn.squeeze(0).tolist()
                else:
                    attn_list = [1.0 / max(1, len(toks))] * len(toks)
            else:
                logits, attn = self.model(
                    torch.tensor([ids], dtype=torch.long),
                    torch.tensor([ng_ids], dtype=torch.long),
                )
                attn_list = attn.squeeze(0).tolist()

            probs = torch.softmax(logits, dim=-1).squeeze(0)
            conf, idx = probs.max(dim=-1)
            conf_f = float(conf.item())
            intent = self.classes[int(idx.item())]
            ent = float(-(probs * torch.log(probs.clamp(min=1e-9))).sum().item())
            ent_ratio = ent / math.log(len(self.classes))

        top_attn: List[Tuple[str, float]] = []
        for tok, w in zip(toks[:max_len], attn_list[: len(toks)]):
            top_attn.append((tok, round(float(w), 4)))
        top_attn.sort(key=lambda x: -x[1])

        is_fallback = (
            not toks
            or conf_f < self.cfg.get("oos_confidence_threshold", 0.58)
            or ent_ratio > self.cfg.get("oos_max_entropy_ratio", 0.62)
            or cov < self.cfg.get("oos_min_vocab_coverage", 0.45)
        )

        if is_fallback:
            return DLReply(
                user_text=text,
                cleaned_text=cleaned,
                intent="out_of_scope",
                confidence=round(conf_f, 4),
                entropy_ratio=round(ent_ratio, 4),
                vocab_coverage=round(cov, 4),
                is_fallback=True,
                response=OOS_FALLBACK_MESSAGE,
                top_attention_tokens=top_attn[:5],
            )

        candidates = self.responses.get(intent, ["Terima kasih telah menghubungi FactAudit."])
        resp = candidates[0] if self.deterministic else self._rng.choice(candidates)
        return DLReply(
            user_text=text,
            cleaned_text=cleaned,
            intent=intent,
            confidence=round(conf_f, 4),
            entropy_ratio=round(ent_ratio, 4),
            vocab_coverage=round(cov, 4),
            is_fallback=False,
            response=resp,
            top_attention_tokens=top_attn[:5],
        )
