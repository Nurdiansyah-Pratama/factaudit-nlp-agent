"""Central configuration for FactAudit Autonomous NLP Agent."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path


DEFAULT_ROOT = Path(__file__).resolve().parents[2]


@dataclass
class AgentConfig:
    project_root: Path = DEFAULT_ROOT
    corpus_path: Path = DEFAULT_ROOT / "data" / "corpus_penelitian_pengabdian.json"
    eval_benchmark_path: Path = DEFAULT_ROOT / "data" / "factaudit_eval_benchmark.json"
    claim_pairs_path: Path = DEFAULT_ROOT / "data" / "claim_evidence_pairs.json"
    intents_path: Path = DEFAULT_ROOT / "data" / "intents.json"
    artifacts_dir: Path = DEFAULT_ROOT / "artifacts"

    # Pre-trained Hugging Face models
    embedding_model_name: str = "sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2"
    nli_model_name: str = "w11wo/indonesian-roberta-base-indonli"
    secondary_nli_model_name: str = "LazarusNLP/indobert-lite-base-p1-indonli-multilingual-nli-distil-mdeberta"
    wordpiece_tokenizer_name: str = "indobenchmark/indobert-base-p1"

    # Hybrid retrieval parameters (BM25 + Dense Semantic Embeddings + RRF)
    retrieval_mode: str = "hybrid"  # "bm25" | "dense" | "hybrid"
    top_k: int = 3
    rrf_k: int = 60
    bm25_weight: float = 0.45
    dense_weight: float = 0.55

    # Grounding & anti-hallucination guardrail thresholds
    min_dense_similarity: float = 0.40
    min_lexical_overlap_fallback: float = 0.14
    min_nli_confidence: float = 0.36
    max_nli_length: int = 384
