"""FactAudit Autonomous RAG & Pre-Trained Transformer NLI Agent (UAS CPMK0503)."""

from .config import AgentConfig
from .preprocessing import (
    WordPieceInspector,
    decompose_into_claims,
    detect_guardrail_trigger,
    normalize_text,
    tokenize_bm25,
)
from .corpus import EvidenceChunk, KnowledgeBase
from .retriever import HybridRetriever, RetrievedEvidence
from .verifier import BaselineMLVerifier, NLIVerdict, TransformerNLIVerifier
from .agent import AgentTraceStep, ClaimAuditResult, FactAuditAgent, ParagraphAuditReport

__all__ = [
    "AgentConfig",
    "WordPieceInspector",
    "decompose_into_claims",
    "detect_guardrail_trigger",
    "normalize_text",
    "tokenize_bm25",
    "EvidenceChunk",
    "KnowledgeBase",
    "HybridRetriever",
    "RetrievedEvidence",
    "BaselineMLVerifier",
    "NLIVerdict",
    "TransformerNLIVerifier",
    "AgentTraceStep",
    "ClaimAuditResult",
    "FactAuditAgent",
    "ParagraphAuditReport",
]
