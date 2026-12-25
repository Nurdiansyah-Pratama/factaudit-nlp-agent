"""Autonomous Multi-Step Agentic Loop (Perception -> Plan -> Retrieve -> Verify -> Critique -> Report)."""

from __future__ import annotations

import time
from dataclasses import dataclass, field
from datetime import datetime
from typing import Any, Dict, List, Optional

from .config import AgentConfig
from .corpus import KnowledgeBase
from .preprocessing import (
    WordPieceInspector,
    decompose_into_claims,
    detect_guardrail_trigger,
    extract_numbers,
)
from .retriever import HybridRetriever, RetrievedEvidence
from .verifier import NLIVerdict, TransformerNLIVerifier


@dataclass
class AgentTraceStep:
    step_name: str
    status: str
    detail: str


@dataclass
class ClaimAuditResult:
    claim: str
    verdict: str  # SUPPORTED | REFUTED | NOT ENOUGH INFORMATION | OUT_OF_SCOPE
    confidence: float
    probabilities: Dict[str, float]
    rationale: str
    primary_citation: str
    evidences: List[RetrievedEvidence]
    trace: List[AgentTraceStep]
    latency_ms: float
    is_grounded: bool


@dataclass
class ParagraphAuditReport:
    timestamp: str
    input_text: str
    model_name: str
    retrieval_mode: str
    claim_results: List[ClaimAuditResult]
    summary_counts: Dict[str, int]
    factual_integrity_score: float
    total_latency_ms: float

    def to_markdown(self) -> str:
        lines = [
            "# Laporan Audit Fakta — FactAudit Agent",
            f"- **Waktu Audit:** {self.timestamp}",
            f"- **Model Verifikasi NLI:** `{self.model_name}`",
            f"- **Mode Retrieval:** `{self.retrieval_mode}`",
            f"- **Skor Integritas Faktual:** `{self.factual_integrity_score:.1f}%` "
            f"(Supported: {self.summary_counts.get('SUPPORTED', 0)}, "
            f"Refuted: {self.summary_counts.get('REFUTED', 0)}, "
            f"NEI: {self.summary_counts.get('NOT ENOUGH INFORMATION', 0)})",
            f"- **Total Latensi:** `{self.total_latency_ms:.1f} ms`",
            "",
            "## Teks Masukan",
            f"> {self.input_text}",
            "",
            "## Hasil Audit per Klaim Atomik",
        ]
        for idx, res in enumerate(self.claim_results, start=1):
            badge = {
                "SUPPORTED": "✅ SUPPORTED (Didukung Bukti)",
                "REFUTED": "❌ REFUTED (Bertentangan dengan Bukti)",
                "NOT ENOUGH INFORMATION": "⚠️ NOT ENOUGH INFORMATION (Bukti Tidak Mencukupi)",
                "OUT_OF_SCOPE": "🛡️ OUT OF SCOPE (Di Luar Domain)",
            }.get(res.verdict, res.verdict)
            lines.extend(
                [
                    f"### Klaim {idx}: {badge}",
                    f"- **Klaim:** {res.claim}",
                    f"- **Keyakinan Model:** `{res.confidence:.2%}` "
                    f"(S={res.probabilities.get('SUPPORTED', 0):.2f}, "
                    f"R={res.probabilities.get('REFUTED', 0):.2f}, "
                    f"NEI={res.probabilities.get('NOT ENOUGH INFORMATION', 0):.2f})",
                    f"- **Sitasi Bukti Utama:** {res.primary_citation}",
                    f"- **Alasan & Self-Critique:** {res.rationale}",
                ]
            )
            if res.evidences:
                top_ev = res.evidences[0]
                lines.append(
                    f"- **Kutipan Bukti:** \"{top_ev.chunk.text}\" "
                    f"(Dense={top_ev.dense_score:.3f}, BM25={top_ev.bm25_score:.2f})"
                )
            lines.append("")
        return "\n".join(lines)


class FactAuditAgent:
    """Autonomous Agentic RAG & Pre-Trained Transformer NLI Fact Verification Agent."""

    def __init__(
        self,
        config: Optional[AgentConfig] = None,
        kb: Optional[KnowledgeBase] = None,
        retriever: Optional[HybridRetriever] = None,
        verifier: Optional[TransformerNLIVerifier] = None,
    ) -> None:
        self.config = config or AgentConfig()
        self.kb = kb if kb is not None else KnowledgeBase.from_json(self.config.corpus_path)
        self.retriever = retriever or HybridRetriever(
            kb=self.kb,
            embedding_model_name=self.config.embedding_model_name,
            rrf_k=self.config.rrf_k,
            bm25_weight=self.config.bm25_weight,
            dense_weight=self.config.dense_weight,
        )
        self.verifier = verifier or TransformerNLIVerifier(
            model_name=self.config.nli_model_name,
            max_length=self.config.max_nli_length,
        )
        self.wordpiece_inspector = WordPieceInspector(self.config.wordpiece_tokenizer_name)
        self.memory: List[ParagraphAuditReport] = []

    def refresh_index(self) -> None:
        """Rebuild hybrid retrieval indices after user uploads new PDF/TXT documents."""
        self.retriever.rebuild_index()

    def audit_claim(
        self,
        claim: str,
        retrieval_mode: Optional[str] = None,
        top_k: Optional[int] = None,
    ) -> ClaimAuditResult:
        t0 = time.perf_counter()
        mode = retrieval_mode or self.config.retrieval_mode
        k = top_k or self.config.top_k
        trace: List[AgentTraceStep] = []

        # STEP 1: Perception & Safety Guardrail
        triggered, reason_code, msg = detect_guardrail_trigger(claim)
        if triggered:
            trace.append(AgentTraceStep("1. Perception & Guardrail", "BLOCKED", f"{reason_code}: {msg}"))
            latency = (time.perf_counter() - t0) * 1000.0
            return ClaimAuditResult(
                claim=claim,
                verdict="NOT ENOUGH INFORMATION",
                confidence=0.95,
                probabilities={"SUPPORTED": 0.0, "REFUTED": 0.0, "NOT ENOUGH INFORMATION": 1.0},
                rationale=msg,
                primary_citation="Tidak ada (ditolak guardrail keamanan / luar domain).",
                evidences=[],
                trace=trace,
                latency_ms=round(latency, 1),
                is_grounded=True,
            )
        trace.append(AgentTraceStep("1. Perception & Guardrail", "OK", f"Klaim valid terdeteksi ({len(claim.split())} kata)."))

        # STEP 2: Planning
        claim_nums = extract_numbers(claim)
        plan_note = (
            f"Strategi: Hybrid Retrieval ({mode}, top_k={k}) + Verifikasi NLI ({self.verifier.model_name})."
        )
        if claim_nums:
            plan_note += f" Audit numerik aktif untuk angka: {claim_nums}."
        trace.append(AgentTraceStep("2. Planning", "OK", plan_note))

        # STEP 3: Tool Execution — Two-Stage Hybrid Retrieval
        evidences = self.retriever.retrieve(claim, top_k=k, mode=mode)
        if not evidences:
            trace.append(AgentTraceStep("3. Hybrid Retrieval", "EMPTY", "Korpus kosong, tidak ada bukti ditemukan."))
            latency = (time.perf_counter() - t0) * 1000.0
            return ClaimAuditResult(
                claim=claim,
                verdict="NOT ENOUGH INFORMATION",
                confidence=1.0,
                probabilities={"SUPPORTED": 0.0, "REFUTED": 0.0, "NOT ENOUGH INFORMATION": 1.0},
                rationale="Korpus pengetahuan belum memiliki dokumen rujukan.",
                primary_citation="Tidak tersedia",
                evidences=[],
                trace=trace,
                latency_ms=round(latency, 1),
                is_grounded=True,
            )

        best_ev = evidences[0]
        trace.append(
            AgentTraceStep(
                "3. Hybrid Retrieval",
                "OK",
                f"Top-1: {best_ev.chunk.citation()} (Dense={best_ev.dense_score:.3f}, BM25={best_ev.bm25_score:.2f}, Overlap={best_ev.lexical_overlap:.2f})",
            )
        )

        # STEP 4: Grounding Sufficiency Gate (Anti-Hallucination Check BEFORE/ALONGSIDE NLI)
        max_dense = max(ev.dense_score for ev in evidences)
        max_overlap = max(ev.lexical_overlap for ev in evidences)
        if max_dense < self.config.min_dense_similarity and max_overlap < self.config.min_lexical_overlap_fallback:
            trace.append(
                AgentTraceStep(
                    "4. Grounding Gate",
                    "ABSTAIN",
                    f"Relevansi bukti terlalu rendah (max_dense={max_dense:.3f} < {self.config.min_dense_similarity}, overlap={max_overlap:.2f}). Menahan keputusan agar bebas halusinasi.",
                )
            )
            latency = (time.perf_counter() - t0) * 1000.0
            return ClaimAuditResult(
                claim=claim,
                verdict="NOT ENOUGH INFORMATION",
                confidence=round(1.0 - max_dense, 4),
                probabilities={"SUPPORTED": 0.05, "REFUTED": 0.05, "NOT ENOUGH INFORMATION": 0.90},
                rationale=(
                    "Tidak ditemukan dokumen rujukan yang cukup relevan di korpus penelitian/pengabdian "
                    f"(skor kemiripan semantik tertinggi {max_dense:.2f}). Agen memilih abstain untuk mencegah halusinasi."
                ),
                primary_citation="Tidak ada bukti relevan pada korpus aktif.",
                evidences=evidences,
                trace=trace,
                latency_ms=round(latency, 1),
                is_grounded=True,
            )

        # STEP 5: Pre-Trained Transformer NLI Verification across top retrieved evidence
        scored_candidates: List[tuple[RetrievedEvidence, NLIVerdict]] = []
        for ev in evidences[: min(3, len(evidences))]:
            # Only verify against sufficiently relevant candidates
            if ev.rank == 1 or ev.dense_score >= self.config.min_dense_similarity:
                v = self.verifier.verify(evidence=ev.chunk.text, claim=claim)
                scored_candidates.append((ev, v))

        # Select decisive grounded verdict: check multi-chunk synthesis if top-2 chunks belong to the same document
        chosen_ev, chosen_verdict = scored_candidates[0]
        if (
            chosen_verdict.label == "NOT ENOUGH INFORMATION"
            and len(evidences) >= 2
            and evidences[0].chunk.doc_id == evidences[1].chunk.doc_id
            and evidences[1].dense_score >= self.config.min_dense_similarity
        ):
            combined_evidence = f"{evidences[0].chunk.text} {evidences[1].chunk.text}"
            multi_v = self.verifier.verify(evidence=combined_evidence, claim=claim)
            if multi_v.label in ("SUPPORTED", "REFUTED") and multi_v.confidence >= 0.45:
                chosen_verdict = multi_v

        if chosen_verdict.label == "NOT ENOUGH INFORMATION" and len(scored_candidates) > 1:
            for alt_ev, alt_v in scored_candidates[1:]:
                if (
                    alt_v.label in ("SUPPORTED", "REFUTED")
                    and alt_v.confidence >= 0.55
                    and alt_ev.dense_score >= max(self.config.min_dense_similarity, best_ev.dense_score - 0.12)
                ):
                    chosen_ev, chosen_verdict = alt_ev, alt_v
                    break

        trace.append(
            AgentTraceStep(
                "4. Transformer NLI Verification",
                "OK",
                f"Prediksi: {chosen_verdict.label} (conf={chosen_verdict.confidence:.2%}) terhadap {chosen_ev.chunk.doc_id}.",
            )
        )

        # STEP 6: Self-Critique & Confidence Calibration
        final_label = chosen_verdict.label
        final_conf = chosen_verdict.confidence
        rationale_parts: List[str] = []

        if final_label in ("SUPPORTED", "REFUTED") and final_conf < self.config.min_nli_confidence:
            final_label = "NOT ENOUGH INFORMATION"
            rationale_parts.append(
                f"Self-critique: keyakinan NLI ({chosen_verdict.confidence:.2%}) di bawah ambang batas "
                f"({self.config.min_nli_confidence:.0%}), sehingga dikalibrasi menjadi NOT ENOUGH INFORMATION."
            )
            trace.append(AgentTraceStep("5. Self-Critique & Calibration", "CALIBRATED", rationale_parts[-1]))
        else:
            if final_label == "SUPPORTED":
                rationale_parts.append(
                    f"Klaim didukung secara konsisten oleh bukti pada {chosen_ev.chunk.citation()}."
                )
            elif final_label == "REFUTED":
                rationale_parts.append(
                    f"Klaim bertentangan dengan fakta yang tercantum pada {chosen_ev.chunk.citation()}."
                )
            else:
                rationale_parts.append(
                    f"Bukti terdekat pada {chosen_ev.chunk.citation()} membahas topik terkait, namun tidak cukup untuk memastikan kebenaran maupun kesalahan klaim."
                )
            if chosen_verdict.numerical_note:
                rationale_parts.append(chosen_verdict.numerical_note)
            trace.append(AgentTraceStep("5. Self-Critique & Calibration", "VERIFIED", f"Keputusan akhir terkalibrasi: {final_label}."))

        latency = (time.perf_counter() - t0) * 1000.0
        return ClaimAuditResult(
            claim=claim,
            verdict=final_label,
            confidence=round(final_conf, 4),
            probabilities=chosen_verdict.probabilities,
            rationale=" ".join(rationale_parts),
            primary_citation=chosen_ev.chunk.citation(),
            evidences=evidences,
            trace=trace,
            latency_ms=round(latency, 1),
            is_grounded=True,
        )

    def audit_paragraph(
        self,
        text: str,
        retrieval_mode: Optional[str] = None,
        top_k: Optional[int] = None,
        save_to_memory: bool = True,
    ) -> ParagraphAuditReport:
        t0 = time.perf_counter()
        mode = retrieval_mode or self.config.retrieval_mode
        claims = decompose_into_claims(text)
        results = [self.audit_claim(c, retrieval_mode=mode, top_k=top_k) for c in claims]

        counts = {"SUPPORTED": 0, "REFUTED": 0, "NOT ENOUGH INFORMATION": 0}
        for r in results:
            counts[r.verdict] = counts.get(r.verdict, 0) + 1

        decided = counts["SUPPORTED"] + counts["REFUTED"]
        integrity = (counts["SUPPORTED"] / decided * 100.0) if decided > 0 else 0.0
        total_ms = (time.perf_counter() - t0) * 1000.0

        report = ParagraphAuditReport(
            timestamp=datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
            input_text=text,
            model_name=self.verifier.model_name,
            retrieval_mode=mode,
            claim_results=results,
            summary_counts=counts,
            factual_integrity_score=round(integrity, 2),
            total_latency_ms=round(total_ms, 1),
        )
        if save_to_memory:
            self.memory.append(report)
        return report
