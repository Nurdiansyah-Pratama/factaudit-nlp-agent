"""Comprehensive Scientific Evaluation Suite for UAS CPMK0503 (Ablation, Model Comparison, Error Analysis)."""

from __future__ import annotations

import json
import time
from collections import Counter
from pathlib import Path
from typing import Any, Dict, List

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
    precision_recall_fscore_support,
)

from .agent import FactAuditAgent
from .config import AgentConfig
from .corpus import KnowledgeBase
from .retriever import HybridRetriever
from .verifier import BaselineMLVerifier, CANONICAL_LABELS, TransformerNLIVerifier


def evaluate_retrieval_ablation(
    retriever: HybridRetriever,
    cases: List[Dict[str, Any]],
) -> Dict[str, Dict[str, float]]:
    """Compare BM25 Only vs Dense Semantic Only vs Hybrid RRF on in-corpus claims."""
    in_corpus_cases = [c for c in cases if c.get("expected_doc_id")]
    modes = ["bm25", "dense", "hybrid"]
    summary: Dict[str, Dict[str, float]] = {}

    for mode in modes:
        r1 = r3 = r5 = 0
        rr_sum = 0.0
        latencies: List[float] = []
        for case in in_corpus_cases:
            t0 = time.perf_counter()
            evs = retriever.retrieve(case["claim"], top_k=5, mode=mode)
            latencies.append((time.perf_counter() - t0) * 1000.0)
            doc_ids = [ev.chunk.doc_id for ev in evs]
            target = case["expected_doc_id"]
            if target in doc_ids[:1]:
                r1 += 1
            if target in doc_ids[:3]:
                r3 += 1
            if target in doc_ids[:5]:
                r5 += 1
            if target in doc_ids:
                rr_sum += 1.0 / (doc_ids.index(target) + 1)

        total = max(1, len(in_corpus_cases))
        summary[mode] = {
            "num_queries": total,
            "recall_at_1": round(r1 / total, 4),
            "recall_at_3": round(r3 / total, 4),
            "recall_at_5": round(r5 / total, 4),
            "mrr": round(rr_sum / total, 4),
            "avg_latency_ms": round(float(np.mean(latencies)), 2),
        }
    return summary


def _classify_error_mode(case: Dict[str, Any], pred: str, retrieved_doc_ids: List[str]) -> str:
    expected_doc = case.get("expected_doc_id")
    if expected_doc and expected_doc not in retrieved_doc_ids[:3]:
        return "Retrieval Miss (Dokumen Rujukan Tidak Masuk Top-3)"
    if case["expected_label"] == "REFUTED" and case.get("challenge_type") == "numerical":
        return "Numerical Sensitivity (Perbedaan Angka/Satuan Halus)"
    if case["expected_label"] == "REFUTED" and case.get("challenge_type") == "negation":
        return "Implicit/Explicit Negation Error"
    if case["expected_label"] == "NOT ENOUGH INFORMATION" and pred != "NOT ENOUGH INFORMATION":
        return "Over-Confident Prediction (Kurang Hati-hati pada Klaim Tanpa Bukti)"
    if pred == "NOT ENOUGH INFORMATION" and case["expected_label"] != "NOT ENOUGH INFORMATION":
        return "Over-Cautious Abstention (Terlalu Konservatif)"
    return "Semantic Paraphrase / Nuance Mismatch"


def evaluate_end_to_end_agent(
    agent: FactAuditAgent,
    cases: List[Dict[str, Any]],
    label: str,
) -> Dict[str, Any]:
    y_true: List[str] = []
    y_pred: List[str] = []
    latencies: List[float] = []
    detailed_rows: List[Dict[str, Any]] = []
    errors: List[Dict[str, Any]] = []

    for case in cases:
        res = agent.audit_claim(case["claim"], retrieval_mode="hybrid", top_k=3)
        y_true.append(case["expected_label"])
        y_pred.append(res.verdict)
        latencies.append(res.latency_ms)
        top_docs = [ev.chunk.doc_id for ev in res.evidences]
        is_correct = res.verdict == case["expected_label"]

        row = {
            "id": case["id"],
            "claim": case["claim"],
            "expected_label": case["expected_label"],
            "predicted_label": res.verdict,
            "confidence": res.confidence,
            "correct": is_correct,
            "challenge_type": case.get("challenge_type", "standard"),
            "expected_doc_id": case.get("expected_doc_id"),
            "retrieved_top_docs": top_docs,
            "primary_citation": res.primary_citation,
            "latency_ms": res.latency_ms,
        }
        detailed_rows.append(row)
        if not is_correct:
            err_mode = _classify_error_mode(case, res.verdict, top_docs)
            errors.append({**row, "error_mode": err_mode, "rationale": res.rationale})

    acc = float(accuracy_score(y_true, y_pred))
    prec, rec, f1, _ = precision_recall_fscore_support(
        y_true, y_pred, labels=list(CANONICAL_LABELS), average="macro", zero_division=0
    )
    cm = confusion_matrix(y_true, y_pred, labels=list(CANONICAL_LABELS))
    cls_rep = classification_report(
        y_true, y_pred, labels=list(CANONICAL_LABELS), output_dict=True, zero_division=0
    )

    # Breakdown by challenge_type
    by_challenge: Dict[str, Dict[str, Any]] = {}
    for ch in sorted({c.get("challenge_type", "standard") for c in cases}):
        sub = [r for r in detailed_rows if r["challenge_type"] == ch]
        sub_acc = sum(1 for r in sub if r["correct"]) / max(1, len(sub))
        by_challenge[ch] = {"count": len(sub), "accuracy": round(sub_acc, 4)}

    # Out-of-domain & Unanswerable Abstention / Anti-Hallucination Rate
    nei_cases = [r for r in detailed_rows if r["expected_label"] == "NOT ENOUGH INFORMATION"]
    abstention_rate = sum(1 for r in nei_cases if r["predicted_label"] == "NOT ENOUGH INFORMATION") / max(1, len(nei_cases))

    err_counts = dict(Counter(e["error_mode"] for e in errors))

    return {
        "model_label": label,
        "model_name": agent.verifier.model_name,
        "total_cases": len(cases),
        "accuracy": round(acc, 4),
        "macro_precision": round(float(prec), 4),
        "macro_recall": round(float(rec), 4),
        "macro_f1": round(float(f1), 4),
        "anti_hallucination_abstention_rate": round(abstention_rate, 4),
        "avg_latency_ms": round(float(np.mean(latencies)), 2),
        "confusion_matrix": cm.tolist(),
        "labels": list(CANONICAL_LABELS),
        "classification_report": cls_rep,
        "robustness_by_challenge": by_challenge,
        "error_mode_counts": err_counts,
        "error_examples": errors[:15],
    }


def _generate_evaluation_charts(
    retrieval_summary: Dict[str, Dict[str, float]],
    model_results: List[Dict[str, Any]],
    primary_result: Dict[str, Any],
    eval_dir: Path,
) -> Dict[str, str]:
    eval_dir.mkdir(parents=True, exist_ok=True)
    paths: Dict[str, str] = {}

    # 1. Retrieval Ablation Chart
    modes = ["bm25", "dense", "hybrid"]
    mode_labels = ["BM25 Only\n(Leksikal)", "Dense Only\n(Transformer Emb.)", "Hybrid RRF\n(BM25 + Dense)"]
    r1 = [retrieval_summary[m]["recall_at_1"] for m in modes]
    r3 = [retrieval_summary[m]["recall_at_3"] for m in modes]
    mrr = [retrieval_summary[m]["mrr"] for m in modes]

    x = np.arange(len(modes))
    w = 0.25
    fig, ax = plt.subplots(figsize=(8.8, 4.6))
    b1 = ax.bar(x - w, r1, w, label="Recall@1", color="#3b82f6")
    b2 = ax.bar(x, r3, w, label="Recall@3", color="#10b981")
    b3 = ax.bar(x + w, mrr, w, label="MRR", color="#8b5cf6")
    for bars in (b1, b2, b3):
        for bar in bars:
            h = bar.get_height()
            ax.annotate(f"{h:.2f}", (bar.get_x() + bar.get_width() / 2, h), ha="center", va="bottom", fontsize=9)
    ax.set_xticks(x)
    ax.set_xticklabels(mode_labels)
    ax.set_ylim(0, 1.15)
    ax.set_ylabel("Skor")
    ax.set_title("Ablation Study Tahap Retrieval (Korpus Penelitian & Pengabdian)")
    ax.legend()
    ax.grid(axis="y", alpha=0.3)
    plt.tight_layout()
    p1 = eval_dir / "uas_retrieval_ablation.png"
    fig.savefig(p1, dpi=150)
    plt.close(fig)
    paths["retrieval_ablation"] = str(p1)

    # 2. End-to-End Model Comparison Chart
    names = [m["model_label"] for m in model_results]
    accs = [m["accuracy"] for m in model_results]
    f1s = [m["macro_f1"] for m in model_results]
    absts = [m["anti_hallucination_abstention_rate"] for m in model_results]

    x = np.arange(len(names))
    fig, ax = plt.subplots(figsize=(9.2, 4.8))
    b1 = ax.bar(x - w, accs, w, label="Accuracy", color="#2563eb")
    b2 = ax.bar(x, f1s, w, label="Macro F1", color="#059669")
    b3 = ax.bar(x + w, absts, w, label="Anti-Hallucination (NEI Recall)", color="#f59e0b")
    for bars in (b1, b2, b3):
        for bar in bars:
            h = bar.get_height()
            ax.annotate(f"{h:.2f}", (bar.get_x() + bar.get_width() / 2, h), ha="center", va="bottom", fontsize=9)
    ax.set_xticks(x)
    ax.set_xticklabels(names)
    ax.set_ylim(0, 1.15)
    ax.set_ylabel("Skor")
    ax.set_title("Perbandingan Model Verifikasi Fakta End-to-End (60 Kasus Benchmark)")
    ax.legend()
    ax.grid(axis="y", alpha=0.3)
    plt.tight_layout()
    p2 = eval_dir / "uas_model_comparison.png"
    fig.savefig(p2, dpi=150)
    plt.close(fig)
    paths["model_comparison"] = str(p2)

    # 3. Confusion Matrix of Primary FactAudit Agent
    cm = np.array(primary_result["confusion_matrix"])
    short_labels = ["SUPPORTED", "REFUTED", "NEI"]
    fig, ax = plt.subplots(figsize=(6.4, 5.4))
    im = ax.imshow(cm, interpolation="nearest", cmap="Blues")
    ax.figure.colorbar(im, ax=ax)
    ax.set(
        xticks=np.arange(len(short_labels)),
        yticks=np.arange(len(short_labels)),
        xticklabels=short_labels,
        yticklabels=short_labels,
        title=f"Confusion Matrix — {primary_result['model_label']}",
        ylabel="Label Aktual",
        xlabel="Label Prediksi",
    )
    thresh = cm.max() / 2.0 if cm.max() > 0 else 0.5
    for i in range(cm.shape[0]):
        for j in range(cm.shape[1]):
            ax.text(
                j,
                i,
                f"{cm[i, j]}",
                ha="center",
                va="center",
                fontsize=12,
                color="white" if cm[i, j] > thresh else "black",
            )
    plt.tight_layout()
    p3 = eval_dir / "uas_confusion_matrix.png"
    fig.savefig(p3, dpi=150)
    plt.close(fig)
    paths["confusion_matrix"] = str(p3)

    # 4. Robustness Breakdown Chart
    rb = primary_result["robustness_by_challenge"]
    ch_names = list(rb.keys())
    ch_accs = [rb[k]["accuracy"] for k in ch_names]
    fig, ax = plt.subplots(figsize=(8.6, 4.4))
    bars = ax.barh(ch_names, ch_accs, color="#0ea5e9")
    for bar, k in zip(bars, ch_names):
        w_val = bar.get_width()
        ax.text(w_val + 0.02, bar.get_y() + bar.get_height() / 2, f"{w_val:.1%} (n={rb[k]['count']})", va="center")
    ax.set_xlim(0, 1.22)
    ax.set_xlabel("Akurasi")
    ax.set_title(f"Robustness Breakdown per Kategori Tantangan — {primary_result['model_label']}")
    ax.grid(axis="x", alpha=0.3)
    plt.tight_layout()
    p4 = eval_dir / "uas_robustness_breakdown.png"
    fig.savefig(p4, dpi=150)
    plt.close(fig)
    paths["robustness_breakdown"] = str(p4)

    return paths


def run_full_uas_evaluation(config: AgentConfig | None = None) -> Dict[str, Any]:
    """Run retrieval ablation, 3-model end-to-end comparison, error analysis, and export charts/JSON."""
    cfg = config or AgentConfig()
    kb = KnowledgeBase.from_json(cfg.corpus_path)
    cases = json.loads(cfg.eval_benchmark_path.read_text(encoding="utf-8"))["cases"]
    retriever = HybridRetriever(
        kb=kb,
        embedding_model_name=cfg.embedding_model_name,
        rrf_k=cfg.rrf_k,
        bm25_weight=cfg.bm25_weight,
        dense_weight=cfg.dense_weight,
    )

    print("[1/4] Menjalankan Ablation Study Retrieval (BM25 vs Dense vs Hybrid RRF)...")
    retrieval_summary = evaluate_retrieval_ablation(retriever, cases)

    print("[2/4] Mengevaluasi Baseline Classical ML (TF-IDF + LogisticRegression)...")
    ml_verifier = BaselineMLVerifier(cfg.claim_pairs_path)
    ml_agent = FactAuditAgent(config=cfg, kb=kb, retriever=retriever, verifier=ml_verifier)
    res_ml = evaluate_end_to_end_agent(ml_agent, cases, label="Baseline ML\n(TF-IDF+LR)")

    print(f"[3/4] Mengevaluasi Primary Pre-trained Transformer ({cfg.nli_model_name})...")
    primary_verifier = TransformerNLIVerifier(cfg.nli_model_name, max_length=cfg.max_nli_length)
    primary_agent = FactAuditAgent(config=cfg, kb=kb, retriever=retriever, verifier=primary_verifier)
    res_primary = evaluate_end_to_end_agent(primary_agent, cases, label="IndoRoBERTa\nIndoNLI (Primary)")

    print(f"[4/4] Mengevaluasi Secondary Pre-trained Transformer ({cfg.secondary_nli_model_name})...")
    sec_verifier = TransformerNLIVerifier(cfg.secondary_nli_model_name, max_length=cfg.max_nli_length)
    sec_agent = FactAuditAgent(config=cfg, kb=kb, retriever=retriever, verifier=sec_verifier)
    res_secondary = evaluate_end_to_end_agent(sec_agent, cases, label="IndoBERT-Lite\nIndoNLI (Fast)")

    model_results = [res_ml, res_primary, res_secondary]
    # Pick best transformer as primary highlight if secondary outperforms primary on Macro-F1
    best_model = max([res_primary, res_secondary], key=lambda x: (x["macro_f1"], x["accuracy"]))

    eval_dir = cfg.artifacts_dir / "evaluation"
    charts = _generate_evaluation_charts(retrieval_summary, model_results, best_model, eval_dir)

    report = {
        "benchmark_size": len(cases),
        "corpus_summary": kb.summary(),
        "retrieval_ablation": retrieval_summary,
        "model_comparison": model_results,
        "recommended_primary_model": {
            "model_label": best_model["model_label"].replace("\n", " "),
            "model_name": best_model["model_name"],
            "accuracy": best_model["accuracy"],
            "macro_f1": best_model["macro_f1"],
            "anti_hallucination_abstention_rate": best_model["anti_hallucination_abstention_rate"],
        },
        "charts": charts,
    }
    out_json = eval_dir / "uas_evaluation_report.json"
    out_json.write_text(json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8")
    return report
