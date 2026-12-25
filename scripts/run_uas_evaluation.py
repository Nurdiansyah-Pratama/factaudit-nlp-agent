"""Runner for Asesmen CPMK0503 (UAS): Full Retrieval Ablation + 3-Model NLI Evaluation."""

from __future__ import annotations

import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from factaudit_agent.config import AgentConfig
from factaudit_agent.evaluation import run_full_uas_evaluation


def main() -> None:
    report = run_full_uas_evaluation(AgentConfig(project_root=ROOT))
    print("\n=== RETRIEVAL ABLATION STUDY ===")
    for mode, m in report["retrieval_ablation"].items():
        print(f"  {mode:8s} -> R@1={m['recall_at_1']:.4f}, R@3={m['recall_at_3']:.4f}, R@5={m['recall_at_5']:.4f}, MRR={m['mrr']:.4f}, lat={m['avg_latency_ms']}ms")

    print("\n=== END-TO-END MODEL COMPARISON ===")
    for m in report["model_comparison"]:
        lbl = m["model_label"].replace("\n", " ")
        print(
            f"  {lbl:34s} -> Acc={m['accuracy']:.4f}, Macro-F1={m['macro_f1']:.4f}, "
            f"NEI-Recall={m['anti_hallucination_abstention_rate']:.4f}, lat={m['avg_latency_ms']}ms"
        )
        print(f"     Robustness: {m['robustness_by_challenge']}")
        print(f"     Errors ({sum(m['error_mode_counts'].values())}): {m['error_mode_counts']}")

    print("\nRecommended primary model:", json.dumps(report["recommended_primary_model"], indent=2))


if __name__ == "__main__":
    main()
