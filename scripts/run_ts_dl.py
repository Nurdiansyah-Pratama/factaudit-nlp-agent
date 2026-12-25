"""Runner for Asesmen CPMK0501 (TS Part 2): FactAudit Deep Learning Chatbot (PyTorch)."""

from __future__ import annotations

import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from factaudit_dl import DLTrainingConfig, FactAuditDLChatbot, train_and_evaluate_dl_chatbot


def main() -> None:
    report = train_and_evaluate_dl_chatbot(
        intents_path=ROOT / "data" / "intents.json",
        artifacts_dir=ROOT / "artifacts",
        cfg=DLTrainingConfig(),
    )
    print("=== HASIL EVALUASI CHATBOT DEEP LEARNING (TS PART 2 — FACTAUDIT) ===")
    print("Dataset:", json.dumps(report["dataset"], indent=2, ensure_ascii=False))
    print("Model terpilih:", report["best_model"])
    print("Perbandingan model:")
    for name, metrics in report["model_comparison"].items():
        print(f"  - {name}: {metrics}")

    bot = FactAuditDLChatbot(ROOT / "artifacts" / "models" / "factaudit_dl_chatbot.pt")
    print("\n=== UJI INFERENSI CHATBOT DL ===")
    samples = [
        "Halo, siapa kamu?",
        "gmn cara cek hoax yg nyebar di grup?",
        "Apa itu contradiction?",
        "Apa maksud entailment dalam NLI?",
        "Bagaimana cara cek kredibilitas sumber?",
        "Tolong buatkan resep rendang daging sapi padang",
        "Berapa harga nasi goreng di depan kampus?",
    ]
    for s in samples:
        r = bot.reply(s)
        print(
            f"Q: {s}\n  -> intent={r.intent} | conf={r.confidence:.3f} | ent={r.entropy_ratio:.3f} "
            f"| cov={r.vocab_coverage:.2f} | fallback={r.is_fallback} | attn={r.top_attention_tokens[:3]}"
        )


if __name__ == "__main__":
    main()
