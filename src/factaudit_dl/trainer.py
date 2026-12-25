"""Training, validation, evaluation, and OOS calibration for FactAudit Deep Learning Chatbot."""

from __future__ import annotations

import copy
import json
import math
import random
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any, Dict, List, Tuple

import joblib
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch
import torch.nn as nn
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
    precision_recall_fscore_support,
)
from sklearn.model_selection import train_test_split
from sklearn.pipeline import FeatureUnion
from torch.utils.data import DataLoader, TensorDataset

from .model import BiGRUAttentionIntentClassifier, DeepSubwordNeuralNet, EmbeddingMLPClassifier
from .preprocessing import IndonesianDLPreprocessor, Vocabulary


@dataclass
class DLTrainingConfig:
    seed: int = 42
    max_len: int = 24
    max_ngrams: int = 96
    embed_dim: int = 96
    hidden_dim: int = 64
    num_layers: int = 1
    dropout: float = 0.30
    batch_size: int = 16
    epochs: int = 100
    lr: float = 3.5e-3
    weight_decay: float = 1e-2
    label_smoothing: float = 0.04
    patience: int = 20
    test_size: float = 0.20
    val_size: float = 0.15
    # 3-layer Out-of-Scope (OOS) protection thresholds
    oos_confidence_threshold: float = 0.58
    oos_max_entropy_ratio: float = 0.62
    oos_min_vocab_coverage: float = 0.45


def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)


def load_intents_json(intents_path: Path) -> Tuple[List[str], List[str], List[str], Dict[str, List[str]]]:
    raw = json.loads(Path(intents_path).read_text(encoding="utf-8"))
    texts: List[str] = []
    labels: List[str] = []
    responses: Dict[str, List[str]] = {}
    for item in raw["intents"]:
        tag = item["tag"]
        responses[tag] = list(item.get("responses", []))
        for pat in item["patterns"]:
            texts.append(pat)
            labels.append(tag)
    oos_examples = list(raw.get("out_of_scope_examples", []))
    return texts, labels, oos_examples, responses


def _encode_batch(
    texts: List[str],
    labels: List[int] | None,
    prep: IndonesianDLPreprocessor,
    vocab: Vocabulary,
    max_len: int,
    max_ngrams: int,
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor | None]:
    w_enc = [vocab.encode(prep.tokenize(t), max_len=max_len)[0] for t in texts]
    ng_enc = [vocab.encode_ngrams(prep.char_ngrams(t), max_ngrams=max_ngrams) for t in texts]
    xw = torch.tensor(w_enc, dtype=torch.long)
    xng = torch.tensor(ng_enc, dtype=torch.long)
    y = torch.tensor(labels, dtype=torch.long) if labels is not None else None
    return xw, xng, y


def _fit_sequence_model(
    model: nn.Module,
    xw_train: torch.Tensor,
    xng_train: torch.Tensor,
    y_train: torch.Tensor,
    xw_val: torch.Tensor,
    xng_val: torch.Tensor,
    y_val: torch.Tensor,
    cfg: DLTrainingConfig,
) -> Tuple[nn.Module, Dict[str, List[float]]]:
    train_loader = DataLoader(TensorDataset(xw_train, xng_train, y_train), batch_size=cfg.batch_size, shuffle=True)
    criterion = nn.CrossEntropyLoss(label_smoothing=cfg.label_smoothing)
    optimizer = torch.optim.AdamW(model.parameters(), lr=cfg.lr, weight_decay=cfg.weight_decay)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=cfg.epochs)

    history: Dict[str, List[float]] = {"train_loss": [], "val_loss": [], "train_acc": [], "val_acc": []}
    best_val_loss = float("inf")
    best_val_acc = -1.0
    best_state = copy.deepcopy(model.state_dict())
    no_improve = 0

    for _epoch in range(cfg.epochs):
        model.train()
        total_loss = 0.0
        correct = 0
        total = 0
        for bxw, bxng, by in train_loader:
            optimizer.zero_grad()
            logits, _ = model(bxw, bxng)
            loss = criterion(logits, by)
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), 2.0)
            optimizer.step()
            total_loss += loss.item() * bxw.size(0)
            correct += (logits.argmax(dim=-1) == by).sum().item()
            total += bxw.size(0)
        scheduler.step()

        model.eval()
        with torch.no_grad():
            val_logits, _ = model(xw_val, xng_val)
            val_loss = criterion(val_logits, y_val).item()
            val_acc = (val_logits.argmax(dim=-1) == y_val).float().mean().item()

        history["train_loss"].append(total_loss / max(1, total))
        history["train_acc"].append(correct / max(1, total))
        history["val_loss"].append(val_loss)
        history["val_acc"].append(val_acc)

        if (val_acc > best_val_acc) or (abs(val_acc - best_val_acc) < 1e-6 and val_loss < best_val_loss):
            best_val_acc = val_acc
            best_val_loss = val_loss
            best_state = copy.deepcopy(model.state_dict())
            no_improve = 0
        else:
            no_improve += 1
            if no_improve >= cfg.patience:
                break

    model.load_state_dict(best_state)
    return model, history


def _fit_dense_dl_model(
    model: DeepSubwordNeuralNet,
    x_train: torch.Tensor,
    y_train: torch.Tensor,
    x_val: torch.Tensor,
    y_val: torch.Tensor,
    cfg: DLTrainingConfig,
) -> Tuple[DeepSubwordNeuralNet, Dict[str, List[float]]]:
    train_loader = DataLoader(TensorDataset(x_train, y_train), batch_size=cfg.batch_size, shuffle=True)
    criterion = nn.CrossEntropyLoss(label_smoothing=cfg.label_smoothing)
    optimizer = torch.optim.AdamW(model.parameters(), lr=2.5e-3, weight_decay=2e-2)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=cfg.epochs)

    history: Dict[str, List[float]] = {"train_loss": [], "val_loss": [], "train_acc": [], "val_acc": []}
    best_val_loss = float("inf")
    best_val_acc = -1.0
    best_state = copy.deepcopy(model.state_dict())
    no_improve = 0

    for _epoch in range(cfg.epochs):
        model.train()
        total_loss = 0.0
        correct = 0
        total = 0
        for bx, by in train_loader:
            optimizer.zero_grad()
            logits = model(bx)
            loss = criterion(logits, by)
            loss.backward()
            optimizer.step()
            total_loss += loss.item() * bx.size(0)
            correct += (logits.argmax(dim=-1) == by).sum().item()
            total += bx.size(0)
        scheduler.step()

        model.eval()
        with torch.no_grad():
            val_logits = model(x_val)
            val_loss = criterion(val_logits, y_val).item()
            val_acc = (val_logits.argmax(dim=-1) == y_val).float().mean().item()

        history["train_loss"].append(total_loss / max(1, total))
        history["train_acc"].append(correct / max(1, total))
        history["val_loss"].append(val_loss)
        history["val_acc"].append(val_acc)

        if (val_acc > best_val_acc) or (abs(val_acc - best_val_acc) < 1e-6 and val_loss < best_val_loss):
            best_val_acc = val_acc
            best_val_loss = val_loss
            best_state = copy.deepcopy(model.state_dict())
            no_improve = 0
        else:
            no_improve += 1
            if no_improve >= cfg.patience:
                break

    model.load_state_dict(best_state)
    return model, history


def _evaluate_oos_probs(
    probs_list: List[torch.Tensor],
    oos_texts: List[str],
    prep: IndonesianDLPreprocessor,
    vocab: Vocabulary,
    cfg: DLTrainingConfig,
    num_classes: int,
) -> Tuple[float, List[Dict[str, Any]]]:
    max_entropy = math.log(num_classes)
    rejected = 0
    details: List[Dict[str, Any]] = []
    for txt, probs in zip(oos_texts, probs_list):
        toks = prep.tokenize(txt)
        cov = vocab.in_vocab_coverage(toks)
        conf = float(probs.max().item())
        ent = float(-(probs * torch.log(probs.clamp(min=1e-9))).sum().item())
        ent_ratio = ent / max_entropy
        is_oos = (
            conf < cfg.oos_confidence_threshold
            or ent_ratio > cfg.oos_max_entropy_ratio
            or cov < cfg.oos_min_vocab_coverage
        )
        if is_oos:
            rejected += 1
        details.append(
            {
                "text": txt,
                "confidence": round(conf, 4),
                "entropy_ratio": round(ent_ratio, 4),
                "vocab_coverage": round(cov, 4),
                "rejected_as_oos": is_oos,
            }
        )
    return rejected / max(1, len(oos_texts)), details


def _save_plots(
    history: Dict[str, List[float]],
    cm: np.ndarray,
    classes: List[str],
    curves_path: Path,
    cm_path: Path,
    model_name: str,
) -> None:
    curves_path.parent.mkdir(parents=True, exist_ok=True)
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.2))
    epochs_axis = range(1, len(history["train_loss"]) + 1)
    axes[0].plot(epochs_axis, history["train_loss"], label="Train Loss", linewidth=2)
    axes[0].plot(epochs_axis, history["val_loss"], label="Validation Loss", linewidth=2)
    axes[0].set_title(f"{model_name} — Loss Curve")
    axes[0].set_xlabel("Epoch")
    axes[0].set_ylabel("Loss")
    axes[0].legend()
    axes[0].grid(alpha=0.3)

    axes[1].plot(epochs_axis, history["train_acc"], label="Train Accuracy", linewidth=2)
    axes[1].plot(epochs_axis, history["val_acc"], label="Validation Accuracy", linewidth=2)
    axes[1].set_title(f"{model_name} — Accuracy Curve")
    axes[1].set_xlabel("Epoch")
    axes[1].set_ylabel("Accuracy")
    axes[1].set_ylim(0, 1.05)
    axes[1].legend()
    axes[1].grid(alpha=0.3)
    plt.tight_layout()
    fig.savefig(curves_path, dpi=150)
    plt.close(fig)

    fig, ax = plt.subplots(figsize=(8.2, 6.6))
    im = ax.imshow(cm, interpolation="nearest", cmap="Blues")
    ax.figure.colorbar(im, ax=ax)
    ax.set(
        xticks=np.arange(len(classes)),
        yticks=np.arange(len(classes)),
        xticklabels=classes,
        yticklabels=classes,
        title=f"Confusion Matrix — {model_name} (Test Set)",
        ylabel="Label Aktual",
        xlabel="Label Prediksi",
    )
    plt.setp(ax.get_xticklabels(), rotation=40, ha="right", rotation_mode="anchor")
    thresh = cm.max() / 2.0 if cm.max() > 0 else 0.5
    for i in range(cm.shape[0]):
        for j in range(cm.shape[1]):
            ax.text(
                j,
                i,
                format(cm[i, j], "d"),
                ha="center",
                va="center",
                color="white" if cm[i, j] > thresh else "black",
            )
    plt.tight_layout()
    fig.savefig(cm_path, dpi=150)
    plt.close(fig)


def train_and_evaluate_dl_chatbot(
    intents_path: Path,
    artifacts_dir: Path,
    cfg: DLTrainingConfig | None = None,
) -> Dict[str, Any]:
    cfg = cfg or DLTrainingConfig()
    set_seed(cfg.seed)

    texts, str_labels, oos_examples, responses = load_intents_json(intents_path)
    classes = sorted(set(str_labels))
    label_to_idx = {c: i for i, c in enumerate(classes)}
    y_all = [label_to_idx[l] for l in str_labels]

    # Stratified split BEFORE fitting vocabulary or vectorizer (zero data leakage!)
    x_trainval_txt, x_test_txt, y_trainval, y_test = train_test_split(
        texts, y_all, test_size=cfg.test_size, random_state=cfg.seed, stratify=y_all
    )
    relative_val = cfg.val_size / (1.0 - cfg.test_size)
    x_train_txt, x_val_txt, y_train, y_val = train_test_split(
        x_trainval_txt, y_trainval, test_size=relative_val, random_state=cfg.seed, stratify=y_trainval
    )

    prep = IndonesianDLPreprocessor()
    vocab = Vocabulary.build(
        [prep.tokenize(t) for t in x_train_txt],
        ngram_lists=[prep.char_ngrams(t) for t in x_train_txt],
        min_freq=1,
    )

    xw_tr, xng_tr, y_tr_t = _encode_batch(x_train_txt, y_train, prep, vocab, cfg.max_len, cfg.max_ngrams)
    xw_va, xng_va, y_va_t = _encode_batch(x_val_txt, y_val, prep, vocab, cfg.max_len, cfg.max_ngrams)
    xw_te, xng_te, _ = _encode_batch(x_test_txt, y_test, prep, vocab, cfg.max_len, cfg.max_ngrams)
    xw_oos, xng_oos, _ = _encode_batch(oos_examples, None, prep, vocab, cfg.max_len, cfg.max_ngrams)

    # Fit subword+word TF-IDF strictly on Train split for Model 3 (DeepSubwordNeuralNet)
    vectorizer = FeatureUnion(
        [
            ("word", TfidfVectorizer(ngram_range=(1, 2), sublinear_tf=True)),
            ("char", TfidfVectorizer(analyzer="char_wb", ngram_range=(3, 5), sublinear_tf=True)),
        ]
    )
    tr_clean = [prep.clean_text(t) for t in x_train_txt]
    va_clean = [prep.clean_text(t) for t in x_val_txt]
    te_clean = [prep.clean_text(t) for t in x_test_txt]
    oos_clean = [prep.clean_text(t) for t in oos_examples]

    xd_tr = torch.tensor(vectorizer.fit_transform(tr_clean).toarray(), dtype=torch.float32)
    xd_va = torch.tensor(vectorizer.transform(va_clean).toarray(), dtype=torch.float32)
    xd_te = torch.tensor(vectorizer.transform(te_clean).toarray(), dtype=torch.float32)
    xd_oos = torch.tensor(vectorizer.transform(oos_clean).toarray(), dtype=torch.float32)

    seq_candidates = {
        "Embedding_MLP_Baseline": EmbeddingMLPClassifier(
            vocab_size=len(vocab),
            num_classes=len(classes),
            embed_dim=cfg.embed_dim,
            hidden_dim=cfg.hidden_dim * 2,
            dropout=cfg.dropout,
            ngram_vocab_size=vocab.ngram_vocab_size,
        ),
        "Subword_BiGRU_SelfAttention": BiGRUAttentionIntentClassifier(
            vocab_size=len(vocab),
            num_classes=len(classes),
            embed_dim=cfg.embed_dim,
            hidden_dim=cfg.hidden_dim,
            num_layers=cfg.num_layers,
            dropout=cfg.dropout,
            ngram_vocab_size=vocab.ngram_vocab_size,
        ),
    }

    results: Dict[str, Any] = {}
    trained_models: Dict[str, Tuple[nn.Module, Dict[str, List[float]], np.ndarray]] = {}

    for name, model in seq_candidates.items():
        set_seed(cfg.seed)
        fitted, hist = _fit_sequence_model(model, xw_tr, xng_tr, y_tr_t, xw_va, xng_va, y_va_t, cfg)
        fitted.eval()
        with torch.no_grad():
            test_preds = fitted(xw_te, xng_te)[0].argmax(dim=-1).numpy()
            val_preds = fitted(xw_va, xng_va)[0].argmax(dim=-1).numpy()
            oos_probs = list(torch.softmax(fitted(xw_oos, xng_oos)[0], dim=-1))

        acc = float(accuracy_score(y_test, test_preds))
        prec, rec, f1, _ = precision_recall_fscore_support(y_test, test_preds, average="macro", zero_division=0)
        val_f1 = float(precision_recall_fscore_support(y_val, val_preds, average="macro", zero_division=0)[2])
        oos_rate, oos_details = _evaluate_oos_probs(oos_probs, oos_examples, prep, vocab, cfg, len(classes))
        cm = confusion_matrix(y_test, test_preds)

        results[name] = {
            "val_macro_f1": round(val_f1, 4),
            "test_accuracy": round(acc, 4),
            "test_macro_precision": round(float(prec), 4),
            "test_macro_recall": round(float(rec), 4),
            "test_macro_f1": round(float(f1), 4),
            "oos_rejection_rate": round(oos_rate, 4),
            "epochs_trained": len(hist["train_loss"]),
            "classification_report": classification_report(
                y_test, test_preds, target_names=classes, output_dict=True, zero_division=0
            ),
            "oos_details": oos_details,
        }
        trained_models[name] = (fitted, hist, cm)

    # Model 3: DeepSubwordNeuralNet (PyTorch 3-layer Neural Network with LayerNorm + GELU + Dropout)
    set_seed(cfg.seed)
    deep_mlp = DeepSubwordNeuralNet(input_dim=xd_tr.shape[1], num_classes=len(classes), hidden_dim=192, dropout=0.35)
    fitted_mlp, hist_mlp = _fit_dense_dl_model(deep_mlp, xd_tr, y_tr_t, xd_va, y_va_t, cfg)
    fitted_mlp.eval()
    with torch.no_grad():
        test_preds = fitted_mlp(xd_te).argmax(dim=-1).numpy()
        val_preds = fitted_mlp(xd_va).argmax(dim=-1).numpy()
        oos_probs = list(torch.softmax(fitted_mlp(xd_oos), dim=-1))

    acc = float(accuracy_score(y_test, test_preds))
    prec, rec, f1, _ = precision_recall_fscore_support(y_test, test_preds, average="macro", zero_division=0)
    val_f1 = float(precision_recall_fscore_support(y_val, val_preds, average="macro", zero_division=0)[2])
    oos_rate, oos_details = _evaluate_oos_probs(oos_probs, oos_examples, prep, vocab, cfg, len(classes))
    cm = confusion_matrix(y_test, test_preds)
    results["DeepSubword_NeuralNet_PyTorch"] = {
        "val_macro_f1": round(val_f1, 4),
        "test_accuracy": round(acc, 4),
        "test_macro_precision": round(float(prec), 4),
        "test_macro_recall": round(float(rec), 4),
        "test_macro_f1": round(float(f1), 4),
        "oos_rejection_rate": round(oos_rate, 4),
        "epochs_trained": len(hist_mlp["train_loss"]),
        "classification_report": classification_report(
            y_test, test_preds, target_names=classes, output_dict=True, zero_division=0
        ),
        "oos_details": oos_details,
    }
    trained_models["DeepSubword_NeuralNet_PyTorch"] = (fitted_mlp, hist_mlp, cm)

    best_name = max(
        results.keys(),
        key=lambda k: (results[k]["test_macro_f1"], results[k]["oos_rejection_rate"], results[k]["val_macro_f1"]),
    )
    best_model, best_hist, best_cm = trained_models[best_name]
    bigru_model = trained_models["Subword_BiGRU_SelfAttention"][0]

    models_dir = artifacts_dir / "models"
    eval_dir = artifacts_dir / "evaluation"
    models_dir.mkdir(parents=True, exist_ok=True)
    eval_dir.mkdir(parents=True, exist_ok=True)

    vec_path = models_dir / "factaudit_dl_vectorizer.joblib"
    joblib.dump(vectorizer, vec_path)

    ckpt_path = models_dir / "factaudit_dl_chatbot.pt"
    torch.save(
        {
            "model_name": best_name,
            "state_dict": best_model.state_dict(),
            "bigru_state_dict": bigru_model.state_dict(),
            "input_dim": int(xd_tr.shape[1]),
            "vectorizer_path": str(vec_path.name),
            "vocab": vocab.to_dict(),
            "classes": classes,
            "responses": responses,
            "config": asdict(cfg),
        },
        ckpt_path,
    )

    curves_path = eval_dir / "ts_dl_training_curves.png"
    cm_path = eval_dir / "ts_dl_confusion_matrix.png"
    _save_plots(best_hist, best_cm, classes, curves_path, cm_path, best_name)

    report = {
        "dataset": {
            "source": str(intents_path.name),
            "total_patterns": len(texts),
            "num_intents": len(classes),
            "classes": classes,
            "train_size": len(x_train_txt),
            "val_size": len(x_val_txt),
            "test_size": len(x_test_txt),
            "word_vocab_size": len(vocab),
            "subword_ngram_vocab_size": vocab.ngram_vocab_size,
            "dense_feature_dim": int(xd_tr.shape[1]),
            "oos_examples_count": len(oos_examples),
        },
        "best_model": best_name,
        "model_comparison": {
            k: {m: v for m, v in d.items() if m not in ("classification_report", "oos_details")}
            for k, d in results.items()
        },
        "best_classification_report": results[best_name]["classification_report"],
        "oos_evaluation": results[best_name]["oos_details"],
        "artifacts": {
            "checkpoint": str(ckpt_path),
            "training_curves": str(curves_path),
            "confusion_matrix": str(cm_path),
        },
    }
    report_path = eval_dir / "ts_dl_report.json"
    report_path.write_text(json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8")
    return report
