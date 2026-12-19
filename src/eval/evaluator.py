"""
Evaluation Module — Accuracy, Precision, Recall, F1, AUC, FPR, Explainability
"""
import json
import numpy as np
import pandas as pd
from pathlib import Path
from dataclasses import dataclass, field
from typing import Dict, List, Optional

try:
    from sklearn.metrics import (
        accuracy_score, precision_score, recall_score,
        f1_score, roc_auc_score, confusion_matrix,
        classification_report
    )
    SK_OK = True
except ImportError:
    SK_OK = False

ROOT    = Path(__file__).resolve().parents[2]
OUT_DIR = ROOT / "outputs"
OUT_DIR.mkdir(exist_ok=True)


@dataclass
class Metrics:
    total: int = 0
    tp: int = 0; tn: int = 0; fp: int = 0; fn: int = 0
    accuracy:   float = 0.0
    precision:  float = 0.0
    recall:     float = 0.0
    f1:         float = 0.0
    auc_roc:    float = 0.0
    fpr:        float = 0.0
    fnr:        float = 0.0
    explainability: float = 0.0
    avg_time_s: float = 0.0
    per_source: Dict = field(default_factory=dict)


class PhishingEvaluator:

    def __init__(self):
        self.records = []

    def add(self, pred: str, true_label: int,
            score: float = 0.0, elapsed: float = 0.0,
            num_indicators: int = 0, has_explanation: bool = False,
            source: str = ""):
        pred_bin = 1 if pred in ("PHISHING","SUSPICIOUS") else 0
        self.records.append({
            "pred": pred_bin, "true": true_label,
            "score": score, "elapsed": elapsed,
            "indicators": num_indicators,
            "explained": has_explanation,
            "source": source,
        })

    def compute(self) -> Metrics:
        m = Metrics(total=len(self.records))
        if not self.records:
            return m

        y_true = [r["true"] for r in self.records]
        y_pred = [r["pred"] for r in self.records]
        y_sc   = [r["score"] for r in self.records]

        for yt, yp in zip(y_true, y_pred):
            if yt==1 and yp==1: m.tp += 1
            elif yt==0 and yp==0: m.tn += 1
            elif yt==0 and yp==1: m.fp += 1
            else: m.fn += 1

        if SK_OK:
            m.accuracy  = accuracy_score(y_true, y_pred)
            m.precision = precision_score(y_true, y_pred, zero_division=0)
            m.recall    = recall_score(y_true, y_pred, zero_division=0)
            m.f1        = f1_score(y_true, y_pred, zero_division=0)
            try:
                m.auc_roc = roc_auc_score(y_true, y_sc)
            except Exception:
                m.auc_roc = 0.0
        else:
            m.accuracy  = (m.tp+m.tn)/max(m.total,1)
            m.precision = m.tp/max(m.tp+m.fp,1)
            m.recall    = m.tp/max(m.tp+m.fn,1)
            m.f1        = 2*m.precision*m.recall/max(m.precision+m.recall,1e-9)

        m.fpr = m.fp / max(m.fp+m.tn, 1)
        m.fnr = m.fn / max(m.fn+m.tp, 1)
        m.avg_time_s = sum(r["elapsed"] for r in self.records) / max(m.total,1)

        # Explainability: pct explained × avg indicator richness
        pct_expl = sum(1 for r in self.records if r["explained"]) / max(m.total,1)
        avg_inds = sum(r["indicators"] for r in self.records) / max(m.total,1)
        m.explainability = pct_expl * min(1.0, avg_inds/5)

        # Per-source breakdown
        sources = set(r["source"] for r in self.records)
        for src in sources:
            sub = [r for r in self.records if r["source"]==src]
            yt_s = [r["true"] for r in sub]
            yp_s = [r["pred"] for r in sub]
            acc_s = sum(yt==yp for yt,yp in zip(yt_s,yp_s)) / max(len(sub),1)
            m.per_source[src] = {"n": len(sub), "accuracy": round(acc_s,4)}

        return m

    def report(self, m: Optional[Metrics] = None) -> str:
        m = m or self.compute()
        lines = [
            "╔══════════════════════════════════════════════╗",
            "║   PHISHING DETECTION — EVALUATION REPORT     ║",
            "╠══════════════════════════════════════════════╣",
            f"║  Total samples        : {m.total:<21}║",
            f"║  True Positives  (TP) : {m.tp:<21}║",
            f"║  True Negatives  (TN) : {m.tn:<21}║",
            f"║  False Positives (FP) : {m.fp:<21}║",
            f"║  False Negatives (FN) : {m.fn:<21}║",
            "╠══════════════════════════════════════════════╣",
            f"║  Accuracy             : {m.accuracy:.4f}{'':<16}║",
            f"║  Precision            : {m.precision:.4f}{'':<16}║",
            f"║  Recall               : {m.recall:.4f}{'':<16}║",
            f"║  F1-Score             : {m.f1:.4f}{'':<16}║",
            f"║  AUC-ROC              : {m.auc_roc:.4f}{'':<16}║",
            f"║  False Positive Rate  : {m.fpr:.4f}{'':<16}║",
            f"║  False Negative Rate  : {m.fnr:.4f}{'':<16}║",
            "╠══════════════════════════════════════════════╣",
            f"║  Explainability Score : {m.explainability:.4f}{'':<16}║",
            f"║  Avg Detection Time   : {m.avg_time_s:.3f}s{'':<14}║",
            "╠══════════════════════════════════════════════╣",
        ]
        for src, info in m.per_source.items():
            s = f"{src[:18]}: n={info['n']} acc={info['accuracy']}"
            lines.append(f"║  {s:<44}║")
        lines.append("╚══════════════════════════════════════════════╝")
        return "\n".join(lines)

    def save(self, path: Optional[Path] = None):
        m = self.compute()
        p = path or OUT_DIR / "eval_results.json"
        data = {
            "total": m.total, "tp": m.tp, "tn": m.tn, "fp": m.fp, "fn": m.fn,
            "accuracy": m.accuracy, "precision": m.precision,
            "recall": m.recall, "f1": m.f1, "auc_roc": m.auc_roc,
            "fpr": m.fpr, "fnr": m.fnr,
            "explainability": m.explainability,
            "avg_time_s": m.avg_time_s,
            "per_source": m.per_source,
        }
        with open(p, "w") as f:
            json.dump(data, f, indent=2)
        print(f"  Evaluation saved → {p}")
