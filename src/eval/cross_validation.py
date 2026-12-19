"""
Cross-Validation & Hyperparameter Tuning
Stratified K-Fold CV with GridSearchCV for all models.
Produces publication-ready performance tables.
"""

import json, warnings
import numpy as np
import pandas as pd
from pathlib import Path
from typing import Dict, List, Tuple
from dataclasses import dataclass, field

warnings.filterwarnings("ignore")

from sklearn.model_selection import (
    StratifiedKFold, GridSearchCV, cross_validate, learning_curve
)
from sklearn.ensemble import RandomForestClassifier, GradientBoostingClassifier
from sklearn.svm import SVC
from sklearn.neural_network import MLPClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import Pipeline
from sklearn.calibration import CalibratedClassifierCV
from sklearn.metrics import make_scorer, f1_score, precision_score, recall_score

ROOT    = Path(__file__).resolve().parents[2]
OUT_DIR = ROOT / "outputs"
OUT_DIR.mkdir(exist_ok=True)


@dataclass
class CVResult:
    model_name:  str
    cv_accuracy: List[float] = field(default_factory=list)
    cv_f1:       List[float] = field(default_factory=list)
    cv_precision:List[float] = field(default_factory=list)
    cv_recall:   List[float] = field(default_factory=list)
    mean_f1:     float = 0.0
    std_f1:      float = 0.0
    best_params: Dict = field(default_factory=dict)


# ── Hyperparameter grids ───────────────────────────────────────────────────────

PARAM_GRIDS = {
    "RandomForest": {
        "clf__n_estimators": [100, 200],
        "clf__max_depth":    [10, 20, None],
        "clf__min_samples_leaf": [1, 2],
    },
    "GradientBoosting": {
        "clf__n_estimators":  [100, 150],
        "clf__max_depth":     [3, 5],
        "clf__learning_rate": [0.05, 0.10],
    },
    "SVM": {
        "clf__estimator__C":     [1, 5, 10],
        "clf__estimator__gamma": ["scale", "auto"],
    },
    "MLP": {
        "clf__hidden_layer_sizes": [(64, 32), (128, 64), (128, 64, 32)],
        "clf__alpha":              [0.0001, 0.001],
    },
    "LogisticRegression": {
        "clf__C":        [0.1, 1.0, 5.0],
        "clf__penalty":  ["l2"],
    },
}


def build_pipelines() -> Dict[str, Pipeline]:
    return {
        "RandomForest": Pipeline([
            ("scaler", StandardScaler()),
            ("clf", RandomForestClassifier(
                class_weight="balanced", random_state=42, n_jobs=-1))
        ]),
        "GradientBoosting": Pipeline([
            ("scaler", StandardScaler()),
            ("clf", GradientBoostingClassifier(random_state=42))
        ]),
        "SVM": Pipeline([
            ("scaler", StandardScaler()),
            ("clf", CalibratedClassifierCV(
                SVC(kernel="rbf", class_weight="balanced", random_state=42), cv=3
            ))
        ]),
        "MLP": Pipeline([
            ("scaler", StandardScaler()),
            ("clf", MLPClassifier(
                activation="relu", solver="adam", max_iter=300,
                early_stopping=True, random_state=42
            ))
        ]),
        "LogisticRegression": Pipeline([
            ("scaler", StandardScaler()),
            ("clf", LogisticRegression(
                class_weight="balanced", max_iter=500, random_state=42
            ))
        ]),
    }


class CrossValidator:
    """
    Runs stratified K-fold cross-validation and optional
    hyperparameter tuning via GridSearchCV.
    """

    def __init__(self, n_folds: int = 5, tune: bool = False):
        self.n_folds = n_folds
        self.tune    = tune
        self.results: Dict[str, CVResult] = {}

    def run(self, X: np.ndarray, y: np.ndarray) -> Dict[str, CVResult]:
        pipelines = build_pipelines()
        skf = StratifiedKFold(n_splits=self.n_folds, shuffle=True, random_state=42)

        scoring = {
            "accuracy":  "accuracy",
            "f1":        make_scorer(f1_score, zero_division=0),
            "precision": make_scorer(precision_score, zero_division=0),
            "recall":    make_scorer(recall_score, zero_division=0),
        }

        print(f"\n  {self.n_folds}-Fold Stratified Cross-Validation")
        print("  " + "─" * 70)
        print(f"  {'Model':<22} {'F1 Mean':>8} {'F1 Std':>8} "
              f"{'Prec':>8} {'Recall':>8} {'Acc':>8}")
        print("  " + "─" * 70)

        for name, pipe in pipelines.items():
            # Optionally tune hyperparameters
            if self.tune and name in PARAM_GRIDS:
                try:
                    grid = GridSearchCV(
                        pipe, PARAM_GRIDS[name],
                        cv=StratifiedKFold(n_splits=3, shuffle=True, random_state=42),
                        scoring="f1", n_jobs=-1, refit=True, verbose=0
                    )
                    grid.fit(X, y)
                    pipe = grid.best_estimator_
                    best_p = grid.best_params_
                except Exception as e:
                    best_p = {}
            else:
                best_p = {}

            # CV
            try:
                cv_res = cross_validate(
                    pipe, X, y, cv=skf, scoring=scoring,
                    n_jobs=-1, return_train_score=False
                )
                f1s   = cv_res["test_f1"]
                accs  = cv_res["test_accuracy"]
                precs = cv_res["test_precision"]
                recs  = cv_res["test_recall"]
            except Exception as e:
                print(f"  {name}: CV error — {e}")
                f1s = accs = precs = recs = np.zeros(self.n_folds)

            result = CVResult(
                model_name=name,
                cv_f1=f1s.tolist(),
                cv_accuracy=accs.tolist(),
                cv_precision=precs.tolist(),
                cv_recall=recs.tolist(),
                mean_f1=float(f1s.mean()),
                std_f1=float(f1s.std()),
                best_params=best_p,
            )
            self.results[name] = result

            print(f"  {name:<22} {f1s.mean():>8.4f} {f1s.std():>8.4f} "
                  f"{precs.mean():>8.4f} {recs.mean():>8.4f} {accs.mean():>8.4f}")

        print("  " + "─" * 70)
        best = max(self.results, key=lambda n: self.results[n].mean_f1)
        print(f"  Best: {best}  F1={self.results[best].mean_f1:.4f} "
              f"± {self.results[best].std_f1:.4f}")
        return self.results

    def learning_curve_data(
        self, model_name: str, X: np.ndarray, y: np.ndarray
    ) -> Dict:
        """Compute learning curve to detect overfitting."""
        pipe = build_pipelines().get(model_name)
        if pipe is None:
            return {}
        train_sizes, train_scores, val_scores = learning_curve(
            pipe, X, y,
            cv=StratifiedKFold(n_splits=5, shuffle=True, random_state=42),
            train_sizes=np.linspace(0.2, 1.0, 8),
            scoring="f1", n_jobs=-1
        )
        return {
            "train_sizes":   train_sizes.tolist(),
            "train_mean":    train_scores.mean(axis=1).tolist(),
            "train_std":     train_scores.std(axis=1).tolist(),
            "val_mean":      val_scores.mean(axis=1).tolist(),
            "val_std":       val_scores.std(axis=1).tolist(),
        }

    def save(self, out_dir=None):
        data = {
            name: {
                "mean_f1":      r.mean_f1,
                "std_f1":       r.std_f1,
                "cv_f1":        r.cv_f1,
                "cv_accuracy":  r.cv_accuracy,
                "cv_precision": r.cv_precision,
                "cv_recall":    r.cv_recall,
                "best_params":  r.best_params,
            }
            for name, r in self.results.items()
        }
        path = (out_dir or OUT_DIR) / "cv_results.json"
        with open(path, "w") as f:
            json.dump(data, f, indent=2)
        print(f"  CV results saved → {path}")

    def latex_table(self) -> str:
        """Generate IEEE-ready LaTeX table from CV results."""
        lines = [
            r"\begin{table}[h]",
            r"\centering",
            r"\caption{5-Fold Cross-Validation Results — Multimodal Phishing Detection}",
            r"\label{tab:cv_results}",
            r"\begin{tabular}{lcccc}",
            r"\hline",
            r"Model & Accuracy & Precision & Recall & F1-Score \\",
            r"\hline",
        ]
        for name, r in self.results.items():
            acc  = np.mean(r.cv_accuracy)
            prec = np.mean(r.cv_precision)
            rec  = np.mean(r.cv_recall)
            f1   = r.mean_f1
            std  = r.std_f1
            lines.append(
                f"{name} & {acc:.4f} & {prec:.4f} & {rec:.4f} & "
                f"{f1:.4f} $\\pm$ {std:.4f} \\\\"
            )
        lines += [r"\hline", r"\end{tabular}", r"\end{table}"]
        return "\n".join(lines)
