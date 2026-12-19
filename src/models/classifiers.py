"""
ML Models for Multimodal Phishing Detection
Includes: Random Forest, SVM, MLP (Neural Net), and Ensemble
All trained on the 42-dim feature vector (URL + Text + Image).
"""
import os, json
import numpy as np
import pandas as pd
from pathlib import Path
from typing import Dict, Tuple, Optional, List
from dataclasses import dataclass, field

from sklearn.ensemble import RandomForestClassifier, GradientBoostingClassifier, VotingClassifier
from sklearn.svm import SVC
from sklearn.neural_network import MLPClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import Pipeline
from sklearn.model_selection import cross_val_score, StratifiedKFold
from sklearn.metrics import (
    accuracy_score, precision_score, recall_score,
    f1_score, roc_auc_score, confusion_matrix,
    classification_report, roc_curve
)
from sklearn.calibration import CalibratedClassifierCV
import joblib

ROOT     = Path(__file__).resolve().parents[2]
OUT_DIR  = ROOT / "outputs"
OUT_DIR.mkdir(exist_ok=True)


@dataclass
class ModelResult:
    name: str
    accuracy:  float = 0.0
    precision: float = 0.0
    recall:    float = 0.0
    f1:        float = 0.0
    auc_roc:   float = 0.0
    fpr:       float = 0.0
    fnr:       float = 0.0
    cv_mean:   float = 0.0
    cv_std:    float = 0.0
    confusion:  list = field(default_factory=list)
    report:    str  = ""


def build_models() -> Dict:
    """Return dict of model_name → sklearn Pipeline."""
    return {
        "RandomForest": Pipeline([
            ("scaler", StandardScaler()),
            ("clf", RandomForestClassifier(
                n_estimators=200, max_depth=20,
                min_samples_leaf=2, class_weight="balanced",
                random_state=42, n_jobs=-1
            ))
        ]),
        "GradientBoosting": Pipeline([
            ("scaler", StandardScaler()),
            ("clf", GradientBoostingClassifier(
                n_estimators=150, max_depth=5,
                learning_rate=0.1, subsample=0.8,
                random_state=42
            ))
        ]),
        "SVM": Pipeline([
            ("scaler", StandardScaler()),
            ("clf", CalibratedClassifierCV(
                SVC(kernel="rbf", C=10, gamma="scale",
                    class_weight="balanced", random_state=42),
                cv=3
            ))
        ]),
        "MLP": Pipeline([
            ("scaler", StandardScaler()),
            ("clf", MLPClassifier(
                hidden_layer_sizes=(128, 64, 32),
                activation="relu", solver="adam",
                max_iter=300, early_stopping=True,
                validation_fraction=0.1,
                random_state=42
            ))
        ]),
        "LogisticRegression": Pipeline([
            ("scaler", StandardScaler()),
            ("clf", LogisticRegression(
                C=5, class_weight="balanced",
                max_iter=500, random_state=42
            ))
        ]),
    }


def build_ensemble(models: Dict) -> Pipeline:
    """Soft-voting ensemble of all individual models."""
    estimators = [(name, pipe) for name, pipe in models.items()]
    return Pipeline([
        ("scaler", StandardScaler()),
        ("clf", VotingClassifier(
            estimators=[(n, p.named_steps["clf"]) for n, p in models.items()],
            voting="soft",
            n_jobs=-1
        ))
    ])


class PhishingModelTrainer:
    """
    Trains, evaluates, and saves all models on the 42-dim feature matrix.
    """

    def __init__(self):
        self.models   = build_models()
        self.results: Dict[str, ModelResult] = {}
        self.trained: Dict[str, Pipeline]   = {}

    def train_all(
        self,
        X_train: np.ndarray, y_train: np.ndarray,
        X_test:  np.ndarray, y_test:  np.ndarray,
        cv_folds: int = 5,
    ) -> Dict[str, ModelResult]:

        print("\n" + "═"*60)
        print("  TRAINING ALL MODELS")
        print("═"*60)

        for name, pipe in self.models.items():
            print(f"\n  [{name}]")
            # CV score on train set
            skf = StratifiedKFold(n_splits=cv_folds, shuffle=True, random_state=42)
            cv_scores = cross_val_score(
                pipe, X_train, y_train, cv=skf,
                scoring="f1", n_jobs=-1
            )
            print(f"    CV F1 = {cv_scores.mean():.4f} ± {cv_scores.std():.4f}")

            # Full fit
            pipe.fit(X_train, y_train)
            self.trained[name] = pipe

            # Evaluate on test
            result = self._evaluate(name, pipe, X_test, y_test)
            result.cv_mean = float(cv_scores.mean())
            result.cv_std  = float(cv_scores.std())
            self.results[name] = result

            print(f"    Acc={result.accuracy:.4f}  Prec={result.precision:.4f}  "
                  f"Rec={result.recall:.4f}  F1={result.f1:.4f}  AUC={result.auc_roc:.4f}")

            # Save model
            path = OUT_DIR / f"model_{name}.pkl"
            joblib.dump(pipe, path)
            print(f"    Saved → {path.name}")

        # Ensemble
        print("\n  [Ensemble — Soft Voting]")
        ens = build_ensemble(self.models)
        # Re-fit ensemble on pre-scaled data (use LogReg scaler as proxy)
        scaler = StandardScaler()
        Xtr_s  = scaler.fit_transform(X_train)
        Xte_s  = scaler.transform(X_test)
        # Build simple voting from trained clf objects
        from sklearn.ensemble import VotingClassifier
        estimators = [(n, p.named_steps["clf"]) for n, p in self.trained.items()]
        vc = VotingClassifier(estimators=estimators, voting="soft")
        vc.fit(Xtr_s, y_train)

        class _EnsWrapper:
            def __init__(self, vc, sc):
                self.vc, self.sc = vc, sc
            def predict(self, X):
                return self.vc.predict(self.sc.transform(X))
            def predict_proba(self, X):
                return self.vc.predict_proba(self.sc.transform(X))

        ens_wrapped = _EnsWrapper(vc, scaler)
        result = self._evaluate("Ensemble", ens_wrapped, X_test, y_test)
        self.results["Ensemble"] = result
        self.trained["Ensemble"] = ens_wrapped
        joblib.dump((vc, scaler), OUT_DIR / "model_Ensemble.pkl")
        print(f"    Acc={result.accuracy:.4f}  Prec={result.precision:.4f}  "
              f"Rec={result.recall:.4f}  F1={result.f1:.4f}  AUC={result.auc_roc:.4f}")

        return self.results

    def _evaluate(self, name: str, model, X: np.ndarray, y: np.ndarray) -> ModelResult:
        y_pred = model.predict(X)
        try:
            y_prob = model.predict_proba(X)[:, 1]
            auc = roc_auc_score(y, y_prob)
        except Exception:
            auc = 0.0

        cm  = confusion_matrix(y, y_pred)
        tn, fp, fn, tp = cm.ravel() if cm.size == 4 else (0,0,0,len(y))
        fpr = fp / max(fp + tn, 1)
        fnr = fn / max(fn + tp, 1)

        return ModelResult(
            name=name,
            accuracy  = accuracy_score(y, y_pred),
            precision = precision_score(y, y_pred, zero_division=0),
            recall    = recall_score(y, y_pred, zero_division=0),
            f1        = f1_score(y, y_pred, zero_division=0),
            auc_roc   = auc,
            fpr=fpr, fnr=fnr,
            confusion = cm.tolist(),
            report    = classification_report(y, y_pred,
                            target_names=["Legitimate","Phishing"])
        )

    def print_comparison(self):
        print("\n" + "═"*80)
        print(f"  {'MODEL':<20} {'ACC':>6} {'PREC':>6} {'REC':>6} {'F1':>6} {'AUC':>6} {'FPR':>6} {'FNR':>6}")
        print("─"*80)
        for name, r in self.results.items():
            print(f"  {name:<20} {r.accuracy:>6.4f} {r.precision:>6.4f} "
                  f"{r.recall:>6.4f} {r.f1:>6.4f} {r.auc_roc:>6.4f} "
                  f"{r.fpr:>6.4f} {r.fnr:>6.4f}")
        print("═"*80)

    def save_results_json(self):
        data = {n: {
            "accuracy": r.accuracy, "precision": r.precision,
            "recall": r.recall, "f1": r.f1, "auc_roc": r.auc_roc,
            "fpr": r.fpr, "fnr": r.fnr,
            "cv_mean": r.cv_mean, "cv_std": r.cv_std,
            "confusion_matrix": r.confusion,
        } for n, r in self.results.items()}
        path = OUT_DIR / "model_results.json"
        with open(path, "w") as f:
            json.dump(data, f, indent=2)
        print(f"\n  Results saved → {path}")

    def best_model(self) -> Tuple[str, object]:
        best = max(self.results, key=lambda n: self.results[n].f1)
        return best, self.trained[best]

    def load_model(self, name: str):
        path = OUT_DIR / f"model_{name}.pkl"
        if name == "Ensemble":
            vc, scaler = joblib.load(path)
            class _W:
                def __init__(self, vc, sc):
                    self.vc, self.sc = vc, sc
                def predict(self, X):
                    return self.vc.predict(self.sc.transform(X))
                def predict_proba(self, X):
                    return self.vc.predict_proba(self.sc.transform(X))
            return _W(vc, scaler)
        return joblib.load(path)
