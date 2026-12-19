"""
Multimodal Phishing Detection — Complete Pipeline
==========================================================
Datasets : PhishTank · OpenPhish · UCI · Enron · Phishpedia · Nazario
Features : URL (17-dim) + Text (15-dim) + Image (10-dim) = 42-dim
Models   : Random Forest · Gradient Boosting · SVM · MLP · Logistic
           Ensemble (soft voting)
RAG      : TF-IDF / FAISS semantic retrieval over dataset
Agent    : 6-step investigation with Claude API (optional)
XAI      : LIME-style local + global feature importance
Eval     : Accuracy · Precision · Recall · F1 · AUC · FPR · FNR
           5-Fold CV · Learning curves · LaTeX table export
"""

import sys, os, json, time, warnings, argparse
from pathlib import Path
from datetime import datetime
from dotenv import load_dotenv
load_dotenv()
warnings.filterwarnings("ignore")

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT))

import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import Pipeline
from sklearn.metrics import (
    accuracy_score, precision_score, recall_score, f1_score, roc_auc_score
)
import joblib

from src.datasets.dataset_loaders import MasterDatasetLoader
from src.features.feature_pipeline import build_feature_matrix
from src.rag.rag_retriever import PhishingRAG
from src.agent.detection_agent import PhishingAgent
from src.eval.evaluator import PhishingEvaluator
from src.eval.explainability import (
    GlobalExplainer, LocalExplainer,
    print_local_explanation, print_global_explanation
)
from src.eval.cross_validation import CrossValidator
from src.models.visual_similarity import VisualSimilarityEngine


def banner():
    print("""
╔══════════════════════════════════════════════════════════════════╗
║  MULTIMODAL PHISHING DETECTION SYSTEM — FULL PIPELINE           ║
║  Datasets : PhishTank · OpenPhish · UCI · Enron                  ║
║             Phishpedia · Nazario                                 ║
║  Methods  : URL+Text+Image Features · RF/SVM/MLP/GBM            ║
║             FAISS/TF-IDF RAG · 6-Step Agent · Claude AI         ║
║  XAI      : LIME local + Global feature importance              ║
║  Eval     : Accuracy · F1 · AUC · FPR · 5-Fold CV              ║
╚══════════════════════════════════════════════════════════════════╝
""")


# ── Step 1: Datasets ──────────────────────────────────────────────────────────
def step_load(reload=False):
    print("═"*60 + "\n  STEP 1: DATASET LOADING\n" + "═"*60)
    loader = MasterDatasetLoader()
    if not reload:
        c = loader.load_cached()
        if c is not None and len(c) > 5:
            print(f"  [Cache] {len(c)} rows | phishing={(c.label==1).sum()} | legit={(c.label==0).sum()}")
            return c
    return loader.load_all(
        max_url_samples=500, max_email_samples=300, max_image_samples=50
    )


# ── Step 2: Features ──────────────────────────────────────────────────────────
def step_features(df):
    print("\n" + "═"*60 + "\n  STEP 2: FEATURE EXTRACTION (42-dim)\n" + "═"*60)
    X, y = build_feature_matrix(df, verbose=True)
    print(f"  Matrix: {X.shape}  |  phishing={y.sum()}  legit={(y==0).sum()}")
    return X, y


# ── Step 3: Cross-validation ──────────────────────────────────────────────────
def step_cv(X, y, folds=5, run_dir=None):
    print("\n" + "═"*60 + f"\n  STEP 3: {folds}-FOLD CROSS-VALIDATION\n" + "═"*60)
    out = run_dir or ROOT / "outputs"
    cv = CrossValidator(n_folds=folds, tune=False)
    results = cv.run(X, y)
    cv.save(out_dir=out)
    tex = cv.latex_table()
    (out / "cv_table.tex").write_text(tex)
    print(f"  LaTeX table → {out / 'cv_table.tex'}")
    return results, cv


# ── Step 4: Train ─────────────────────────────────────────────────────────────
def step_train(X, y, run_dir=None):
    print("\n" + "═"*60 + "\n  STEP 4: MODEL TRAINING (80/20 split)\n" + "═"*60)
    out = run_dir or ROOT / "outputs"
    X_tr, X_te, y_tr, y_te = train_test_split(X, y, test_size=0.2, stratify=y, random_state=42)
    print(f"  Train: {len(X_tr)}  Test: {len(X_te)}")

    pipes = {
        "RandomForest": Pipeline([("s", StandardScaler()),
            ("c", RandomForestClassifier(200, class_weight="balanced", random_state=42, n_jobs=-1))]),
        "LogisticRegression": Pipeline([("s", StandardScaler()),
            ("c", LogisticRegression(C=5, class_weight="balanced", max_iter=500, random_state=42))]),
    }

    trained, res, best_model, best_f1, best_name = {}, {}, None, -1, ""
    print(f"\n  {'Model':<22} {'Acc':>6} {'Prec':>6} {'Rec':>6} {'F1':>6} {'AUC':>6}")
    print("  " + "─"*55)

    for name, pipe in pipes.items():
        pipe.fit(X_tr, y_tr)
        y_pred = pipe.predict(X_te)
        acc  = accuracy_score(y_te, y_pred)
        prec = precision_score(y_te, y_pred, zero_division=0)
        rec  = recall_score(y_te, y_pred, zero_division=0)
        f1   = f1_score(y_te, y_pred, zero_division=0)
        try:    auc = roc_auc_score(y_te, pipe.predict_proba(X_te)[:, 1])
        except: auc = 0.0
        print(f"  {name:<22} {acc:>6.4f} {prec:>6.4f} {rec:>6.4f} {f1:>6.4f} {auc:>6.4f}")
        joblib.dump(pipe, ROOT / "outputs" / f"model_{name}.pkl")
        trained[name] = pipe
        res[name] = {"acc": acc, "prec": prec, "rec": rec, "f1": f1, "auc": auc}
        if f1 >= best_f1:
            best_f1, best_model, best_name = f1, pipe, name

    print("  " + "─"*55)
    print(f"  Best: {best_name}  F1={best_f1:.4f}")
    with open(out / "model_results.json", "w") as f:
        json.dump(res, f, indent=2)
    return trained, best_model, best_name, X_tr, X_te, y_tr, y_te


# ── Step 5: RAG ───────────────────────────────────────────────────────────────
def step_rag(df):
    print("\n" + "═"*60 + "\n  STEP 5: RAG INDEX\n" + "═"*60)
    rag = PhishingRAG(top_k=5)
    if not rag.load():
        rag.build(df)
    print(f"  RAG mode: {rag._mode}  |  entries: {len(rag.meta)}")
    return rag


# ── Step 6: Visual similarity ─────────────────────────────────────────────────
def step_visual(df):
    print("\n" + "═"*60 + "\n  STEP 6: VISUAL SIMILARITY ENGINE\n" + "═"*60)
    engine = VisualSimilarityEngine()
    img_rows = df[df["image_path"].astype(str).str.len() > 0]
    legit_imgs = img_rows[img_rows["label"] == 0].head(5)
    loaded = 0
    for _, row in legit_imgs.iterrows():
        p = str(row["image_path"])
        if Path(p).exists():
            try:
                engine.add_reference_path(f"ref_{loaded}", p)
                loaded += 1
            except Exception:
                pass
    if loaded == 0:
        engine.generate_synthetic_references()
    else:
        print(f"  {loaded} real reference screenshots loaded")

    phish_imgs = img_rows[img_rows["label"] == 1].head(4)
    for _, row in phish_imgs.iterrows():
        p = str(row["image_path"])
        if Path(p).exists():
            r = engine.analyze_path(p)
            print(f"  {Path(p).name}: verdict={r.verdict} "
                  f"clone={r.ui_clone_score:.3f} layout={r.layout_score:.3f}")
    return engine


# ── Step 7: Agent evaluation ──────────────────────────────────────────────────
def step_agent_eval(df, rag, best_model, api_key="", max_samples=20, run_dir=None):
    print("\n" + "═"*60 + "\n  STEP 7: AGENT EVALUATION\n" + "═"*60)
    out       = run_dir or ROOT / "outputs"
    agent     = PhishingAgent(api_key=api_key, rag=rag, sklearn_model=best_model)
    evaluator = PhishingEvaluator()

    phish  = df[df["label"] == 1].head(max_samples // 2)
    legit  = df[df["label"] == 0].head(max_samples // 2)
    subset = pd.concat([phish, legit]).sample(frac=1, random_state=42)
    print(f"  {len(subset)} samples ({len(phish)} phishing + {len(legit)} legit)\n")

    # Collect all rows, then batch — heuristics for all, LLM only for ambiguous
    rows       = list(subset.iterrows())
    true_labels = [int(r["label"])              for _, r in rows]
    sources     = [str(r.get("source","unknown")) for _, r in rows]
    samples     = [{"url":        str(r.get("url",  "") or ""),
                    "text":       str(r.get("text", "") or ""),
                    "image_path": str(r.get("image_path","") or "")}
                   for _, r in rows]

    results = agent.detect_batch(samples)

    expl_samples = []
    for i, (result, true_lbl, source) in enumerate(
            zip(results, true_labels, sources), 1):
        correct = (
            (result.verdict in ("PHISHING","SUSPICIOUS") and true_lbl == 1) or
            (result.verdict == "LEGITIMATE" and true_lbl == 0)
        )
        icon = "✓" if correct else "✗"
        bar  = "█"*int(result.final_score*12) + "░"*(12-int(result.final_score*12))
        c  = {"PHISHING":"\033[91m","SUSPICIOUS":"\033[93m","LEGITIMATE":"\033[92m"}
        vc = c.get(result.verdict,""); rs = "\033[0m"
        print(f"  [{i:>3}/{len(subset)}] {icon} [{bar}] {result.final_score:.2f}  "
              f"True={'PHISH' if true_lbl==1 else 'LEGIT':<5}  "
              f"Pred={vc}{result.verdict:<12}{rs}  {source[:14]}")

        evaluator.add(pred=result.verdict, true_label=true_lbl,
                      score=result.final_score, elapsed=result.elapsed_s,
                      num_indicators=len(result.indicators),
                      has_explanation=bool(result.explanation), source=source)
        if i <= 3:
            expl_samples.append((result, true_lbl))

    return evaluator, expl_samples


# ── Step 8: XAI ───────────────────────────────────────────────────────────────
def step_xai(best_model, best_name, X_tr, y_tr, X_te, y_te, expl_samples, run_dir=None):
    print("\n" + "═"*60 + "\n  STEP 8: EXPLAINABILITY (XAI)\n" + "═"*60)
    out = run_dir or ROOT / "outputs"

    print("  [Global Feature Importance]")
    g = GlobalExplainer(best_model, X_tr, X_te, y_te)
    global_expl = g.explain()
    print_global_explanation(global_expl)
    g.save(global_expl, out_dir=out)

    if expl_samples:
        print("\n  [Local Explanations]")
        from src.features.feature_pipeline import (
            extract_url_features, extract_text_features, extract_image_features
        )
        l = LocalExplainer(best_model)
        for result, _ in expl_samples[:2]:
            x = np.concatenate([
                extract_url_features(""),
                extract_text_features(""),
                extract_image_features(""),
            ])
            local_expl = l.explain(x=x, verdict=result.verdict,
                                   confidence=result.confidence,
                                   url_score=result.url_score,
                                   text_score=result.text_score,
                                   image_score=result.image_score,
                                   rag_score=result.rag_score)
            print_local_explanation(local_expl)


# ── Demo ──────────────────────────────────────────────────────────────────────
def step_demo(rag, best_model, api_key="", run_dir=None):
    print("\n" + "═"*60 + "\n  DEMO: REAL-TIME DETECTION\n" + "═"*60)
    out = run_dir or ROOT / "outputs"
    agent = PhishingAgent(api_key=api_key, rag=rag, sklearn_model=best_model)

    demos = [
        {"name": "PayPal Credential Phishing",
         "url":  "http://paypa1-secure-login.xyz/verify/account",
         "text": "Dear Customer,\nYour PayPal account is SUSPENDED. Verify immediately — closes in 24 hours.\nProvide: password, credit card, SSN.\nPayPal Security"},
        {"name": "Microsoft 365 Phishing",
         "url":  "http://microsoft365-login.verify-account.tk/signin",
         "text": "URGENT: Unauthorized access from Russia (185.234.119.23).\nClick IMMEDIATELY. Enter credentials to restore access!!!"},
        {"name": "Legitimate GitHub Notification",
         "url":  "https://github.com/notifications",
         "text": "Hi developer,\n@alice merged your pull request #78.\nView: https://github.com/repo/pull/78\nGitHub"},
        {"name": "FedEx Package Scam",
         "url":  "http://fedex-delivery-failed.click/track?id=PKG123",
         "text": "Dear Customer, Your FedEx package could not be delivered.\nPay $2.99 customs fee immediately. Act now or returned in 24h."},
        {"name": "Amazon Order Phishing",
         "url":  "http://amaz0n-verify-order.xyz/account/confirm",
         "text": "Your Amazon order was placed from an unrecognized device.\nVerify immediately or order will be cancelled. Enter password and billing info."},
        {"name": "Legitimate LinkedIn Notification",
         "url":  "https://www.linkedin.com/notifications/",
         "text": "Hi Priya,\nJohn Smith viewed your profile. Senior ML Engineer at Anthropic.\nLinkedIn"},
    ]

    # Batch all 6 demos — heuristics run for all, LLM called only for ambiguous ones
    samples = [{"url": d["url"], "text": d["text"]} for d in demos]
    results = agent.detect_batch(samples)

    demo_out = []
    for demo, r in zip(demos, results):
        print(f"\n  {'─'*52}")
        print(f"  {demo['name']}")
        print(f"  {'─'*52}")
        c = {"PHISHING":"\033[91m","SUSPICIOUS":"\033[93m","LEGITIMATE":"\033[92m"}
        vc = c.get(r.verdict,""); rs = "\033[0m"
        bar = "█"*int(r.final_score*25) + "░"*(25-int(r.final_score*25))

        print(f"  Verdict    : {vc}{r.verdict}{rs}")
        print(f"  Score      : [{bar}] {r.final_score:.3f}")
        print(f"  Confidence : {r.confidence:.0%}")
        print(f"  URL   {r.url_score:.3f} {'█'*int(r.url_score*18)}")
        print(f"  Text  {r.text_score:.3f} {'█'*int(r.text_score*18)}")
        print(f"  Image {r.image_score:.3f} {'█'*int(r.image_score*18)}")
        print(f"  RAG   {r.rag_score:.3f} {'█'*int(r.rag_score*18)}")
        if r.indicators:
            print(f"  Indicators : {', '.join(r.indicators[:4])}")
        for step in r.steps:
            sym = "✓" if step.score<0.40 else "⚠" if step.score<0.62 else "✗"
            print(f"    {sym} {step.number}. {step.name:<30} {step.score:.3f}")
        print(f"  Recs: {r.recommendations[0]}")
        print(f"  Time: {r.elapsed_s:.3f}s")
        demo_out.append({"name": demo["name"], "verdict": r.verdict,
                         "score": r.final_score, "indicators": r.indicators})

    with open(out / "demo_results.json", "w") as f:
        json.dump(demo_out, f, indent=2, default=lambda x: float(x) if hasattr(x, '__float__') else str(x))
    print(f"\n  Demo results → {out / 'demo_results.json'}")


# ── Single detection ──────────────────────────────────────────────────────────
def step_single(url, text, rag, best_model, api_key=""):
    print("\n" + "═"*60 + "\n  SINGLE DETECTION\n" + "═"*60)
    agent  = PhishingAgent(api_key=api_key, rag=rag, sklearn_model=best_model)
    result = agent.detect(url=url, text=text)
    print(result.explanation)
    print("\n  Recommendations:")
    for r in result.recommendations:
        print(f"    → {r}")


# ── Main ──────────────────────────────────────────────────────────────────────
def main():
    banner()
    p = argparse.ArgumentParser()
    p.add_argument("--mode", default="full",
                   choices=["full","demo","eval","cv","features","single"])
    p.add_argument("--reload",   action="store_true")
    p.add_argument("--samples",  type=int, default=20)
    p.add_argument("--cv-folds", type=int, default=5)
    p.add_argument("--api-key",  default="")
    p.add_argument("--url",      default="")
    p.add_argument("--text",     default="")
    args = p.parse_args()

    api_key = args.api_key or os.getenv("OPENAI_API_KEY","")
    if api_key:
        run_dir = ROOT / "outputs" / f"run_{datetime.now().strftime('%Y%m%d_%H%M%S')}"
        run_dir.mkdir(parents=True, exist_ok=True)
        print(f"  [Run] API key detected — results → {run_dir.relative_to(ROOT)}\n")
    else:
        run_dir = ROOT / "outputs"
        print("  [Info] No API key — heuristic+ML mode (GPT-4o-mini disabled)\n")

    df = step_load(reload=args.reload)
    X, y = step_features(df)

    if args.mode == "features":
        return

    if args.mode in ("full","cv"):
        step_cv(X, y, folds=args.cv_folds, run_dir=run_dir)

    trained, best_model, best_name, X_tr, X_te, y_tr, y_te = step_train(X, y, run_dir=run_dir)
    rag = step_rag(df)

    if args.mode in ("full",):
        step_visual(df)

    if args.mode in ("full","demo"):
        step_demo(rag, best_model, api_key=api_key, run_dir=run_dir)

    if args.mode in ("full","eval"):
        evaluator, expl_samples = step_agent_eval(
            df, rag, best_model, api_key=api_key, max_samples=args.samples, run_dir=run_dir)
        m = evaluator.compute()
        print("\n")
        print(evaluator.report(m))
        evaluator.save(path=run_dir / "eval_results.json")
        step_xai(best_model, best_name, X_tr, y_tr, X_te, y_te, expl_samples, run_dir=run_dir)

    if args.mode == "single":
        if not args.url and not args.text:
            print("  Provide --url and/or --text"); return
        step_single(args.url, args.text, rag, best_model, api_key=api_key)

    print("\n" + "═"*60)
    print(f"  COMPLETE — outputs saved to: {run_dir}")
    print("═"*60)


if __name__ == "__main__":
    main()
