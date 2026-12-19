import json
from pathlib import Path
from flask import Flask, render_template, request, jsonify

app = Flask(__name__)

OUTPUTS = Path(__file__).parent.parent / "outputs"


def load(path):
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except Exception:
        return None


def get_runs():
    if not OUTPUTS.exists():
        return []
    return sorted(
        [d.name for d in OUTPUTS.iterdir() if d.is_dir() and d.name.startswith("run_")],
        reverse=True,
    )


def cv_summary(cv):
    if not cv:
        return []
    rows = []
    for model, s in cv.items():
        prec_list = s.get("cv_precision", [])
        rec_list  = s.get("cv_recall", [])
        avg_prec = round(sum(prec_list) / len(prec_list), 4) if prec_list else 0
        avg_rec  = round(sum(rec_list)  / len(rec_list),  4) if rec_list  else 0
        rows.append({
            "model":     model,
            "f1":        round(s["mean_f1"], 4),
            "f1_std":    round(s["std_f1"],  4),
            "precision": avg_prec,
            "recall":    avg_rec,
        })
    rows.sort(key=lambda x: x["f1"], reverse=True)
    return rows


@app.route("/")
def index():
    runs = get_runs()
    selected = request.args.get("run", runs[0] if runs else "")
    run_dir = OUTPUTS / selected if selected else OUTPUTS

    demo  = load(run_dir / "demo_results.json")
    ev    = load(run_dir / "eval_results.json")
    cv    = load(run_dir / "cv_results.json")
    model = load(run_dir / "model_results.json")
    xai   = load(run_dir / "global_explanation.json")

    return render_template(
        "index.html",
        runs=runs,
        selected=selected,
        demo=demo,
        ev=ev,
        cv_summary=cv_summary(cv),
        model=model,
        xai=xai,
    )


@app.route("/api/runs")
def api_runs():
    return jsonify(get_runs())


if __name__ == "__main__":
    app.run(debug=True, port=5000)
