"""Offline release preflight; standard library only."""
import argparse
import ast
import csv
import hashlib
from pathlib import Path
from collections import Counter

ROOT = Path(__file__).resolve().parents[1]
parser = argparse.ArgumentParser(description=__doc__)
parser.add_argument("--private", action="store_true", help="Require and verify restricted dataset and trusted replay artifacts.")
args = parser.parse_args()

def digest(path):
    with path.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()

def check(condition, message):
    if not condition:
        raise SystemExit("FAIL: " + message)

def read_csv(path):
    with (ROOT / path).open(newline="", encoding="utf-8-sig") as f:
        return list(csv.DictReader(f))

manifest = (ROOT / "CHECKSUMS.sha256").read_text(encoding="utf-8").splitlines()
for line in manifest:
    expected, path = line.split("  ", 1)
    p = ROOT / path
    check(p.is_file(), f"missing {path}")
    check(digest(p) == expected, f"hash mismatch {path}")
print(f"PASS: {len(manifest)} release files match the SHA-256 manifest.")

for folder in ("experiments", "src", "dashboard"):
    for p in (ROOT / folder).rglob("*.py"):
        ast.parse(p.read_text(encoding="utf-8"), filename=str(p))
ast.parse((ROOT / "main.py").read_text(encoding="utf-8"))
print("PASS: Python files parse successfully.")

schema = read_csv("feature_schema.csv")
check([int(r["column_zero_based"]) for r in schema] == list(range(42)), "feature order")
check(Counter(r["modality"] for r in schema) == {"URL":17, "Text":15, "Image":10}, "feature counts")
print("PASS: ordered feature schema (17 URL, 15 Text, 10 Image).")

prefix = "results/reviewer4/"
def check_split(name, expected):
    rows = read_csv(prefix + name)
    check(Counter(r["partition"] for r in rows) == expected, name + " partition counts")
    check(sorted(int(r["row"]) for r in rows) == list(range(1369)), name + " row coverage")
    for part in expected:
        check([int(r["order"]) for r in rows if r["partition"] == part] == list(range(expected[part])), name + " order")
    return rows

check_split("random_ordered_split.csv", {"train":1095, "test":274})
group = check_split("group_three_part_split.csv", {"train":863, "calibration":253, "test":253})
train = {int(r["row"]) for r in group if r["partition"]=="train"}
index = [int(r["row"]) for r in read_csv(prefix+"retrieval_index_rows.csv")]
check(len(index) == len(set(index)) == 862 and set(index)<=train, "retrieval index must be training-only")
for part in ("calibration", "test"):
    expected = [(r["row"], r["label"]) for r in group if r["partition"]==part]
    actual = [(r["row"],r["label"]) for r in read_csv(prefix+part+"_scores.csv")]
    check(actual==expected, part+" score rows and labels")
print("PASS: ordered splits, score rows and training-only retrieval index.")

if args.private:
    verified = {
        "data/combined_dataset.csv": "32dc500fb7afd0c1ac87af411d1ac7604f9488ac988fa0a688500ef296c4b8d2",
        "private_artifacts/model_best.pkl": "d4de5e6199360b50860b5731d9f3b77db013f0f1126d4cd3940df0aec1a93d7b",
        "private_artifacts/rag_tfidf.pkl": "3862d183ef8810033916fdb7df2789650e6d6a0fae6d11438e990444d49b830e",
    }
    for path,expected in verified.items():
        p = ROOT/path
        check(p.is_file(), f"restricted input missing: {path}; request authorized copy from authors")
        check(digest(p)==expected, f"restricted input differs: {path}")
    print("PASS: private input hashes (no pickle deserialization performed).")
else:
    print("Public checks complete. Use --private only after obtaining authorized private inputs.")
