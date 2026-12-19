# Reviewer 4 reproducibility addendum

This addendum is merged into the repository root; no additional rearrangement is needed. This addendum was audited against the uploaded Phishing_GitHub_Revision_Package(2).zip, SHA-256 bf1a2d5761cc9e16aae860a036ab8a703777c34a6b9fb6b0176b0869e26cdfab (byte-identical to the earlier revision package). The exact base Git commit is not present in the ZIP and was not independently verified. Once merged, record the actual commit SHA with `git rev-parse HEAD` in the manuscript and release notes. Do not describe this addendum as already uploaded or tagged.

Private dataset: data/combined_dataset.csv, SHA-256 32dc500fb7afd0c1ac87af411d1ac7604f9488ac988fa0a688500ef296c4b8d2. Preserve raw row order; split indices are zero-based. No raw dataset, model pickle, retrieval pickle, API key or original email is included here. Original dataset and demo artifacts must be accessed through an authorized private reproduction workflow. Do not publicly redistribute them without permission.

## Commands (from repository root)
```bash
python -m venv .venv
# activate the environment; install requirements
python -m pip install -r requirements.txt
python experiments/export_reviewer_splits.py
python experiments/run_cv.py
python experiments/run_reviewer2.py
python experiments/run_comment3_calibration.py
python experiments/run_retrieval.py
python experiments/verify_archived.py
python experiments/run_permutation.py
python experiments/replay_demo.py --artifacts private_artifacts
```
The replay command verifies the SHA-256 of both trusted pickles before deserializing. Only use the original files you own/trust; do not deserialize unknown pickles. It uses the saved synthetic/illustrative case inputs already in main.py, the original RF model, and the original TF-IDF index. It explicitly calls the pre-LLM scoring function, never an external API. For the other experiments, use the private original data CSV.

## Mapping (table/figure numbering refers to manuscript Version 2(7), before removal/renumbering)
| Result | Command | Ordered partition evidence under results/reviewer4/ | Outputs |
|---|---|---|---|
| Table 3, Table 5, ROC | run_cv.py | random_ordered_split.csv, cv_ordered_folds.csv | results/new/cv_summary.csv, cv_folds.csv, heldout.csv, heldout_scores.csv; archived verification in results/verified_rerun/ |
| Table 4 group CV, Table 6 random/group comparison | run_reviewer2.py | random_ordered_split.csv, group_two_part_split.csv, group_ordered_folds.csv | results/new/reviewer1_comment2_results.json; historical results/archived/reviewer1_comment2_comparison.csv |
| Offline RF threshold calibration | run_comment3_calibration.py | group_three_part_split.csv | results/new/reviewer1_comment3_metrics.csv, reviewer1_comment3_results.json, rf_calibration_scores.csv, rf_test_scores.csv |
| Table 7 common-threshold retrieval | run_retrieval.py | group_three_part_split.csv, retrieval_index_rows.csv | results/new/shared_threshold.csv, calibration_scores.csv, test_scores.csv; fresh copies and log in results/reviewer4/ |
| Table 8 / Figures 8–9 (replacement) | run_permutation.py | random_ordered_split.csv | results/new/reviewer4/permutation_accuracy.csv (reference: results/reviewer4/permutation_accuracy.csv) |
| Tables 11/13, Figure 13 six cases | replay_demo.py | six named illustrative inputs from main.py; not a test split | results/new/reviewer4/demo_replayed.csv (reference: results/reviewer4/demo_replayed.csv) |
| Tables 9/10 and Figures 10–12 | none traceable | none | REMOVE or independently recompute genuine SHAP and LIME on a defined model/split |

The legacy 20-message demonstration has aggregate reports but exact original record IDs and model/index association were not established; do not report as reproducible or independent. Legacy step_agent_eval selects the first 10 records of each class in the supplied dataframe then shuffles with seed 42, not an independent external set. Remove the historical 20-case metrics if original evidence cannot be recovered.

## Verified reruns
The audit used Python and core numerical packages NumPy 2.3.5, pandas 2.2.3, scikit-learn 1.8.0, SciPy 1.17.0; missing progress-bar/HTTP modules were replaced in the audit launcher only by an identity iterator and HTTP functions that raise immediately. No scoring code or model hyperparameters were changed; no external LLM requests were possible. The repository scripts use the normal requirements.txt installation. The fresh retrieval calibration and test rows, labels and scores, plus all metrics, exactly matched the archived outputs. Table 7 therefore requires no change. The six-case replay exactly matches the reported rounded values and verdicts. The demo checkpoint is RF with 50 trees, class_weight=balanced, random_state=42, StandardScaler, and TF-IDF index of 26 entries (640 terms), rather than the Table 7 RF/index. The checkpoint's original training partition and index provenance have not been proven independent.

Permutation importance: RF from build_models(), n_estimators=200, max_depth=20, min_samples_leaf=2, class_weight=balanced, random_state=42; StandardScaler; original ordered 1095/274 split, accuracy-based scoring, 10 repeats, seed 42. RF held-out F1 0.981042654028436, accuracy 0.9708029197080292. Modality shares sum absolute mean accuracy decreases across each feature group: text 95.3964%, URL 4.6036%, image 0%. No nonzero image features in the matrix. All 42 feature results are exported, including negative importances. RAG and metadata/header features are not part of this model.

SHAP/LIME: archived legacy explainability.py has a 42-column naming map, optional SHAP on training features, a permutation fallback, and zero-out sensitivity for local contributions, not the reported extended-feature LIME surrogate. Its output cannot substantiate the manuscript's RAG/header attribution tables. The exact models/data generating them were not located. No new SHAP or LIME values were invented.

## Scoring and routing
Both the controlled retrieval and demo use score 0 for empty query/no retrieval, 0.1 for a nonempty retrieved set with no phishing neighbors, else min(1, 2 * best_phishing_neighbor_similarity * phishing_neighbor_fraction). No severity term. Retrieval-disabled arm sets score zero. Query is URL plus first 200 text characters; indexed document URL plus first 300 characters. The controlled configuration uses TF-IDF unigram/bigram, max_features=5000 and top 5, 862 eligible training records only. Demo uses the saved 26-entry TF-IDF index. General original retriever supports FAISS or TF-IDF, not the illustrated Jaccard backend or a hardcoded 24-entry curated base.

Heuristic score H=0.30*S_url+0.30*S_text+0.20*S_img+0.20*S_rag. Historical source uses final score clip(0.60*H+0.40*P_ML,0,1) if P_ML>0; otherwise it clips H. Eligibility is 0.15 <= final score <= 0.85, not max(P_ML,1-P_ML). Final demonstration verdict: legitimate if score<0.38; suspicious if 0.38<=score<0.62; phishing otherwise. 4/6 eligible, 0/6 invoked. Table 7 instead uses the binary shared threshold 0.19. RF calibration uses 0.275 on classifier probabilities, not fused scores.

The merged README documents the completed reruns. All fresh outputs are isolated under results/new/ (including results/new/reviewer4/ for the newly added scripts). The existing results/reviewer4/, results/archived/, and results/verified_rerun/ are preserved as evidence. After publication, cite the actual Git commit SHA; this package does not establish that the live repository has been updated. Do not claim complete end-to-end or extended-feature XAI reproducibility.
