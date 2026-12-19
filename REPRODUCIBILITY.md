# Experimental Reproducibility

This guide documents the experiment-specific commands, ordered partitions, score definitions, outputs, and limitations of the evaluated phishing detection framework. Use the repository commit identified in the manuscript to reproduce the reported experiments. Historical filenames are retained to preserve traceability to the archived evidence. The original source package and later documentation updates are distinct snapshots.

Restricted dataset: data/combined_dataset.csv, SHA-256 32dc500fb7afd0c1ac87af411d1ac7604f9488ac988fa0a688500ef296c4b8d2. Preserve raw row order; split indices are zero-based. The public source package excludes the raw dataset, original emails, model and retrieval pickles, and API credentials. Original dataset and demo artifacts must be accessed through an authorized private reproduction workflow. Do not publicly redistribute them without permission.

## Commands (from repository root)
```bash
python -m venv .venv
# activate the environment; install requirements
python -m pip install -r requirements.txt
python experiments/export_reviewer_splits.py
python experiments/run_cv.py
python experiments/run_group_evaluation.py
python experiments/run_threshold_calibration.py
python experiments/run_retrieval.py
python experiments/verify_archived.py
python experiments/run_permutation.py
python experiments/replay_demo.py --artifacts private_artifacts
```
The replay command verifies the SHA-256 of both trusted pickles before deserializing. Only use the original files you own/trust; do not deserialize unknown pickles. It uses the saved synthetic/illustrative case inputs already in main.py, the original RF model, and the original TF-IDF index. It explicitly calls the pre-LLM scoring function, never an external API. For the other experiments, use the private original data CSV.

## Experiment-to-output mapping (final manuscript numbering)
| Result | Command | Ordered partition evidence under results/reviewer4/ | Outputs |
|---|---|---|---|
| Table 3, Table 5, Figure 6 | run_cv.py | random_ordered_split.csv, cv_ordered_folds.csv | results/new/cv_summary.csv, cv_folds.csv, heldout.csv, heldout_scores.csv; archived verification in results/verified_rerun/ |
| Table 4 group CV, Table 6 random/group comparison | run_group_evaluation.py | random_ordered_split.csv, group_two_part_split.csv, group_ordered_folds.csv | results/new/group_evaluation_results.json; reference: results/archived/reviewer1_comment2_results.json and reviewer1_comment2_comparison.csv |
| Offline RF threshold calibration | run_threshold_calibration.py | group_three_part_split.csv | results/new/threshold_calibration_metrics.csv, threshold_calibration_results.json, rf_calibration_scores.csv, rf_test_scores.csv; reference: results/verified_rerun/reviewer1_comment3_metrics.csv, reviewer1_comment3_results.json, rf_calibration_scores.csv, rf_test_scores.csv |
| Table 7 common-threshold retrieval | run_retrieval.py | group_three_part_split.csv, retrieval_index_rows.csv | results/new/shared_threshold.csv, calibration_scores.csv, test_scores.csv; fresh copies and log in results/reviewer4/ |
| Table 8 / Figures 7–8 | run_permutation.py | random_ordered_split.csv | results/new/reviewer4/permutation_accuracy.csv (reference: results/reviewer4/permutation_accuracy.csv) |
| Tables 9 and 11, Figure 9 (six cases) | replay_demo.py | six named illustrative inputs from main.py; not a test split | results/new/reviewer4/demo_replayed.csv (reference: results/reviewer4/demo_replayed.csv) |

The group-aware and offline threshold calibration scripts use descriptive filenames for commands and newly generated outputs. Their numerical procedures are unchanged; the historical reference files retain their original filenames.

The legacy 20-message demonstration is excluded from the final manuscript because the exact original record IDs and model/index association were not established. The historical step_agent_eval procedure selects the first 10 records of each class in the supplied dataframe and shuffles them with seed 42; it is not an independent external evaluation.

## Verified reruns
The audit used Python and core numerical packages NumPy 2.3.5, pandas 2.2.3, scikit-learn 1.8.0, SciPy 1.17.0; missing progress-bar/HTTP modules were replaced in the audit launcher only by an identity iterator and HTTP functions that raise immediately. No scoring code or model hyperparameters were changed; no external LLM requests were possible. The repository scripts use the normal requirements.txt installation. Run the public checks described in README.md before requesting restricted artifacts. The fresh retrieval calibration and test rows, labels and scores, plus all metrics, exactly matched the archived outputs. The common-threshold results in Table 7 are supported by the archived predictions. The six-case replay exactly matches the reported rounded values and verdicts. The demo checkpoint is RF with 50 trees, class_weight=balanced, random_state=42, StandardScaler, and TF-IDF index of 26 entries (640 terms), rather than the Table 7 RF/index. The checkpoint's original training partition and index provenance have not been proven independent.

Permutation importance: RF from build_models(), n_estimators=200, max_depth=20, min_samples_leaf=2, class_weight=balanced, random_state=42; StandardScaler; original ordered 1095/274 split, accuracy-based scoring, 10 repeats, seed 42. RF held-out F1 0.981042654028436, accuracy 0.9708029197080292. Modality shares sum absolute mean accuracy decreases across each feature group: text 95.3964%, URL 4.6036%, image 0%. No nonzero image features in the matrix. All 42 feature results are exported, including negative importances. RAG and metadata/header features are not part of this model.

SHAP/LIME: archived legacy explainability.py has a 42-column naming map, optional SHAP on training features, a permutation fallback, and zero-out sensitivity for local contributions, not the reported extended-feature LIME surrogate. Its output cannot substantiate the manuscript's RAG/header attribution tables. The exact models and partitions generating those attributions were not located. Consequently, the final manuscript reports permutation-based global importance and instance-level score decomposition; SHAP and LIME are reserved for future independently reproducible evaluation.

## Scoring and routing
Both the controlled retrieval and demo use score 0 for empty query/no retrieval, 0.1 for a nonempty retrieved set with no phishing neighbors, else min(1, 2 * best_phishing_neighbor_similarity * phishing_neighbor_fraction). No severity term. Retrieval-disabled arm sets score zero. Query is URL plus first 200 text characters; indexed document URL plus first 300 characters. The controlled configuration uses TF-IDF unigram/bigram, max_features=5000 and top 5, 862 eligible training records only. Demo uses the saved 26-entry TF-IDF index. General original retriever supports FAISS or TF-IDF, not the illustrated Jaccard backend or a hardcoded 24-entry curated base.

Heuristic score H=0.30*S_url+0.30*S_text+0.20*S_img+0.20*S_rag. Historical source uses final score clip(0.60*H+0.40*P_ML,0,1) if P_ML>0; otherwise it clips H. Eligibility is 0.15 <= final score <= 0.85, not max(P_ML,1-P_ML). Final demonstration verdict: legitimate if score<0.38; suspicious if 0.38<=score<0.62; phishing otherwise. 4/6 eligible, 0/6 invoked. Table 7 instead uses the binary shared threshold 0.19. RF calibration uses 0.275 on classifier probabilities, not fused scores.

The README documents the completed reruns. All fresh outputs are isolated under results/new/ (including results/new/reviewer4/ for the newly added scripts). The existing results/reviewer4/, results/archived/, and results/verified_rerun/ are preserved as evidence. The manuscript identifies the exact repository revision via its full Git commit SHA. The evidence supports the individual evaluated protocols, rather than an independently reproduced end-to-end multimodal/LLM system or extended-feature explainability analysis.
