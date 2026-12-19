# Confidence-Aware Multimodal Phishing Detection with Retrieval-Augmented LLM Reasoning

Merged reproducibility companion to manuscript Version 2(7) and the Reviewer 4 revision. This repository contains the original project modules, portable reviewer experiment scripts, the 42-feature schema, exact zero-based ordered split manifests, archived predictions, and rerun outputs. The controlled Table 7 retrieval rerun and six-case replay reproduced the archived scores and verdicts; permutation importance was recomputed for the identified RF and held-out split.

See [REPRODUCIBILITY_REVIEWER4.md](REPRODUCIBILITY_REVIEWER4.md) for experiment-by-experiment mapping, results, formulas, configuration differences and limitations. Table/figure numbers in that document refer to Version 2(7), before subsequent renumbering.

## Repository layout

    experiments/                 Reproduction commands
    src/                         Original implementation modules
    data/README.md               Restricted dataset instructions
    results/archived/            Historical experimental outputs
    results/verified_rerun/       Earlier CV, held-out and calibration reruns
    results/reviewer4/            Ordered split files and Reviewer 4 rerun evidence
    results/new/                 Generated on execution; never replaces archived evidence
    feature_schema.csv           Ordered 42-feature definitions
    CHECKSUMS.sha256              Integrity manifest for this release (excludes itself)

## 1. Set up (from repository root)

Use Python 3.13.5 (previous packaging environment) or a compatible Python version. The later audit ran using Python 3.12 with the documented core numerical package versions. The historical environment is not completely established.

Create an environment:

    python -m venv .venv

Activate in Windows PowerShell:

    .venv\Scripts\Activate.ps1

Or Windows Command Prompt:

    .venv\Scripts\activate.bat

Or Linux/macOS:

    source .venv/bin/activate

Install the reproducibility dependencies:

    python -m pip install -r requirements.txt

The optional legacy prototype uses requirements-optional.txt and may require external services. Do not run the legacy downloader, dashboard or agent's external LLM path for the controlled experiments.

## 2. Verify the public release (no private dataset required)

    python experiments/verify_release.py
    python experiments/verify_archived.py

The first command checks the release manifest, Python syntax, feature schema and split/index consistency. The second recalculates the archived common-threshold retrieval metrics, CV F1 summaries and held-out AUC. This verifies saved predictions; it is not model retraining.

## 3. Repeat the original experiments (authorized private inputs required)

The original dataset and archived demonstration model/retrieval index are not distributed in the public source package. Obtain authorized copies from the authors under the journal's controlled data-access process. The separate private input package, if supplied securely by the authors, can be extracted into this repository root without renaming or rearranging files. Expected files:

    data/combined_dataset.csv
    private_artifacts/model_best.pkl
    private_artifacts/rag_tfidf.pkl

The model and index are trusted historical pickle artifacts; never load an unknown or untrusted pickle. Input hashes are verified by the following preflight:

    python experiments/verify_release.py --private

The same check validates dataset identity, which is necessary because split IDs are zero-based and depend on exact row order. The dataset has 1,369 rows (1,060 phishing-labelled, 309 legitimate), including 500 fallback and 18 explicitly synthetic records. Source provenance and incomplete pairing remain limitations. Do not repair historical screenshot paths silently; this would change the experiment.

Run the experiments from the repository root:

    python experiments/export_reviewer_splits.py
    python experiments/run_cv.py
    python experiments/run_reviewer2.py
    python experiments/run_comment3_calibration.py
    python experiments/run_retrieval.py
    python experiments/run_permutation.py

For the optional six-case demonstration replay, use the trusted archived artifacts:

    python experiments/replay_demo.py --artifacts private_artifacts

New results are written to results/new/ and results/new/reviewer4/. The evidence under archived/, verified_rerun/ and reviewer4/ is not overwritten. The experiment scripts do not require API credentials or send data to an external LLM. Run offline after installing dependencies.

The controlled retrieval experiment uses a frozen training-only TF-IDF index (862 records) and a common calibration-selected threshold of 0.19. The older separate-threshold script run_comment4_rag_ablation.py is retained only as historical evidence. The six-case replay uses a distinct archived 50-tree RF and a 26-entry TF-IDF index; the training partition of this archived model is not established. It is illustrative, not an independent benchmark.

## 4. Scope and limitations

- The classifier uses 42 features: 17 URL, 15 text, 10 image. Retrieval is a subsequent scoring component.
- The observed routing condition concerns the fused score, not standalone RF confidence. The six-case run used zero external LLM invocations.
- The historical implementation applies 60/40 fusion only when the classifier probability is strictly positive.
- The original SHAP/LIME extended-feature model and partition, and the exact historical 20-message demonstration records/model association, were not established. Do not claim these experiments are reproduced. The recomputed permutation-importance evidence is included.
- The prior environment versions are not fully established; the pinned requirements are the packaging-time versions. The later audit used matching core numerical versions but a different Pillow version and local non-networking import shims for missing tqdm/requests. See the addendum for the audit scope.
- No license is assigned without author/coauthor authorization. Raw emails, live phishing URLs, screenshots, original datasets, private pickles and credentials must not be publicly uploaded without the applicable permissions. Review public outputs before publishing.

## 5. Release revision

This ZIP is a source snapshot, not a Git commit. After uploading the extracted public contents (including all folders), cite the actual GitHub commit SHA in the manuscript and response letter. For a local Git clone, run git rev-parse HEAD. Verify anonymous access to the final public revision before submission.
