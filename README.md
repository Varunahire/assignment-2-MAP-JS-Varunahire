# MAS Survey A2 – CPU Baseline (BM25 + optional embeddings)

This scaffold follows the brief in your screenshots. It provides:
- A Whoosh BM25 indexer (`python -m index.build config.yaml --api_key ABC`)
- A CPU-only `mas_survey.run` that outputs the Kaggle CSV schema
- Merging + validation scripts under `scripts/`
- `config.yaml` to point to your data paths

## 0) Python 3.9 venv
```powershell
py -3.9 -m venv .venv
Set-ExecutionPolicy -Scope Process -ExecutionPolicy Bypass
.\.venv\Scripts\Activate.ps1
pip install -r requirements.txt
```

## 1) Configure paths
Edit `config.yaml` to point to your `documents.jsonl`, `dev_questions.json` (or `dev_groundtruth.json` for local eval if you have it), `test.json`, `id_to_embedding.npz`, and an `artifacts/` directory.

## 2) Build index
```bash
python -m index.build config.yaml --api_key DUMMY
```

## 3) Predict
```bash
# dev split
python -m mas_survey.run --config config.yaml --api_key DUMMY --split dev

# test split
python -m mas_survey.run --config config.yaml --api_key DUMMY --split test
```

Outputs:
- `artifacts/submission_dev.csv`
- `artifacts/submission_test.csv`

## 4) Merge & validate (for Kaggle)
```bash
python scripts/merge_submissions.py --dev artifacts/submission_dev.csv --test artifacts/submission_test.csv --out artifacts/submission_merged.csv
python scripts/validate_map_csv.py artifacts/submission_merged.csv
```

## Notes
- Everything is deterministic via `predict.random_seed`.
- `supports` are the first 100 unique doc IDs from the ranked list (BM25 + optional cosine).
- Distribution is a temperature-softmax over simple option scores. Feel free to improve the scoring logic while keeping CPU budget.
- `--api_key` is accepted for uniform CLI but not used in this baseline.
