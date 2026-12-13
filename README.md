# Name That LLM — reproducible baseline

CPU-only baseline for Kaggle's [Name That LLM](https://www.kaggle.com/competitions/name-that-llm) competition.

## Competition facts

- Predict which of 18 frontier models generated each passage.
- Training data: 2,699 passages across 150 prompts.
- Hidden test prompts do not occur in training, so validation must split by `prompt_id`.
- Metric: balanced accuracy (mean recall across the 18 labels).
- Entry deadline: 2027-01-06 23:59 UTC; final deadline: 2027-01-13 23:59 UTC.
- Kaggle notebook runtime: at most nine hours, with internet disabled.
- Required output: `/kaggle/working/submission.parquet`, columns `id` and `model`.

## Approach

`run_baseline.py` combines character TF-IDF with 20 compact normalized stylometric measurements and a class-balanced linear SVM. It reports prompt-grouped cross-validation, fits all training rows, validates every prediction, and writes the required Parquet file. It uses no external data, network access, or downloaded model weights.

This is deliberately a strong, auditable baseline—not a claimed winning system. The next experiments should measure stylometric features and public external data against the same fixed prompt-grouped folds.

## Run locally

Accept the competition rules and place `train.csv` and `test.csv` under `data/`, then:

```bash
python -m pip install -r requirements.txt
python run_baseline.py --data-dir data --output-dir outputs/baseline
```

For a fast schema/output check without competition data:

```bash
python run_baseline.py --self-test --output-dir outputs/self-test
```

On Kaggle, upload `run_baseline.py` as a notebook script or copy it into a notebook cell. It automatically reads `/kaggle/input/competitions/name-that-llm` when that path exists and writes to `/kaggle/working` by default.

## Status

The [public-pool notebook](https://www.kaggle.com/code/meraaz/name-that-llm-public-pool) fits the character-and-style model on the official training set plus 4,280 filtered public passages. It runs on CPU with internet disabled and verifies the attached pool against the checksum from the local experiment. The training-pool method and measurements are in [RESULTS.md](RESULTS.md).

Build the notebook with:

```bash
python build_encoder_notebook.py --pool-submission kaggle-pool/public-pool.ipynb
```

- Competition requirements audited on 2026-12-13.
- Baseline implementation and synthetic end-to-end test complete.
- Kaggle authentication, rule acceptance, and official data access verified.
- Initial word+character baseline: **0.302618** mean balanced accuracy.
- Promoted character-only baseline (`C=0.25`): **0.308531** (`0.012909` standard deviation), an absolute improvement of **0.005913** on the same fixed folds.
- Promoted character + style model (`C=0.25`): **0.324087** (`0.012725` standard deviation), an absolute improvement of **0.015556** over the submitted character-only model.
- The local test file contains only three example rows; Kaggle reruns the submitted notebook against the hidden test set.
- Published offline notebook: [Name That LLM — Character TF-IDF Baseline](https://www.kaggle.com/code/meraaz/name-that-llm-character-tf-idf-baseline), version 3.
- Competition submission `59824145` completed with a **0.298 public leaderboard score**. The private score remains hidden. Four daily submissions remained after submission.
- Improved notebook version 4 submission `59824898` scored **0.326 public**, a `+0.028` improvement over the first submission. The private score remains hidden. Three daily submissions remained after submission.

