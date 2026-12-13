# Competition audit

**Verified:** 2026-12-13

## Requirements

| Item | Requirement |
|---|---|
| Task | 18-class attribution of LLM-generated passages |
| Train schema | `id`, `prompt_id`, `text`, `model` |
| Test schema | `id`, `text` |
| Train size | 2,699 passages; 150 prompt groups |
| Hidden test | Approximately 4,000 passages; prompts disjoint from train |
| Metric | Balanced accuracy |
| Output | `submission.parquet` with exactly `id`, `model` |
| Runtime | CPU or GPU notebook, at most 9 hours |
| Network | Disabled during submitted run |
| External data | Freely and publicly available data permitted |
| Entry deadline | 2027-01-06 23:59 UTC |
| Final deadline | 2027-01-13 23:59 UTC |
| Prizes | Ten equal awards of $5,000 |

## Risks and controls

- **Prompt leakage:** random row splits overestimate performance because up to 18 models answer each prompt. Use grouped folds keyed by `prompt_id`.
- **Class weighting:** the metric weights every class equally. Train with balanced class weights and report balanced accuracy.
- **Hidden class mix:** do not tune to public class frequencies or force predictions to the training distribution.
- **Offline execution:** use only packages available in Kaggle or contained in the notebook; this baseline needs no downloads.
- **Submission integrity:** assert unique IDs, exact row coverage, no nulls, and only the 18 official labels before writing Parquet.

## Measured baseline

Kaggle authentication and competition access were verified on 2026-12-13. The first official-data run completed with these prompt-grouped balanced-accuracy scores:

| Fold | Score |
|---:|---:|
| 0 | 0.309387 |
| 1 | 0.320370 |
| 2 | 0.279630 |
| 3 | 0.307407 |
| 4 | 0.296296 |
| **Mean** | **0.302618** |
| Standard deviation | 0.013801 |

The run wrote a valid three-row `submission.parquet` for the interactive test stub. Kaggle must rerun the notebook against the approximately 4,000-row hidden test set for a leaderboard score.

Notebook version 3 completed successfully on Kaggle after two documented environment fixes: adding a Python kernelspec and ignoring Jupyter's injected CLI arguments. Competition submission `59824145` completed with a **0.298 public score**; the private score remains hidden.

## Next experiment

The controlled feature and regularization sweep is recorded in [RESULTS.md](RESULTS.md). Character-only TF-IDF with `C=0.25` is the promoted baseline. Keep the grouped folds and submission checks fixed before adding stylometric features, external data, or a larger pretrained encoder.

