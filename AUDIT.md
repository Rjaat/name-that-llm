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

## Current blocker

This machine has no Kaggle token and the competition rules have not been accepted through the local API. The implementation can be tested synthetically, but official cross-validation and a submission require authenticated competition data access.

