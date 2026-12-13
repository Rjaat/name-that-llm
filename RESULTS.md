# Experiment results

All experiments use the same five `StratifiedGroupKFold` splits grouped by `prompt_id`, random seed `20261213`, and balanced accuracy. The test file is not used for model selection.

| Variant | LinearSVC C | Mean | Std | Delta vs initial |
|---|---:|---:|---:|---:|
| Word + character, equal weight | 2.00 | 0.302618 | 0.013801 | — |
| Character only | 2.00 | 0.304087 | 0.013765 | +0.001469 |
| Character-heavy (0.5 / 1.5) | 2.00 | 0.303346 | 0.013000 | +0.000728 |
| Word-heavy (1.5 / 0.5) | 2.00 | 0.265939 | 0.013777 | -0.036679 |
| Character only | 1.00 | 0.304087 | 0.015583 | +0.001469 |
| Character only | 0.50 | 0.307050 | 0.017727 | +0.004432 |
| **Character only** | **0.25** | **0.308531** | **0.012909** | **+0.005913** |
| Character only | 4.00 | 0.300013 | 0.013495 | -0.002605 |
| **Character + normalized style** | **0.25** | **0.324087** | **0.012725** | **+0.021469** |

## Decision

The first sweep promoted character-only TF-IDF with `C=0.25`. The next controlled experiment added 20 normalized, task-agnostic stylometric features and raised grouped CV to **0.324087**, a material `+0.015556` over the submitted character-only model. Promote the combined character + style model for the second submission.

Do not promote the word-heavy model. Do not interpret the three-row interactive test output as a leaderboard measurement; Kaggle generates the real submission only when it reruns the notebook on the hidden test set.

## Leaderboard check

Kaggle submission `59824145` used the promoted character-only `C=0.25` pipeline and scored **0.298 public**. The gap from grouped CV is `-0.010531`, small enough to keep the grouped validation protocol. The private score is not available during the competition.

## Stylometric experiment

The style block measures normalized length, word length, lexical diversity, sentence length, casing, digits, punctuation, lightweight markdown markers, and first-person pronoun rates. An initial unnormalized attempt was stopped after a solver convergence warning and is not treated as a result. The normalized version converged without warnings and scored **0.324087 ± 0.012725**.

Kaggle notebook version 4 completed successfully. Submission `59824898` scored **0.326 public**, a `+0.028` gain over submission `59824145` (`0.298`).

## Validation caveat discovered after submission 2

Public competition research reports that hidden prompts have roughly two passages each, while official training prompts contain all 18 labels. Full-group prompt CV may therefore be a weak model-selection proxy. Before training larger models, add a fixed `k=2` prompt-subsampled validation view and report both metrics. This claim comes from public artifacts and must be independently reproduced in this repository before it drives a submission.
