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

## Public training pool pilot

The existing five prompt-disjoint folds were preserved. The two-passage metric draws up to two out-of-fold predictions per prompt using ten fixed seeds, computes balanced accuracy across each combined draw, then averages the scores. This is a sensitivity check for sparse prompt coverage. Its correlation with the leaderboard remains unmeasured.

| Training data | Five-fold balanced accuracy | Two-passage balanced accuracy |
|---|---:|---:|
| Official data only | 0.324087 | 0.330615 |
| Official data + 4,280 public passages | 0.345951 | 0.342146 |

The [Name That LLM Open Pool](https://www.kaggle.com/datasets/crtproduction/name-that-llm-open-pool) parquet contained 348,023 rows. The filter required a recorded route, an exact served-model suffix match, an explicit source license, and no flagged proxy, routing risk, or prompt overlap. It excluded normalized duplicates and passages sharing a 13-word sequence with any official training passage. These checks use the pool's provenance records and flag fields. They cannot establish the absence of semantic or hidden-test overlap. The fixed sample contains 250 rows for each of 17 labels and 30 for `qwen3.8-max`. Its input SHA-256 is `3e3dd359e8e85dfbe3376550736d950155ca8b8e7b460230d371ebe74c7dd47c`.

```bash
python run_pool_experiment.py --pool data/open-pool/ntl_open_pool.parquet --report outputs/pool-250.json
python build_encoder_notebook.py kaggle-encoder/encoder.ipynb
```

The notebook generator requires `nbformat`. Kaggle supplies PyTorch and Transformers for the GPU pilot. The private [RoBERTa pilot](https://www.kaggle.com/code/meraaz/name-that-llm-encoder-pilot) downloads the [public backbone](https://huggingface.co/FacebookAI/roberta-base) during training and reports fold 0 metrics for the encoder and the submitted model. A competition notebook would need to attach the weights for offline execution.

Kaggle notebook version 1 completed on 540 held-out passages. RoBERTa scored **0.261111** balanced accuracy after one epoch on the public pool sample and one epoch on official training rows. The character-and-style control scored **0.344444** on the same Kaggle fold. Its value differs from local fold 0, so compare the two Kaggle values directly. This pilot configuration was dropped. The public-pool augmentation remains the best five-fold result from this round.

## Public-pool Kaggle submission

The [offline CPU notebook](https://www.kaggle.com/code/meraaz/name-that-llm-public-pool) completed with the same public-pool checksum and sample counts as the local experiment. The exported Parquet passed schema, ID coverage, and label checks on the three Kaggle preview rows. Notebook version 1 scored **0.350** on the public leaderboard as submission `59826061`, up **0.024** from the official-data-only character-and-style submission. The private score remains hidden.

## Milestone of 0.70 public

[Alex Chilton's 0.702 reference](https://www.kaggle.com/code/alexchilton/name-that-llm-0-702-all-public-what-failed) and the [Lightningv08 0.734 reference](https://www.kaggle.com/code/lightningv08/0-734-qwen3-8-27b-glm-gpt-style-pairs) are upstream leaderboard results. The pulled manifests require dozens of inputs across datasets, model versions, and notebook outputs. The larger recipe combines Qwen checkpoints with sibling-specific classifiers. A reproduction would need to verify the version, availability, and training provenance of its attachments.

The [first checkpoint experiment](https://www.kaggle.com/code/meraaz/name-that-llm-public-encoder-ensemble) averages ModernBERT and DeBERTa probabilities using [Nuri Dudak's Apache-2.0 encoder release](https://www.kaggle.com/datasets/nuridudak/ntl-two-stage-encoders). Both checkpoints declare the competition's exact 18 labels. The script uses their native Transformers architectures, safetensors, and one public Kaggle attachment. This experiment isolates the value of pretrained attribution checkpoints. The official training file supplies the label vocabulary, so the code does not report an in-sample accuracy as validation.

For the next ensemble component, the [Nishant Dahal two-stage LoRA release](https://www.kaggle.com/datasets/nishantdahal/ntl-two-stage-lora) is accessible and declares CC BY-SA 4.0. Its Qwen3-8B metadata specifies a 24-layer trunk, eight layer taps, and a separate trained classification head. Use the matching head, label order, and layer aggregation when reproducing it.

The encoder ensemble passed offline preview validation and scored **0.575 public** as submission `59826302`, up **0.225** from the public-pool model. Version 1 produced the score. Version 2 makes the same code publicly visible.

The [Qwen blend](https://www.kaggle.com/code/meraaz/name-that-llm-qwen-encoder-blend) uses 60% Qwen3-8B and 20% each ModernBERT and DeBERTa. These are initial weights for the benchmark. It pairs [Nishant Dahal’s adapter and readout](https://www.kaggle.com/datasets/nishantdahal/ntl-two-stage-lora) with the public Qwen3-8B base on Kaggle. The [Sanjay K. inference reference](https://github.com/SSanjay0614/Name-That-LLM-Kaggle/tree/main/kernel_v1) documents the layer normalization, masked pooling, and plain classification head used by this checkpoint family. Build the notebook with `python build_qwen_notebook.py`.

## Top 10 goal

On December 14 the [public leaderboard](https://www.kaggle.com/competitions/name-that-llm/leaderboard) showed 0.810 at rank ten. Our working benchmark is 0.830. The private standings will decide the final rank.

Five prompt-grouped folds of the character-and-style baseline at C=0.25 produced 196 errors between the three Gemini Flash versions, including 91 between 3.7 and 3.8. The three GPT-5.6 variants accounted for another 132 mutual errors. The new top_confusions field counts both directions once per mistaken passage. Verify these patterns on independent predictions from stronger models before adding specialist classifiers. Public checkpoints may have trained on the official rows.

### Family specialists, December 14

Run `python run_specialists.py` from the project root. Each fold fits character and style features on training prompts only. When the baseline predicts one of three Gemini Flash or GPT-5.6 variants, a separate three-class linear SVM can revise the choice within that family.

| Variant | Mean balanced accuracy | Errors fixed | Correct answers lost |
| --- | ---: | ---: | ---: |
| Baseline | 0.324087 | 0 | 0 |
| Flash | 0.325568 | 33 | 29 |
| GPT | 0.326679 | 16 | 9 |
| Both | 0.328161 | 49 | 38 |

Both specialists together improved three folds, tied one and hurt one. We chose families after inspecting errors on these same folds, so the gain is exploratory. Keep this out of the encoder submission pending independent validation.

### Qwen v2 leaderboard result

The three-row preview passed submission validation. [Kaggle submission](https://www.kaggle.com/competitions/name-that-llm/submissions) `59843571` scored **0.577 public**, up 0.002 over the encoder pair. This measures the 60/20/20 blend. Qwen alone remains unmeasured.

### Qwen v3 topic experiment

The v2 plain head follows the [reference](https://github.com/SSanjay0614/Name-That-LLM-Kaggle/tree/main/kernel_v1) for the layer taps, EOS, first-token masking and layer normalization. The same adapter includes a centered head. Version 3 assigns it 30% of the Qwen vote for inferred topic groups of 2–18 passages. Other rows retain v2 scoring. Projecting before centering reduces memory. Add the bias after centering.

Run `topic_groups(pd.read_csv("data/train.csv").text)` from the topic_groups module. At cosine threshold 0.15, 212 groups contained 1,246 passages. Of those, 1,242 belonged to groups with exactly one prompt ID. Thresholds 0.20 and 0.25 covered 512 and 194 passages respectively, all in single-prompt groups. This measures training-set grouping quality only. The 30% weight is experimental. No prompt IDs are used at inference.

On December 15, version 3 passed preview validation. None of the three preview rows formed a topic group, so the preview exercised only the fallback path. Kaggle accepted [submission](https://www.kaggle.com/competitions/name-that-llm/submissions) `59896913` for scoring. The comparison baseline is 0.577.

Version 3 scored **0.585 public**, up 0.008 from v2.

### Qwen v4 topic coverage

Version 4 uses unigram TF-IDF and average-linkage clustering at cosine distance 0.88. A single high-similarity pair can join two components in v3. Average linkage considers all cross-group pairs. Model weights are unchanged.

Run `python audit_topics.py` to reproduce these training diagnostics. The last column counts rows whose entire inferred group shares one prompt.

| Responses sampled per prompt | Rows | Grouped | In single-prompt groups |
| --- | ---: | ---: | ---: |
| All | 2699 | 2583 | 2578 |
| 2 | 300 | 261 | 242 |
| 4 | 600 | 566 | 543 |
| 8 | 1200 | 1164 | 1135 |

The threshold was selected on training data. Mixed groups are more common in the two-response sample, and the hidden prompt mix is unknown. These diagnostics cannot establish a leaderboard gain.

On December 15 Kaggle accepted v4 as submission 59925472. Compare against v3 at 0.585.

Version 4 scored **0.587 public** as submission 59925472, up 0.002 over v3. On December 15 tenth place scored 0.813.

The next preview exports per-model probabilities and IDs as component_probabilities.npz. This preserves the current prediction blend and enables offline weight comparisons. Kaggle preview data has only three rows. Hidden evaluation outputs may not be downloadable, so this export alone does not provide held-out validation.

## Qwen14B benchmark

Launched a separate public notebook at https://www.kaggle.com/code/meraaz/name-that-llm-qwen14-benchmark using Nishant Dahal's CC-BY-SA-4.0 two-stage LoRA dataset and Qwen3-14B base. Attribution and dataset license remain attached through the Kaggle input. The metadata specifies 27 trunk layers and eight taps ending at layer 27.

The generator preserves 60/20/20 blend weights and v4 topic grouping. It uses automatic placement across two T4 GPUs with a 13GiB per-device weight budget, batches of four and pooling on GPU zero. Preview output and peak memory remain unverified. Build with python build_qwen14_notebook.py. Notebook cells passed Python compilation. This is an experiment, with no score claim.

Qwen14B version 2 passed three-row preview output validation and was submitted as 59928238. Compare against the 0.587 control. No hidden-test score was available at submission time.

Qwen14B submission 59928238 scored **0.605 public**, up 0.018 over the 8B v4 blend. This is the current best.

## December 19 review of December 18 submissions

Kaggle marked both runs complete. Submission 60048163 (local DeBERTa folds and TF-IDF) scored 0.404. Submission 60056365 (Qwen14B, ModernBERT, DeBERTa and 15% local ensemble) scored 0.601. Keep submission 59928238 at 0.605 as the public benchmark. The comparison changed several weights, so it cannot isolate the local encoder's effect.
