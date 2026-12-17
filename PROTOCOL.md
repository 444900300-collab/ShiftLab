# Frozen replay protocol

Version 0.1.0 targets one historical snapshot. It reproduces the 2,268-row reference file. It does not reconstruct the original LLM inference runs. All analysis choices here are exploratory.

## Replication checklist

1. Record the [commit and file hashes](shiftlab/manifest.json) before replay. The 18 Git blob IDs come from the pinned upstream revision. The downloader validates byte counts and SHA-256.
2. Preserve row order and check gold labels across all six paired files per task. Check Qwen2.5 and Llama 3 across adjacent update pairs. Log provenance limitations in the audit.
3. Remove the whole target family from the reference pool. Retain six reference checkpoints. Check pair names, vector lengths, duplicate identities and duplicate correctness columns. A reference called "new" is the second checkpoint of another family. Its date relative to the target is unverified.
4. Freeze all 63 reference masks and both priority orderings for a target/task before computing the target regression labels. Apply floor-rounded budgets separately to each eligible population. Never choose a mask by the held-out recall.
5. Compare the recomputed CSV to the immutable digest. The expected 10% counts, using mask 63 once per target and task, are 7,901 eligible records, 1,576 regressions and 785 rerun slots. A repeated question can contribute in multiple model updates.

## What the statistics mean

Each mask has equal weight within its stratum. Each of the 12 task and target combinations has the same number of masks per stratum. The resulting means weight the combinations equally. The summary reads the seven-decimal table. Bootstrap estimates use the unrounded scores.

At two references there are 3 within-family and 12 across-family panels. Three references give 12 two-family and 8 three-family panels. Four references give 3 two-family and 12 three-family panels. Within a fixed size, the family comparisons balance each individual checkpoint's marginal inclusion probability. They do not isolate a causal effect of training diversity.

## Paired bootstrap

The primary rule uses uniform ties and a 10% rerun budget. Take 2,000 replicates. In each replicate draw the original number of questions with replacement within MMLU-Pro, GPQA and GSM8K in that order. Keep the same row indices across all targets and references on a task. Recompute eligible rows, the rounded budget, the rankings and the recall denominator. The implementation compresses the six reference errors to six bits for scoring and counts the true regressions in each bucket separately. A seventh bit records the event and never enters the risk score.

The seed is 20261216. Before each draw update the state with (1664525 × state + 1013904223) modulo 2^32. The zero-based index is floor(state × task size / 2^32). Keep the state across tasks and replicates. The interval endpoints are the 50th and 1,950th sorted differences, counting from one. No interpolation or multiplicity correction is applied. Empty regression denominators stop the interval calculation.

| Contrast | First stratum minus second stratum |
| --- | --- |
| two_models_more_families | 2 families minus 1 at size 2 |
| three_models_more_families | 3 families minus 2 at size 3 |
| four_models_more_families | 3 families minus 2 at size 4 |
| six_minus_five | All six minus the mean of five-reference panels |
| six_minus_one | All six minus the mean of single-reference panels |
| six_minus_three_distinct | All six minus one reference per family |

These intervals condition on the available models and resample questions only. They do not estimate across-model or across-time uncertainty.

## How to try to falsify the interpretation

- Compute the same curve with confidence-only, confidence discretized to k+1 levels, and uniform ties. Discrete error counts can improve resolution when another column is introduced.
- Compare a strong single model, random pairs, high-accuracy pairs, and low-correlation pairs using only historical source tasks. Estimate the cost of obtaining missing logs and the number of upgrades over which it is amortized.
- Repeat on later upgrades, with prompt hashes, documented task versions and timestamps. Reject records whose availability cannot be established before the target update.
- Separately investigate scoring-rule changes and generation randomness. One greedy prediction per checkpoint cannot distinguish lasting loss of capability from all forms of execution noise.

The repository deliberately excludes raw benchmark questions, original row-level logs and the separate multimodal scoring investigation. The frozen CSV is a result of this analysis, not a training set.
