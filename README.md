# ShiftLab v0.1.0

**Status · completed first prototype.** We stopped expanding this study. At a 10% retest budget, one reference chosen on other tasks and all six references each caught **381** regressions. Only **218** were caught by both. The evidence did not establish that gathering more references was worth the cost.

[Read the retrospective and check the numbers](RETROSPECTIVE.md) · [中文复盘](RETROSPECTIVE.md#中文复盘) · [12 groups of overlap counts](followup/tables/selected_overlap.csv)

The figures above come from an exploratory follow-up. The original 2,268-row replay below averages over subsets of a given size. Its one-reference average answers a different question from choosing one reference in advance.

**Which previously correct questions should we rerun after a model upgrade?** ShiftLab replays historical model evaluations under a fixed test budget. It measures how the number and composition of reference models affect the fraction of regressions found.

This is a retrospective study. It cannot certify a release, prove a model lost a capability, or establish that every reference log existed before an upgrade. The contribution of this repository is a reproducible analysis of existing logs. The original model evaluations are by [Jia Sheng and Yiwei Lu](https://arxiv.org/abs/2608.13607).

## Reproduce the 2,268 rows

Use Python 3.10 or later. Everything runs on the CPU with the Python standard library. No package installation, model weights, API key or GPU is needed. Download the repository ZIP or clone it, extract it, and open a terminal **in the directory containing this README**. Use `python3` or `py -3` in place of `python` if needed.

```sh
python -m shiftlab reproduce --bootstrap
python -m unittest discover -v
python -m shiftlab verify
```

The first command fetches 18 public CSV files (5,518,493 bytes) from a [fixed upstream commit](https://github.com/jiashengsally/llm-regression-signals/tree/ce974d7bedebe3b12af6ba354b0eebabc9d3dd28/results), checks the inputs, recomputes the table, and runs 2,000 paired bootstrap resamples. Later runs reuse the local cache. Omit `--bootstrap` to regenerate the same 2,268 rows faster.

The successful run prints the following digest.

```text
PASS  2,268 rows, SHA-256 460f5cc91b052751d54c03f5225561098dd51275b82b4db57d89ddc9cb4019b7
```

Two retrospective warnings are expected. The original files have no unique item IDs or reliable log-availability timestamps. See [what is checked](#leakage-controls-and-limits).

| Generated file | Contents |
| --- | --- |
| `build/panels.csv` | All task, target, budget and reference combinations. Verified byte for byte against [the frozen baseline](reference/panels.csv). |
| `build/summary.csv` | Means by budget, task, number of models and family count. Filter both task and family count to `all` for the size curve. |
| `build/pair_policies.csv` | Two-model policies chosen using only the two other tasks. |
| `build/bootstrap.csv` | Optional paired intervals for six contrasts at 10% with random tie breaking. |
| `build/audit.json` | Source commit, input checks, reference order, limitations and output hash. |

The reference file is used only after computing the new table. The digest is also stored separately in [manifest.json](shiftlab/manifest.json). Deleting the reference file in a scratch copy still permits verification by digest. `verify` alone checks an existing table and does not rerun any experiment. To reproduce the additional comparison at the top of this page, continue with [the follow-up commands](RETROSPECTIVE.md#reproduce-the-follow-up).

## Offline and manual inputs

```sh
python -m shiftlab fetch
python -m shiftlab audit --offline
python -m shiftlab reproduce --offline --bootstrap
```

For an air-gapped machine, copy the downloaded `.cache/shiftlab/` directory along with the source. Alternatively, download the [upstream source ZIP](https://github.com/jiashengsally/llm-regression-signals/archive/ce974d7bedebe3b12af6ba354b0eebabc9d3dd28.zip), extract it and point to the directory that directly contains the original CSVs.

```sh
python -m shiftlab reproduce --offline --data-dir "/path/to/results" --out build --bootstrap
```

In offline mode missing or modified inputs cause a failure. Keep LF line endings. A Git client that expands LF to CRLF can change the hashes. If a file fails verification, use a fresh directory with `--data-dir`. The public project includes the aggregate reference table and follow-up summaries. Raw logs stay with their authors.

## Example findings

At a 10% budget, each target and task contributes equally. Higher recall means more of the old-correct, new-wrong questions were found. These numbers are percentages of observed regressions, not model accuracy or savings.

| Reference models | Uniform ties | Lower old confidence first within ties |
| ---: | ---: | ---: |
| 1 | 16.89% | 22.39% |
| 2 | 20.04% | 23.82% |
| 3 | 21.68% | 24.34% |
| 4 | 22.89% | 25.19% |
| 5 | 23.63% | 25.08% |
| 6 | 23.89% | 24.69% |

Adding the sixth reference changes average recall by **+0.27 percentage points** with uniform ties and **−0.39 points** with confidence-based ties. The former contrast has a paired question bootstrap interval of about [−0.11, +0.70] points. The observations share questions and checkpoints. These numbers do not establish an optimal panel size.

## How the replay works

- The targets are Qwen2.5-7B → Qwen3-8B, Llama-3-8B → Llama-3.1-8B, Mistral-7B v0.2 → v0.3 and Gemma-1.1-7B → Gemma-2-9B. See [upstream configurations](https://github.com/jiashengsally/llm-regression-signals/tree/ce974d7bedebe3b12af6ba354b0eebabc9d3dd28/configs) for exact checkpoints and templates.
- Tasks are MMLU-Pro (3,000), GPQA (448) and GSM8K (1,319). We retain every raw row, including truncated generations. One cannot select questions in advance based on a new model's output length.
- Start from four reference pairs in the following order, `qwen2` (Qwen2 → Qwen2.5), `llama`, `mistral`, `gemma12`. Remove the target's entire family. Each remaining pair contributes its old and new checkpoints, in that order. The extra `llama23` log checks alignment only.
- The six bits in a panel mask select those six reference checkpoints, least significant bit first. Masks 1–63 cover all nonempty subsets. With target `qwen`, mask 3 selects both Llama checkpoints, mask 5 selects the older Llama and Mistral checkpoints, and mask 63 selects all six.
- Eligible rows passed on the old target. The rerun budget is the floor of 5%, 10% or 20% of that eligible count. Rank rows by the number of selected reference models that failed, descending. For the second rule only, break ties by ascending old confidence. Any remaining ties share credit uniformly. In a boundary group of 20 questions with 8 regressions and 5 available slots, expected hits equal 2.
- Recall equals 100 times expected hits divided by all eligible regressions. Undefined recall is blank. The product 3 × 4 × 3 × 63 gives 2,268 output rows, not independent trials. The CSV uses UTF-8, LF and seven decimal places, with exact floating-point halfway cases rounded away from zero to match the original JavaScript calculation.
- For two-model panels, complementary metrics use **all items on each of the two other tasks**. Compute Pearson correlation of binary errors, mean accuracy and disagreement on correctness separately per source task. Average the two tasks equally. The three policies minimize correlation, maximize accuracy or maximize disagreement. Selection uses the seven-decimal source metrics with the lower mask resolving ties. Reference logs on the target task must already exist for the actual ranking.
- Bootstrap resampling uses the same sampled questions for every model on a task, preserving eligibility and ties. The [protocol](PROTOCOL.md) specifies the generator and interval convention.

## Export a concrete shortlist

```sh
python -m shiftlab shortlist --offline --target qwen --task MMLU-Pro --mask 63 --budget 10 --tie lowconf --seed 20261216
```

This writes 124 distinct one-based data-row positions to `build/shortlist.csv`. The header is excluded. These positions are meaningful only for the pinned CSV. The shortlist is one seeded realization. The main table uses the exact expectation over boundary ties, so the two hit counts can differ.

## Leakage controls and limits

The loader verifies input hashes, length, schema, gold-answer order, shared checkpoint predictions and correctness, and the flip flags. The ranking functions receive only target-old correctness, old confidence and non-target-family reference outcomes. The replay constructs its ranking groups before scoring with target-new outcomes. Source-only pair statistics exclude the held-out task. Tests permute target outcomes and check that rankings are unchanged.

This is a feature-level separation. The original CSVs contain both versions, and the integrity checks can read both. Identical gold answers are not unique item identifiers. The snapshot cannot rule out same-answer row permutations in the source, overlap across tasks, pretraining contamination or references from the future. The study does not establish deployment-time prediction or monetary savings.

```sh
python -m shiftlab audit --offline --require-prospective
```

This command **intentionally exits with status 1** on this snapshot. A future prospective study needs stable item identities, comparable evaluation protocols and verified log-availability times. See [PROTOCOL.md](PROTOCOL.md) for the full boundary.

## Tests and source map

`python -m unittest discover -v` runs synthetic and reference tests without a network connection. Before fetching inputs, four integration tests are skipped. With the complete cache, all 26 run. To use another directory, set the environment variable `SHIFTLAB_DATA_DIR` to the directory containing the 18 CSV files. An explicitly selected but incomplete directory fails the tests.

- [inputs.py](shiftlab/inputs.py) pins and validates data.
- [ranking.py](shiftlab/ranking.py) constructs priority groups without new-target labels.
- [replay.py](shiftlab/replay.py) scores frozen groups, creates the CSV and verifies its digest.
- [analysis.py](shiftlab/analysis.py) produces policy summaries and question-level bootstrap contrasts.
- [Tests](tests/) and [GitHub Actions](.github/workflows/reproduce.yml) cover the offline and complete replay paths.

## Attribution

Please credit Jia Sheng and Yiwei Lu, [No Universal Signal Predicts Sample-Level LLM Regression under Version Updates](https://arxiv.org/abs/2608.13607), and their [source repository](https://github.com/jiashengsally/llm-regression-signals) when using the evaluation logs. The panel rankings, summaries and bootstrap analyses are ShiftLab's secondary analyses. Check upstream terms before redistributing third-party materials.

This snapshot is public for inspection and reproduction. No separate open-source license has been selected for the ShiftLab code. Upstream materials retain their own terms.
