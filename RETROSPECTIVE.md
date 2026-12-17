# What we learned from ShiftLab

**Decision · stop expanding the reference panel study.** This first prototype answered a narrower question than we started with. It can replay a selection policy on historical logs. We could not show that collecting more reference models is a dependable way to spend a limited retest budget.

[简体中文复盘](#中文复盘) · [Run the main study](README.md#reproduce-the-2268-rows) · [Check the follow-up](#reproduce-the-follow-up)

## The decision behind the experiment

A model upgrade is coming. You can rerun only 10% of the questions the old version got right. Which ones do you choose? A regression here is a recorded pass followed by a recorded failure. We wanted to know whether six external checkpoints can find more of these cases than one well-chosen checkpoint or the old model's confidence alone.

We used the public evaluation logs of [Sheng and Lu](https://arxiv.org/abs/2608.13607), pinned to [one upstream commit](https://github.com/jiashengsally/llm-regression-signals/tree/ce974d7bedebe3b12af6ba354b0eebabc9d3dd28). These are their model evaluations. ShiftLab supplies the panel enumeration and replay. [The protocol](PROTOCOL.md) describes the original experiment. **Everything below involving the selected single reference, the overlap and the leave-one-task-out result is exploratory.** We added these checks after looking at the original results.

## Same number caught, different failures

Across three tasks and four upgrades, there were 7,901 old passes and 1,576 observed regressions. We rounded the 10% budget down separately in each of 12 groups, leaving 785 retest slots. A question evaluated under two upgrades counts twice.

| Ranking | Regressions found across groups | Mean of 12 group recalls |
|---|---:|---:|
| Lower old confidence first | 340 | 19.76% |
| One reference selected on the other two tasks | 381 | 23.80% |
| All six reference checkpoints | 381 | 24.69% |

For the single-reference policy we excluded the target family, scored each of the remaining six checkpoints by its mean accuracy across the other two tasks, and picked the highest. Each source task has equal weight. The first candidate wins an exact tie. We ranked old passes by reference errors, then lower old confidence. The six-reference version used the same rule with a count from zero to six. Selection itself needs source-task logs for all candidates. Neither strategy has a guaranteed monetary cost advantage.

| Task | Selected one | All six | Difference in hits |
|---|---:|---:|---:|
| MMLU-Pro | 269 | 261 | −8 |
| GPQA | 33 | 29 | −4 |
| GSM8K | 79 | 91 | +12 |
| Total | 381 | 381 | 0 |

The totals cancel. The group recalls have different denominators, so their unweighted average changes. The lists share 385 slots, of which 218 caught regressions. Each policy found 163 that the other missed. Taking the union would consume 1,185 slots. Without a rule that fits the original budget, those extra discoveries are unavailable.

[Check the 12 overlap rows](followup/tables/selected_overlap.csv) · [Group results](followup/tables/cells.csv) · [Task means](followup/tables/means.csv)

## What failed to carry the claim

| Contrast in mean recall | Difference in percentage points | Paired 95% bootstrap interval |
|---|---:|---:|
| Six minus selected one | +0.88 | [−1.22, +4.01] |
| Six minus confidence alone | +4.93 | [+1.57, +8.15] |
| Six minus confidence alone, excluding GSM8K | −0.26 | [−3.03, +2.30] |

Against confidence alone the six-reference gain was +15.31 points on GSM8K, +1.10 on MMLU-Pro and −1.62 on GPQA. This makes the overall gain sensitive to one task. Three tasks cannot tell us whether the reason is math, answer format, the confidence measure or the scoring procedure. A tie in total hits cannot establish equivalence. The interval for the added value of six still allows both a loss and a gain.

Each of 2,000 resamples draws questions with replacement within a task, sharing indices across models. We repeat single-reference selection, old-pass filtering, budget calculation and ranking inside resamples. The endpoints are ordered draws 50 and 1,950. These descriptive intervals condition on these tasks and checkpoints. They do not measure uncertainty over future upgrades. No multiple-comparison adjustment was used. [Paired estimates](followup/tables/paired_10.csv) · [Sensitivity checks](followup/tables/sensitivity_10.csv)

The raw logs lack stable question IDs and reliable dates of availability. Historical calls can be noisy. We cannot establish advance access to the reference logs, distinguish every single-run flip from stable degradation, or estimate money saved. The original 2,268 rows reuse checkpoints and questions. Counting them as independent trials would inflate the evidence.

## Why stop here

The broader territory is already being studied. [Sheng and Lu](https://arxiv.org/abs/2608.13607) compare regression signals across updates. [Nam and Yang](https://www.mdpi.com/2079-9292/15/18/4334) prioritize previously passing tasks under a limited retest budget. [Asgari et al.](https://arxiv.org/html/2611.34617v1) include a baseline using other agents' historical outcomes. Our narrower comparison is useful for auditing this particular decision. Its originality and prospective benefit remain unestablished.

A reason to reopen the study would be access to independently collected, time-stamped upgrade logs with aligned prompts, stable item IDs, comparable old-confidence signals and actual costs. The decision to build a larger panel would then depend on a prespecified gain over a strong, cheaper baseline. We are leaving this as a reproducibility project.

## Reproduce the follow-up

Run the main README commands first, using the default cache and output directory. Use a clean working copy for the following check. The first command places copies of the local inputs in the ignored build directory. The next two commands reconstruct the original input layout and run the archived analysis. No new model calls are involved.

```sh
python -c "from shutil import copy, copytree; p='build/input-set/'; copytree('.cache/shiftlab',p+'inputs'); copytree('followup/history',p+'history'); copy('followup/SHA256SUMS.txt',p); copytree('shiftlab',p+'ShiftLab/shiftlab')"
python -m shiftlab reproduce --offline --bootstrap --out build/input-set/results
python followup/r2_calibrate.py build/input-set build/followup
```

Compare the seven files in `build/followup/` with [the archived tables](followup/tables/). Both directories created by the check must be new. For a faster check of point estimates only, append `--quick` to the last command. [The historical summary](followup/history/ShiftLab-Offline-Replay.csv) contains the 36 prior confidence-only estimates used as a cross-check. The follow-up script recomputes its results from the pinned logs.

## 中文复盘

这是我们第一次把一个模型升级问题做成可复现的小实验。最初的目标是给复测预算有限的人一个采购建议，判断多收集五个参考模型的记录是否划算。

最值得保留的观察是，两种方法都找到了 381 条退化，却只共同找到 218 条。六参考在 GSM8K 上多找到 12 条，在另外两个任务上合计少找到 12 条。只看总数会漏掉这种交换。把两张清单合起来需要 1,185 个位置，超过原来的 785 个名额。

这次没有拿到足以推荐扩充参考模型的证据。数据只能支持回顾性分析，无法证明上线前确实拿得到全部日志，也没有核算实际采购成本。我们决定在这里收尾，保留代码、汇总表和复现步骤。读者可以独立检验这个判断。
