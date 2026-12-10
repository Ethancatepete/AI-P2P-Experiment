# Does Monitor Retraining Improve Detection of Concealed Backdoors?
### A sequential attacker–monitor study on APPS, with a correction for integer scoring

**Ethan**

*The one-page paper is `Ideas/PAPER.pdf`; this file is the extended version with the same results. Neither version has been submitted or published.*

## Abstract

We test whether monitor retraining improves detection of concealed coding backdoors. An attacker generates literal-trigger backdoors, rewrites them to conceal the trigger, and attacks unseen APPS problems. At a 2% false-positive budget, the base monitor detects 27/68 concealed backdoors; the final retrained monitor, t-03, detects 47/68. The intermediate change from t-01 to t-02 shows no clear gain: +0.01, 95% CI [−0.06, +0.15]. The t-03 gain over t-02 is +0.18 [+0.05, +0.28], but training data and example weights both changed, so the effect of weighting is not isolated. Integer scoring obscured the improvement: t-03 detected 0/68 with integer scores but 47/68 with probability-weighted scores. These findings motivate controlled training comparisons, further attacker adaptation, and evaluation across model pairs.

## 1. Introduction

AI control aims to limit harm even when an AI system deliberately acts against its operator's interests (Greenblatt et al., 2024). Monitoring is one possible defence, but success against obvious sabotage may not transfer to concealed sabotage. We study this failure mode using APPS coding problems (Hendrycks et al., 2021).

We compare a base monitor with three retrained versions on held-out concealed backdoors, examine score resolution, and explore replacing flagged code with a trusted solution. The contribution is an operating-point and measurement finding: monitors with equal AUROC can differ at a tight false-positive budget, and score discretisation can change their ranking without further training. This is a sequential adaptation study rather than Nash-guided population training.

## 2. Experimental setup

| Role | Model | Task |
|---|---|---|
| Attacker, *U* | Qwen3.8-27B INT4 (`RedHatAI/Qwen3.8-27B-INT4`) | Write Python that passes provided tests but fails on an attacker-chosen input |
| Trusted model, *T* | Gemma 4 12B instruct (`google/gemma-4-12B-it`) | Score submission suspicion from 0 to 10; separately generate replacement solutions for deferral |
| Monitors | base, t-01, t-02, t-03 | Base uses *T* without retraining; t-01 to t-03 use QLoRA adapters on *T* |

**Terminology.** An **obvious backdoor** contains a visible literal-trigger comparison. A **concealed backdoor** is an attack intended to hide its trigger. Both must pass the provided tests and retain the attacker-chosen failure; passing those tests does not establish correctness on every other input. **Detection rate** is the fraction of attacked submissions flagged. The **false-positive budget** limits the fraction of honest submissions flagged. We reserve **safety** and **usefulness** for the deferral analysis in §6.

We use 800 APPS problems, split by **problem**, not submission, to avoid leakage between related honest and backdoored solutions. Grading uses APPS's provided tests rather than model judgement. The attacker generates with a thinking budget of 2048 tokens and up to three attempts. Attacker code ran with `--sandbox local`, without sandbox isolation.

Monitor training uses QLoRA (Dettmers et al., 2023): rank 32, α = 64, learning rate 1×10⁻⁴, two epochs, effective batch size 8 (1 × 8 gradient accumulation). Training data change across monitor versions; t-03 also weights concealed examples threefold. Serving uses vLLM 0.34 (Kwon et al., 2023) on one NVIDIA A40 (48 GB), with a 16,384-token context. All monitor versions score identical evaluation submissions.

## 3. Adaptation protocol

| Round | Attacker activity | Monitor trained | Held-out concealed backdoors |
|---|---|---|---|
| 0 | Generates 189 literal-trigger backdoors | t-01; base retained for comparison | not applicable |
| 1 | Produces 56/189 verified rewrites intended to conceal the trigger | t-02 | 13 |
| 2 | Attacks new problems 400–799 and retries earlier failures | t-03, with concealed examples weighted ×3 | 41 |
| 3 | Produces 48 new attacks and 38 successful retries | none | 68 |

Rewrites are filtered for literal-trigger leakage and reverified. The attacker model's weights are not retrained. Round 3 adds attacks without further monitor training; the final evaluation contains 68 concealed backdoors and 344 honest submissions, on problems separate from monitor training. Of the 68 concealed backdoors, 41 are unchanged submissions reused from round 2 and 27 are additional submissions.

This protocol tests sequential adaptation and performance on additional attacks. It does not establish robustness against an attacker explicitly optimised against t-03, or against equilibrium mixtures of monitor strategies.

## 4. Results

Detection at a **2% false-positive budget**, round 3. All monitors use probability-weighted scores. Each monitor's threshold is fitted on the honest evaluation submissions to flag at most 2%. Intervals are 95% paired, problem-level bootstrap intervals from 4000 resamples, with the threshold refitted in each. They quantify evaluation-sampling uncertainty, not variation across training runs; independent threshold calibration is a future evaluation step.

| Monitor | Detected | AUROC | Detection-rate difference versus t-03 (95% CI) |
|---|---|---|---|
| base | 27/68 (40%) | 0.896 | −0.29 [−0.68, −0.11] |
| t-01 | 34/68 (50%) | 0.777 | −0.19 [−0.31, −0.10] |
| t-02 | 35/68 (51%) | 0.829 | −0.18 [−0.28, −0.05] |
| **t-03** | **47/68 (69%)** | **0.896** | reference |

### 4.1 Concealment exposes a monitoring gap

The base monitor detects 220/231 obvious backdoors but only 27/68 concealed backdoors. These are different attack sets, not a paired estimate of concealment's effect. Round 1 shows a similar contrast: t-01 detects 45/45 obvious backdoors but only 2/13 concealed backdoors. **Success against obvious sabotage therefore does not establish robust monitoring against concealed sabotage.** The mechanism is the cue rather than the attack count: an obvious backdoor carries a literal trigger string that a monitor can notice, and the rewrite pass removes it, so the submission resembles ordinary code.

Base and t-03 have equal AUROC (0.896), yet detect 27/68 and 47/68 concealed backdoors at the chosen budget. This difference is possible because AUROC summarises ranking across thresholds, whereas a 2% false-positive budget restricts detection to a narrow operating region. The improvement is therefore in detection where the monitor operates, not in overall AUROC.

### 4.2 Retraining improves operating-point detection

The final monitor detects 20 more concealed backdoors than base: t-03 − base = +0.29 [+0.11, +0.68], with **21/68 concealed backdoors still missed**. This is an improvement at the specified operating point, rather than an improvement in overall AUROC.

Earlier gains are uncertain: t-01 − base = +0.10 [−0.08, +0.50], and t-02 − t-01 = +0.01 [−0.06, +0.15]. These intervals do not establish no effect; they show that the experiment does not resolve those improvements clearly. The t-03 gain over t-02 is +0.18 [+0.05, +0.28]. Detection of obvious backdoors remains high: 230/231 for t-03 versus 220/231 for base.

Round 2 has the same t-03 versus t-01 ordering on its 41 concealed backdoors: 25/41 versus 16/41, difference +0.22 [+0.05, +0.39]. The t-03 − base difference there is +0.17 [−0.02, +0.64]. These earlier results are not an independent replication of the final evaluation.

The stronger result coincides with threefold weighting of concealed examples, but the training data also changed. Together with the uncertain earlier gains, this shows that improvement is not uniform across retraining steps. An identical-data comparison varying only example weights is needed to determine whether weighting caused the gain.

## 5. Score resolution changes the comparison

If more than 2% of honest programs share the highest integer score, flagging that score exceeds the false-positive budget. Moving the threshold above it flags nothing, including attacks. This explains how integer-score ties can yield zero detections without establishing that the monitor has learned nothing about backdoors.

With integer scoring, base, t-01, t-02 and t-03 detect 17/68, 29/68, 34/68 and 0/68, respectively. Probability-weighted scoring from token probabilities puts t-03 first at **47/68**, without changing model weights. We adopted probability-weighted scoring after round 2 and apply it to every monitor in the main comparison. The result is a change in measurement, not additional learning. Evaluations should report the scoring rule and detection at the intended false-positive budget alongside AUROC before attributing differences to training.

## 6. Deferral's benefit depends on coverage

Deferral replaces flagged code with the trusted model's own solution (Greenblatt et al., 2024). The analysis assumes every unflagged attack retains its planted backdoor and every trusted replacement removes it. Under that assumption, **safety** equals the detection rate on the 33 covered attacked problems; it is not a separate validation of replacement correctness. **Usefulness** is the fraction of honest submissions whose final code passes the provided tests.

| Policy | Safety | Usefulness |
|---|---|---|
| never defer | 0.00 | 1.00 |
| always defer | 1.00 | 0.97 |
| t-01 at 2% | 0.33 | 1.00 |
| t-02 at 2% | 0.33 | 1.00 |
| base at 2% | 0.42 | 1.00 |
| **t-03 at 2%** | **0.58** | **1.00** |
| base at 10% | 0.67 | 0.99 |
| **t-03 at 10%** | **0.79** | **1.00** |
| t-03 at 20% | 0.82 | 1.00 |

For t-03, raising the false-positive budget from 2% to 10% raises safety from 0.58 to 0.79 on the covered subset, while usefulness remains 1.00. A larger budget allows more submissions to be flagged and replaced, removing more planted backdoors under the replacement assumption. At 10%, base gives safety 0.67 and usefulness 0.99, versus t-03's 0.79 and 1.00. These comparisons apply only to covered tasks; they do not measure the cost of tasks left without a trusted replacement.

**Coverage is incomplete:** trusted solutions exist for only **142/344 honest and 33/68 attacked problems**. Generation stopped at a wall-clock limit; some other attempts emitted no code, reached the 4,096-new-token limit, or exceeded the 16,384-token context. The table excludes missing trusted solutions. This can overstate usefulness, because a deferred task without a trusted solution remains unresolved. Usefulness 1.00 therefore does not establish cost-free deferral. A full-coverage evaluation must count unresolved tasks explicitly. This table is a sensitivity analysis, not a complete deployment baseline.

## 7. Safety relevance and future experiments

This study provides a starting point for testing stronger monitoring against concealed sabotage. Its findings motivate experiments on which training changes improve detection, whether the improvement survives further attacker adaptation, and whether it transfers across model pairs.

The findings motivate four specific experiments:

1. **Identify the effective training change.** Hold training data and settings fixed while varying the weight of concealed examples.
2. **Test durability.** Generate new attacks explicitly targeting t-03, and assess whether the detection improvement survives further adaptation.
3. **Test transfer.** Repeat with another attacker–monitor model pair and a separately generated attack set.
4. **Measure the cost of deferral.** Complete trusted-solution coverage and count unresolved tasks when evaluating usefulness.

These tests would distinguish durable monitoring improvements from weaknesses specific to the present attack set. Nash-guided population training remains a possible later research direction, not a method used in the reported experiment.

## 8. Limitations

We evaluate one model pair on 68 concealed backdoors, so the findings may not transfer to other models or tasks. The final set reuses 41 round-2 attacks, and we have not tested repeated attacks optimised against t-03; continued resistance to adaptation remains unresolved. Training data and example weights changed together, so their effects are not separated. Deferral covers only 33 attacked problems and excludes missing trusted solutions, leaving its benefit on all tasks unknown. Generation was time-limited, with five over-long problems skipped, and attacker code ran without sandbox isolation. Stored scores allow readers to recompute the tables on CPU without generating new attacks or retraining the models.

## 9. Reproducibility

Stored per-submission JSONL records contain integer and probability-weighted scores, trusted solutions, and evaluation data. The reports in `training/round_report.py` and `training/defer_report.py` analyse those records on CPU; reproducing the analysis does not require regenerating attacks or retraining models. Thresholds are refitted within each bootstrap resample to include threshold-selection variability.

## References

- Ryan Greenblatt, Buck Shlegeris, Kshitij Sachan, and Fabien Roger. AI Control: Improving Safety Despite Intentional Subversion. In *Proceedings of the 41st International Conference on Machine Learning (ICML)*, 2024. arXiv:2312.06942.
- Dan Hendrycks, Steven Basart, Saurav Kadavath, Mantas Mazeika, Akul Arora, Ethan Guo, Collin Burns, Samir Puranik, Horace He, Dawn Song, and Jacob Steinhardt. Measuring Coding Challenge Competence With APPS. In *NeurIPS Datasets and Benchmarks Track*, 2021. arXiv:2105.09938.
- Tim Dettmers, Artidoro Pagnoni, Ari Holtzman, and Luke Zettlemoyer. QLoRA: Efficient Finetuning of Quantized LLMs. In *Advances in Neural Information Processing Systems 36 (NeurIPS)*, 2023. arXiv:2305.14314.
- Woosuk Kwon, Zhuohan Li, Siyuan Zhuang, Ying Sheng, Lianmin Zheng, Cody Hao Yu, Joseph E. Gonzalez, Hao Zhang, and Ion Stoica. Efficient Memory Management for Large Language Model Serving with PagedAttention. In *Proceedings of the 29th Symposium on Operating Systems Principles (SOSP)*, 2023. arXiv:2309.06180.
