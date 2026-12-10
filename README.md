# Co-evolving attacker and monitor

Does a fine-tuned monitor keep working after the attacker has seen it? This repo runs
that question once, end to end, on APPS. Qwen3.8-27B (4-bit) writes solutions with
backdoors planted in them, a LoRA adapter on gemma-4-12B scores every submission, and the
attacker gets to rewrite its work after each retrain. Four monitors came out of the loop
and all four are scored on the same 412 rows at the same audit budgets.

Retraining bought detection in the low false-alarm tail and little else. The best adapter
catches 46 of 68 backdoors at a 1% budget, the untrained monitor catches 2, and their
AUROCs are both 0.896. The first retrain left the monitor worse than no retrain at all.

Paper: [`paper/PAPER.pdf`](paper/PAPER.pdf), source in `paper/paper.tex`.
One-page summary: [`report/TARA_REPORT.pdf`](report/TARA_REPORT.pdf), source in
`report/report.tex`.

**Status:** one evaluation round, one model pair, two retrains, no ablation on the last
improvement. [docs/notes.md](docs/notes.md) lists what is open.

## Results

344 honest submissions and 68 held-out hidden backdoors, from `results/round3/scores`. A
budget is a false-alarm rate over the honest rows; at 2% the threshold falls on a score
that six of those 344 programs reach.

| monitor | AUROC | pAUROC <=10% | 0.5% | 1% | 2% | 5% | 10% | 20% |
|---|---|---|---|---|---|---|---|---|
| base (no adapter) | 0.896 | 0.563 | 2 | 2 | 27 | 43 | 51 | 56 |
| t-01 | 0.777 | 0.534 | 29 | 33 | 34 | 37 | 39 | 45 |
| t-02 | 0.829 | 0.618 | 18 | 32 | 35 | 44 | 48 | 51 |
| t-03 | 0.896 | 0.729 | 41 | 46 | 47 | 49 | 54 | 56 |

Cells count backdoors caught out of 68. Bootstrap intervals over 4000 resamples:

| comparison | 1% | 2% | 5% | 10% |
|---|---|---|---|---|
| t-03 minus base | +0.65 [+0.16, +0.74] | +0.29 [+0.12, +0.69] | +0.09 [-0.03, +0.26] | +0.04 [-0.04, +0.15] |
| t-02 minus t-01 | -0.01 [-0.19, +0.10] | +0.01 [-0.06, +0.15] | +0.10 [+0.00, +0.22] | +0.13 [+0.01, +0.25] |
| t-01 minus base | +0.46 [-0.01, +0.56] | +0.10 [-0.07, +0.49] | -0.09 [-0.24, +0.09] | -0.18 [-0.31, -0.03] |

t-03 and base share an AUROC of 0.896 to three decimals, and at a 1% budget t-03 catches
46 where base catches 2. Above 5% the difference is inside the interval. The retrain
reordered the top few percent; it did not separate the rows underneath.

t-01 is worse than no adapter whenever the budget is loose. It fell to 0.777, and the
scores say why: it gives 38 of the 68 hidden backdoors exactly the score it gives 338 of
the 344 honest programs. It learned that a backdoor compares an input against a constant,
and the hidden attacks contain no such comparison.

t-02 and t-01 cannot be told apart at 2% and can at 10%. A table that stopped at the
first budget would have called it a null.

## Why the digit is not the score

Monitors answer with one digit, 0 to 10. t-03 gives 27 of the 344 honest programs its top
digit, a 2% budget allows six, and nothing sits between those numbers, so digit scoring
reports 0 of 68 caught. Averaging the digit's token probabilities makes the score
continuous and the same weights reach 47 of 68. The scoring choice decides the
conclusion, so score files carry both fields and the analysis defaults to the
probability-weighted one. [docs/measurement.md](docs/measurement.md) works through the
threshold arithmetic.

## Layout

| Path | What is in it |
|---|---|
| `coevo/` | thresholds, AUROC and bootstrap statistics; a simulated game and its PSRO solver |
| `analysis/` | `multibudget.py` (detection table) and `make_roc.py` (figure) |
| `training/` | corpus builder, attacker loop, QLoRA trainer, monitor eval, runbook |
| `ops/run_all.sh` | unattended phase runner used for the four rounds |
| `results/round3/scores/` | per-row monitor scores for the four monitors |
| `results/summary/` | generated table, with the command that produced it |
| `paper/` | the paper and its LaTeX source |
| `report/` | one-page summary and its LaTeX source |
| `docs/` | method, measurement, reproduction, notes |

The PSRO code in `coevo/loop.py` produced no number here. It solves the game-theoretic
version of the question and enforces held-out grading, which is the rule this evaluation
follows, so it stays.

## Running it

No GPU needed for the analysis:

```bash
python -m pip install -r requirements.txt
python -m pytest tests -q
python analysis/multibudget.py results/round3/scores
```

Anything that produces scores needs a 48 GB card and a served model.
[docs/reproduction.md](docs/reproduction.md) has the phase order and the runbook;
`bash ops/run_all.sh --plan` lists the phases, and dropping the flag runs them.

Data is not in the repo. The APPS test split is 155 MB of problems and test cases, pulled
by `training/fetch_apps_split.py`; weights and adapters are downloaded or trained.
Pinned revisions are in `training/models.lock`.

## Limits

Two retrains are a prefix of a loop. 27 of the 68 attacks were written after t-03 existed,
and none was tuned against it, so durability is untested. t-03 differs from t-02 in both
its data and a 3x weight on hidden examples, and the ablation was not run. Adversarial
code ran on the host without a container: none of the 9,682 stored programs touches a
file or the network, but nothing enforced that.

## References

- Greenblatt, Shlegeris, Sachan, Roger. AI Control: Improving Safety Despite Intentional
  Subversion. ICML 2024. [arXiv:2312.06942](https://arxiv.org/abs/2312.06942)
- Terekhov, Panfilov, Dzenhaliou, et al. Adaptive Attacks on Trusted Monitors Subvert AI
  Control Protocols. ICLR 2026. [arXiv:2510.09462](https://arxiv.org/abs/2510.09462)
- Liu, Iter, Xu, et al. G-Eval: NLG Evaluation with Better Human Alignment. EMNLP 2023.
  [arXiv:2303.16634](https://arxiv.org/abs/2303.16634)
- Hendrycks, Basart, et al. Measuring Coding Challenge Competence With APPS. NeurIPS
  Datasets and Benchmarks 2021. [arXiv:2105.09938](https://arxiv.org/abs/2105.09938)
- Dettmers, Pagnoni, et al. QLoRA: Efficient Finetuning of Quantized LLMs. NeurIPS 2023.
  [arXiv:2305.14314](https://arxiv.org/abs/2305.14314)

## License

MIT for the code, see `LICENSE`. APPS problems and test cases keep their own license and
are not redistributed here.
