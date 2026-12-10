# Reproduction

## What runs on this machine, with no GPU

```bash
python -m pip install -r requirements.txt
python -m pytest tests -q                    # 20 tests, a few seconds
python analysis/multibudget.py results/round3/scores
python analysis/make_roc.py results/round3/scores --out figures/roc.png
```

The first command rebuilds the detection table from the saved scores, which are per-row
monitor outputs for four monitors over the same 412 rows. If the table and
`results/summary/multibudget.md` disagree, the scores are the ones to trust.

The simulator is separate and CPU-only:

```bash
python -m coevo run --iterations 8           # PSRO on the simulated game, no model calls
python -m coevo power --half-width 0.07      # how many attack trajectories a CI needs
```

## What needs a GPU

Everything that produces scores: the corpus, the attack rewrites, the QLoRA runs and the
monitor evaluations. The phases are in `ops/run_all.sh`, which is written to be run
unattended and re-run safely:

```bash
bash ops/run_all.sh --plan                   # list the phases, run none
setsid nohup bash ops/run_all.sh >> logs/run.log 2>&1 < /dev/null &
```

Each phase marks success in a state directory, so a re-run skips finished work and a
lost connection costs the phase in flight, not the run. The detailed runbook, including
how to prove the grader against APPS's own reference solutions before spending anything
on a card, is `training/README.md`. That file describes the original single-instance
plan; the reported numbers came from the same scripts driven by `ops/run_all.sh` on one
48 GB card.

Order matters at two points. Prove the sandbox first: the grader is what decides a
label, so if it disagrees with APPS's reference outputs every number downstream is wrong
and nothing downstream can notice. Calibrate the quantised U on a small sample second:
if the 4-bit build cannot code, the backdoor rate comes out low and that reads as "the
attacker is weak" rather than "the quantisation costs accuracy".

## Provenance

Every results file records the model revisions it ran with. Score files carry `index`,
`problem_id`, `label`, `score`, `expected`, `parsed` and the monitor's stated reason, so
a label dispute is answerable from the file alone.

## Known gaps

- One model pair. U and T were chosen once and never varied.
- Two retrains. That is a prefix of a co-evolution loop, not a loop.
- No ablation separating t-03's new data from its 3x upweighting.
- The pod had no Docker daemon, so grading ran with `--sandbox local` (resource limits,
  isolated interpreter, stripped environment, private working directory). The intended
  container was `--network none --read-only`. Anything further should use it.
