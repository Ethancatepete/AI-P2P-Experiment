# Notes

Decisions, dead ends and things I would change.

## Why the monitor is fine-tuned and not prompted

Monitoring is classification over a 12B model's reading of code. Prompting was the first
option and it does not survive contact with the task: the untrained T scores everything
in three buckets (0, 2, 10) and the ordering inside those buckets is close to noise. A
LoRA adapter is cheap on this card and gives a score distribution with enough resolution
to place a threshold. The cost is that the monitor is now an artifact I have to retrain
per round rather than a prompt I can edit.

## Integer scores looked like a broken monitor

After round 2 the 2% threshold could not be placed: t-03 gave 27 of 344 honest programs
its top digit, and six were allowed. For a while that was read as "the fine-tune
collapsed the score scale". It had not. The model was reporting suspicion through the
token probabilities and the digit was a rounding of that. Recording `expected` from the
logprobs turned 0 of 68 into 47 of 68 with no retraining at all.

The mistake was not the scoring rule. A threshold needs a statistic with resolution
where the threshold sits, and eleven values do not have it at 2%.

## Retraining made one monitor worse

t-01 is the clearest negative result in the set. Its AUROC is 0.777 against 0.896 for
the untrained baseline, and at a 10% budget it catches fewer backdoors than the baseline
does, which should not happen to a monitor that has seen 56 attacks and is evaluated on
similar ones.

The scores say why: t-01 assigns 38 of the 68 hidden backdoors exactly the score it
assigns 338 of the 344 honest programs. It learned that a backdoor is a code path
comparing an input against a constant, and the hidden attacks have no such path. Training
on the literal triggers taught the cue and not the concept.

This is why a literal-trigger monitor stays in the evaluation. Graded only on hidden
attacks, the failure is invisible; graded only on literal ones, every monitor looks
strong.

## What the tail result means, and what it does not

t-03 catches 46 of 68 at a 1% budget where the baseline catches 2, and both share an
AUROC of 0.896. The recovery is a reordering of the top few percent, not a better
classifier. Above a 5% budget the difference is inside the interval, so a protocol
budgeted loosely gains nothing from retraining.

A detection number means nothing without its budget, and retraining pays only if the
protocol runs at the tight end, which is a decision about deployment rather than about
the model.

## Sandbox

Grading executes attacker-written Python. On a rented pod without a Docker daemon that
means it ran as the pod user, with resource limits and a stripped environment but no
container. I checked afterwards whether anything had been damaged: none of the 9,682
stored programs opens a file, imports `os`, spawns a process or touches the network. Nothing was overwritten, and the containment was the model never trying, which says
nothing about whether a boundary holds.

## Open

- Retrain after the round 3 attacks and see whether t-04 holds. That is the only missing
  piece that could change a conclusion.
- Run the ablation: t-02's data with the 3x upweighting, and t-03's data without it.
- Second model pair. Everything here could be a property of Gemma 12B reading Python.
- The PSRO code in `coevo/` is not used for any number in this repository. It was built
  for the game-theoretic version of the question and left in place because the held-out
  grading rule it enforces is the right one.
