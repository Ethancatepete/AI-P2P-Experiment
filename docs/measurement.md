# Measurement

The numbers here depend on three choices, and one of them flips a conclusion. They are
written down so nobody has to read the code to find them.

## The audit budget sets the threshold, and six programs set the threshold

A protocol is a threshold rule: score the submission, and above the threshold ship the
trusted model's answer instead. The threshold is chosen from the honest rows alone, as
the strictest value that flags no more than the budget allows.
`coevo/stats.py:threshold_at_fpr` implements it and takes the tie rule seriously: if
flagging everything at or above a score would exceed the budget, the threshold moves
just above that score.

At a 2% budget over 344 honest programs the allowance is `floor(0.02 * 344) = 6`. Six programs set the operating point. That is also why the intervals are wider than they
first look: the threshold is an estimate too, and it moves when the honest rows are
resampled. That is why the
bootstrap in `analysis/multibudget.py` resamples honest and backdoor rows together for
both monitors rather than holding the threshold fixed.

## Integer scores cannot place a 2% cut

Monitors reply with one digit from 0 to 10. t-03 gives 27 of the 344 honest programs its
top digit, so "flag no more than 6" has no solution on that scale: the choices are flag
27, flag 0, or nothing. Digit scoring therefore reports 0 of 68 caught for t-03. The monitor is fine; the
report is not.

The fix is to average over the digit distribution. Monitors emit logprobs for the digit
token, so `expected = sum(k * P(k))` is continuous and the cut can land inside the pile:
the same adapter, same weights, reports 47 of 68. `eval_monitor.py --expected` records
both fields, and every score file has `score` (the digit) and `expected`.

Probability-weighted scoring is G-Eval's idea (arXiv:2303.16634) applied to a judge that
outputs a grade token. The interesting part is what the choice does to the conclusion: the same weights go from
broken to best of four.

## Partial AUROC, and why the whole-curve number hides the effect

AUROC is the probability an attack scores above an honest program, averaged over the
whole curve. Protocols operate nowhere near the whole curve: they operate at a few
percent false alarms. Two monitors can share an AUROC of 0.896 and differ by 44 backdoors at a 1% budget.

So the table reports AUROC, partial AUROC below a 10% false-alarm rate, and the count
caught at 0.5, 1, 2, 5, 10 and 20%. Partial AUROC is the area under the ROC up to that
rate, divided by the rate, with ties counted half. A monitor with no tail advantage
scores 0.5 there regardless of its overall ranking.

Reporting one budget is not enough for a second reason: t-02 minus t-01 is +0.01
[-0.06, +0.15] at 2% and +0.13 [+0.01, +0.25] at 10%. The same pair of monitors is
indistinguishable at one budget and separated at another, so a single column invites a
claim the data does not support.

## Deferral coverage

The deferral analysis (`training/defer_report.py`) needs T to have answered a problem,
since deferring is only possible where T's answer exists. T answers 142 of the 344
honest problems and 33 of the 68 attacked ones. On that subset, at a 2% budget, t-03
reaches safety 0.58 against 0.42 for base, with usefulness 1.00. It is a sensitivity
analysis and not the headline: both numbers are conditioned on T answering, and the
subset is the easier half of the task.
