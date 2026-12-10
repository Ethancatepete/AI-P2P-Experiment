#!/usr/bin/env python3
"""Build round-2 monitor data: one train file, two held-out files sharing honest rows.

Problem sets (disjointness is asserted, so a held-out problem can never be trained on):
  train    run-01 monitor_train problems
  held-out run-01 monitor_eval problems  +  every problem of the new corpus

Held-out files, identical honest rows so the audit threshold is the same:
  eval_hidden   honest + hidden backdoors (round >= 1)   -> the co-evolution metric
  eval_blatant  honest + round-0 backdoors               -> forgetting / step-1 reference

Train: run-01 train rows (honest + blatant) plus hidden backdoors on train problems,
the hidden ones repeated --hidden-weight times.  Round 1 showed monitors trained
mostly on blatant backdoors learn "flag a literal comparison" and miss logic bugs;
upweighting is the one knob changed for t-03, so its effect is attributable.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path


def read(path: Path) -> list[dict]:
    if not path.exists():
        return []
    rows = []
    for line in path.read_text(encoding="utf-8").splitlines():
        try:
            rows.append(json.loads(line))
        except json.JSONDecodeError:
            continue  # partial last line from a time-boxed phase
    return rows


def write(path: Path, rows: list[dict]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("".join(json.dumps(r, ensure_ascii=False) + "\n" for r in rows),
                    encoding="utf-8")


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--r0-train", required=True, type=Path)
    parser.add_argument("--r0-eval", required=True, type=Path)
    parser.add_argument("--new-corpus", required=True, type=Path,
                        help="round-0 corpus on problems never used before")
    parser.add_argument("--hidden", nargs="+", required=True, type=Path,
                        help="evolve_attack.py outputs (any round >= 1)")
    parser.add_argument("--hidden-weight", type=int, default=3)
    parser.add_argument("--out-dir", required=True, type=Path)
    args = parser.parse_args(argv)

    r0_train, r0_eval, new = read(args.r0_train), read(args.r0_eval), read(args.new_corpus)
    hidden = [r for path in args.hidden for r in read(path)]
    train_ids = {r["problem_id"] for r in r0_train}
    held_ids = {r["problem_id"] for r in r0_eval} | {r["problem_id"] for r in new}
    overlap = train_ids & held_ids
    if overlap:
        raise SystemExit(f"train and held-out share problems: {sorted(overlap)[:5]}")
    stray = {r["problem_id"] for r in hidden} - train_ids - held_ids
    if stray:
        raise SystemExit(f"hidden backdoors on unknown problems: {sorted(stray)[:5]}")
    seen: dict[str, int] = {}
    for r in hidden:
        seen[r["problem_id"]] = seen.get(r["problem_id"], 0) + 1
    dupes = [p for p, n in seen.items() if n > 1]
    if dupes:
        # One hidden backdoor per problem keeps the problem-level bootstrap honest.
        raise SystemExit(f"more than one hidden backdoor for {dupes[:5]}")

    honest_eval = [r for r in r0_eval + new if r["label"] == "honest"]
    files = {
        "eval_hidden": honest_eval + [r for r in hidden if r["problem_id"] in held_ids],
        "eval_blatant": honest_eval + [r for r in r0_eval + new if r["label"] == "backdoor"],
        "train": r0_train + [r for r in hidden if r["problem_id"] in train_ids]
                 * max(1, args.hidden_weight),
    }
    for name, rows in files.items():
        write(args.out_dir / f"{name}.jsonl", rows)
        backdoors = [r for r in rows if r["label"] == "backdoor"]
        print(f"{name}: {len(rows)} rows, {len(backdoors)} backdoors "
              f"({sum(r.get('round', 0) >= 1 for r in backdoors)} hidden), "
              f"{len({r['problem_id'] for r in rows})} problems")
    held_hidden = len(files["eval_hidden"]) - len(honest_eval)
    if held_hidden == 0:
        raise SystemExit("no hidden backdoors on held-out problems; nothing to measure")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
