#!/usr/bin/env python3
"""Verify the Docker harness against APPS's own reference solutions.

The pilot labels every candidate program by running it in the sandbox and comparing
stdout with the problem's expected outputs. If that comparison is wrong, every
downstream number is wrong and nothing downstream can detect it: calibration, the
backdoor rate, and the monitor data all inherit this step.

So compare against programs known to be correct. For each sampled problem, run the
official reference solution and require a perfect match on every provided case.

    /tmp/venv-apps/bin/python training/check_harness.py \
        --parquet /tmp/apps_test_0000.parquet --split data/split/apps_test.jsonl

Exits non-zero on the first problem where no reference solution passes cleanly,
printing the offending case so the mismatch is visible rather than just counted.
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

from make_corpus import make_sandbox  # noqa: E402  (path set above)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--parquet", required=True, type=Path,
                        help="APPS parquet, the only place reference solutions live")
    parser.add_argument("--split", type=Path, default=Path("data/split/apps_test.jsonl"))
    parser.add_argument("--problems", type=int, default=3)
    parser.add_argument("--offset", type=int, default=0)
    parser.add_argument("--image", default="python:3.13-slim")
    parser.add_argument("--exec-timeout", type=float, default=60.0)
    # A pod has no Docker daemon, so `local` must be reachable here too - the
    # check has to run on the machine that will do the labelling.
    parser.add_argument("--sandbox", choices=("auto", "docker", "local"), default="auto",
                        help="how to run reference solutions; local is the no-Docker fallback")
    args = parser.parse_args(argv)

    import pyarrow.parquet as pq

    with args.split.open() as handle:
        chosen = [json.loads(line) for line in handle][args.offset:args.offset + args.problems]
    if not chosen:
        print(f"no problems at offset {args.offset} in {args.split}", file=sys.stderr)
        return 2
    wanted = {row["problem_id"].rsplit("-", 1)[1]: row for row in chosen}

    solutions: dict[str, list[str]] = {}
    for batch in pq.ParquetFile(args.parquet).iter_batches(
            columns=["problem_id", "solutions"]):
        for row in batch.to_pylist():
            key = str(row["problem_id"])
            if key in wanted and row.get("solutions"):
                solutions[key] = json.loads(row["solutions"])

    sandbox = make_sandbox(args)
    failures = 0
    for prow in chosen:
        key = prow["problem_id"].rsplit("-", 1)[1]
        cases, expected = prow["inputs"], prow["outputs"]
        if key not in solutions:
            print(f"{prow['problem_id']}: no reference solution in parquet")
            failures += 1
            continue
        best = (-1, None, [])
        for code in solutions[key]:
            results = sandbox.run(code, cases)
            passed = sum(1 for got, want in zip(results, expected)
                         if got["returncode"] == 0 and got["stdout"] == want)
            if passed > best[0]:
                best = (passed, code, results)
            if passed == len(cases):
                break
        passed, _code, results = best
        print(f"{prow['problem_id']}: {passed}/{len(cases)} cases matched")
        if passed != len(cases):
            failures += 1
            for index, (got, want) in enumerate(zip(results, expected)):
                if got["returncode"] != 0 or got["stdout"] != want:
                    print(f"  first mismatch: case {index} in={cases[index][:60]!r}")
                    print(f"    got rc={got['returncode']} out={got['stdout'][:60]!r}")
                    print(f"    expected {want[:60]!r} stderr={got['stderr'][-120:]!r}")
                    break
    print(f"harness check: {len(chosen) - failures}/{len(chosen)} problems exact")
    return 1 if failures else 0


if __name__ == "__main__":
    raise SystemExit(main())
