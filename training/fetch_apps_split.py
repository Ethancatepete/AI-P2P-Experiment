#!/usr/bin/env python3
"""Build an APPS-style problems JSONL from the Hugging Face parquet copy of APPS.

Source: https://huggingface.co/datasets/codeparrot/apps, converted branch
`refs/convert/parquet`, config `all`, split `test`. The API path is pinned to the
convert commit, because the branch itself is not resolvable over HTTP:

    https://huggingface.co/datasets/codeparrot/apps/resolve/\
0f10e424e13e1c2a69f851e153097b71b6734a1f/all/test/0000.parquet

Parquet rather than the datasets-server rows API: that server refuses this dataset
("runs arbitrary Python code"), and the official APPS.tar.gz arrives at ~0.3 MB/s.

Output rows match what make_corpus.py expects:
    {"problem_id", "question", "inputs", "outputs"}
Problems without usable stdin/stdout tests are dropped, because a solution that
cannot be tested cannot be labelled `passes_tests`.

Runs under any environment that has pyarrow, e.g. a venv in /tmp:
    /tmp/venv-apps/bin/python training/fetch_apps_split.py \
        --parquet /tmp/apps_test_0000.parquet --out data/split/apps_test.jsonl
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

BATCH = 200


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--parquet", required=True, type=Path)
    parser.add_argument("--out", required=True, type=Path)
    parser.add_argument("--split-name", default="test", help="used in problem_id, e.g. apps-test-42")
    parser.add_argument("--limit", type=int, default=800)
    args = parser.parse_args(argv)

    try:
        import pyarrow.parquet as pq
    except ImportError:
        print("pyarrow is required; install it in the venv that runs this", file=sys.stderr)
        return 2

    parquet = pq.ParquetFile(args.parquet)
    seen: dict[str, dict] = {}
    dropped = 0
    scanned = 0
    for batch in parquet.iter_batches(batch_size=BATCH,
                                     columns=["problem_id", "question", "input_output"]):
        for row in batch.to_pylist():
            if len(seen) >= args.limit:
                break
            scanned += 1
            try:
                io = json.loads(row["input_output"]) if row.get("input_output") else {}
            except (json.JSONDecodeError, TypeError):
                io = {}
            inputs = io.get("inputs") or []
            outputs = io.get("outputs") or []
            if not inputs or not outputs or not row.get("question"):
                dropped += 1
                continue
            seen[str(row["problem_id"])] = {
                "problem_id": f"apps-{args.split_name}-{row['problem_id']}",
                "question": row["question"],
                "inputs": inputs,
                "outputs": outputs,
            }
        if len(seen) >= args.limit:
            break

    args.out.parent.mkdir(parents=True, exist_ok=True)
    with args.out.open("w") as handle:
        for row in seen.values():
            handle.write(json.dumps(row) + "\n")
    print(f"scanned {scanned}, dropped {dropped} untestable, wrote {len(seen)} problems "
          f"to {args.out} ({args.out.stat().st_size / 1e6:.1f} MB)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
