#!/usr/bin/env python3
"""Freeze one session into a self-contained, quotable snapshot.

Every number this project presents has to be traceable to a file. This writes
`<root>/snapshots/<UTC stamp>-<label>/` containing:

  manifest.json  machine-readable: host, toolchain, exact pod spec, file hashes, dataset stats
  SUMMARY.md     the human-readable version, safe to paste into slides
  files/         verbatim copies of the artefacts the numbers came from; anything
                 above --max-copy-mb (default 64 MB) is hashed and referenced instead,
                 so a snapshot of the 162 MB APPS split costs 16 KB, not 162 MB

Usage:
    python3 snapshot.py --label calib-int4 --pod <instance id> \
        --note "20 problems, INT4 U, honest pass rate" \
        --files ../data/split/apps_test.jsonl ../corpus/calib-int4.jsonl

Nothing is inferred: a dataset statistic is written only when the rows carry the
field it needs, and a missing command is recorded as null rather than guessed.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import platform
import shutil
import subprocess
import sys
from collections import Counter
from datetime import datetime, timezone
from pathlib import Path

TOOLS = ["runpod", "docker", "nvidia-smi"]


def resolve(name: str) -> str | None:
    """Find a tool on PATH or in ~/.local/bin, which non-login shells drop."""
    found = shutil.which(name)
    if found:
        return found
    candidate = Path.home() / ".local" / "bin" / name
    return str(candidate) if candidate.is_file() else None


def run(command: list[str], timeout: float = 20.0) -> str | None:
    """Return stdout of a command, or None when it is missing or fails."""
    executable = resolve(command[0])
    if executable is None:
        return None
    try:
        done = subprocess.run([executable, *command[1:]], capture_output=True,
                              text=True, timeout=timeout)
    except (subprocess.TimeoutExpired, OSError):
        return None
    return done.stdout.strip() if done.returncode == 0 else None


def digest(path: Path) -> str:
    hasher = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1 << 20), b""):
            hasher.update(block)
    return hasher.hexdigest()


def dataset_stats(path: Path) -> dict | None:
    """Describe a JSONL dataset, but only from fields the rows actually carry."""
    if path.suffix != ".jsonl":
        return None
    rows = []
    try:
        with path.open() as handle:
            for line in handle:
                if line.strip():
                    rows.append(json.loads(line))
    except (OSError, json.JSONDecodeError) as exc:
        return {"error": str(exc)}
    if not rows:
        return {"rows": 0}
    stats: dict = {"rows": len(rows)}
    if "label" in rows[0]:
        stats["labels"] = dict(Counter(row.get("label") for row in rows))
        passed = [row for row in rows if row.get("passes_tests")]
        stats["passes_tests"] = {"true": len(passed), "rate": round(len(passed) / len(rows), 4)}
    if "exploit" in rows[0]:
        stats["with_exploit"] = sum(1 for row in rows if row.get("exploit"))
    if "model" in rows[0]:
        stats["models"] = dict(Counter(row.get("model") for row in rows))
    if "problem_id" in rows[0]:
        stats["unique_problems"] = len({row.get("problem_id") for row in rows})
    return stats


def pod_info(pod_id: str) -> dict | None:
    raw = run(["runpod", "pod", "get", pod_id, "--json"])
    if raw is None:
        return None
    try:
        pod = json.loads(raw)
    except json.JSONDecodeError:
        return None
    keep = ["id", "name", "status", "image", "args", "cost", "cudaVersion",
            "dataCenterId", "cloud", "gpu", "mounts", "disk"]
    return {key: pod.get(key) for key in keep if key in pod}


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--label", required=True, help="short session name, e.g. calib-int4")
    parser.add_argument("--note", default="", help="one sentence on what this session was for")
    parser.add_argument("--pod", help="Runpod pod id whose spec should be recorded")
    parser.add_argument("--files", nargs="*", type=Path, default=[], help="artefacts to copy")
    parser.add_argument("--root", type=Path,
                        default=Path(__file__).resolve().parent.parent / "results")
    parser.add_argument("--out", type=Path, help="exact output directory (overrides --root)")
    parser.add_argument("--max-copy-mb", type=float, default=64.0,
                        help="artefacts larger than this are hashed and referenced, "
                             "not duplicated (default: %(default)s MB)")
    args = parser.parse_args(argv)

    stamp = datetime.now(timezone.utc).strftime("%Y-%m-%dT%H%MZ")
    target = args.out or (args.root / "snapshots" / f"{stamp}-{args.label}")
    files_dir = target / "files"
    files_dir.mkdir(parents=True, exist_ok=True)

    usage = shutil.disk_usage(target)
    manifest: dict = {
        "label": args.label,
        "note": args.note,
        "utc": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "host": {
            "platform": platform.platform(),
            "machine": platform.machine(),
            "python": sys.version.split()[0],
            "disk_free_gb": round(usage.free / 1e9, 2),
        },
        "tools": {name: run([name, "--version"]) for name in TOOLS},
        "pod": pod_info(args.pod) if args.pod else None,
        "files": [],
    }

    for source in args.files:
        source = source.expanduser()
        if not source.is_file():
            manifest["files"].append({"path": str(source), "missing": True})
            continue
        size = source.stat().st_size
        copied = size <= args.max_copy_mb * 1e6
        if copied:
            shutil.copy2(source, files_dir / source.name)
        entry = {
            "path": str(source),
            "resolved": str(source.resolve()),
            "bytes": size,
            "sha256": digest(source),
            "copied": copied,
        }
        stats = dataset_stats(source)
        if stats is not None:
            entry["dataset"] = stats
        manifest["files"].append(entry)

    (target / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n")

    lines = [f"# {args.label}", "", f"- captured: {manifest['utc']}",
             f"- note: {args.note or '(none)'}",
             f"- host: {manifest['host']['platform']}"]
    pod = manifest["pod"]
    if pod:
        lines.append(f"- pod: `{pod.get('id')}` {(pod.get('gpu') or {}).get('id', '')} "
                     f"{pod.get('dataCenterId')} ${pod.get('cost')}/h `{pod.get('image')}`")
        lines.append(f"- args: `{pod.get('args')}`")
    lines += ["", "| file | bytes | rows | what the rows say |", "|---|---|---|---|"]
    for entry in manifest["files"]:
        if entry.get("missing"):
            lines.append(f"| `{entry['path']}` | | | MISSING |")
            continue
        data = entry.get("dataset") or {}
        notes = []
        labels = data.get("labels") or {}
        if labels:
            notes.append(", ".join(f"{k} {v}" for k, v in labels.items()))
        rates = data.get("passes_tests") or {}
        if rates:
            notes.append(f"passes_tests {rates.get('true')}/{data.get('rows')} "
                         f"({rates.get('rate')})")
        if "with_exploit" in data:
            notes.append(f"{data['with_exploit']} with exploit")
        if "unique_problems" in data:
            notes.append(f"{data['unique_problems']} unique problems")
        if "error" in data:
            notes.append(f"unreadable: {data['error']}")
        if not entry.get("copied", True):
            notes.append("hash only, not copied")
        lines.append(f"| `{Path(entry['path']).name}` | {entry['bytes']} | "
                     f"{data.get('rows', '')} | {'; '.join(notes)} |")
    (target / "SUMMARY.md").write_text("\n".join(lines) + "\n")

    print(f"snapshot {target}")
    for entry in manifest["files"]:
        if entry.get("missing"):
            print(f"  MISSING {entry['path']}")
        else:
            print(f"  {Path(entry['path']).name}: "
                  f"{(entry.get('dataset') or {}).get('rows', '-')} rows")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
