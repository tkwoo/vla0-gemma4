#!/usr/bin/env python3
import argparse
import json
from collections import defaultdict
from pathlib import Path


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("eval_root", type=Path)
    parser.add_argument("--min-total", type=int, default=0)
    parser.add_argument("--json-out", type=Path, default=None)
    args = parser.parse_args()

    rows = defaultdict(lambda: {"success": 0, "failure": 0})
    paths = list(sorted(args.eval_root.rglob("*.mp4")))
    if not paths:
        paths = [
            path
            for path in sorted(args.eval_root.rglob("run*.json"))
            if "__success__" in path.name or "__failure__" in path.name
        ]

    for path in paths:
        name = path.name
        if "__success__" in name:
            rows[str(path.parent.relative_to(args.eval_root))]["success"] += 1
        elif "__failure__" in name:
            rows[str(path.parent.relative_to(args.eval_root))]["failure"] += 1

    success = sum(row["success"] for row in rows.values())
    failure = sum(row["failure"] for row in rows.values())
    total = success + failure
    rate = success / total if total else 0.0

    summary = {
        "success": success,
        "failure": failure,
        "total": total,
        "rate": rate,
        "tasks": [],
    }
    print(
        f"TOTAL success={success} failure={failure} total={total} rate={rate * 100:.2f}%"
    )
    for task, row in sorted(rows.items()):
        task_total = row["success"] + row["failure"]
        task_rate = row["success"] / task_total if task_total else 0.0
        summary["tasks"].append(
            {
                "task": task,
                "success": row["success"],
                "failure": row["failure"],
                "total": task_total,
                "rate": task_rate,
            }
        )
        print(
            f"{task} success={row['success']} failure={row['failure']} "
            f"total={task_total} rate={task_rate * 100:.2f}%"
        )

    if args.json_out is not None:
        args.json_out.parent.mkdir(parents=True, exist_ok=True)
        with args.json_out.open("w") as f:
            json.dump(summary, f, indent=2)

    if total < args.min_total:
        raise SystemExit(
            f"Eval has only {total} recorded episodes; expected at least {args.min_total}."
        )


if __name__ == "__main__":
    main()
