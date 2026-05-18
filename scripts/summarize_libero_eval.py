#!/usr/bin/env python3
import argparse
import json
from pathlib import Path


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("eval_root", type=Path)
    parser.add_argument(
        "--min-total",
        type=int,
        default=0,
        help="Exit with failure if fewer episodes are recorded.",
    )
    args = parser.parse_args()

    success = 0
    failure = 0
    rows = []
    for result_path in sorted(args.eval_root.rglob("results.json")):
        with result_path.open() as f:
            data = json.load(f)
        task_success = int(data.get("success", 0))
        task_failure = int(data.get("failure", 0))
        success += task_success
        failure += task_failure
        rows.append(
            (
                str(result_path.parent.relative_to(args.eval_root)),
                task_success,
                task_failure,
            )
        )

    total = success + failure
    rate = (success / total * 100.0) if total else 0.0
    print(f"TOTAL success={success} failure={failure} total={total} rate={rate:.2f}%")
    for task, task_success, task_failure in rows:
        task_total = task_success + task_failure
        task_rate = (task_success / task_total * 100.0) if task_total else 0.0
        print(
            f"{task} success={task_success} failure={task_failure} "
            f"total={task_total} rate={task_rate:.2f}%"
        )

    if total < args.min_total:
        raise SystemExit(
            f"Eval has only {total} recorded episodes; expected at least {args.min_total}."
        )


if __name__ == "__main__":
    main()
