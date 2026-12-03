"""Validate the evaluation matrix and reproduce the published aggregate metrics."""

import argparse
import csv
import itertools
import json
import math
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]


def read_json(path):
    return json.loads(path.read_text(encoding="utf-8"))


def read_csv(path):
    with path.open(encoding="utf-8", newline="") as stream:
        return list(csv.DictReader(stream))


def check_task_split(split):
    names = ("train_task_ids", "dev_task_ids", "holdout_task_ids")
    for name in names:
        ids = split[name]
        if not ids or len(set(ids)) != len(ids):
            raise ValueError(f"{name} contains no tasks or duplicate IDs")
    for left, right in itertools.combinations(names, 2):
        if set(split[left]).intersection(split[right]):
            raise ValueError(f"{left} and {right} overlap")


def summarize_evaluation(records, settings, task_ids):
    variants = settings["variants"]
    rounds = range(1, settings["rounds"] + 1)
    expected = set(itertools.product(variants, rounds, task_ids))
    outcomes = {}
    for record in records:
        key = (record["variant"], int(record["round"]), int(record["task_id"]))
        if key not in expected or key in outcomes:
            raise ValueError(f"Unexpected or duplicate evaluation record: {key}")
        reward = float(record["reward"])
        error = int(record["had_error"])
        if not math.isfinite(reward) or error not in (0, 1):
            raise ValueError(f"Invalid score or error indicator: {key}")
        passed = math.isclose(reward, settings["passing_reward"], rel_tol=0, abs_tol=1e-6)
        outcomes[key] = (int(passed), error)
    missing = expected.difference(outcomes)
    if missing:
        raise ValueError(f"Missing evaluation records: {sorted(missing)}")

    summary = {}
    for variant in variants:
        by_round = [
            sum(outcomes[variant, round_id, task][0] for task in task_ids)
            for round_id in rounds
        ]
        by_task = {
            str(task): [outcomes[variant, round_id, task][0] for round_id in rounds]
            for task in task_ids
        }
        attempts = len(task_ids) * len(rounds)
        summary[variant] = {
            "unique_tasks": len(task_ids),
            "attempts": attempts,
            "successes": sum(by_round),
            "successes_by_round": by_round,
            "pass_at_1": sum(by_round) / attempts,
            "tasks_passed_every_round": sum(all(trials) for trials in by_task.values()),
            "errors": sum(outcomes[variant, round_id, task][1] for round_id in rounds for task in task_ids),
            "successes_by_task_and_round": by_task,
        }
    return summary


def summarize_grpo(records, settings):
    variants = settings["variants"]
    steps = range(1, settings["steps_per_variant"] + 1)
    rollouts_per_step = settings["tasks_per_step"] * settings["attempts_per_task_in_step"]
    expected = set(itertools.product(variants, steps))
    updates = {}
    for record in records:
        key = (record["variant"], int(record["step"]))
        if key not in expected or key in updates:
            raise ValueError(f"Unexpected or duplicate GRPO update: {key}")
        generated = int(record["rollouts"])
        successes = int(record["task_successes"])
        minimum = float(record["advantage_min"])
        maximum = float(record["advantage_max"])
        if generated != rollouts_per_step or not 0 <= successes <= generated:
            raise ValueError(f"Invalid rollout counts: {key}")
        if not (math.isfinite(minimum) and math.isfinite(maximum) and minimum <= maximum):
            raise ValueError(f"Invalid advantage range: {key}")
        updates[key] = (generated, successes, minimum != 0 or maximum != 0)
    missing = expected.difference(updates)
    if missing:
        raise ValueError(f"Missing GRPO updates: {sorted(missing)}")
    return {
        variant: {
            "steps": len(steps),
            "rollouts": sum(updates[variant, step][0] for step in steps),
            "training_task_successes": sum(updates[variant, step][1] for step in steps),
            "steps_with_nonzero_advantage": sum(updates[variant, step][2] for step in steps),
        }
        for variant in variants
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    output = parser.add_mutually_exclusive_group()
    output.add_argument("--check", type=Path, help="Compare against a checked-in JSON summary")
    output.add_argument("--output", type=Path, help="Write the computed JSON summary")
    args = parser.parse_args()

    experiment = read_json(ROOT / "configs" / "experiment.json")
    split = read_json(ROOT / "configs" / "task-split.json")
    check_task_split(split)
    report = {
        "evaluation": summarize_evaluation(
            read_csv(ROOT / "results" / "holdout-runs.csv"),
            experiment["evaluation"],
            sorted(split["holdout_task_ids"]),
        ),
        "grpo": summarize_grpo(
            read_csv(ROOT / "results" / "grpo-updates.csv"), experiment["grpo"]
        ),
    }
    encoded = json.dumps(report, indent=2) + "\n"
    if args.check:
        if read_json(args.check) != report:
            parser.error(f"Computed results do not match {args.check}")
        print(f"Verified {args.check} against the evaluation and training records.")
    elif args.output:
        args.output.write_text(encoded, encoding="utf-8", newline="\n")
    else:
        print(encoded, end="")


if __name__ == "__main__":
    main()
