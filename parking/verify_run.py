"""Recheck guided CARLA outcomes and visual cadence from local CSV traces."""

import argparse
import json
import math
from pathlib import Path

from .artifacts import write_json
from .core import GOAL, wrap
from .report import guided_summary, is_true, read_rows
from .scenarios import challenge


def verify_episode(row, trace, interval):
    """Replay the scoring conditions independently of the episode summary."""
    seed = int(row["seed"])
    if not trace or len(trace) != int(row["steps"]) or len(trace) > 230:
        raise ValueError(f"Invalid trace length for seed {seed}")
    settled = calls = remaining = brake_ticks = 0
    for tick, step in enumerate(trace, 1):
        if (int(step["seed"]) != seed or int(step["step"]) != tick
                or step["policy"] != "guided_sac"):
            raise ValueError(f"Unexpected trace entry at seed {seed}, tick {tick}")
        speed = abs(float(step["measured_mps"]))
        heading = abs(wrap(float(step["yaw_after"]) - GOAL[2]))
        if not math.isfinite(speed) or not math.isfinite(heading):
            raise ValueError(f"Invalid pose or speed at seed {seed}, tick {tick}")
        inside = is_true(step["inside_bay"])
        contact = is_true(step["contact"])
        settled = settled + 1 if inside and speed < .055 and heading <= math.radians(8) else 0
        if int(step["settled_steps"]) != settled or (tick < len(trace) and (contact or settled >= 6)):
            raise ValueError(f"Invalid settling or terminal tick at seed {seed}, tick {tick}")
        if is_true(step["parking_stop"]):
            if float(step["applied_speed"]) != 0:
                raise ValueError(f"Nonzero command during parking stop at seed {seed}, tick {tick}")
            brake_ticks += 1
        else:
            brake_ticks = 0
        if remaining == 0:
            calls += 1
            remaining = interval
        remaining -= 1
        if is_true(step["safety_brake"]) or is_true(step["safety_slowdown"]):
            remaining = 0

    success = settled >= 6 and not contact
    timeout = len(trace) == 230 and not (success or contact)
    if not (success or timeout or contact):
        raise ValueError(f"Premature termination for seed {seed}")
    expected = dict(success=success, collision=contact, timeout=timeout,
                    parking_stop=brake_ticks > 0, inside_bay=inside)
    counts = dict(visual_calls=calls, settled_steps=settled)
    for field, key in (("safety_brakes", "safety_brake"), ("safety_slowdowns", "safety_slowdown"),
                       ("precision_steps", "precision_stop")):
        counts[field] = sum(is_true(s[key]) for s in trace)
    for field, value in {**expected, **counts}.items():
        actual = is_true(row[field]) if field in expected else int(row[field])
        if actual != value:
            raise ValueError(f"Inconsistent {field} for seed {seed}")
    if not math.isclose(float(row["heading_deg"]), math.degrees(heading), abs_tol=1e-6):
        raise ValueError(f"Inconsistent final heading for seed {seed}")
    return brake_ticks >= 6, speed


def verify_run(folder):
    folder = Path(folder)
    metadata = json.loads((folder / "evaluation_metadata.json").read_text(encoding="utf8"))
    args, server = metadata["arguments"], metadata["policy_server"]
    interval = args["replan_every"]
    if (args["backend"] != "carla" or args["no_collision_guard"] or not 1 <= interval <= 10
            or server["controller"] != "guided-sac" or interval != server["replan_every"]):
        raise ValueError("Expected a guided CARLA run with the collision guard and a known cadence")
    rows = read_rows(folder / "evaluation.csv")
    seeds = range(args["seed"], args["seed"] + args["episodes"])
    if [int(row["seed"]) for row in rows] != list(seeds):
        raise ValueError("Evaluation seeds do not match the requested range")
    traces = {seed: [] for seed in seeds}
    for step in read_rows(folder / "episode_traces.csv"):
        seed = int(step["seed"])
        if seed not in traces:
            raise ValueError(f"Unexpected seed {seed} in traces")
        traces[seed].append(step)

    summary = guided_summary(rows)
    held, speeds = 0, []
    for row in rows:
        seed = int(row["seed"])
        case = challenge(seed) if args["challenge"] else None
        if (row["policy"] != "guided_sac" or row["profile"] != (case.name if case else "standard")
                or (case and int(row["side"]) != case.side)):
            raise ValueError(f"Unexpected controller or scenario for seed {seed}")
        stopped, speed = verify_episode(row, traces[seed], interval)
        held += int(stopped)
        speeds.append(speed)
    summary.update(seed_first=seeds.start, seed_last=seeds.stop - 1, brake_held_last_six_ticks=held,
                   max_terminal_speed_mps=round(max(speeds), 7))
    if args["challenge"]:
        summary["profiles"] = {
            profile: guided_summary([r for r in rows if r["profile"] == profile])
            for profile in dict.fromkeys(r["profile"] for r in rows)
        }
    return summary


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run", type=Path, required=True)
    args = parser.parse_args()
    result = verify_run(args.run)
    write_json(args.run / "report" / "verified.json", result)
    print(json.dumps(result, indent=2))
