"""Plan or run a frozen batch-8 policy, or run the recorded paired evaluation."""
import argparse
import fcntl
import json
import os
from pathlib import Path
import signal
from types import SimpleNamespace

import torch

from wheelleg_warp.research.robomaster_2026_official import run_navigation as nav
from wheelleg_warp.research.robomaster_2026_official.compare_final_policies import compare_final
from wheelleg_warp.research.robomaster_2026_official.freeze_navigation_policy import load_navigation_policy
from wheelleg_warp.research.robomaster_2026_official.policy_sampling import weights_hash
from wheelleg_warp.research.robomaster_2026_official.train_official_ppo import write_status

ROOT = Path(__file__).resolve().parents[1]
CONFIG = ROOT / "config/batch8/protocol.json"


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("mode", choices=["plan", "navigate", "compare"])
    parser.add_argument("--case", type=int, choices=range(1, 6), default=3)
    parser.add_argument("--start", type=float, nargs=2)
    parser.add_argument("--goal", type=float, nargs=2)
    parser.add_argument("--output", type=Path)
    parser.add_argument("--cuda", action="store_true", help="Use Warp CUDA ray tracing; physics remains on CPU")
    args = parser.parse_args()
    if (args.start is None) != (args.goal is None) or (args.start is not None and args.mode == "compare"):
        parser.error("--start and --goal must be supplied together for plan or navigate")
    if args.mode != "plan" and args.output is None:
        parser.error("Supply --output for a new run directory")
    protocol = json.loads(CONFIG.read_text())
    spec = protocol["final_comparison"]
    key = spec["routes"][args.case - 1]
    case = spec["goal_cases"][key] if args.start is None else dict(spawn_cad_xy=args.start, goal_cad_xy=args.goal)
    if not (nav.ROOT / "pruned_map_preview/scene.mjb").is_file():
        parser.exit(2, "Run tools/import_field.py before using the official field.\n")
    if args.mode == "plan":
        tasks = {t["id"]: t for t in json.loads((nav.ROOT / "NAVIGATION_TASKS.json").read_text())["tasks"]}
        print(json.dumps(nav.plan_to_goal(nav.ROOT, tasks, case["spawn_cad_xy"], case["goal_cad_xy"]), indent=2))
        return

    trained = load_navigation_policy(ROOT / "models/batch8_trained.pt")
    if weights_hash(trained.actor) != protocol["trained_policy_sha256"]:
        raise ValueError("Batch-8 trained policy hash mismatch")
    initial_path = ROOT / protocol["start_checkpoint"]
    if args.mode == "compare":
        initial = torch.load(initial_path, weights_only=True, map_location="cpu")
        if weights_hash(load_navigation_policy(initial_path).actor) != protocol["initial_policy_sha256"]:
            raise ValueError("Batch-8 initial policy hash mismatch")
    os.environ["WHEELLEG_COLLISION_MAP"] = protocol["comparison_collision_map"]
    lock = ROOT / "work/mission_20261111/mission_execution.lock"
    lock.parent.mkdir(parents=True, exist_ok=True)
    with lock.open("a") as handle:
        fcntl.flock(handle, fcntl.LOCK_EX | fcntl.LOCK_NB)
        out = args.output.resolve()
        out.mkdir(parents=True, exist_ok=False)
        stopped = False
        def stop(*_):
            nonlocal stopped
            stopped = True
        for sig in (signal.SIGINT, signal.SIGTERM):
            signal.signal(sig, stop)
        def interrupted():
            return stopped or (out / "STOP").exists()
        progress = dict(pid=os.getpid(), evaluation=True, budget=15 if args.mode == "compare" else 1,
                        episode=0, successes=0, updates=0)
        def status(phase, **fields):
            if phase == "comparing":
                progress["episode"] += 1
            progress.update(fields, phase=phase)
            write_status(out / "status.json", progress)
        collector = protocol["collector_config"]
        try:
            if args.mode == "compare":
                complete = compare_final(out, protocol, collector, trained, initial,
                                         cuda=args.cuda, status=status, interrupted=interrupted)
                if complete:
                    records = json.loads((out / "final_comparison/summary.json").read_text())["results"]
                    progress["successes"] = sum(row["success"] for row in records)
            else:
                status("collecting", episode=1, active_path="navigation", goal_cad_xy=case["goal_cad_xy"])
                options = dict(collector, **case)
                options.update(task=nav.GOAL_NAV, run_id="navigation", sample_policy=True, policy_led=True,
                               route_choice=True, live=True, cuda_lidar=args.cuda,
                               wave_v23_heading_hold=True, wave_friction=1.1)
                result = nav.execute_route(SimpleNamespace(**options), out=out / "navigation",
                                           session=trained, interrupted=interrupted)
                if result.get("software_exception"):
                    raise RuntimeError("Simulation error; inspect navigation/report.json")
                progress["successes"] = int(result["task_completed"])
                complete = result["stop_reason"] != "user_stop"
            status("complete" if complete else "stopped")
        except Exception:
            status("error")
            raise


if __name__ == "__main__":
    main()
