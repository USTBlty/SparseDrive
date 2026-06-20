import argparse
import pickle
from pathlib import Path

import numpy as np


def trajectory_stats(traj):
    traj = np.asarray(traj, dtype=np.float64)
    if traj.ndim != 2 or traj.shape[-1] != 2:
        return np.nan, np.nan, np.nan
    step = np.linalg.norm(np.diff(traj, axis=0), axis=1)
    return float(np.linalg.norm(traj[-1])), float(step.mean()), float(step.max())


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("meta_dir", type=Path)
    parser.add_argument("--moving-thresh", type=float, default=0.5)
    args = parser.parse_args()

    files = sorted(args.meta_dir.glob("*.pkl"))
    if not files:
        raise FileNotFoundError(f"No pkl files found in {args.meta_dir}")

    stopped_all = 0
    stopped_choice_but_has_moving = 0
    missing_planning = 0

    header = [
        "file",
        "cmd",
        "speed",
        "desired",
        "brake",
        "chosen",
        "chosen_score",
        "chosen_last",
        "best_moving",
        "best_moving_score",
        "best_moving_last",
        "final_diff",
    ]
    print("\t".join(header))

    for path in files:
        with path.open("rb") as f:
            meta = pickle.load(f)

        cmd = int(meta.get("command", 0))
        final_plan = np.asarray(meta.get("plan", []), dtype=np.float64)
        planning = meta.get("planning")
        planning_score = meta.get("planning_score")

        if planning is None or planning_score is None:
            missing_planning += 1
            print(
                "\t".join(
                    [
                        path.name,
                        str(cmd),
                        f"{float(meta.get('speed', np.nan)):.3f}",
                        f"{float(meta.get('desired_speed', np.nan)):.3f}",
                        str(int(bool(meta.get("brake", False)))),
                        "NA",
                        "NA",
                        "NA",
                        "NA",
                        "NA",
                        "NA",
                        "NA",
                    ]
                )
            )
            continue

        planning = np.asarray(planning, dtype=np.float64)
        planning_score = np.asarray(planning_score, dtype=np.float64)
        cmd_plan = planning[cmd]
        cmd_score = planning_score[cmd]

        chosen = int(np.argmax(cmd_score))
        chosen_last, _, _ = trajectory_stats(cmd_plan[chosen])
        final_diff = float(np.linalg.norm(final_plan - cmd_plan[chosen]))

        mode_stats = []
        for mode_idx, traj in enumerate(cmd_plan):
            last_norm, step_mean, step_max = trajectory_stats(traj)
            mode_stats.append((mode_idx, float(cmd_score[mode_idx]), last_norm, step_mean, step_max))

        moving_modes = [item for item in mode_stats if item[2] >= args.moving_thresh]
        if moving_modes:
            best_moving = max(moving_modes, key=lambda item: item[1])
        else:
            best_moving = None
            stopped_all += 1

        if chosen_last < args.moving_thresh and best_moving is not None:
            stopped_choice_but_has_moving += 1

        print(
            "\t".join(
                [
                    path.name,
                    str(cmd),
                    f"{float(meta.get('speed', np.nan)):.3f}",
                    f"{float(meta.get('desired_speed', np.nan)):.3f}",
                    str(int(bool(meta.get("brake", False)))),
                    str(chosen),
                    f"{float(cmd_score[chosen]):.3f}",
                    f"{chosen_last:.3f}",
                    str(best_moving[0]) if best_moving is not None else "NA",
                    f"{best_moving[1]:.3f}" if best_moving is not None else "NA",
                    f"{best_moving[2]:.3f}" if best_moving is not None else "NA",
                    f"{final_diff:.6f}",
                ]
            )
        )

    print()
    print(f"frames: {len(files)}")
    print(f"missing planning/planning_score: {missing_planning}")
    print(f"all modes stopped: {stopped_all}")
    print(f"chosen stopped but moving mode exists: {stopped_choice_but_has_moving}")


if __name__ == "__main__":
    main()
