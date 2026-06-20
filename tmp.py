import pickle, numpy as np
from pathlib import Path

for name in ["0002.pkl", "0005.pkl", "0010.pkl", "0015.pkl"]:
    with open(Path("close_loop_log/save/sparsedrive_debug/meta") / name, "rb") as f:
        m = pickle.load(f)

    cmd = int(m["command"])
    planning = np.asarray(m["planning"])
    score = np.asarray(m["planning_score"])
    print("\n", name, "cmd", cmd)

    for i, traj in enumerate(planning[cmd]):
        last = np.linalg.norm(traj[-1])
        x_min, x_max = traj[:, 0].min(), traj[:, 0].max()
        y_last = traj[-1, 1]
        print(
            f"mode {i}: score={score[cmd, i]:.3f}, "
            f"last={last:.2f}, y_last={y_last:.2f}, "
            f"x_range=({x_min:.2f},{x_max:.2f})"
        )
PY