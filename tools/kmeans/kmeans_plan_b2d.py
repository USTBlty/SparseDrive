import argparse
import importlib
import os

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from mmcv import Config
from mmdet.datasets import build_dataset
from sklearn.cluster import KMeans
from tqdm import tqdm


def import_plugin(cfg):
    if not getattr(cfg, "plugin", False):
        return
    if not hasattr(cfg, "plugin_dir"):
        return
    module_dir = os.path.dirname(cfg.plugin_dir)
    module_path = module_dir.replace("/", ".").replace("\\", ".")
    print(module_path)
    importlib.import_module(module_path)


def iter_ann_infos(dataset):
    if hasattr(dataset, "get_ann_info"):
        for idx in range(len(dataset)):
            yield dataset.get_ann_info(idx)
        return

    if hasattr(dataset, "datasets"):
        for sub_dataset in dataset.datasets:
            yield from iter_ann_infos(sub_dataset)
        return

    if hasattr(dataset, "dataset"):
        yield from iter_ann_infos(dataset.dataset)
        return

    raise TypeError(f"Unsupported dataset wrapper: {type(dataset)}")


def pad_or_cluster(trajs, num_clusters, fut_ts, random_state, n_init):
    if len(trajs) == 0:
        return np.zeros((num_clusters, fut_ts, 2), dtype=np.float32)

    trajs = np.concatenate(trajs, axis=0).reshape(-1, fut_ts * 2)
    if trajs.shape[0] < num_clusters:
        cluster = np.zeros((num_clusters, fut_ts, 2), dtype=np.float32)
        cluster[: trajs.shape[0]] = trajs.reshape(-1, fut_ts, 2)
        if trajs.shape[0] > 0:
            cluster[trajs.shape[0] :] = trajs[-1].reshape(1, fut_ts, 2)
        return cluster

    cluster = KMeans(
        n_clusters=num_clusters,
        random_state=random_state,
        n_init=n_init,
    ).fit(trajs).cluster_centers_
    return cluster.reshape(-1, fut_ts, 2).astype(np.float32)


def main():
    parser = argparse.ArgumentParser(
        description="Generate SparseDrive-style B2D planning anchors from B2D3DDataset."
    )
    parser.add_argument("--config", default="projects/configs/sparsedrive_stage2.py")
    parser.add_argument("--split", default="train", choices=["train", "val", "test"])
    parser.add_argument("--clusters", type=int, default=6)
    parser.add_argument("--num-cmd", type=int, default=None)
    parser.add_argument("--out", default=None)
    parser.add_argument(
        "--allow-partial",
        action="store_true",
        help="Use samples with incomplete future masks instead of matching original full-future filtering.",
    )
    parser.add_argument("--random-state", type=int, default=0)
    parser.add_argument("--n-init", type=int, default=10)
    args = parser.parse_args()

    cfg = Config.fromfile(args.config)
    import_plugin(cfg)

    dataset_cfg = cfg.data[args.split]
    dataset = build_dataset(dataset_cfg)

    navi_trajs = None
    fut_ts = None
    cmd_counts = None
    valid_count = 0

    for ann_info in tqdm(iter_ann_infos(dataset), total=len(dataset)):
        plan_traj = ann_info["gt_ego_fut_trajs"]
        plan_mask = ann_info["gt_ego_fut_masks"]
        cmd_one_hot = ann_info["gt_ego_fut_cmd"].astype(np.int32)

        if fut_ts is None:
            fut_ts = int(plan_traj.shape[-2])
            num_cmd = args.num_cmd or int(cmd_one_hot.shape[-1])
            navi_trajs = [[] for _ in range(num_cmd)]
            cmd_counts = np.zeros(num_cmd, dtype=np.int64)

        if not args.allow_partial and int(plan_mask.sum()) != fut_ts:
            continue

        cmd = int(cmd_one_hot.argmax(axis=-1))
        if cmd < 0 or cmd >= len(navi_trajs):
            continue

        plan_traj = plan_traj.cumsum(axis=-2)
        navi_trajs[cmd].append(plan_traj[None])
        cmd_counts[cmd] += 1
        valid_count += 1

    if fut_ts is None:
        raise RuntimeError("No valid planning samples were found.")

    os.makedirs("data/kmeans", exist_ok=True)
    os.makedirs("vis/kmeans", exist_ok=True)

    clusters = []
    for cmd, trajs in enumerate(navi_trajs):
        print(f"cmd {cmd}: {len(trajs)} samples")
        clusters.append(
            pad_or_cluster(
                trajs,
                args.clusters,
                fut_ts,
                args.random_state,
                args.n_init,
            )
        )

    clusters = np.stack(clusters, axis=0)
    out_path = args.out or f"data/kmeans/kmeans_plan_{args.clusters}.npy"
    np.save(out_path, clusters)

    for cmd, cluster in enumerate(clusters):
        for mode in range(cluster.shape[0]):
            plt.plot(cluster[mode, :, 0], cluster[mode, :, 1], linewidth=0.8)
        plt.title(f"cmd {cmd}")
        plt.axis("equal")
        plt.savefig(
            f"vis/kmeans/plan_b2d_cmd{cmd}_{args.clusters}",
            bbox_inches="tight",
        )
        plt.close()

    print(f"valid samples: {valid_count}")
    print(f"command counts: {cmd_counts.tolist()}")
    print(f"saved {out_path}, shape={clusters.shape}")


if __name__ == "__main__":
    main()
