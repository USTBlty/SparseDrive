import json

from tqdm import tqdm
import torch
import torch.nn as nn
import numpy as np
from shapely.geometry import Polygon

from mmcv.utils import print_log
from mmdet.datasets import build_dataset, build_dataloader

from projects.mmdet3d_plugin.datasets.utils import box3d_to_corners


def check_collision(ego_box, boxes):
    '''
        ego_box: tensor with shape [7], [x, y, z, w, l, h, yaw]
        boxes: tensor with shape [N, 7]
    '''
    if  boxes.shape[0] == 0:
        return False

    # follow uniad, add a 0.5m offset
    ego_box[0] += 0.5 * torch.cos(ego_box[6])
    ego_box[1] += 0.5 * torch.sin(ego_box[6])
    ego_corners_box = box3d_to_corners(ego_box.unsqueeze(0))[0, [0, 3, 7, 4], :2]
    corners_box = box3d_to_corners(boxes)[:, [0, 3, 7, 4], :2]
    ego_poly = Polygon([(point[0], point[1]) for point in ego_corners_box])
    for i in range(len(corners_box)):
        box_poly =  Polygon([(point[0], point[1]) for point in corners_box[i]])
        collision = ego_poly.intersects(box_poly)
        if collision:
            return True

    return False

def get_yaw(traj):
    start = traj[0]
    end = traj[-1]
    dist = torch.linalg.norm(end - start, dim=-1)
    if dist < 0.5:
        return traj.new_ones(traj.shape[0]) * np.pi / 2

    zeros = traj.new_zeros((1, 2))
    traj_cat = torch.cat([zeros, traj], dim=0)
    yaw = traj.new_zeros(traj.shape[0]+1)
    yaw[..., 1:-1] = torch.atan2(
        traj_cat[..., 2:, 1] - traj_cat[..., :-2, 1],
        traj_cat[..., 2:, 0] - traj_cat[..., :-2, 0],
    )
    yaw[..., -1] = torch.atan2(
        traj_cat[..., -1, 1] - traj_cat[..., -2, 1],
        traj_cat[..., -1, 0] - traj_cat[..., -2, 0],
    )
    return yaw[1:]

class PlanningMetric():
    def __init__(
        self,
        n_future=6,
        compute_on_step: bool = False,
    ):
        self.W = 1.85
        self.H = 4.084

        self.n_future = n_future
        self.reset()

    def reset(self):
        self.obj_col = torch.zeros(self.n_future)
        self.obj_box_col = torch.zeros(self.n_future)
        self.L2 = torch.zeros(self.n_future)
        self.total = torch.tensor(0)

    def evaluate_single_coll(self, traj, fut_boxes):
        n_future = traj.shape[0]
        yaw = get_yaw(traj)
        ego_box = traj.new_zeros((n_future, 7))
        ego_box[:, :2] = traj
        ego_box[:, 3:6] = ego_box.new_tensor([self.H, self.W, 1.56])
        ego_box[:, 6] = yaw
        collision = torch.zeros(n_future, dtype=torch.bool)

        for t in range(n_future):
            ego_box_t = ego_box[t].clone()
            boxes = fut_boxes[t][0].clone()
            collision[t] = check_collision(ego_box_t, boxes)
        return collision

    def evaluate_coll(self, trajs, gt_trajs, fut_boxes):
        B, n_future, _ = trajs.shape
        trajs = trajs * torch.tensor([-1, 1], device=trajs.device)
        gt_trajs = gt_trajs * torch.tensor([-1, 1], device=gt_trajs.device)

        obj_coll_sum = torch.zeros(n_future, device=trajs.device)
        obj_box_coll_sum = torch.zeros(n_future, device=trajs.device)

        assert B == 1, 'only supprt bs=1'
        for i in range(B):
            gt_box_coll = self.evaluate_single_coll(gt_trajs[i], fut_boxes)
            box_coll = self.evaluate_single_coll(trajs[i], fut_boxes)
            box_coll = torch.logical_and(box_coll, torch.logical_not(gt_box_coll))
            
            obj_coll_sum += gt_box_coll.long()
            obj_box_coll_sum += box_coll.long()

        return obj_coll_sum, obj_box_coll_sum

    def compute_L2(self, trajs, gt_trajs, gt_trajs_mask):
        '''
        trajs: torch.Tensor (B, n_future, 3)
        gt_trajs: torch.Tensor (B, n_future, 3)
        '''
        return torch.sqrt((((trajs[:, :, :2] - gt_trajs[:, :, :2]) ** 2) * gt_trajs_mask).sum(dim=-1)) 

    def update(self, trajs, gt_trajs, gt_trajs_mask, fut_boxes):
        assert trajs.shape == gt_trajs.shape
        trajs[..., 0] = - trajs[..., 0]
        gt_trajs[..., 0] = - gt_trajs[..., 0]
        L2 = self.compute_L2(trajs, gt_trajs, gt_trajs_mask)
        obj_coll_sum, obj_box_coll_sum = self.evaluate_coll(trajs[:,:,:2], gt_trajs[:,:,:2], fut_boxes)

        self.obj_col += obj_coll_sum
        self.obj_box_col += obj_box_coll_sum
        self.L2 += L2.sum(dim=0)
        self.total +=len(trajs)

    def compute(self):
        return {
            'obj_col': self.obj_col / self.total,
            'obj_box_col': self.obj_box_col / self.total,
            'L2' : self.L2 / self.total
        }


def _to_serializable_float(value):
    if value is None:
        return None
    if isinstance(value, torch.Tensor):
        if value.numel() == 0:
            return None
        return float(value.reshape(-1)[0].item())
    if isinstance(value, np.ndarray):
        if value.size == 0:
            return None
        return float(value.reshape(-1)[0])
    if hasattr(value, "item"):
        return float(value.item())
    return float(value)


def _to_serializable_timestep_values(value, timesteps):
    if value is None:
        return None
    if not isinstance(value, torch.Tensor):
        value = torch.as_tensor(value)
    value = value.detach().cpu().reshape(-1)
    out = []
    for timestep in timesteps:
        if timestep < value.numel():
            out.append(float(value[timestep].item()))
        else:
            out.append(None)
    return out


def _aux_tensor(value):
    if value is None:
        return None
    if isinstance(value, torch.Tensor):
        return value.detach().cpu().float().reshape(-1)
    return torch.as_tensor(value).detach().cpu().float().reshape(-1)


def _effective_delta_from_aux(adapter_aux, axis):
    effective = _aux_tensor(adapter_aux.get(f"effective_delta_{axis}"))
    if effective is not None:
        return effective
    raw = _aux_tensor(adapter_aux.get(f"delta_{axis}"))
    if raw is None:
        return None
    scale_key = "scale_vel" if axis == "v" else "scale_path"
    scale = _aux_tensor(adapter_aux.get(scale_key))
    if scale is None:
        return None
    return raw * scale.reshape(-1)[0]


def _mean_abs_effective_from_aux(adapter_aux, axis):
    value = adapter_aux.get(
        f"sample_mean_abs_effective_delta_{axis}",
        adapter_aux.get(f"mean_abs_effective_delta_{axis}"),
    )
    if value is not None:
        return _to_serializable_float(value)
    effective = _effective_delta_from_aux(adapter_aux, axis)
    if effective is None or effective.numel() == 0:
        return None
    return float(effective.abs().mean().item())


def _max_abs_effective_from_aux(adapter_aux, axis):
    value = adapter_aux.get(
        f"sample_max_abs_effective_delta_{axis}",
        adapter_aux.get(f"max_abs_effective_delta_{axis}"),
    )
    if value is not None:
        return _to_serializable_float(value)
    effective = _effective_delta_from_aux(adapter_aux, axis)
    if effective is None or effective.numel() == 0:
        return None
    return float(effective.abs().max().item())


def _get_sample_info(dataset, index):
    info = {}
    data_infos = getattr(dataset, "data_infos", None)
    if data_infos is not None and index < len(data_infos):
        raw_info = data_infos[index]
        for key in ("token", "folder", "town_name", "timestamp"):
            if key in raw_info:
                value = raw_info[key]
                if isinstance(value, np.generic):
                    value = value.item()
                info[key] = value
        folder = raw_info.get("folder", "")
        scenario = folder.split("/")[-1].split("_Town")[0] if folder else None
        info["scenario_type"] = scenario
    info["sample_index"] = index
    return info


def _nearest_agent_info(traj, fut_boxes, timestep):
    boxes = fut_boxes[timestep][0]
    if isinstance(boxes, np.ndarray):
        boxes = torch.from_numpy(boxes)
    if boxes.shape[0] == 0:
        return {
            "nearest_agent_index": None,
            "nearest_agent_distance": None,
            "collision_agent_id": None,
        }
    boxes = boxes.to(device=traj.device, dtype=traj.dtype)
    dists = torch.linalg.vector_norm(boxes[:, :2] - traj[timestep, :2], dim=-1)
    nearest_idx = int(dists.argmin().item())
    return {
        "nearest_agent_index": nearest_idx,
        "nearest_agent_distance": float(dists[nearest_idx].item()),
        # fut_boxes currently carries geometry only; no stable agent id is kept.
        "collision_agent_id": None,
    }


class PVIntroducedCollisionAnalyzer:
    """Compare raw y0 and adapter y_hat box collision on the planning eval set."""

    def __init__(self, n_future=6, max_records=50):
        self.metric = PlanningMetric(n_future=n_future)
        self.n_future = n_future
        self.max_records = max_records
        self.total = 0
        self.y0_safe_yhat_collide = 0
        self.y0_collide_yhat_safe = 0
        self.both_collide = 0
        self.both_safe = 0
        self.introduced_collision_timesteps = 0
        self.resolved_collision_timesteps = 0
        self.y0_obj_col = torch.zeros(self.n_future)
        self.yhat_obj_col = torch.zeros(self.n_future)
        self.y0_box_col = torch.zeros(self.n_future)
        self.yhat_box_col = torch.zeros(self.n_future)
        self.effective_delta_count = 0
        self.mean_abs_effective_delta_s_sum = 0.0
        self.mean_abs_effective_delta_d_sum = 0.0
        self.mean_abs_effective_delta_v_sum = 0.0
        self.max_abs_effective_delta_s = 0.0
        self.max_abs_effective_delta_d = 0.0
        self.max_abs_effective_delta_v = 0.0
        self.aux_metric_sums = {}
        self.aux_metric_counts = {}
        self.aux_metric_max = {}
        self.aux_mean_keys = (
            "mean_abs_delta_s_from_v",
            "mean_abs_delta_s_from_v_raw",
            "fraction_vel_path_bound_saturated",
            "mean_abs_total_effective_delta_s",
            "mean_abs_v_from_yhat_minus_vhat",
        )
        self.aux_max_keys = (
            "max_abs_delta_s_from_v",
            "max_abs_delta_s_from_v_raw",
            "max_abs_total_effective_delta_s",
        )
        self.records = []
        self.scenario_stats = {}

    def _scenario_bucket(self, sample_info):
        scenario = sample_info.get("scenario_type") or "unknown"
        if scenario not in self.scenario_stats:
            self.scenario_stats[scenario] = {
                "total": 0,
                "introduced": 0,
                "resolved": 0,
                "both_collide": 0,
                "both_safe": 0,
                "introduced_timesteps": 0,
                "resolved_timesteps": 0,
            }
        return self.scenario_stats[scenario]

    def _collision_with_and_without_gt_mask(self, traj, gt_traj, fut_boxes):
        n_future = min(self.n_future, traj.shape[0], gt_traj.shape[0], len(fut_boxes))
        traj = traj[:n_future, :2].unsqueeze(0).clone()
        gt_traj = gt_traj[:n_future, :2].to(device=traj.device, dtype=traj.dtype)
        gt_traj = gt_traj.unsqueeze(0).clone()
        fut_boxes = fut_boxes[:n_future]

        # Keep this helper bit-for-bit aligned with PlanningMetric.update():
        # update() first flips x in-place, then evaluate_coll() applies its own
        # internal frame conversion and masks predicted box collisions by GT
        # box collisions.  Calling evaluate_single_coll() directly can drift
        # from the official obj_box_col definition.
        traj[..., 0] = -traj[..., 0]
        gt_traj[..., 0] = -gt_traj[..., 0]
        obj_coll_sum, obj_box_coll_sum = self.metric.evaluate_coll(
            traj, gt_traj, fut_boxes
        )
        return obj_coll_sum.bool(), obj_box_coll_sum.bool()

    def update(self, res, gt_traj, fut_boxes, sample_info):
        if "final_planning" not in res:
            return

        y0 = res.get("final_planning_raw", res["final_planning"])[: self.n_future, :2]
        yhat = res["final_planning"][: self.n_future, :2]
        if not isinstance(y0, torch.Tensor):
            y0 = torch.as_tensor(y0)
        if not isinstance(yhat, torch.Tensor):
            yhat = torch.as_tensor(yhat)
        gt_traj = gt_traj.to(device=yhat.device, dtype=yhat.dtype)
        y0 = y0.to(device=yhat.device, dtype=yhat.dtype)

        y0_obj_coll, y0_coll = self._collision_with_and_without_gt_mask(
            y0, gt_traj, fut_boxes
        )
        yhat_obj_coll, yhat_coll = self._collision_with_and_without_gt_mask(
            yhat, gt_traj, fut_boxes
        )
        n_future = min(self.n_future, y0_coll.shape[0], yhat_coll.shape[0])
        self.y0_obj_col[:n_future] += y0_obj_coll[:n_future].long()
        self.yhat_obj_col[:n_future] += yhat_obj_coll[:n_future].long()
        self.y0_box_col[:n_future] += y0_coll[:n_future].long()
        self.yhat_box_col[:n_future] += yhat_coll[:n_future].long()
        y0_any = bool(y0_coll.any().item())
        yhat_any = bool(yhat_coll.any().item())

        self.total += 1
        scenario_stat = self._scenario_bucket(sample_info)
        scenario_stat["total"] += 1
        if not y0_any and yhat_any:
            self.y0_safe_yhat_collide += 1
            scenario_stat["introduced"] += 1
        elif y0_any and not yhat_any:
            self.y0_collide_yhat_safe += 1
            scenario_stat["resolved"] += 1
        elif y0_any and yhat_any:
            self.both_collide += 1
            scenario_stat["both_collide"] += 1
        else:
            self.both_safe += 1
            scenario_stat["both_safe"] += 1

        introduced_mask = torch.logical_and(torch.logical_not(y0_coll), yhat_coll)
        resolved_mask = torch.logical_and(y0_coll, torch.logical_not(yhat_coll))
        introduced_steps = int(introduced_mask.sum().item())
        resolved_steps = int(resolved_mask.sum().item())
        self.introduced_collision_timesteps += introduced_steps
        self.resolved_collision_timesteps += resolved_steps
        scenario_stat["introduced_timesteps"] += introduced_steps
        scenario_stat["resolved_timesteps"] += resolved_steps

        adapter_aux = res.get("adapter_aux", {})
        mean_eff_s = _mean_abs_effective_from_aux(adapter_aux, "s")
        mean_eff_d = _mean_abs_effective_from_aux(adapter_aux, "d")
        mean_eff_v = _mean_abs_effective_from_aux(adapter_aux, "v")
        max_eff_s = _max_abs_effective_from_aux(adapter_aux, "s")
        max_eff_d = _max_abs_effective_from_aux(adapter_aux, "d")
        max_eff_v = _max_abs_effective_from_aux(adapter_aux, "v")
        if mean_eff_s is not None and mean_eff_d is not None and mean_eff_v is not None:
            self.effective_delta_count += 1
            self.mean_abs_effective_delta_s_sum += mean_eff_s
            self.mean_abs_effective_delta_d_sum += mean_eff_d
            self.mean_abs_effective_delta_v_sum += mean_eff_v
            self.max_abs_effective_delta_s = max(self.max_abs_effective_delta_s, max_eff_s or 0.0)
            self.max_abs_effective_delta_d = max(self.max_abs_effective_delta_d, max_eff_d or 0.0)
            self.max_abs_effective_delta_v = max(self.max_abs_effective_delta_v, max_eff_v or 0.0)
        for key in self.aux_mean_keys:
            value = adapter_aux.get(f"sample_{key}", adapter_aux.get(key))
            value = _to_serializable_float(value) if value is not None else None
            if value is not None:
                self.aux_metric_sums[key] = self.aux_metric_sums.get(key, 0.0) + value
                self.aux_metric_counts[key] = self.aux_metric_counts.get(key, 0) + 1
        for key in self.aux_max_keys:
            value = adapter_aux.get(f"sample_{key}", adapter_aux.get(key))
            value = _to_serializable_float(value) if value is not None else None
            if value is not None:
                self.aux_metric_max[key] = max(
                    self.aux_metric_max.get(key, 0.0), value
                )

        if introduced_mask.any() and len(self.records) < self.max_records:
            timesteps = torch.nonzero(introduced_mask, as_tuple=False).flatten()
            timestep_list = [int(t.item()) for t in timesteps]
            first_timestep = int(timesteps[0].item())
            nearest = _nearest_agent_info(yhat, fut_boxes, first_timestep)
            effective_delta_s = _effective_delta_from_aux(adapter_aux, "s")
            effective_delta_d = _effective_delta_from_aux(adapter_aux, "d")
            effective_delta_v = _effective_delta_from_aux(adapter_aux, "v")
            delta_s_from_v = _aux_tensor(adapter_aux.get("delta_s_from_v"))
            total_effective_delta_s = _aux_tensor(
                adapter_aux.get("total_effective_delta_s")
            )
            record = dict(sample_info)
            record.update(
                {
                    "collision_timesteps": timestep_list,
                    "collision_times_sec": [
                        round((int(t.item()) + 1) * 0.5, 2) for t in timesteps
                    ],
                    "effective_delta_s_at_collision": (
                        _to_serializable_timestep_values(
                            effective_delta_s, timestep_list
                        )
                    ),
                    "direct_delta_s_at_collision": (
                        _to_serializable_timestep_values(
                            effective_delta_s, timestep_list
                        )
                    ),
                    "effective_delta_d_at_collision": (
                        _to_serializable_timestep_values(
                            effective_delta_d, timestep_list
                        )
                    ),
                    "direct_delta_d_at_collision": (
                        _to_serializable_timestep_values(
                            effective_delta_d, timestep_list
                        )
                    ),
                    "effective_delta_v_at_collision": (
                        _to_serializable_timestep_values(
                            effective_delta_v, timestep_list
                        )
                    ),
                    "delta_s_from_v_at_collision": (
                        _to_serializable_timestep_values(
                            delta_s_from_v, timestep_list
                        )
                    ),
                    "total_effective_delta_s_at_collision": (
                        _to_serializable_timestep_values(
                            total_effective_delta_s, timestep_list
                        )
                    ),
                    "mean_abs_effective_delta_s": mean_eff_s,
                    "max_abs_effective_delta_s": max_eff_s,
                    "mean_abs_effective_delta_d": mean_eff_d,
                    "max_abs_effective_delta_d": max_eff_d,
                    "mean_abs_effective_delta_v": mean_eff_v,
                    "max_abs_effective_delta_v": max_eff_v,
                    "mean_abs_delta_s": _to_serializable_float(
                        adapter_aux.get(
                            "sample_mean_abs_delta_s",
                            adapter_aux.get("mean_abs_delta_s"),
                        )
                    ),
                    "max_abs_delta_s": _to_serializable_float(
                        adapter_aux.get(
                            "sample_max_abs_delta_s",
                            adapter_aux.get("max_abs_delta_s"),
                        )
                    ),
                    "mean_abs_delta_d": _to_serializable_float(
                        adapter_aux.get(
                            "sample_mean_abs_delta_d",
                            adapter_aux.get("mean_abs_delta_d"),
                        )
                    ),
                    "max_abs_delta_d": _to_serializable_float(
                        adapter_aux.get(
                            "sample_max_abs_delta_d",
                            adapter_aux.get("max_abs_delta_d"),
                        )
                    ),
                    "mean_abs_delta_v": _to_serializable_float(
                        adapter_aux.get(
                            "sample_mean_abs_delta_v",
                            adapter_aux.get("mean_abs_delta_v"),
                        )
                    ),
                    "max_abs_delta_v": _to_serializable_float(
                        adapter_aux.get(
                            "sample_max_abs_delta_v",
                            adapter_aux.get("max_abs_delta_v"),
                        )
                    ),
                    **nearest,
                }
            )
            self.records.append(record)

    def compute(self):
        total = max(self.total, 1)
        effective_total = max(self.effective_delta_count, 1)
        def _cumulative_avg_metric(values):
            if self.total == 0:
                return 0.0
            values = (values / self.total).tolist()
            prefix_values = [
                float(np.array(values[: i + 1]).mean()) for i in range(len(values))
            ]
            return (prefix_values[1] + prefix_values[3] + prefix_values[5]) / 3

        return {
            "pv_collision_total": self.total,
            "pv_y0_safe_yhat_collide": self.y0_safe_yhat_collide,
            "pv_y0_collide_yhat_safe": self.y0_collide_yhat_safe,
            "pv_both_collide": self.both_collide,
            "pv_both_safe": self.both_safe,
            "pv_y0_obj_col_avg": _cumulative_avg_metric(self.y0_obj_col),
            "pv_yhat_obj_col_avg": _cumulative_avg_metric(self.yhat_obj_col),
            "pv_y0_obj_box_col_avg": _cumulative_avg_metric(self.y0_box_col),
            "pv_yhat_obj_box_col_avg": _cumulative_avg_metric(self.yhat_box_col),
            "mean_abs_effective_delta_s": self.mean_abs_effective_delta_s_sum / effective_total,
            "max_abs_effective_delta_s": self.max_abs_effective_delta_s,
            "mean_abs_effective_delta_d": self.mean_abs_effective_delta_d_sum / effective_total,
            "max_abs_effective_delta_d": self.max_abs_effective_delta_d,
            "mean_abs_effective_delta_v": self.mean_abs_effective_delta_v_sum / effective_total,
            "max_abs_effective_delta_v": self.max_abs_effective_delta_v,
            "pv_introduced_collision_rate": self.y0_safe_yhat_collide / total,
            "pv_resolved_collision_rate": self.y0_collide_yhat_safe / total,
            "pv_introduced_collision_timesteps": self.introduced_collision_timesteps,
            "pv_resolved_collision_timesteps": self.resolved_collision_timesteps,
            "pv_introduced_collision_records": self.records,
            "pv_scenario_collision_summary": self.scenario_stats,
            **{
                key: self.aux_metric_sums.get(key, 0.0)
                / max(self.aux_metric_counts.get(key, 0), 1)
                for key in self.aux_mean_keys
            },
            **{key: self.aux_metric_max.get(key, 0.0) for key in self.aux_max_keys},
        }


class NewPlanMetric():
    def __init__(self, plan_config):
        self.statistic = dict()
        for key, value in plan_config.items():
            self.statistic[key] = [0, 0]
    
    def update(self, key, result):
        self.statistic[key][0] += result
        self.statistic[key][1] += 1
    
    def compute(self):
        out = dict()
        for key, value in self.statistic.items():
            try:
                out[key] = value[0] / value[1]
            except:
                pass
        return out


def planning_eval_old(results, eval_config, logger, dataset=None):
    if dataset is None:
        dataset = build_dataset(eval_config)
    dataloader = build_dataloader(
            dataset, samples_per_gpu=1, workers_per_gpu=1, shuffle=False, dist=False)
    planning_metrics = PlanningMetric()
    pv_collision_analyzer = PVIntroducedCollisionAnalyzer(
        n_future=planning_metrics.n_future,
        max_records=50,
    )
    num_eval_samples = 0
    num_fut_boxes = 0
    metric_vs_pv_abs_sum = 0.0
    metric_vs_pv_count = 0
    metric_vs_pv_max = 0.0
    for i, data in enumerate(tqdm(dataloader)):
        sdc_planning = data['gt_ego_fut_trajs'].cumsum(dim=-2).unsqueeze(1)
        sdc_planning_mask = data['gt_ego_fut_masks'].unsqueeze(-1).repeat(1, 1, 2).unsqueeze(1)
        command = data['gt_ego_fut_cmd'].argmax(dim=-1).item()
        fut_boxes = data['fut_boxes']
        if not sdc_planning_mask.all(): ## for incomplete gt, we do not count this sample
            continue
        res = results[i]
        metric_final_planning = res['img_bbox']['final_planning'][:6, :2].clone()
        metric_final_planning_for_check = metric_final_planning.clone()
        pred_sdc_traj = metric_final_planning.clone().unsqueeze(0)
        planning_metrics.update(
            pred_sdc_traj[:, :6, :2],
            sdc_planning[0, :, :6, :2].clone(),
            sdc_planning_mask[0, :, :6, :2],
            fut_boxes,
        )
        pv_yhat = res["img_bbox"]["final_planning"][:6, :2]
        if not isinstance(pv_yhat, torch.Tensor):
            pv_yhat = torch.as_tensor(pv_yhat)
        pv_yhat = pv_yhat.to(
            device=metric_final_planning_for_check.device,
            dtype=metric_final_planning_for_check.dtype,
        )
        metric_vs_pv_abs = (metric_final_planning_for_check - pv_yhat).abs()
        metric_vs_pv_abs_sum += float(metric_vs_pv_abs.sum().item())
        metric_vs_pv_count += int(metric_vs_pv_abs.numel())
        metric_vs_pv_max = max(metric_vs_pv_max, float(metric_vs_pv_abs.max().item()))
        pv_collision_analyzer.update(
            res["img_bbox"],
            sdc_planning[0, 0, :6, :2].clone(),
            fut_boxes,
            _get_sample_info(dataset, i),
        )
        num_eval_samples += 1
        num_fut_boxes += sum(fut_boxes[t][0].shape[0] for t in range(len(fut_boxes)))
       
    planning_results = planning_metrics.compute()
    planning_metrics.reset()
    from prettytable import PrettyTable
    planning_tab = PrettyTable()
    metric_dict = {
        "max_abs_diff_metric_vs_pv": metric_vs_pv_max,
        "mean_abs_diff_metric_vs_pv": (
            metric_vs_pv_abs_sum / max(metric_vs_pv_count, 1)
        ),
    }
    print_log(
        f"Planning collision eval used {num_fut_boxes} future boxes "
        f"over {num_eval_samples} valid samples.",
        logger=logger,
    )
    if num_eval_samples > 0 and num_fut_boxes == 0:
        print_log(
            "WARNING: planning collision eval received no future boxes; "
            "collision metrics will be forced to zero.",
            logger=logger,
        )

    planning_tab.field_names = [
    "metrics", "0.5s", "1.0s", "1.5s", "2.0s", "2.5s", "3.0s", "avg"]
    for key in planning_results.keys():
        value = planning_results[key].tolist()
        new_values = []
        for i in range(len(value)):
            new_values.append(np.array(value[:i+1]).mean())
        value = new_values
        avg = [value[1], value[3], value[5]]
        avg = sum(avg) / len(avg)
        value.append(avg)
        metric_dict[key] = avg
        row_value = []
        row_value.append(key)
        for i in range(len(value)):
            if 'col' in key:
                row_value.append('%.3f' % float(value[i]*100) + '%')
            else:
                row_value.append('%.4f' % float(value[i]))
        planning_tab.add_row(row_value)

    print_log('\n'+str(planning_tab), logger=logger)
    print_log(
        "Metric/PV final_planning consistency: "
        f"max_abs_diff_metric_vs_pv={metric_dict['max_abs_diff_metric_vs_pv']:.8f}, "
        f"mean_abs_diff_metric_vs_pv={metric_dict['mean_abs_diff_metric_vs_pv']:.8f}",
        logger=logger,
    )
    pv_summary = pv_collision_analyzer.compute()
    if pv_summary["pv_collision_total"] > 0:
        from prettytable import PrettyTable
        pv_tab = PrettyTable()
        pv_tab.field_names = ["PV y0/y_hat box collision", "count"]
        for key in (
            "pv_y0_safe_yhat_collide",
            "pv_y0_collide_yhat_safe",
            "pv_both_collide",
            "pv_both_safe",
            "pv_y0_obj_col_avg",
            "pv_yhat_obj_col_avg",
            "pv_y0_obj_box_col_avg",
            "pv_yhat_obj_box_col_avg",
            "mean_abs_effective_delta_s",
            "max_abs_effective_delta_s",
            "mean_abs_effective_delta_d",
            "max_abs_effective_delta_d",
            "mean_abs_effective_delta_v",
            "max_abs_effective_delta_v",
            "mean_abs_delta_s_from_v",
            "max_abs_delta_s_from_v",
            "mean_abs_delta_s_from_v_raw",
            "max_abs_delta_s_from_v_raw",
            "fraction_vel_path_bound_saturated",
            "mean_abs_total_effective_delta_s",
            "max_abs_total_effective_delta_s",
            "mean_abs_v_from_yhat_minus_vhat",
            "pv_introduced_collision_timesteps",
            "pv_resolved_collision_timesteps",
        ):
            pv_tab.add_row([key, pv_summary[key]])
            metric_dict[key] = pv_summary[key]
        metric_dict["pv_introduced_collision_rate"] = pv_summary[
            "pv_introduced_collision_rate"
        ]
        metric_dict["pv_resolved_collision_rate"] = pv_summary[
            "pv_resolved_collision_rate"
        ]
        print_log("\n" + str(pv_tab), logger=logger)
        scenario_summary = pv_summary.get("pv_scenario_collision_summary", {})
        if scenario_summary:
            scenario_tab = PrettyTable()
            scenario_tab.field_names = [
                "scenario",
                "total",
                "introduced",
                "resolved",
                "both_collide",
                "both_safe",
                "intro_steps",
                "resolved_steps",
            ]
            for scenario, stats in sorted(
                scenario_summary.items(),
                key=lambda item: (
                    -item[1].get("introduced", 0),
                    item[0],
                ),
            ):
                scenario_tab.add_row(
                    [
                        scenario,
                        stats.get("total", 0),
                        stats.get("introduced", 0),
                        stats.get("resolved", 0),
                        stats.get("both_collide", 0),
                        stats.get("both_safe", 0),
                        stats.get("introduced_timesteps", 0),
                        stats.get("resolved_timesteps", 0),
                    ]
                )
            print_log(
                "\nPV scenario-wise introduced/resolved collision summary:\n"
                + str(scenario_tab),
                logger=logger,
            )
        if pv_summary["pv_introduced_collision_records"]:
            print_log(
                "PV introduced collision examples (first 50 max):",
                logger=logger,
            )
            for record in pv_summary["pv_introduced_collision_records"]:
                print_log(json.dumps(record, ensure_ascii=False), logger=logger)
    return metric_dict


def planning_eval(results, eval_config, logger):
    dataset = build_dataset(eval_config)
    if not getattr(dataset, "plan_config", {}):
        return planning_eval_old(results, eval_config, logger, dataset=dataset)
    dataloader = build_dataloader(
            dataset, samples_per_gpu=1, workers_per_gpu=1, shuffle=False, dist=False)
    plan_config = dataset.plan_config
    new_metric = NewPlanMetric(plan_config)
    for i, data in enumerate(tqdm(dataloader)):
        res = results[i]['img_bbox']
        for key, value in plan_config.items():
            if "spatial" in key or "temporal" in key:
                pred = res[key + "_reg_final"]
                gt = data["gt_" + key][0]
                mask = data["gt_" + key + "_mask"][0]
                if not mask.all():
                    continue
                L2 = (torch.norm(pred-gt, dim=-1) * mask).sum().item()
                new_metric.update(key, L2)
            elif "speed" in key:
                pred = res[key]
                gt_cls = data["gt_" + key][0]
                gt_reg = (gt_cls * torch.tensor(value["speed_intervals"])).sum()
                new_metric.update(key, (pred-gt_reg).abs().item())
            elif "vel_seq" in key:
                try:
                    pred = res[key]
                except:
                    pred = res["vel_seq_final"]
                gt = data["gt_" + key]
                new_metric.update(key, (pred[0]-gt[0][0]).abs().item())
    output = new_metric.compute()
    print(output)
    return output
