import os
import json
import datetime
import pathlib
import time
import copy

import math
from scipy.optimize import fsolve
from pyquaternion import Quaternion

from PIL import Image
import cv2
import numpy as np
import torch
import pickle

import carla
from team_code.pid_controller import PIDController
from team_code.planner import RoutePlanner
from leaderboard.autoagents import autonomous_agent
from leaderboard.utils.route_manipulation import _get_latlon_ref
from srunner.scenariomanager.carla_data_provider import CarlaDataProvider

from mmcv import Config
from mmcv.runner import load_checkpoint
from mmcv.parallel import MMDataParallel, MMDistributedDataParallel
from mmcv.parallel.collate import collate as mm_collate_to_batch_form
from mmdet.models import build_detector
from mmdet.datasets.pipelines import Compose

try:
    from tools.visualization.visualize import Visualizer
except ModuleNotFoundError:
    Visualizer = None

IS_BENCH2DRIVE = os.environ.get('IS_BENCH2DRIVE', None)
CAMERAS = ['CAM_FRONT', 'CAM_FRONT_RIGHT', 'CAM_FRONT_LEFT', 'CAM_BACK', 'CAM_BACK_LEFT', 'CAM_BACK_RIGHT']
frame_rate = 10
resize_scale = 0.44
save_interval = 200

lefthand_ego_to_lidar = np.array([[ 0, 1, 0, 0],
                                  [ 1, 0, 0, 0],
                                  [ 0, 0, 1, 0],
                                  [ 0, 0, 0, 1]])

left2right = np.eye(4)
left2right[1,1] = -1


def get_entry_point():
    return 'SparseDriveAgent'

class Clock():
    def __init__(self):
        self.time =  time.time()
        self.verbose = False

    def count(self, tag):
        if self.verbose:
            prev_time = self.time
            self.time = time.time()
            print(tag, self.time - prev_time)
        else:
            pass
    

class SparseDriveAgent(autonomous_agent.AutonomousAgent):
    @staticmethod
    def _to_numpy(value):
        if torch.is_tensor(value):
            return value.detach().cpu().numpy()
        return np.asarray(value)

    @staticmethod
    def _json_safe(value):
        if torch.is_tensor(value):
            value = value.detach().cpu().numpy()
        if isinstance(value, np.ndarray):
            return value.tolist()
        if isinstance(value, np.generic):
            return value.item()
        if isinstance(value, dict):
            return {str(k): SparseDriveAgent._json_safe(v) for k, v in value.items()}
        if isinstance(value, (list, tuple)):
            return [SparseDriveAgent._json_safe(v) for v in value]
        return value

    @staticmethod
    def _parse_route_save_name(save_name):
        parts = save_name.split("_")
        parsed = {
            "route_save_name": save_name,
            "route_id": None,
            "scenario": None,
            "town": None,
            "weather_id": None,
        }
        if len(parts) < 5 or parts[0] != "RouteScenario":
            return parsed
        parsed["route_id"] = parts[1]
        town_idx = None
        for i, part in enumerate(parts):
            if part.startswith("Town"):
                town_idx = i
                break
        if town_idx is None:
            return parsed
        parsed["town"] = parts[town_idx]
        rest = parts[town_idx + 1 :]
        # save_name format:
        # RouteScenario_${id}_rep0_${town}_${scenario_name}_${weather_id}_${mm}_${dd}_${hh}_${MM}_${ss}
        if len(rest) >= 6:
            parsed["scenario"] = "_".join(rest[:-6])
            parsed["weather_id"] = rest[-6]
        elif rest:
            parsed["scenario"] = "_".join(rest)
        return parsed

    def _plan_stats(self, plan):
        if plan is None:
            return None
        arr = self._to_numpy(plan).astype(np.float64)
        if arr.ndim == 3 and arr.shape[0] == 1:
            arr = arr[0]
        if arr.ndim < 2 or arr.shape[-1] < 2:
            return {"shape": list(arr.shape)}
        xy = arr[..., :2]
        if xy.shape[0] > 1:
            step_distances = np.linalg.norm(xy[1:] - xy[:-1], axis=-1)
            velocities = step_distances / max(self.diag_dt, 1e-6)
        else:
            step_distances = np.zeros((0,), dtype=np.float64)
            velocities = np.zeros((0,), dtype=np.float64)
        return {
            "shape": list(xy.shape),
            "waypoints": xy.tolist(),
            "waypoint_norms": np.linalg.norm(xy, axis=-1).tolist(),
            "step_distances": step_distances.tolist(),
            "v_from_waypoints": velocities.tolist(),
            "mean_v_from_waypoints": float(velocities.mean()) if velocities.size else 0.0,
            "final_displacement": float(np.linalg.norm(xy[-1])) if xy.size else 0.0,
        }

    def _adapter_aux_for_diag(self, adapter_aux):
        if not adapter_aux:
            return None
        keys = [
            "gamma_path",
            "scale_path",
            "gamma_vel",
            "scale_vel",
            "mean_abs_delta_s",
            "mean_abs_delta_d",
            "mean_abs_delta_v",
            "mean_abs_effective_delta_s",
            "max_abs_effective_delta_s",
            "mean_abs_effective_delta_d",
            "max_abs_effective_delta_d",
            "mean_abs_effective_delta_v",
            "max_abs_effective_delta_v",
            "effective_delta_s",
            "effective_delta_d",
            "effective_delta_v",
            "scaled_effective_delta_s",
            "scaled_effective_delta_d",
            "scaled_delta_s_from_v",
            "scaled_total_effective_delta_s",
            "delta_s_from_v",
            "total_effective_delta_s",
            "inference_scale_s",
            "inference_scale_d",
            "temporal_envelope",
            "tangent",
            "normal",
            "segment_displacement_norm",
            "tangent_angle",
            "normal_angle",
            "tangent_angle_change",
            "low_motion_mask",
            "tangent_fallback_mask",
            "tangent_fallback_count",
            "sample_tangent_fallback_count",
            "mean_abs_scaled_delta_s",
            "max_abs_scaled_delta_s",
            "mean_abs_scaled_delta_d",
            "max_abs_scaled_delta_d",
            "selected_command",
            "selected_mode",
            "selected_candidate",
        ]
        return {
            key: self._json_safe(adapter_aux[key])
            for key in keys
            if key in adapter_aux
        }

    def _planning_score_for_diag(self, output):
        if "planning_score" not in output:
            return None
        score = self._to_numpy(output["planning_score"]).astype(np.float64)
        flat = score.reshape(-1)
        if flat.size == 0:
            return {"shape": list(score.shape)}
        return {
            "shape": list(score.shape),
            "argmax_flat": int(flat.argmax()),
            "max": float(flat.max()),
            "min": float(flat.min()),
            "mean": float(flat.mean()),
        }

    def _nearest_agent_for_diag(self):
        try:
            world = CarlaDataProvider.get_world()
            hero = self.hero_actor
            hero_loc = hero.get_location()
            hero_tf = hero.get_transform()
            forward = hero_tf.get_forward_vector()
            right = hero_tf.get_right_vector()
            nearest_any = None
            nearest_front = None
            actors = list(world.get_actors().filter("vehicle.*"))
            actors += list(world.get_actors().filter("walker.pedestrian.*"))
            for actor in actors:
                if actor.id == hero.id:
                    continue
                loc = actor.get_location()
                dx = loc.x - hero_loc.x
                dy = loc.y - hero_loc.y
                dz = loc.z - hero_loc.z
                dist = math.sqrt(dx * dx + dy * dy + dz * dz)
                vel = actor.get_velocity()
                speed = math.sqrt(vel.x * vel.x + vel.y * vel.y + vel.z * vel.z)
                longitudinal = dx * forward.x + dy * forward.y + dz * forward.z
                lateral = dx * right.x + dy * right.y + dz * right.z
                item = {
                    "id": int(actor.id),
                    "type_id": actor.type_id,
                    "distance": float(dist),
                    "speed": float(speed),
                    "longitudinal": float(longitudinal),
                    "lateral": float(lateral),
                }
                if nearest_any is None or dist < nearest_any["distance"]:
                    nearest_any = item
                if longitudinal > 0.0 and abs(lateral) < 8.0:
                    if nearest_front is None or longitudinal < nearest_front["longitudinal"]:
                        nearest_front = item
            return {"nearest_any": nearest_any, "nearest_front": nearest_front}
        except Exception as exc:
            return {"error": str(exc)}

    @staticmethod
    def _vector_for_diag(vector):
        return [float(vector.x), float(vector.y), float(vector.z)]

    @staticmethod
    def _rotation_for_diag(rotation):
        return [float(rotation.roll), float(rotation.pitch), float(rotation.yaw)]

    def _nearby_actor_predictions_for_diag(self, tick_data, output):
        """Match nearby CARLA actors to decoded SparseDrive detections by XY distance."""
        try:
            boxes = self._to_numpy(output.get("boxes_3d", np.empty((0, 9))))
            scores = self._to_numpy(output.get("scores_3d", np.empty((0,))))
            labels = self._to_numpy(output.get("labels_3d", np.empty((0,), dtype=np.int64)))
            trajs = self._to_numpy(output.get("trajs_3d", np.empty((0, 0, 0, 2))))
            traj_scores = self._to_numpy(output.get("trajs_score", np.empty((0, 0))))
            instance_ids = (
                self._to_numpy(output["instance_ids"])
                if "instance_ids" in output
                else None
            )
            num_predictions = min(
                len(boxes), len(scores), len(labels), len(trajs), len(traj_scores)
            )
            boxes = boxes[:num_predictions]
            scores = scores[:num_predictions]
            labels = labels[:num_predictions]
            trajs = trajs[:num_predictions]
            traj_scores = traj_scores[:num_predictions]

            hero = self.hero_actor
            hero_transform = hero.get_transform()
            hero_location = hero_transform.location
            forward = hero_transform.get_forward_vector()
            right = hero_transform.get_right_vector()
            global2lidar = np.asarray(tick_data["global2lidar"], dtype=np.float64)
            actors = list(CarlaDataProvider.get_world().get_actors().filter("vehicle.*"))
            actors += list(
                CarlaDataProvider.get_world().get_actors().filter(
                    "walker.pedestrian.*"
                )
            )
            nearby = []
            for actor in actors:
                if actor.id == hero.id:
                    continue
                transform = actor.get_transform()
                location = transform.location
                dx = location.x - hero_location.x
                dy = location.y - hero_location.y
                dz = location.z - hero_location.z
                distance = math.sqrt(dx * dx + dy * dy + dz * dz)
                if distance > self.diag_actor_radius:
                    continue
                world_right_handed = np.asarray(
                    [location.x, -location.y, location.z, 1.0], dtype=np.float64
                )
                model_lidar = global2lidar @ world_right_handed
                relative = [
                    float(dx * right.x + dy * right.y + dz * right.z),
                    float(dx * forward.x + dy * forward.y + dz * forward.z),
                    float(dz),
                ]
                match = {
                    "collision_actor_matched_to_prediction": False,
                    "matching_rule": "nearest decoded box center in model lidar XY",
                    "matching_threshold_m": self.diag_prediction_match_threshold,
                    "matching_distance": None,
                    "matching_iou": None,
                    "matched_prediction_index": None,
                    "match_reliable": False,
                    "prediction": None,
                }
                if num_predictions > 0:
                    distances = np.linalg.norm(
                        boxes[:, :2].astype(np.float64) - model_lidar[None, :2],
                        axis=-1,
                    )
                    prediction_index = int(np.argmin(distances))
                    matching_distance = float(distances[prediction_index])
                    reliable = matching_distance <= self.diag_prediction_match_threshold
                    match.update(
                        {
                            "collision_actor_matched_to_prediction": bool(reliable),
                            "matching_distance": matching_distance,
                            "matched_prediction_index": prediction_index,
                            "match_reliable": bool(reliable),
                        }
                    )
                    if reliable:
                        box = boxes[prediction_index]
                        label = int(labels[prediction_index])
                        mode_scores = traj_scores[prediction_index]
                        trusted_mode = int(np.argmax(mode_scores)) if mode_scores.size else None
                        match["prediction"] = {
                            "detection_score": float(scores[prediction_index]),
                            "classification": label,
                            "class_name": (
                                self.diag_class_names[label]
                                if 0 <= label < len(self.diag_class_names)
                                else None
                            ),
                            "instance_id": (
                                int(instance_ids[prediction_index])
                                if instance_ids is not None
                                and prediction_index < len(instance_ids)
                                else None
                            ),
                            "box_center": box[:3].tolist(),
                            "box_size": box[3:6].tolist(),
                            "heading": float(box[6]) if len(box) > 6 else None,
                            "velocity": box[7:9].tolist() if len(box) > 8 else None,
                            "future_trajectories": trajs[prediction_index].tolist(),
                            "motion_mode_scores": mode_scores.tolist(),
                            "trusted_motion_mode": trusted_mode,
                            "trusted_future": (
                                trajs[prediction_index, trusted_mode].tolist()
                                if trusted_mode is not None
                                else None
                            ),
                        }
                bbox = actor.bounding_box
                velocity = actor.get_velocity()
                nearby.append(
                    {
                        "actor_id": int(actor.id),
                        "actor_type": actor.type_id,
                        "distance_to_ego": float(distance),
                        "world_position": self._vector_for_diag(location),
                        "world_rotation": self._rotation_for_diag(transform.rotation),
                        "velocity": self._vector_for_diag(velocity),
                        "bounding_box_extent": self._vector_for_diag(bbox.extent),
                        "relative_position_in_ego_frame": relative,
                        "position_in_model_lidar_frame": model_lidar[:3].tolist(),
                        "prediction_match": match,
                    }
                )
            nearby.sort(key=lambda item: item["distance_to_ego"])
            return {
                "coordinate_convention": "model lidar XY; x=lateral, y=forward",
                "decoded_prediction_count": int(num_predictions),
                "actors": nearby,
            }
        except Exception as exc:
            return {"error": str(exc), "actors": []}

    def _traffic_light_for_diag(self):
        try:
            if not self.hero_actor.is_at_traffic_light():
                return {"at_traffic_light": False, "state": None}
            light = self.hero_actor.get_traffic_light()
            state = self.hero_actor.get_traffic_light_state()
            return {
                "at_traffic_light": True,
                "state": str(state),
                "id": int(light.id) if light is not None else None,
            }
        except Exception as exc:
            return {"error": str(exc)}

    def _route_progress_for_diag(self, position):
        """Estimate monotonic progress by projecting onto the original route."""
        points = getattr(self, "diag_route_points", None)
        if points is None or len(points) < 2:
            return None
        position = np.asarray(position, dtype=np.float64)[:2]
        starts = points[:-1]
        segments = points[1:] - starts
        segment_length_sq = np.sum(segments * segments, axis=1)
        valid = segment_length_sq > 1e-12
        if not np.any(valid):
            return None
        fractions = np.zeros_like(segment_length_sq)
        fractions[valid] = np.clip(
            np.sum((position - starts[valid]) * segments[valid], axis=1)
            / segment_length_sq[valid],
            0.0,
            1.0,
        )
        projections = starts + fractions[:, None] * segments
        distances = np.linalg.norm(projections - position, axis=1)
        progress_distance = (
            self.diag_route_cumulative[:-1]
            + fractions * self.diag_route_segment_lengths
        )
        progress_percent = 100.0 * progress_distance / self.diag_route_total_length
        # Prefer the nearest projection that does not jump substantially
        # backwards at intersections, then enforce monotonic logged progress.
        eligible = progress_percent >= self.diag_last_route_progress - 1.0
        if np.any(eligible):
            candidate_indices = np.flatnonzero(eligible)
            index = candidate_indices[np.argmin(distances[eligible])]
        else:
            index = int(np.argmin(distances))
        current = float(np.clip(progress_percent[index], 0.0, 100.0))
        self.diag_last_route_progress = max(
            self.diag_last_route_progress, current
        )
        return self.diag_last_route_progress

    def _write_diag_tick(self, timestamp, tick_data, control, output, metric_info):
        if not self.diag_enabled:
            return
        desired_speed = self.pid_metadata.get("desired_speed")
        if tick_data["speed"] < 0.1 and desired_speed is not None and desired_speed > 0.5:
            self.diag_low_speed_frames += 1
        else:
            self.diag_low_speed_frames = 0

        final_plan = output.get("final_planning")
        raw_plan = output.get("final_planning_raw", final_plan)
        adapter_aux = output.get("adapter_aux")
        route_progress = self._route_progress_for_diag(tick_data["pos"])
        planning_traj = self._plan_stats(final_plan)
        planning_traj_raw = self._plan_stats(raw_plan)
        hero_transform = self.hero_actor.get_transform()
        hero_bbox = self.hero_actor.bounding_box
        nearby_actor_predictions = self._nearby_actor_predictions_for_diag(
            tick_data, output
        )
        record = {
            **self.diag_route_info,
            "run": self.diag_run_info,
            "tick": int(self.step),
            "frame": int(self.step),
            "timestamp": float(timestamp),
            "sim_time": float(self.step / frame_rate),
            "route_progress": route_progress,
            "route_progress_source": "original_route_polyline_projection",
            "ego_speed": float(tick_data["speed"]),
            "ego_world_position": self._vector_for_diag(hero_transform.location),
            "ego_world_rotation": self._rotation_for_diag(hero_transform.rotation),
            "ego_acceleration": self._json_safe(metric_info.get("acceleration")),
            "ego_bounding_box_extent": self._vector_for_diag(hero_bbox.extent),
            "global2lidar": self._json_safe(tick_data["global2lidar"]),
            "ego2global": self._json_safe(tick_data["ego2global"]),
            "control": {
                "throttle": float(control.throttle),
                "brake": float(control.brake),
                "steer": float(control.steer),
            },
            "pid": {
                "desired_speed": self._json_safe(desired_speed),
                "delta": self._json_safe(self.pid_metadata.get("delta")),
                "angle_final": self._json_safe(self.pid_metadata.get("angle_final")),
                "target_speed": self._json_safe(desired_speed),
                "controller_target_point": self._json_safe(
                    self.pid_metadata.get("target")
                ),
                "controller_aim_point": self._json_safe(
                    self.pid_metadata.get("aim")
                ),
            },
            "command": self._json_safe(self.pid_metadata.get("command")),
            "local_command_xy": self._json_safe(self.pid_metadata.get("local_command_xy")),
            "final_planning": planning_traj,
            "raw_y0": planning_traj_raw,
            "planning_traj": planning_traj,
            "planning_traj_raw": planning_traj_raw,
            "adapter_aux": self._adapter_aux_for_diag(adapter_aux),
            "planning_score": self._planning_score_for_diag(output),
            "traffic_light": self._traffic_light_for_diag(),
            "nearest_agent": self._nearest_agent_for_diag(),
            "nearby_actor_predictions": nearby_actor_predictions,
            "blocked_proxy": {
                "low_speed_frames": int(self.diag_low_speed_frames),
                "low_speed_seconds": float(self.diag_low_speed_frames / frame_rate),
                "flag_10s": bool(self.diag_low_speed_frames >= 10 * frame_rate),
            },
            "metric_info": self._json_safe(metric_info),
        }
        self.diag_buffer.append(
            json.dumps(self._json_safe(record), ensure_ascii=False)
        )
        if len(self.diag_buffer) >= self.diag_flush_interval:
            self._flush_diag_buffer()

    def _flush_diag_buffer(self):
        if not getattr(self, "diag_enabled", False):
            return
        if not getattr(self, "diag_buffer", None):
            return
        with open(self.diag_path, "a") as stream:
            stream.write("\n".join(self.diag_buffer) + "\n")
        self.diag_buffer.clear()

    def setup(self, path_to_conf_file):
        self.track = autonomous_agent.Track.SENSORS
        self.steer_step = 0
        self.last_moving_status = 0
        self.last_moving_step = -1
        self.last_steer = 0
        conf_parts = path_to_conf_file.split('+')
        self.config_path = conf_parts[0]
        self.ckpt_path = conf_parts[1]
        # Two evaluator variants are used in this workspace:
        #   current SparseDriveV2: config+ckpt+route_save_name+gpu_rank
        #   Bench2Drive-main:     config+ckpt+run_tag+route_save_name
        # Bench2Drive-main mutates agent_config across routes, so always prefer
        # the latest non-numeric tail as the route save_name.
        tail = conf_parts[-1] if conf_parts else ""
        if tail.lstrip("-").isdigit() and len(conf_parts) >= 4:
            self.save_name = conf_parts[-2]
            self.gpu_rank = int(tail)
        else:
            self.save_name = tail if len(conf_parts) >= 4 else conf_parts[2]
            self.gpu_rank = int(os.environ.get("GPU_RANK", 0))
        self.step = -1
        self.wall_start = time.time()
        self.initialized = False
        cfg = Config.fromfile(self.config_path)
        self.cfg = cfg
        self.pidcontroller = PIDController(cfg.get("pid_config", None))
        if cfg.get("save_interval") is not None:
            self.save_interval = cfg.get("save_interval")
        else:
            self.save_interval = save_interval
        self.disable_visualization = (
            os.environ.get("SPARSEDRIVE_DISABLE_VIS", "0") == "1"
        )
        self.p8_policy_mode = os.environ.get("SPARSEDRIVE_P8_POLICY", "off").strip().lower()
        if self.p8_policy_mode not in ("off", "p8"):
            raise ValueError(
                "SPARSEDRIVE_P8_POLICY must be unset/off/P8; "
                f"got {self.p8_policy_mode!r}"
            )
        self.p8_policy = None
        self.p8_rule_path = os.environ.get("SPARSEDRIVE_P8_RULE_PATH")
        self.p8_log_dir = os.environ.get("SPARSEDRIVE_P8_LOG_DIR")
        self.p8_diagnostics = os.environ.get("SPARSEDRIVE_P8_DIAGNOSTICS", "0") == "1"
        if self.p8_policy_mode == "p8":
            if not self.p8_rule_path:
                raise RuntimeError(
                    "SPARSEDRIVE_P8_POLICY=P8 requires SPARSEDRIVE_P8_RULE_PATH "
                    "pointing to a frozen deployable P8 spec. No silent fallback "
                    "to baseline is allowed."
                )
            from team_code.p8_live_policy import P8LivePolicy

            self.p8_policy = P8LivePolicy.from_json(self.p8_rule_path)
            self.p8_policy.assert_deployable_for_live()
        self.diag_enabled = os.environ.get("SPARSEDRIVE_DIAG", "0") == "1"
        self.diag_actor_radius = float(
            os.environ.get("SPARSEDRIVE_DIAG_ACTOR_RADIUS", "80.0")
        )
        self.diag_prediction_match_threshold = float(
            os.environ.get("SPARSEDRIVE_DIAG_MATCH_THRESHOLD", "4.0")
        )
        self.diag_flush_interval = max(
            1, int(os.environ.get("SPARSEDRIVE_DIAG_FLUSH_INTERVAL", "10"))
        )
        self.diag_buffer = []
        self.diag_class_names = list(cfg.get("class_names", []))
        self.diag_dt = float(
            cfg.model.head.motion_plan_head.get("adapter_dt", 0.5)
            if hasattr(cfg.model.head, "motion_plan_head")
            else 0.5
        )
        self.diag_low_speed_frames = 0
        self.diag_route_info = self._parse_route_save_name(self.save_name)
        head_cfg = cfg.model.head.motion_plan_head
        self.diag_run_info = {
            "experiment_name": os.environ.get(
                "SPARSEDRIVE_EXPERIMENT_NAME", pathlib.Path(self.config_path).stem
            ),
            "repeat_id": os.environ.get("SPARSEDRIVE_REPEAT_ID"),
            "run_start_time": os.environ.get("SPARSEDRIVE_START_TIME"),
            "config": self.config_path,
            "checkpoint": self.ckpt_path,
            "carla_server_port": int(
                os.environ.get("SPARSEDRIVE_CARLA_PORT", "-1")
            ),
            "traffic_manager_port_requested": int(
                os.environ.get("SPARSEDRIVE_TM_PORT_REQUESTED", "-1")
            ),
            "traffic_manager_port_actual": int(
                CarlaDataProvider.get_traffic_manager_port()
            ),
            "carla_server_seed": None,
            "traffic_manager_seed": int(
                os.environ.get("SPARSEDRIVE_TM_SEED", "0")
            ),
            "scenario_runner_random_seed": int(
                getattr(CarlaDataProvider, "_random_seed", 2000)
            ),
            "python_random_seed_configured": None,
            "numpy_random_seed_configured": None,
            "pytorch_random_seed_configured": None,
            "numpy_state_key_at_agent_setup": int(np.random.get_state()[1][0]),
            "torch_initial_seed_at_agent_setup": int(torch.initial_seed()),
            "uncontrolled_randomness": [
                "CARLA server has no seed argument in the current launcher",
                "Python random is not explicitly seeded",
                "global NumPy random is not explicitly seeded",
                "PyTorch random is not explicitly seeded",
                "GPU kernels and CARLA actor scheduling may remain nondeterministic",
            ],
            "adapter_inference_scale_s": head_cfg.get(
                "adapter_inference_scale_s", 1.0
            ),
            "adapter_inference_scale_d": head_cfg.get(
                "adapter_inference_scale_d", 1.0
            ),
            "adapter_inference_temporal_envelope": head_cfg.get(
                "adapter_inference_temporal_envelope",
                [1.0, 1.0, 1.0, 1.0, 1.0, 1.0],
            ),
            "adapter_tangent_min_displacement": head_cfg.get(
                "adapter_tangent_min_displacement", 1e-3
            ),
            "adapter_enable_tangent_fallback": head_cfg.get(
                "adapter_enable_tangent_fallback", False
            ),
            "use_rescore": bool(
                cfg.model.head.motion_plan_head.planning_decoder.get(
                    "use_rescore", False
                )
            ),
            "freeze_sparsedrive_backbone": bool(
                cfg.model.get("freeze_sparsedrive_backbone", False)
            ),
            "p8_policy_mode": self.p8_policy_mode,
            "p8_rule_path": self.p8_rule_path,
            "p8_diagnostics": self.p8_diagnostics,
        }
        if self.diag_enabled:
            diag_dir = pathlib.Path(
                os.environ.get("SPARSEDRIVE_DIAG_DIR", "close_loop_log/diagnostics")
            )
            diag_dir.mkdir(parents=True, exist_ok=True)
            self.diag_path = diag_dir / f"{self.save_name}.jsonl"
            suffix = 1
            while self.diag_path.exists():
                self.diag_path = diag_dir / f"{self.save_name}.{suffix}.jsonl"
                suffix += 1

        if hasattr(cfg, "plugin"):
            if cfg.plugin:
                import importlib

                if hasattr(cfg, "plugin_dir"):
                    plugin_dir = cfg.plugin_dir
                    _module_dir = os.path.dirname(plugin_dir)
                    _module_dir = _module_dir.split("/")
                    _module_path = _module_dir[0]

                    for m in _module_dir[1:]:
                        _module_path = _module_path + "." + m
                    print(_module_path)
                    plg_lib = importlib.import_module(_module_path)
                else:
                    # import dir is the dirpath for the config file
                    _module_dir = os.path.dirname(args.config)
                    _module_dir = _module_dir.split("/")
                    _module_path = _module_dir[0]
                    for m in _module_dir[1:]:
                        _module_path = _module_path + "." + m
                    print(_module_path)
                    plg_lib = importlib.import_module(_module_path)
  
        model = build_detector(cfg.model, train_cfg=cfg.get('train_cfg'), test_cfg=cfg.get('test_cfg'))
        checkpoint = load_checkpoint(model, self.ckpt_path, map_location='cpu', strict=True)
        self.model = MMDataParallel(model, device_ids=[self.gpu_rank])
        self.device = next(self.model.module.parameters()).device
        self.model.eval()
        self.test_pipeline = []
        for test_pipeline in cfg.test_pipeline:
            if test_pipeline["type"] not in ['LoadMultiViewImageFromFilesInCeph','LoadMultiViewImageFromFiles',]:
                self.test_pipeline.append(test_pipeline)
        self.test_pipeline = Compose(self.test_pipeline)
        self.data_aug_conf = cfg.data_aug_conf

        self.save_path = pathlib.Path(f'close_loop_log/save/{self.save_name}')
        self.save_path.mkdir(parents=True, exist_ok=True)
        (self.save_path / 'meta').mkdir(exist_ok=True)

        plot_choices = dict(
            bev_pred = False,
            bev_gt = False,
            cam_pred = True,
            cam_gt = False,
            bevcam_pred = True,
            det = True,
            track = False,
            motion = True,
            map = True,
            planning = True,
            path = False,
            target_point = False,
            route = False,
            speed = True,
            det_attn_weight = True,
            map_attn_weight = True,
        )
        if self.disable_visualization:
            self.visualizer = None
        else:
            if Visualizer is None:
                raise ModuleNotFoundError(
                    "tools.visualization.visualize is required unless "
                    "SPARSEDRIVE_DISABLE_VIS=1 is set"
                )
            self.visualizer = Visualizer(
                plot_choices,
                self.save_path,
                planning_key=cfg.get("anchor_reference_group", "spatial"),
            )
   
        self.lidar2cam = {
        'CAM_FRONT':np.array([[ 1.  ,  0.  ,  0.  ,  0.  ],
                                [ 0.  ,  0.  ,  1.  ,  0.  ],
                                [ 0.  , -1.  ,  0.  ,  0.  ],
                                [ 0.  , -0.24, -1.19,  1.  ]]),
        'CAM_FRONT_RIGHT':np.array([[ 0.57357644,  0.        ,  0.81915204,  0.        ],
                                    [-0.81915204,  0.        ,  0.57357644,  0.        ],
                                    [ 0.        , -1.        ,  0.        ,  0.        ],
                                    [ 0.22517331, -0.24      , -0.82909407,  1.        ]]),
        'CAM_FRONT_LEFT':np.array([[ 0.57357644,  0.        , -0.81915204,  0.        ],
                                    [ 0.81915204,  0.        ,  0.57357644,  0.        ],
                                    [ 0.        , -1.        ,  0.        ,  0.        ],
                                    [-0.22517331, -0.24      , -0.82909407,  1.        ]]),
        'CAM_BACK':np.array([[-1.00000000e+00,  0.00000000e+00,  1.22464680e-16, 0.00000000e+00],
                            [-1.22464680e-16,  0.00000000e+00, -1.00000000e+00, 0.00000000e+00],
                            [ 0.00000000e+00, -1.00000000e+00,  0.00000000e+00, 0.00000000e+00],
                            [-1.97168135e-16, -2.40000000e-01, -1.61000000e+00, 1.00000000e+00]]),
        'CAM_BACK_LEFT':np.array([[-0.34202014,  0.        , -0.93969262,  0.        ],
                                    [ 0.93969262,  0.        , -0.34202014,  0.        ],
                                    [ 0.        , -1.        ,  0.        ,  0.        ],
                                    [-0.25388956, -0.24      , -0.49288953,  1.        ]]),
        'CAM_BACK_RIGHT':np.array([[-0.34202014,  0.        ,  0.93969262,  0.        ],
                                    [-0.93969262,  0.        , -0.34202014,  0.        ],
                                    [ 0.        , -1.        ,  0.        ,  0.        ],
                                    [ 0.25388956, -0.24      , -0.49288953,  1.        ]])
        }
        self.cam_intrinsic = {
        'CAM_FRONT': np.array([[1.14251841e+03, 0.00000000e+00, 8.00000000e+02],
                            [0.00000000e+00, 1.14251841e+03, 4.50000000e+02],
                            [0.00000000e+00, 0.00000000e+00, 1.00000000e+00]]),
        'CAM_FRONT_RIGHT': np.array([[1.14251841e+03, 0.00000000e+00, 8.00000000e+02],
                                    [0.00000000e+00, 1.14251841e+03, 4.50000000e+02],
                                    [0.00000000e+00, 0.00000000e+00, 1.00000000e+00]]),
        'CAM_FRONT_LEFT': np.array([[1.14251841e+03, 0.00000000e+00, 8.00000000e+02],
                                    [0.00000000e+00, 1.14251841e+03, 4.50000000e+02],
                                    [0.00000000e+00, 0.00000000e+00, 1.00000000e+00]]),
        'CAM_BACK':np.array([[560.16603057,   0.        , 800.        ],
                            [  0.        , 560.16603057, 450.        ],
                            [  0.        ,   0.        ,   1.        ]]),
        'CAM_BACK_LEFT':np.array([[1.14251841e+03, 0.00000000e+00, 8.00000000e+02],
                                    [0.00000000e+00, 1.14251841e+03, 4.50000000e+02],
                                    [0.00000000e+00, 0.00000000e+00, 1.00000000e+00]]),
        'CAM_BACK_RIGHT':np.array([[1.14251841e+03, 0.00000000e+00, 8.00000000e+02],
                                    [0.00000000e+00, 1.14251841e+03, 4.50000000e+02],
                                    [0.00000000e+00, 0.00000000e+00, 1.00000000e+00]]),
        }

        self.lidar2img = {}
        for key, value in self.cam_intrinsic.items():
            transform_matrix = np.eye(3)
            transform_matrix[:2, :2] *= resize_scale
            intrinsic = transform_matrix @ value
            self.cam_intrinsic[key] = intrinsic

            viewpad = np.eye(4)
            viewpad[: intrinsic.shape[0], : intrinsic.shape[1]] = intrinsic
            lidar2cam = self.lidar2cam[key]
            self.lidar2img[key] = viewpad @ lidar2cam.T

        self.lidar2ego = np.array([[ 0. ,  1. ,  0. , -0.39],
                                   [-1. ,  0. ,  0. ,  0.  ],
                                   [ 0. ,  0. ,  1. ,  1.84],
                                   [ 0. ,  0. ,  0. ,  1.  ]])
        
        self.bev_extrinsic = np.array([[1.0,  0.0,  0.0,  0.0], 
                                      [0.0, -1.0,  0.0,  0.0], 
                                      [0.0,  0.0, -1.0, 50.0], 
                                      [0.0,  0.0,  0.0,  1.0]])
        self.bev_intrinsic = np.array([[548.993771650447, 0.0, 256.0, 0], [0.0, 548.993771650447, 256.0, 0], [0.0, 0.0, 1.0, 0], [0, 0, 0, 1.0]])
        self.bev2img = self.bev_intrinsic @ self.bev_extrinsic

        self.clock = Clock() 

        self.stuck_detector = 0
        self.forced_move = 0

    def _init(self):
        # try:
        #     locx, locy = self._global_plan_world_coord[0][0].location.x, self._global_plan_world_coord[0][0].location.y
        #     lon, lat = self._global_plan[0][0]['lon'], self._global_plan[0][0]['lat']
        #     EARTH_RADIUS_EQUA = 6378137.0
        #     def equations(vars):
        #         x, y = vars
        #         eq1 = lon * math.cos(x * math.pi / 180) - (locx * x * 180) / (math.pi * EARTH_RADIUS_EQUA) - math.cos(x * math.pi / 180) * y
        #         eq2 = math.log(math.tan((lat + 90) * math.pi / 360)) * EARTH_RADIUS_EQUA * math.cos(x * math.pi / 180) + locy - math.cos(x * math.pi / 180) * EARTH_RADIUS_EQUA * math.log(math.tan((90 + x) * math.pi / 360))
        #         return [eq1, eq2]
        #     initial_guess = [0, 0]
        #     solution = fsolve(equations, initial_guess)
        #     self.lat_ref, self.lon_ref = solution[0], solution[1]
        # except Exception as e:
        #     print(e, flush=True)
        #     self.lat_ref, self.lon_ref = 0, 0     
        self.lat_ref, self.lon_ref = _get_latlon_ref(CarlaDataProvider.get_world()) 
        self._route_planner = RoutePlanner(4.0, 50.0, lat_ref=self.lat_ref, lon_ref=self.lon_ref)
        self._route_planner.set_route(self._global_plan, True)
        if getattr(self, "_plan_gps_HACK", None):
            self.diag_route_points = np.asarray(
                [
                    self._route_planner.gps_to_location(
                        np.asarray([point["lat"], point["lon"]])
                    )
                    for point, _ in self._plan_gps_HACK
                ],
                dtype=np.float64,
            )
        else:
            self.diag_route_points = np.asarray(
                [item[0] for item in self._route_planner.route], dtype=np.float64
            )
        if len(self.diag_route_points) > 1:
            self.diag_route_segment_lengths = np.linalg.norm(
                self.diag_route_points[1:] - self.diag_route_points[:-1], axis=1
            )
            self.diag_route_cumulative = np.concatenate(
                [np.zeros(1), np.cumsum(self.diag_route_segment_lengths)]
            )
            self.diag_route_total_length = max(
                float(self.diag_route_cumulative[-1]), 1e-12
            )
        else:
            self.diag_route_segment_lengths = np.zeros(0, dtype=np.float64)
            self.diag_route_cumulative = np.zeros(1, dtype=np.float64)
            self.diag_route_total_length = 1e-12
        self.diag_last_route_progress = 0.0
        self._route_planner_far = RoutePlanner(4.0, 50.0, lat_ref=self.lat_ref, lon_ref=self.lon_ref)
        self._route_planner_far.set_route(self._global_plan_far, True)
        self.initialized = True
        self.metric_info = {}

    def sensors(self):
        W = int(1600 * resize_scale)
        H = int(900 * resize_scale)

        sensors =[
                # camera rgb
                {
                    'type': 'sensor.camera.rgb',
                    'x': 0.80, 'y': 0.0, 'z': 1.60,
                    'roll': 0.0, 'pitch': 0.0, 'yaw': 0.0,
                    'width': W, 'height': H, 'fov': 70,
                    'id': 'CAM_FRONT'
                },
                {
                    'type': 'sensor.camera.rgb',
                    'x': 0.27, 'y': -0.55, 'z': 1.60,
                    'roll': 0.0, 'pitch': 0.0, 'yaw': -55.0,
                    'width': W, 'height': H, 'fov': 70,
                    'id': 'CAM_FRONT_LEFT'
                },
                {
                    'type': 'sensor.camera.rgb',
                    'x': 0.27, 'y': 0.55, 'z': 1.60,
                    'roll': 0.0, 'pitch': 0.0, 'yaw': 55.0,
                    'width': W, 'height': H, 'fov': 70,
                    'id': 'CAM_FRONT_RIGHT'
                },
                {
                    'type': 'sensor.camera.rgb',
                    'x': -2.0, 'y': 0.0, 'z': 1.60,
                    'roll': 0.0, 'pitch': 0.0, 'yaw': 180.0,
                    'width': W, 'height': H, 'fov': 110,
                    'id': 'CAM_BACK'
                },
                {
                    'type': 'sensor.camera.rgb',
                    'x': -0.32, 'y': -0.55, 'z': 1.60,
                    'roll': 0.0, 'pitch': 0.0, 'yaw': -110.0,
                    'width': W, 'height': H, 'fov': 70,
                    'id': 'CAM_BACK_LEFT'
                },
                {
                    'type': 'sensor.camera.rgb',
                    'x': -0.32, 'y': 0.55, 'z': 1.60,
                    'roll': 0.0, 'pitch': 0.0, 'yaw': 110.0,
                    'width': W, 'height': H, 'fov': 70,
                    'id': 'CAM_BACK_RIGHT'
                },
                # imu
                {
                    'type': 'sensor.other.imu',
                    'x': -1.4, 'y': 0.0, 'z': 0.0,
                    'roll': 0.0, 'pitch': 0.0, 'yaw': 0.0,
                    'sensor_tick': 0.05,
                    'id': 'IMU'
                },
                # gps
                {
                    'type': 'sensor.other.gnss',
                    'x': -1.4, 'y': 0.0, 'z': 0.0,
                    'roll': 0.0, 'pitch': 0.0, 'yaw': 0.0,
                    'sensor_tick': 0.01,
                    'id': 'GPS'
                },
                # speed
                {
                    'type': 'sensor.speedometer',
                    'reading_frequency': 20,
                    'id': 'SPEED'
                },
                # lidar
                {   'type': 'sensor.lidar.ray_cast',
                    'x': -0.39, 'y': 0.0, 'z': 1.84,
                    'roll': 0.0, 'pitch': 0.0, 'yaw': 0.0,
                    'range': 85,
                    'rotation_frequency': 10,
                    'channels': 64,
                    'points_per_second': 600000,
                    'dropoff_general_rate': 0.0,
                    'dropoff_intensity_limit': 0.0,
                    'dropoff_zero_intensity': 0.0,
                    'id': 'LIDAR_TOP'
                },
            ]
        if IS_BENCH2DRIVE:
            sensors += [
                    {	
                        'type': 'sensor.camera.rgb',
                        'x': 0.0, 'y': 0.0, 'z': 50.0,
                        'roll': 0.0, 'pitch': -90.0, 'yaw': 0.0,
                        'width': 512, 'height': 512, 'fov': 5 * 10.0,
                        'id': 'bev'
                    }]
        return sensors

    def tick(self, input_data):
        self.step += 1
        encode_param = [int(cv2.IMWRITE_JPEG_QUALITY), 20]
        imgs = {}
        for cam in CAMERAS:
            img = input_data[cam][1][:, :, :3]
            _, img = cv2.imencode('.jpg', img, encode_param)
            img = cv2.imdecode(img, cv2.IMREAD_COLOR)
            imgs[cam] = img

        bev = cv2.cvtColor(input_data['bev'][1][:, :, :3], cv2.COLOR_BGR2RGB)
        gps = input_data['GPS'][1][:2]
        speed = input_data['SPEED'][1]['speed']
        compass = input_data['IMU'][1][-1]
        acceleration = input_data['IMU'][1][:3]
        angular_velocity = input_data['IMU'][1][3:6]
  
        lidar = CarlaDataProvider.get_world().get_actors().filter('*sensor.lidar.ray_cast*')[0]
        world2lidar = lidar.get_transform().get_inverse_matrix()
        world2lidar = lefthand_ego_to_lidar @ world2lidar @ left2right
        lidar2global =  self.invert_pose(world2lidar)
        ego2global = self.invert_pose(world2lidar) @ self.invert_pose(self.lidar2ego)
        global2ego = self.lidar2ego @ world2lidar
        pos = np.copy(ego2global[0:2, 3])
        pos[1] *= -1

        # pos_ = self.gps_to_location(gps)
        near_node, near_command = self._route_planner.run_step(pos)
        far_node, far_command = self._route_planner_far.run_step(pos)

        if (math.isnan(compass) == True): #It can happen that the compass sends nan for a few frames
            compass = 0.0
            acceleration = np.zeros(3)
            angular_velocity = np.zeros(3)

        result = {
            'imgs': imgs,
            'gps': gps,
            'pos':pos,
            'speed': speed,
            'compass': compass,
            'bev': bev,
            'acceleration':acceleration,
            'angular_velocity':angular_velocity,
            'command_near':near_command,
            'command_near_xy':near_node,
            'command_far':far_command,
            'command_far_xy':far_node,
            'lidar2global': lidar2global,
            'global2lidar': world2lidar,
            'ego2global': ego2global,
            'global2ego': global2ego,
        }
        
        return result
    
    @torch.no_grad()
    def run_step(self, input_data, timestamp):
        if not self.initialized:
            self._init()
        self.clock.count("start")
        tick_data = self.tick(input_data)
        self.clock.count("tick")

        results = {}
        results['timestamp'] = self.step / frame_rate
        results['img'] = []
        results['lidar2img'] = []
        results['lidar2cam'] = []
        results['cam_intrinsic'] = []
        for cam in CAMERAS:
            results['img'].append(tick_data['imgs'][cam])
            results['lidar2img'].append(self.lidar2img[cam])
            results['lidar2cam'].append(self.lidar2cam[cam])
            results['cam_intrinsic'].append(copy.deepcopy(self.cam_intrinsic[cam]))

        results["bev_img"] = tick_data["bev"]        
        results["bev2img"] = self.bev2img
        results["bev_extrinsic"] = self.bev_extrinsic
        results["bev_intrinsic"] = self.bev_intrinsic
        results["lidar2global"] = tick_data["lidar2global"]
        
        raw_theta = tick_data['compass']   if not np.isnan(tick_data['compass']) else 0
        ego_theta = -raw_theta + np.pi/2
        rotation = list(Quaternion(axis=[0, 0, 1], radians=ego_theta))
        can_bus = np.zeros(18)
        can_bus[0] = tick_data['pos'][0]
        can_bus[1] = -tick_data['pos'][1]
        can_bus[3:7] = rotation
        can_bus[7] = tick_data['speed']
        can_bus[10:13] = tick_data['acceleration']
        can_bus[11] *= -1
        can_bus[13:16] = -tick_data['angular_velocity']
        can_bus[16] = ego_theta
        can_bus[17] = ego_theta / np.pi * 180 
        results['can_bus'] = can_bus
        
        ego_status = np.zeros(10, dtype=np.float32)
        ego_status[:3] = np.array([tick_data['acceleration'][0],-tick_data['acceleration'][1],tick_data['acceleration'][2]])
        ego_status[3:6] = -np.array(tick_data['angular_velocity'])
        ego_status[6:9] = np.array([tick_data['speed'],0,0])
        results["ego_status"] = ego_status
        
        command = tick_data['command_near']
        if command < 0:
            command = 4
        command -= 1
        command_onehot = np.zeros(6)
        command_onehot[command] = 1

        results['gt_ego_fut_cmd'] = command_onehot
        theta_to_lidar = raw_theta

        def global2ego(point):
            ego2global = tick_data["ego2global"]
            ego_trans = ego2global[:3,3]
            point = np.array([point[0]-ego_trans[0],-point[1]-ego_trans[1]])
            rotation_matrix = np.array([[np.cos(theta_to_lidar),-np.sin(theta_to_lidar)],[np.sin(theta_to_lidar),np.cos(theta_to_lidar)]])
            local_point = rotation_matrix @ point
            return local_point

        local_command_xy = global2ego(tick_data['command_near_xy'])
        results['tp_near'] = local_command_xy
        local_command_xy_far = global2ego(tick_data['command_far_xy'])
        results['tp_far'] = local_command_xy_far

        local_route = []
        # for (global_point, _) in self._route_planner.pop_route:
        #     local_point = global2ego(global_point)
        #     local_route.append(local_point)
        for (global_point, _) in self._route_planner.route:
            local_point = global2ego(global_point)
            local_route.append(local_point)
        results["route"] = np.array(local_route)

        stacked_img = np.stack(results['img'], axis=-1)
        results['img_shape'] = stacked_img.shape
        results['ori_shape'] = stacked_img.shape
        results['pad_shape'] = stacked_img.shape

        aug_config = self.get_augmentation()
        results["aug_config"] = aug_config
        self.data = copy.deepcopy(results)
        results = self.test_pipeline(results)
        if "route" in results:
            self.data["route"] = results["route"]
        input_data_batch = mm_collate_to_batch_form([results], samples_per_gpu=1)

        for key, data in input_data_batch.items():
            if key != 'img_metas':
                if torch.is_tensor(data):
                    data = data.to(self.device)
        self.clock.count("data")
        output_data_batch = self.model(**input_data_batch)
        self.clock.count("model")

        output = output_data_batch[0]['img_bbox']
        if self.p8_policy_mode == "p8":
            missing = [
                key
                for key in ("p8_evidence", "r10_proposal")
                if key not in output
            ]
            if missing:
                raise RuntimeError(
                    "SPARSEDRIVE_P8_POLICY=P8 requested, but the current "
                    "model output does not expose live P8/R10 evidence required "
                    f"for safe candidate replacement: missing {missing}. "
                    "Refusing to silently fallback to baseline."
                )
        out_truck = self._to_numpy(output["final_planning"])
        if out_truck.ndim == 3 and out_truck.shape[0] == 1:
            out_truck = out_truck[0]
        
        steer_traj, throttle_traj, brake_traj, metadata_traj = self.pidcontroller.control_pid(out_truck, tick_data['speed'], local_command_xy)
        if brake_traj < 0.05: brake_traj = 0.0
        if throttle_traj > brake_traj: brake_traj = 0.0

        control = carla.VehicleControl()
        self.pid_metadata = metadata_traj
        self.pid_metadata['agent'] = 'only_traj'
        control.steer = np.clip(float(steer_traj), -1, 1)
        control.throttle = np.clip(float(throttle_traj), 0, 1)
        control.brake = np.clip(float(brake_traj), 0, 1)     
        self.pid_metadata['steer'] = control.steer
        self.pid_metadata['throttle'] = control.throttle
        self.pid_metadata['brake'] = control.brake
        self.pid_metadata['steer_traj'] = float(steer_traj)
        self.pid_metadata['throttle_traj'] = float(throttle_traj)
        self.pid_metadata['brake_traj'] = float(brake_traj)
        self.pid_metadata['plan'] = out_truck.tolist()
        if "planning" in output:
            self.pid_metadata["planning"] = self._to_numpy(output["planning"]).tolist()
        if "planning_score" in output:
            self.pid_metadata["planning_score"] = self._to_numpy(output["planning_score"]).tolist()
        self.pid_metadata['command'] = command
        self.pid_metadata['local_command_xy'] = local_command_xy
        self.result = output_data_batch[0]['img_bbox']
        self.result["control"] = control
        self.result["pid_metadata"] = self.pid_metadata

        metric_info = self.get_metric_info()
        self.metric_info[self.step] = metric_info
        self._write_diag_tick(timestamp, tick_data, control, output, metric_info)

        if not self.disable_visualization and self.step % self.save_interval == 0:
            self.save(tick_data)

        return control

    def save(self, tick_data):
        frame = self.step // self.save_interval
        self.data["index"] = self.step
        self.visualizer.add_vis(frame, self.data, self.result)

        outfile = open(self.save_path / 'meta' / ('%04d.pkl' % frame), 'wb')
        pickle.dump(self.pid_metadata, outfile)
        outfile.close()

        # metric info
        outfile = open(self.save_path / 'metric_info.json', 'w')
        json.dump(self.metric_info, outfile, indent=4)
        outfile.close()

    def destroy(self):
        self._flush_diag_buffer()
        del self.model
        torch.cuda.empty_cache()
        if self.visualizer is not None:
            self.visualizer.image2video()

    def gps_to_location(self, gps):
        EARTH_RADIUS_EQUA = 6378137.0
        # gps content: numpy array: [lat, lon, alt]
        lat, lon = gps
        scale = math.cos(self.lat_ref * math.pi / 180.0)
        my = math.log(math.tan((lat+90) * math.pi / 360.0)) * (EARTH_RADIUS_EQUA * scale)
        mx = (lon * (math.pi * EARTH_RADIUS_EQUA * scale)) / 180.0
        y = scale * EARTH_RADIUS_EQUA * math.log(math.tan((90.0 + self.lat_ref) * math.pi / 360.0)) - my
        x = mx - scale * self.lon_ref * math.pi * EARTH_RADIUS_EQUA / 180.0
        return np.array([x, y])

    def get_augmentation(self):
        H = 900 * resize_scale
        W = 1600 * resize_scale
        fH, fW = self.data_aug_conf["final_dim"]
        resize = max(fH / H, fW / W)
        resize_dims = (int(W * resize), int(H * resize))
        newW, newH = resize_dims
        crop_h = (
            int((1 - np.mean(self.data_aug_conf["bot_pct_lim"])) * newH)
            - fH
        )
        crop_w = int(max(0, newW - fW) / 2)
        crop = (crop_w, crop_h, crop_w + fW, crop_h + fH)
        flip = False
        rotate = 0
        rotate_3d = 0
        aug_config = {
            "resize": resize,
            "resize_dims": resize_dims,
            "crop": crop,
            "flip": flip,
            "rotate": rotate,
            "rotate_3d": rotate_3d,
        }
        return aug_config

    def invert_pose(self, pose):
        inv_pose = np.eye(4)
        inv_pose[:3, :3] = np.transpose(pose[:3, :3])
        inv_pose[:3, -1] = - inv_pose[:3, :3] @ pose[:3, -1]
        return inv_pose

def draw(input, step, cfg):
    img = input['img'].data[0][0, 0]
    projection_mat = input['projection_mat'].data[0, 0]
    key_points = torch.tensor([0, 10, -1.8])
    pts_extend = torch.cat(
        [key_points, torch.ones_like(key_points[..., :1])], dim=-1
    )
    points_2d = torch.matmul(
        projection_mat, pts_extend[..., None]
    ).squeeze(-1)
    points_2d = points_2d[..., :2] / torch.clamp(
        points_2d[..., 2:3], min=1e-5
    )
    print(points_2d)
    print(points_2d[0]/img.shape[2], points_2d[1]/img.shape[1])
    points_2d = points_2d.numpy()
    img = img.numpy().transpose(1, 2, 0).astype(np.uint8)
    img = img.copy()
    cv2.circle(img, (int(points_2d[0]), int(points_2d[1])), 5, (0, 0, 255))
    cv2.imwrite(f'vis/{resize_scale}_{cfg.data_aug_conf["final_dim"]}{step}.jpg', img)
