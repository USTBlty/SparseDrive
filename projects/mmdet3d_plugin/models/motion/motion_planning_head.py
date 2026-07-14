from typing import List, Optional, Tuple, Union
import warnings
import copy

import numpy as np
import cv2
import torch
import torch.nn as nn
import torch.nn.functional as F

from mmcv.utils import build_from_cfg, print_log
from mmcv.cnn import Linear, bias_init_with_prob
from mmcv.runner import BaseModule, force_fp32
from mmcv.cnn.bricks.registry import (
    ATTENTION,
    PLUGIN_LAYERS,
    POSITIONAL_ENCODING,
    FEEDFORWARD_NETWORK,
    NORM_LAYERS,
)
from mmdet.core import reduce_mean
from mmdet.models import HEADS
from mmdet.core.bbox.builder import BBOX_SAMPLERS, BBOX_CODERS
from mmdet.models import build_loss

from projects.mmdet3d_plugin.datasets.utils import box3d_to_corners
from projects.mmdet3d_plugin.core.box3d import *

from ..attention import gen_sineembed_for_position
from ..blocks import linear_relu_ln
from ..instance_bank import topk
from ..adapters import PVResidualAdapterWrapper, compute_velocity_from_traj


@HEADS.register_module()
class MotionPlanningHead(BaseModule):
    def __init__(
        self,
        fut_ts=12,
        fut_mode=6,
        ego_fut_ts=6,
        ego_fut_mode=3,
        num_cmd=3,
        motion_anchor=None,
        plan_anchor=None,
        embed_dims=256,
        decouple_attn=False,
        instance_queue=None,
        cond_encoder=None,
        operation_order=None,
        temp_graph_model=None,
        graph_model=None,
        cross_graph_model=None,
        norm_layer=None,
        ffn=None,
        refine_layer=None,
        motion_sampler=None,
        motion_loss_cls=None,
        motion_loss_reg=None,
        planning_sampler=None,
        plan_loss_cls=None,
        plan_loss_reg=None,
        plan_loss_status=None,
        motion_decoder=None,
        planning_decoder=None,
        moe_loss_weight=1.0,
        moe_log_interval=51,
        num_det=50,
        num_map=10,
        enable_pv_residual_adapter=False,
        adapter_num_ctrl=4,
        adapter_hidden_dim=256,
        adapter_max_delta_s=1.5,
        adapter_max_delta_d=0.75,
        adapter_max_delta_v=1.0,
        adapter_dt=0.5,
        adapter_lambda_plan=1.0,
        adapter_lambda_safe=0.0,
        adapter_lambda_res=1e-3,
        adapter_lambda_smooth=1e-2,
        adapter_lambda_vel=0.2,
        adapter_safe_beta=0.1,
        adapter_safe_margin=2.0,
        adapter_near_margin=5.0,
        adapter_ego_radius=2.25,
        adapter_enable_path_residual=True,
        adapter_enable_direct_delta_s=True,
        adapter_enable_direct_delta_d=True,
        adapter_enable_velocity_residual=True,
        adapter_enable_velocity_to_path_coupling=False,
        adapter_max_vel_path_shift=0.75,
        adapter_use_soft_vel_path_bound=True,
        adapter_inference_scale_s=1.0,
        adapter_inference_scale_d=1.0,
        adapter_inference_temporal_envelope=None,
        adapter_tangent_min_displacement=1e-3,
        adapter_enable_tangent_fallback=False,
    ):
        super(MotionPlanningHead, self).__init__()
        self.fut_ts = fut_ts
        self.fut_mode = fut_mode
        self.ego_fut_ts = ego_fut_ts
        self.ego_fut_mode = ego_fut_mode
        self.num_cmd = num_cmd

        self.decouple_attn = decouple_attn
        self.operation_order = operation_order

        # =========== build modules ===========
        def build(cfg, registry):
            if cfg is None:
                return None
            return build_from_cfg(cfg, registry)
        
        self.instance_queue = build(instance_queue, PLUGIN_LAYERS)
        self.cond_encoder = build(cond_encoder, PLUGIN_LAYERS)
        self.motion_sampler = build(motion_sampler, BBOX_SAMPLERS)
        self.planning_sampler = build(planning_sampler, BBOX_SAMPLERS)
        self.motion_decoder = build(motion_decoder, BBOX_CODERS)
        self.planning_decoder = build(planning_decoder, BBOX_CODERS)
        self.op_config_map = {
            "temp_gnn": [temp_graph_model, ATTENTION],
            "gnn": [graph_model, ATTENTION],
            "cross_gnn": [cross_graph_model, ATTENTION],
            "norm": [norm_layer, NORM_LAYERS],
            "ffn": [ffn, FEEDFORWARD_NETWORK],
            "refine": [refine_layer, PLUGIN_LAYERS],
        }
        self.layers = nn.ModuleList(
            [
                build(*self.op_config_map.get(op, [None, None]))
                for op in self.operation_order
            ]
        )
        self.embed_dims = embed_dims

        if self.decouple_attn:
            self.fc_before = nn.Linear(
                self.embed_dims, self.embed_dims * 2, bias=False
            )
            self.fc_after = nn.Linear(
                self.embed_dims * 2, self.embed_dims, bias=False
            )
        else:
            self.fc_before = nn.Identity()
            self.fc_after = nn.Identity()

        self.motion_loss_cls = build_loss(motion_loss_cls)
        self.motion_loss_reg = build_loss(motion_loss_reg)
        self.plan_loss_cls = build_loss(plan_loss_cls)
        self.plan_loss_reg = build_loss(plan_loss_reg)
        self.plan_loss_status = build_loss(plan_loss_status)

        # motion init
        motion_anchor = np.load(motion_anchor)
        self.motion_anchor = nn.Parameter(
            torch.tensor(motion_anchor, dtype=torch.float32),
            requires_grad=False,
        )
        self.motion_anchor_encoder = nn.Sequential(
            *linear_relu_ln(embed_dims, 1, 1),
            Linear(embed_dims, embed_dims),
        )

        # plan anchor init
        plan_anchor = np.load(plan_anchor)
        assert plan_anchor.shape[0] == self.num_cmd, (
            f"plan_anchor command dimension {plan_anchor.shape[0]} "
            f"does not match num_cmd={self.num_cmd}"
        )
        self.plan_anchor = nn.Parameter(
            torch.tensor(plan_anchor, dtype=torch.float32),
            requires_grad=False,
        )
        self.plan_anchor_encoder = nn.Sequential(
            *linear_relu_ln(embed_dims, 1, 1),
            Linear(embed_dims, embed_dims),
        )

        self.num_det = num_det
        self.num_map = num_map
        self.moe_loss_weight = moe_loss_weight
        self.moe_log_interval = moe_log_interval

        self.enable_pv_residual_adapter = enable_pv_residual_adapter
        self.adapter_lambda_plan = adapter_lambda_plan
        self.adapter_lambda_safe = adapter_lambda_safe
        self.adapter_lambda_res = adapter_lambda_res
        self.adapter_lambda_smooth = adapter_lambda_smooth
        self.adapter_lambda_vel = adapter_lambda_vel
        self.adapter_safe_beta = adapter_safe_beta
        self.adapter_safe_margin = adapter_safe_margin
        self.adapter_near_margin = adapter_near_margin
        self.adapter_ego_radius = adapter_ego_radius
        self.adapter_enable_path_residual = adapter_enable_path_residual
        self.adapter_enable_direct_delta_s = adapter_enable_direct_delta_s
        self.adapter_enable_direct_delta_d = adapter_enable_direct_delta_d
        self.adapter_enable_velocity_residual = adapter_enable_velocity_residual
        self.adapter_enable_velocity_to_path_coupling = (
            adapter_enable_velocity_to_path_coupling
        )
        self.adapter_max_vel_path_shift = adapter_max_vel_path_shift
        self.adapter_use_soft_vel_path_bound = adapter_use_soft_vel_path_bound
        self.adapter_inference_scale_s = adapter_inference_scale_s
        self.adapter_inference_scale_d = adapter_inference_scale_d
        self.adapter_inference_temporal_envelope = (
            adapter_inference_temporal_envelope
        )
        self.adapter_tangent_min_displacement = adapter_tangent_min_displacement
        self.adapter_enable_tangent_fallback = adapter_enable_tangent_fallback
        if self.enable_pv_residual_adapter:
            self.pv_adapter = PVResidualAdapterWrapper(
                h_plan_dim=embed_dims,
                ego_state_dim=10,
                hidden_dim=adapter_hidden_dim,
                num_ctrl=adapter_num_ctrl,
                max_delta_s=adapter_max_delta_s,
                max_delta_d=adapter_max_delta_d,
                max_delta_v=adapter_max_delta_v,
                dt=adapter_dt,
                enable_path_residual=adapter_enable_path_residual,
                enable_direct_delta_s=adapter_enable_direct_delta_s,
                enable_direct_delta_d=adapter_enable_direct_delta_d,
                enable_velocity_residual=adapter_enable_velocity_residual,
                enable_velocity_to_path_coupling=adapter_enable_velocity_to_path_coupling,
                max_vel_path_shift=adapter_max_vel_path_shift,
                use_soft_vel_path_bound=adapter_use_soft_vel_path_bound,
                inference_scale_s=adapter_inference_scale_s,
                inference_scale_d=adapter_inference_scale_d,
                inference_temporal_envelope=adapter_inference_temporal_envelope,
                tangent_min_displacement=adapter_tangent_min_displacement,
                enable_tangent_fallback=adapter_enable_tangent_fallback,
            )
        else:
            self.pv_adapter = None

        # Log counter for periodic expert utilization.
        self.register_buffer('_log_counter', torch.tensor(0, dtype=torch.long))

    def _apply_pv_residual_adapter(
        self,
        plan_cls,
        plan_reg,
        plan_query,
        det_output,
        motion_output,
        data,
    ):
        """Correct only the original decoder-selected planning trajectory."""
        bs, _, num_candidates, num_steps, _ = plan_reg.shape
        if num_candidates % self.num_cmd != 0:
            raise ValueError(
                f"{num_candidates} planning candidates cannot be split over "
                f"num_cmd={self.num_cmd}"
            )
        num_modes = num_candidates // self.num_cmd
        if "gt_ego_fut_cmd" not in data:
            raise KeyError(
                "PV residual adapter requires gt_ego_fut_cmd for command selection"
            )
        command = data["gt_ego_fut_cmd"].argmax(dim=-1)
        batch_idx = torch.arange(bs, device=plan_reg.device)
        scores = plan_cls.reshape(bs, self.num_cmd, num_modes)
        plan_reg_steps = plan_reg.reshape(
            bs, self.num_cmd, num_modes, num_steps, 2
        )
        plan_reg_abs = plan_reg_steps.cumsum(dim=-2)
        scores_for_cmd = scores[batch_idx, command]
        plan_reg_for_cmd = plan_reg_abs[batch_idx, command]
        if getattr(self.planning_decoder, "use_rescore", False):
            det_classification = det_output["classification"][-1].sigmoid()
            det_anchors = det_output["prediction"][-1]
            det_confidence = det_classification.max(dim=-1).values
            motion_cls = motion_output["classification"][-1].sigmoid()
            motion_reg = motion_output["prediction"][-1]
            scores_for_cmd = self.planning_decoder.rescore(
                scores_for_cmd,
                plan_reg_for_cmd,
                motion_cls,
                motion_reg,
                det_anchors,
                det_confidence,
            )

        mode_idx = scores_for_cmd.argmax(dim=-1)
        candidate_idx = command * num_modes + mode_idx

        y0 = plan_reg_for_cmd[batch_idx, mode_idx]
        plan_query = plan_query.reshape(bs, 1, self.num_cmd, num_modes, -1)
        h_plan = plan_query[batch_idx, 0, command, mode_idx]
        ego_state = data.get("ego_status")
        if ego_state is None:
            ego_state = y0.new_zeros(bs, 10)
        y_hat, v_hat, adapter_aux = self.pv_adapter(
            y0=y0,
            h_plan=h_plan,
            ego_state=ego_state,
        )

        adapter_aux["selected_command"] = command
        adapter_aux["selected_mode"] = mode_idx
        adapter_aux["selected_candidate"] = candidate_idx
        return y0, y_hat, v_hat, adapter_aux

    def init_weights(self):
        for i, op in enumerate(self.operation_order):
            if self.layers[i] is None:
                continue
            elif op != "refine":
                for p in self.layers[i].parameters():
                    if p.dim() > 1:
                        nn.init.xavier_uniform_(p)
        for m in self.modules():
            if hasattr(m, "init_weight"):
                m.init_weight()

    def get_motion_anchor(
        self, 
        classification, 
        prediction,
    ):
        cls_ids = classification.argmax(dim=-1)
        motion_anchor = self.motion_anchor[cls_ids]
        prediction = prediction.detach()
        return self._agent2lidar(motion_anchor, prediction)

    def _agent2lidar(self, trajs, boxes):
        yaw = torch.atan2(boxes[..., SIN_YAW], boxes[..., COS_YAW])
        cos_yaw = torch.cos(yaw)
        sin_yaw = torch.sin(yaw)
        rot_mat_T = torch.stack(
            [
                torch.stack([cos_yaw, sin_yaw]),
                torch.stack([-sin_yaw, cos_yaw]),
            ]
        )

        trajs_lidar = torch.einsum('abcij,jkab->abcik', trajs, rot_mat_T)
        return trajs_lidar

    def graph_model(
        self,
        index,
        query,
        key=None,
        value=None,
        query_pos=None,
        key_pos=None,
        **kwargs,
    ):
        if self.decouple_attn:
            query = torch.cat([query, query_pos], dim=-1)
            if key is not None:
                key = torch.cat([key, key_pos], dim=-1)
            query_pos, key_pos = None, None
        if value is not None:
            value = self.fc_before(value)
        return self.fc_after(
            self.layers[index](
                query,
                key,
                value,
                query_pos=query_pos,
                key_pos=key_pos,
                **kwargs,
            )
        )

    def forward(
        self, 
        det_output,
        map_output,
        feature_maps,
        metas,
        anchor_encoder,
        mask,
        anchor_handler,
    ):   
        # =========== det/map feature/anchor ===========
        instance_feature = det_output["instance_feature"]
        anchor_embed = det_output["anchor_embed"]
        det_classification = det_output["classification"][-1].sigmoid()
        det_anchors = det_output["prediction"][-1]
        det_confidence = det_classification.max(dim=-1).values
        _, (instance_feature_selected, anchor_embed_selected) = topk(
            det_confidence, self.num_det, instance_feature, anchor_embed
        )

        map_instance_feature = map_output["instance_feature"]
        map_anchor_embed = map_output["anchor_embed"]
        map_classification = map_output["classification"][-1].sigmoid()
        map_anchors = map_output["prediction"][-1]
        map_confidence = map_classification.max(dim=-1).values
        _, (map_instance_feature_selected, map_anchor_embed_selected) = topk(
            map_confidence, self.num_map, map_instance_feature, map_anchor_embed
        )

        # =========== get ego/temporal feature/anchor ===========
        bs, num_anchor, dim = instance_feature.shape
        (
            ego_feature,
            ego_anchor,
            temp_instance_feature,
            temp_anchor,
            temp_mask,
        ) = self.instance_queue.get(
            det_output,
            feature_maps,
            metas,
            bs,
            mask,
            anchor_handler,
        )
        ego_anchor_embed = anchor_encoder(ego_anchor)
        temp_anchor_embed = anchor_encoder(temp_anchor)
        temp_instance_feature = temp_instance_feature.flatten(0, 1)
        temp_anchor_embed = temp_anchor_embed.flatten(0, 1)
        temp_mask = temp_mask.flatten(0, 1)

        # =========== mode anchor init ===========
        motion_anchor = self.get_motion_anchor(det_classification, det_anchors)
        plan_anchor = torch.tile(
            self.plan_anchor[None], (bs, 1, 1, 1, 1)
        )

        # =========== mode query init ===========
        motion_mode_query = self.motion_anchor_encoder(gen_sineembed_for_position(motion_anchor[..., -1, :]))
        plan_pos = gen_sineembed_for_position(plan_anchor[..., -1, :])
        plan_mode_query = self.plan_anchor_encoder(plan_pos).flatten(1, 2).unsqueeze(1)
        cond_embedding = None
        if self.cond_encoder is not None:
            cond_embedding = self.cond_encoder(metas)
            if cond_embedding is not None:
                cond_embedding = cond_embedding.mean(dim=1)[:, None, None]

        # =========== cat instance and ego ===========
        instance_feature_selected = torch.cat([instance_feature_selected, ego_feature], dim=1)
        anchor_embed_selected = torch.cat([anchor_embed_selected, ego_anchor_embed], dim=1)

        instance_feature = torch.cat([instance_feature, ego_feature], dim=1)
        anchor_embed = torch.cat([anchor_embed, ego_anchor_embed], dim=1)

        # =================== forward the layers ====================
        motion_classification = []
        motion_prediction = []
        planning_classification = []
        planning_prediction = []
        planning_status = []
        aux_losses = []
        last_plan_query = None
        for i, op in enumerate(self.operation_order):
            if self.layers[i] is None:
                continue
            elif op == "temp_gnn":
                instance_feature = self.graph_model(
                    i,
                    instance_feature.flatten(0, 1).unsqueeze(1),
                    temp_instance_feature,
                    temp_instance_feature,
                    query_pos=anchor_embed.flatten(0, 1).unsqueeze(1),
                    key_pos=temp_anchor_embed,
                    key_padding_mask=temp_mask,
                )
                instance_feature = instance_feature.reshape(bs, num_anchor + 1, dim)
            elif op == "gnn":
                instance_feature = self.graph_model(
                    i,
                    instance_feature,
                    instance_feature_selected,
                    instance_feature_selected,
                    query_pos=anchor_embed,
                    key_pos=anchor_embed_selected,
                )
            elif op == "norm" or op == "ffn":
                instance_feature = self.layers[i](instance_feature)
                if op == "ffn" and hasattr(self.layers[i], 'get_aux_loss'):
                    aux_losses.append(self.layers[i].get_aux_loss())
            elif op == "cross_gnn":
                instance_feature = self.layers[i](
                    instance_feature,
                    key=map_instance_feature_selected,
                    query_pos=anchor_embed,
                    key_pos=map_anchor_embed_selected,
                )
            elif op == "refine":
                motion_query = motion_mode_query + (instance_feature + anchor_embed)[:, :num_anchor].unsqueeze(2)
                plan_query = plan_mode_query + (instance_feature + anchor_embed)[:, num_anchor:].unsqueeze(2) 
                if cond_embedding is not None:
                    plan_query = plan_query + cond_embedding
                (
                    motion_cls,
                    motion_reg,
                    plan_cls,
                    plan_reg,
                    plan_status,
                ) = self.layers[i](
                    motion_query,
                    plan_query,
                    instance_feature[:, num_anchor:],
                    anchor_embed[:, num_anchor:],
                )
                motion_classification.append(motion_cls)
                motion_prediction.append(motion_reg)
                planning_classification.append(plan_cls)
                planning_prediction.append(plan_reg)
                planning_status.append(plan_status)
                last_plan_query = plan_query
        
        self.instance_queue.cache_motion(instance_feature[:, :num_anchor], det_output, metas)
        self.instance_queue.cache_planning(instance_feature[:, num_anchor:], plan_status)

        motion_output = {
            "classification": motion_classification,
            "prediction": motion_prediction,
            "period": self.instance_queue.period,
            "anchor_queue": self.instance_queue.anchor_queue,
        }
        if aux_losses:
            motion_output['aux_loss'] = sum(aux_losses) / len(aux_losses)

        # Collect per-layer expert utilization stats (training only)
        if self.training:
            expert_stats = []
            for i, op in enumerate(self.operation_order):
                if op == "ffn" and hasattr(self.layers[i], 'get_expert_stats'):
                    stats = self.layers[i].get_expert_stats(reset=True)
                    if stats[0] is not None:
                        expert_stats.append(stats)
            if expert_stats:
                motion_output['expert_stats'] = expert_stats

        planning_traj_raw = None
        planning_traj = None
        adapter_v_hat = None
        adapter_aux = None
        planning_prediction_raw = planning_prediction
        if self.enable_pv_residual_adapter:
            if not planning_prediction or last_plan_query is None:
                raise RuntimeError("PV residual adapter requires a planning refine output")
            (
                planning_traj_raw,
                planning_traj,
                adapter_v_hat,
                adapter_aux,
            ) = self._apply_pv_residual_adapter(
                planning_classification[-1],
                planning_prediction[-1],
                last_plan_query,
                det_output,
                motion_output,
                metas,
            )

        planning_output = {
            "classification": planning_classification,
            "prediction": planning_prediction,
            "prediction_raw": planning_prediction_raw,
            "status": planning_status,
            "period": self.instance_queue.ego_period,
            "anchor_queue": self.instance_queue.ego_anchor_queue,
            "planning_traj_raw": planning_traj_raw,
            "planning_traj": planning_traj,
            "adapter_v_hat": adapter_v_hat,
            "adapter_aux": adapter_aux,
        }
        return motion_output, planning_output
    
    def loss(self,
        motion_model_outs, 
        planning_model_outs,
        data, 
        motion_loss_cache
    ):
        loss = {}
        motion_loss = self.loss_motion(motion_model_outs, data, motion_loss_cache)
        loss.update(motion_loss)
        planning_loss = self.loss_planning(planning_model_outs, data)
        loss.update(planning_loss)
        if 'aux_loss' in motion_model_outs and self.moe_loss_weight > 0:
            loss['moe_aux_loss'] = motion_model_outs['aux_loss'] * self.moe_loss_weight

        expert_stats = motion_model_outs.get('expert_stats')
        if expert_stats is not None:
            for layer_idx, (expert_load, _) in enumerate(expert_stats):
                for expert_idx, load in enumerate(expert_load):
                    loss[
                        f"moe_layer{layer_idx}_expert{expert_idx}_load"
                    ] = load.detach()

        # Periodic expert utilization logging.
        if self.training and self.moe_log_interval > 0:
            self._log_counter += 1
            if self._log_counter.item() % self.moe_log_interval == 0:
                self._log_expert_utilization(motion_model_outs)

        return loss

    def _log_expert_utilization(self, motion_model_outs):
        """Log per-layer expert token distribution."""
        expert_stats = motion_model_outs.get('expert_stats')
        if expert_stats is None:
            return
        for layer_idx, (expert_load, total_tokens) in enumerate(expert_stats):
            loads = [f"{l:.2f}" for l in expert_load.tolist()]
            print_log(
                f"[MoE Layer {layer_idx}] expert_load=[{', '.join(loads)}] "
                f"total_tokens={int(total_tokens)}",
                logger='mmdet',
            )

    @staticmethod
    def _batch_item(batch_value, index):
        if batch_value is None:
            return None
        if isinstance(batch_value, (list, tuple)):
            return batch_value[index]
        if torch.is_tensor(batch_value):
            return batch_value[index]
        if hasattr(batch_value, "data"):
            return MotionPlanningHead._batch_item(batch_value.data, index)
        return batch_value[index]

    def _compute_adapter_clearance_loss(self, y0, y_hat, data):
        """Differentiable point-to-agent-circle clearance proxy.

        Evaluation still uses the official box collision metric.  This loss is
        intentionally a small training-time safety proxy for the path residual.
        ``gt_agent_fut_trajs`` is a per-step displacement sequence in the same
        ego frame as planning waypoints, so future agent centers are obtained by
        ``gt_bboxes_3d[..., :2] + cumsum(gt_agent_fut_trajs)``.
        """
        zero = y_hat.new_zeros(())
        boxes_batch = data.get("gt_bboxes_3d")
        fut_batch = data.get("gt_agent_fut_trajs")
        mask_batch = data.get("gt_agent_fut_masks")
        if boxes_batch is None or fut_batch is None or mask_batch is None:
            return dict(
                loss_safe=zero,
                loss_clear=zero,
                loss_worse=zero,
                valid_count=zero,
                near_frac=zero,
                min_clear_y0=zero,
                min_clear_yhat=zero,
                mean_clear_y0=zero,
                mean_clear_yhat=zero,
            )

        safe_sum = zero
        clear_sum = zero
        worse_sum = zero
        valid_count = zero
        near_count = zero
        clear_y0_sum = zero
        clear_yhat_sum = zero
        min_clear_y0 = None
        min_clear_yhat = None
        bs, ego_steps = y_hat.shape[:2]
        safe_margin = y_hat.new_tensor(self.adapter_safe_margin)
        near_margin = y_hat.new_tensor(self.adapter_near_margin)
        beta = y_hat.new_tensor(self.adapter_safe_beta)
        ego_radius = y_hat.new_tensor(self.adapter_ego_radius)

        for b in range(bs):
            boxes = self._batch_item(boxes_batch, b)
            fut = self._batch_item(fut_batch, b)
            fut_mask = self._batch_item(mask_batch, b)
            if boxes is None or fut is None or fut_mask is None:
                continue
            if hasattr(boxes, "tensor"):
                boxes = boxes.tensor
            boxes = boxes.to(device=y_hat.device, dtype=y_hat.dtype)
            fut = fut.to(device=y_hat.device, dtype=y_hat.dtype)
            fut_mask = fut_mask.to(device=y_hat.device)
            if boxes.numel() == 0 or fut.numel() == 0:
                continue
            if fut.dim() != 3 or fut.shape[-1] < 2:
                continue
            num_agent = min(boxes.shape[0], fut.shape[0])
            if num_agent == 0:
                continue
            boxes = boxes[:num_agent]
            fut = fut[:num_agent]
            fut_mask = fut_mask[:num_agent]
            num_steps = min(ego_steps, fut.shape[1])
            if num_steps == 0:
                continue
            fut = fut[:, :num_steps, :2]
            if fut_mask.dim() == 3:
                fut_mask = fut_mask[..., 0]
            fut_mask = fut_mask[:, :num_steps].bool()
            if not fut_mask.any():
                continue

            agent_xy = boxes[:, None, :2] + fut.cumsum(dim=1)
            if boxes.shape[-1] > L:
                agent_radius = torch.linalg.vector_norm(
                    boxes[:, [W, L]].clamp_min(0.0), dim=-1
                ) * 0.5
            else:
                agent_radius = boxes.new_full((num_agent,), 2.25)
            radius = ego_radius + agent_radius[:, None]

            ego_y0 = y0[b, :num_steps, :2].unsqueeze(0)
            ego_yhat = y_hat[b, :num_steps, :2].unsqueeze(0)
            dist_y0 = torch.linalg.vector_norm(ego_y0 - agent_xy, dim=-1)
            dist_yhat = torch.linalg.vector_norm(ego_yhat - agent_xy, dim=-1)
            clear_y0 = dist_y0 - radius
            clear_yhat = dist_yhat - radius

            clear_loss = F.relu(safe_margin - clear_yhat).square()
            worse_loss = F.relu(clear_y0.detach() - clear_yhat).square()
            near_mask = clear_yhat.detach() < near_margin
            valid = fut_mask.to(dtype=y_hat.dtype)
            safe_loss = clear_loss + beta * near_mask.to(y_hat.dtype) * worse_loss

            safe_sum = safe_sum + (safe_loss * valid).sum()
            clear_sum = clear_sum + (clear_loss * valid).sum()
            worse_sum = worse_sum + (worse_loss * valid * near_mask.to(y_hat.dtype)).sum()
            valid_count = valid_count + valid.sum()
            near_count = near_count + (valid * near_mask.to(y_hat.dtype)).sum()
            clear_y0_sum = clear_y0_sum + (clear_y0 * valid).sum()
            clear_yhat_sum = clear_yhat_sum + (clear_yhat * valid).sum()

            valid_clear_y0 = clear_y0[fut_mask]
            valid_clear_yhat = clear_yhat[fut_mask]
            batch_min_y0 = valid_clear_y0.min()
            batch_min_yhat = valid_clear_yhat.min()
            min_clear_y0 = (
                batch_min_y0
                if min_clear_y0 is None
                else torch.minimum(min_clear_y0, batch_min_y0)
            )
            min_clear_yhat = (
                batch_min_yhat
                if min_clear_yhat is None
                else torch.minimum(min_clear_yhat, batch_min_yhat)
            )

        denom = valid_count.clamp_min(1.0)
        if min_clear_y0 is None:
            min_clear_y0 = zero
            min_clear_yhat = zero
        return dict(
            loss_safe=safe_sum / denom,
            loss_clear=clear_sum / denom,
            loss_worse=worse_sum / denom,
            valid_count=valid_count.detach(),
            near_frac=(near_count / denom).detach(),
            min_clear_y0=min_clear_y0.detach(),
            min_clear_yhat=min_clear_yhat.detach(),
            mean_clear_y0=(clear_y0_sum / denom).detach(),
            mean_clear_yhat=(clear_yhat_sum / denom).detach(),
        )

    @force_fp32(apply_to=("model_outs"))
    def loss_motion(self, model_outs, data, motion_loss_cache):
        cls_scores = model_outs["classification"]
        reg_preds = model_outs["prediction"]
        output = {}
        for decoder_idx, (cls, reg) in enumerate(
            zip(cls_scores, reg_preds)
        ):
            (
                cls_target, 
                cls_weight, 
                reg_pred, 
                reg_target, 
                reg_weight, 
                num_pos
            ) = self.motion_sampler.sample(
                reg,
                data["gt_agent_fut_trajs"],
                data["gt_agent_fut_masks"],
                motion_loss_cache,
            )
            num_pos = max(reduce_mean(num_pos), 1.0)

            cls = cls.flatten(end_dim=1)
            cls_target = cls_target.flatten(end_dim=1)
            cls_weight = cls_weight.flatten(end_dim=1)
            cls_loss = self.motion_loss_cls(cls, cls_target, weight=cls_weight, avg_factor=num_pos)

            reg_weight = reg_weight.flatten(end_dim=1)
            reg_pred = reg_pred.flatten(end_dim=1)
            reg_target = reg_target.flatten(end_dim=1)
            reg_weight = reg_weight.unsqueeze(-1)
            reg_pred = reg_pred.cumsum(dim=-2)
            reg_target = reg_target.cumsum(dim=-2)
            reg_loss = self.motion_loss_reg(
                reg_pred, reg_target, weight=reg_weight, avg_factor=num_pos
            )

            output.update(
                {
                    f"motion_loss_cls_{decoder_idx}": cls_loss,
                    f"motion_loss_reg_{decoder_idx}": reg_loss,
                }
            )

        return output

    @force_fp32(apply_to=("model_outs"))
    def loss_planning(self, model_outs, data):
        cls_scores = model_outs["classification"]
        reg_preds = model_outs["prediction"]
        sampler_reg_preds = model_outs.get("prediction_raw", reg_preds)
        status_preds = model_outs["status"]
        output = {}
        for decoder_idx, (cls, reg, sampler_reg, status) in enumerate(
            zip(cls_scores, reg_preds, sampler_reg_preds, status_preds)
        ):
            (
                cls,
                cls_target, 
                cls_weight, 
                reg_pred, 
                reg_target, 
                reg_weight, 
            ) = self.planning_sampler.sample(
                cls,
                sampler_reg,
                data['gt_ego_fut_trajs'],
                data['gt_ego_fut_masks'],
                data,
            )
            cls = cls.flatten(end_dim=1)
            cls_target = cls_target.flatten(end_dim=1)
            cls_weight = cls_weight.flatten(end_dim=1)
            cls_loss = self.plan_loss_cls(cls, cls_target, weight=cls_weight)

            reg_weight = reg_weight.flatten(end_dim=1)
            reg_pred = reg_pred.flatten(end_dim=1)
            reg_target = reg_target.flatten(end_dim=1)
            reg_weight = reg_weight.unsqueeze(-1)

            reg_loss = self.plan_loss_reg(
                reg_pred, reg_target, weight=reg_weight
            )
            if (
                decoder_idx == len(reg_preds) - 1
                and model_outs.get("adapter_aux") is not None
            ):
                gt_y = data["gt_ego_fut_trajs"].cumsum(dim=-2)
                gt_mask = data["gt_ego_fut_masks"].unsqueeze(-1)
                reg_loss = self.plan_loss_reg(
                    model_outs["planning_traj"], gt_y, weight=gt_mask
                )
                reg_loss = self.adapter_lambda_plan * reg_loss
            status_loss = self.plan_loss_status(status.squeeze(1), data['ego_status'])

            output.update(
                {
                    f"planning_loss_cls_{decoder_idx}": cls_loss,
                    f"planning_loss_reg_{decoder_idx}": reg_loss,
                    f"planning_loss_status_{decoder_idx}": status_loss,
                }
            )

        adapter_aux = model_outs.get("adapter_aux")
        if adapter_aux is not None:
            loss_res = adapter_aux["loss_res"]
            loss_smooth = adapter_aux["loss_smooth"]
            gt_y = data["gt_ego_fut_trajs"].cumsum(dim=-2)
            gt_v = compute_velocity_from_traj(gt_y, self.pv_adapter.dt)
            if self.adapter_lambda_safe > 0:
                safe_stats = self._compute_adapter_clearance_loss(
                    model_outs.get("planning_traj_raw", model_outs["planning_traj"]),
                    model_outs["planning_traj"],
                    data,
                )
            else:
                zero = gt_y.new_zeros(())
                safe_stats = dict(
                    loss_safe=zero,
                    loss_clear=zero,
                    loss_worse=zero,
                    valid_count=zero,
                    near_frac=zero,
                    min_clear_y0=zero,
                    min_clear_yhat=zero,
                    mean_clear_y0=zero,
                    mean_clear_yhat=zero,
                )
            if self.adapter_enable_velocity_residual and self.adapter_lambda_vel > 0:
                vel_error = F.smooth_l1_loss(
                    model_outs["adapter_v_hat"], gt_v, reduction="none"
                )
                vel_mask = data["gt_ego_fut_masks"].to(vel_error.dtype)
                loss_vel = (
                    (vel_error * vel_mask).sum() / vel_mask.sum().clamp_min(1.0)
                )
            else:
                loss_vel = gt_y.new_zeros(())
            output["adapter_loss_plan_weight"] = gt_y.new_tensor(
                self.adapter_lambda_plan
            )
            output["adapter_loss_safe"] = self.adapter_lambda_safe * safe_stats[
                "loss_safe"
            ]
            output["adapter_raw_loss_safe"] = safe_stats["loss_safe"].detach()
            output["adapter_raw_loss_clear"] = safe_stats["loss_clear"].detach()
            output["adapter_raw_loss_worse"] = safe_stats["loss_worse"].detach()
            output["adapter_safe_valid_count"] = safe_stats["valid_count"].detach()
            output["adapter_safe_near_frac"] = safe_stats["near_frac"].detach()
            output["adapter_min_clear_y0"] = safe_stats["min_clear_y0"].detach()
            output["adapter_min_clear_yhat"] = safe_stats["min_clear_yhat"].detach()
            output["adapter_mean_clear_y0"] = safe_stats["mean_clear_y0"].detach()
            output["adapter_mean_clear_yhat"] = safe_stats["mean_clear_yhat"].detach()
            output["adapter_loss_res"] = self.adapter_lambda_res * loss_res
            output["adapter_loss_smooth"] = self.adapter_lambda_smooth * loss_smooth
            output["adapter_loss_vel"] = self.adapter_lambda_vel * loss_vel
            output["adapter_gamma_path"] = adapter_aux["gamma_path"].detach()
            output["adapter_scale_path"] = adapter_aux["scale_path"].detach()
            output["adapter_gamma_vel"] = adapter_aux["gamma_vel"].detach()
            output["adapter_scale_vel"] = adapter_aux["scale_vel"].detach()
            for key in (
                "mean_abs_delta_s",
                "mean_abs_delta_d",
                "mean_abs_delta_v",
                "mean_abs_delta_s_from_v",
                "max_abs_delta_s_from_v",
                "mean_abs_delta_s_from_v_raw",
                "max_abs_delta_s_from_v_raw",
                "fraction_vel_path_bound_saturated",
                "mean_abs_total_effective_delta_s",
                "max_abs_total_effective_delta_s",
                "mean_abs_v_from_yhat_minus_vhat",
                "max_abs_delta_d",
                "max_abs_delta_v",
                "mean_abs_effective_delta_s",
                "max_abs_effective_delta_s",
                "mean_abs_effective_delta_d",
                "max_abs_effective_delta_d",
                "mean_abs_effective_delta_v",
                "max_abs_effective_delta_v",
                "mean_abs_scaled_delta_s",
                "max_abs_scaled_delta_s",
                "mean_abs_scaled_delta_d",
                "max_abs_scaled_delta_d",
                "tangent_fallback_count",
                "mean_y_l2",
            ):
                output[f"adapter_{key}"] = adapter_aux[key].detach()

        return output

    @force_fp32(apply_to=("model_outs"))
    def post_process(
        self, 
        det_output,
        motion_output,
        planning_output,
        data,
    ):
        motion_result = self.motion_decoder.decode(
            det_output["classification"],
            det_output["prediction"],
            det_output.get("instance_id"),
            det_output.get("quality"),
            motion_output,
        )
        planning_result = self.planning_decoder.decode(
            det_output,
            motion_output,
            planning_output, 
            data,
        )

        if planning_output.get("adapter_aux") is not None:
            scalar_aux_keys = (
                "gamma_path",
                "gamma_vel",
                "scale_path",
                "scale_vel",
                "inference_scale_s",
                "inference_scale_d",
                "mean_abs_delta_s",
                "mean_abs_delta_d",
                "mean_abs_delta_v",
                "mean_abs_delta_s_from_v",
                "max_abs_delta_s_from_v",
                "mean_abs_delta_s_from_v_raw",
                "max_abs_delta_s_from_v_raw",
                "fraction_vel_path_bound_saturated",
                "mean_abs_total_effective_delta_s",
                "max_abs_total_effective_delta_s",
                "mean_abs_v_from_yhat_minus_vhat",
                "max_abs_delta_d",
                "max_abs_delta_v",
                "mean_y_l2",
                "effective_delta_s",
                "effective_delta_d",
                "effective_delta_v",
                "scaled_effective_delta_s",
                "scaled_effective_delta_d",
                "scaled_delta_s_from_v",
                "scaled_total_effective_delta_s",
                "delta_s_from_v",
                "delta_s_from_v_raw",
                "total_effective_delta_s",
                "mean_abs_effective_delta_s",
                "max_abs_effective_delta_s",
                "mean_abs_effective_delta_d",
                "max_abs_effective_delta_d",
                "mean_abs_effective_delta_v",
                "max_abs_effective_delta_v",
                "mean_abs_scaled_delta_s",
                "max_abs_scaled_delta_s",
                "mean_abs_scaled_delta_d",
                "max_abs_scaled_delta_d",
                "sample_mean_abs_scaled_delta_s",
                "sample_max_abs_scaled_delta_s",
                "sample_mean_abs_scaled_delta_d",
                "sample_max_abs_scaled_delta_d",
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
                "sample_mean_abs_delta_s",
                "sample_mean_abs_delta_d",
                "sample_mean_abs_delta_v",
                "sample_mean_abs_delta_s_from_v",
                "sample_mean_abs_delta_s_from_v_raw",
                "sample_mean_abs_total_effective_delta_s",
                "sample_fraction_vel_path_bound_saturated",
                "sample_mean_abs_v_from_yhat_minus_vhat",
                "sample_max_abs_delta_s",
                "sample_max_abs_delta_d",
                "sample_max_abs_delta_v",
                "sample_max_abs_delta_s_from_v",
                "sample_max_abs_delta_s_from_v_raw",
                "sample_max_abs_total_effective_delta_s",
                "sample_mean_abs_effective_delta_s",
                "sample_max_abs_effective_delta_s",
                "sample_mean_abs_effective_delta_d",
                "sample_max_abs_effective_delta_d",
                "sample_mean_abs_effective_delta_v",
                "sample_max_abs_effective_delta_v",
                "selected_command",
                "selected_mode",
                "selected_candidate",
            )
            adapter_aux = planning_output["adapter_aux"]
            for b, result in enumerate(planning_result):
                result["final_planning"] = planning_output[
                    "planning_traj"
                ][b].detach().cpu()
                result["final_planning_raw"] = planning_output[
                    "planning_traj_raw"
                ][b].detach().cpu()
                result["adapter_v_hat"] = planning_output[
                    "adapter_v_hat"
                ][b].detach().cpu()
                result["adapter_aux"] = {
                    key: (
                        adapter_aux[key][b].detach().cpu()
                        if adapter_aux[key].ndim > 0
                        else adapter_aux[key].detach().cpu()
                    )
                    for key in scalar_aux_keys
                }

        return motion_result, planning_result
