"""Single path-velocity residual adapter for a selected ego trajectory.

This module deliberately has no dependency on MMCV so its geometry, shapes and
backward pass can be tested with a plain PyTorch environment.
"""

from typing import Dict, Optional, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F


def compute_velocity_from_traj(y: torch.Tensor, dt: float = 0.5) -> torch.Tensor:
    """Compute a point-wise speed profile from an absolute XY trajectory."""
    if y.ndim != 3 or y.shape[-1] != 2:
        raise ValueError(f"y must have shape [B, T, 2], got {tuple(y.shape)}")
    if y.shape[1] < 2:
        return y.new_zeros(y.shape[:2])
    speed = torch.linalg.vector_norm(y[:, 1:] - y[:, :-1], dim=-1) / dt
    return torch.cat([speed, speed[:, -1:]], dim=1)


def build_anchor_frame(
    y: torch.Tensor, eps: float = 1e-6
) -> Tuple[torch.Tensor, torch.Tensor]:
    """Build per-point tangent and left normal vectors along ``y``."""
    tangent, normal, _ = build_anchor_frame_with_diagnostics(
        y,
        eps=eps,
        min_displacement=eps,
        enable_fallback=False,
    )
    return tangent, normal


def build_anchor_frame_with_diagnostics(
    y: torch.Tensor,
    eps: float = 1e-6,
    min_displacement: float = 1e-3,
    enable_fallback: bool = False,
) -> Tuple[torch.Tensor, torch.Tensor, Dict[str, torch.Tensor]]:
    """Build the legacy anchor frame and optional low-motion fallback.

    With ``enable_fallback=False`` the tangent construction is element-wise
    identical to the original V1 implementation. Diagnostics are computed in
    both modes; only an explicitly enabled fallback may alter the frame.
    """
    if y.ndim != 3 or y.shape[-1] != 2:
        raise ValueError(f"y must have shape [B, T, 2], got {tuple(y.shape)}")
    if min_displacement < 0:
        raise ValueError("min_displacement must be non-negative")
    if y.shape[1] < 2:
        displacement_norm = y.new_zeros(y.shape[:2])
        tangent = y.new_zeros(y.shape)
        tangent[..., 0] = 1.0
    else:
        diff = y[:, 1:] - y[:, :-1]
        diff = torch.cat([diff, diff[:, -1:]], dim=1)
        norm = torch.linalg.vector_norm(diff, dim=-1, keepdim=True)
        displacement_norm = norm.squeeze(-1)
        tangent = diff / norm.clamp_min(eps)
        fallback = torch.zeros_like(tangent)
        fallback[..., 0] = 1.0
        tangent = torch.where(norm > eps, tangent, fallback)

    low_motion_mask = displacement_norm < min_displacement
    tangent_fallback_mask = torch.zeros_like(low_motion_mask)
    if enable_fallback and y.shape[1] > 0:
        valid = ~low_motion_mask
        default_tangent = torch.zeros_like(tangent[:, 0])
        default_tangent[..., 0] = 1.0

        # For leading low-motion points, cache the nearest following valid
        # tangent. The forward pass below still gives previous valid tangents
        # priority whenever one exists.
        next_tangents = [None] * y.shape[1]
        next_valid_flags = [None] * y.shape[1]
        next_tangent = default_tangent
        has_next = torch.zeros_like(valid[:, 0])
        for step in range(y.shape[1] - 1, -1, -1):
            next_tangents[step] = next_tangent
            next_valid_flags[step] = has_next
            next_tangent = torch.where(
                valid[:, step, None], tangent[:, step], next_tangent
            )
            has_next = has_next | valid[:, step]

        fallback_steps = []
        previous_tangent = default_tangent
        has_previous = torch.zeros_like(valid[:, 0])
        for step in range(y.shape[1]):
            use_previous = low_motion_mask[:, step] & has_previous
            use_next = (
                low_motion_mask[:, step]
                & ~has_previous
                & next_valid_flags[step]
            )
            fallback_tangent = torch.where(
                use_previous[:, None],
                previous_tangent,
                torch.where(
                    use_next[:, None], next_tangents[step], default_tangent
                ),
            )
            step_tangent = torch.where(
                low_motion_mask[:, step, None],
                fallback_tangent,
                tangent[:, step],
            )
            fallback_steps.append(step_tangent)
            previous_tangent = torch.where(
                valid[:, step, None], tangent[:, step], previous_tangent
            )
            has_previous = has_previous | valid[:, step]
        tangent = torch.stack(fallback_steps, dim=1)
        tangent_fallback_mask = low_motion_mask

    normal = torch.stack([-tangent[..., 1], tangent[..., 0]], dim=-1)
    tangent_angle = torch.atan2(tangent[..., 1], tangent[..., 0])
    normal_angle = torch.atan2(normal[..., 1], normal[..., 0])
    tangent_angle_change = torch.zeros_like(tangent_angle)
    if y.shape[1] > 1:
        raw_angle_change = tangent_angle[:, 1:] - tangent_angle[:, :-1]
        tangent_angle_change[:, 1:] = torch.atan2(
            torch.sin(raw_angle_change), torch.cos(raw_angle_change)
        )
    diagnostics = {
        "segment_displacement_norm": displacement_norm,
        "tangent_angle": tangent_angle,
        "normal_angle": normal_angle,
        "tangent_angle_change": tangent_angle_change,
        "low_motion_mask": low_motion_mask,
        "tangent_fallback_mask": tangent_fallback_mask,
        "tangent_fallback_count": tangent_fallback_mask.sum(),
        "sample_tangent_fallback_count": tangent_fallback_mask.sum(dim=1),
    }
    return tangent, normal, diagnostics


def interpolate_ctrl(ctrl: torch.Tensor, num_steps: int) -> torch.Tensor:
    """Linearly interpolate control values from [B, M] to [B, T]."""
    if ctrl.ndim != 2:
        raise ValueError(f"ctrl must have shape [B, M], got {tuple(ctrl.shape)}")
    return F.interpolate(
        ctrl.unsqueeze(1), size=num_steps, mode="linear", align_corners=True
    ).squeeze(1)


class TrajectoryEncoder(nn.Module):
    def __init__(self, output_dim: int = 128):
        super().__init__()
        self.mlp = nn.Sequential(
            nn.Linear(3, 64),
            nn.GELU(),
            nn.Linear(64, output_dim),
            nn.GELU(),
        )

    def forward(self, y: torch.Tensor, velocity: torch.Tensor) -> torch.Tensor:
        traj_input = torch.cat([y, velocity.unsqueeze(-1)], dim=-1)
        return self.mlp(traj_input).mean(dim=1)


class EgoStateEncoder(nn.Module):
    def __init__(self, input_dim: int, output_dim: int = 64):
        super().__init__()
        self.encoder = nn.Sequential(
            nn.LayerNorm(input_dim),
            nn.Linear(input_dim, output_dim),
            nn.GELU(),
        )

    def forward(self, ego_state: torch.Tensor) -> torch.Tensor:
        return self.encoder(ego_state)


class ConditionFusion(nn.Module):
    def __init__(self, input_dim: int, hidden_dim: int = 256):
        super().__init__()
        self.fusion = nn.Sequential(
            nn.LayerNorm(input_dim),
            nn.Linear(input_dim, hidden_dim),
            nn.GELU(),
            nn.Linear(hidden_dim, hidden_dim),
            nn.GELU(),
        )

    def forward(self, *features: torch.Tensor) -> torch.Tensor:
        return self.fusion(torch.cat(features, dim=-1))


class SinglePVResidualAdapter(nn.Module):
    """Predict bounded longitudinal, lateral and velocity control residuals."""

    def __init__(
        self,
        hidden_dim: int = 256,
        num_ctrl: int = 4,
        max_delta_s: float = 1.5,
        max_delta_d: float = 0.75,
        max_delta_v: float = 1.0,
    ):
        super().__init__()
        self.num_ctrl = num_ctrl
        self.max_delta_s = max_delta_s
        self.max_delta_d = max_delta_d
        self.max_delta_v = max_delta_v
        self.net = nn.Sequential(
            nn.LayerNorm(hidden_dim),
            nn.Linear(hidden_dim, hidden_dim),
            nn.GELU(),
            nn.Linear(hidden_dim, hidden_dim),
            nn.GELU(),
            nn.Linear(hidden_dim, 3 * num_ctrl),
        )
        nn.init.zeros_(self.net[-1].weight)
        nn.init.zeros_(self.net[-1].bias)

    def forward(self, z: torch.Tensor) -> Tuple[torch.Tensor, ...]:
        raw_s, raw_d, raw_v = self.net(z).split(self.num_ctrl, dim=-1)
        delta_s_ctrl = self.max_delta_s * torch.tanh(raw_s)
        delta_d_ctrl = self.max_delta_d * torch.tanh(raw_d)
        delta_v_ctrl = self.max_delta_v * torch.tanh(raw_v)
        return delta_s_ctrl, delta_d_ctrl, delta_v_ctrl


def _scaled_residual_with_zero_bootstrap(
    residual: torch.Tensor, scale: torch.Tensor
) -> torch.Tensor:
    """Apply scale exactly in forward while avoiding a dead all-zero start.

    A zero output layer together with a zero gamma otherwise gives every adapter
    parameter zero gradient. The detached term is value-zero and is active only
    while gamma is exactly zero, so inference remains ``scale * residual``.
    """
    bootstrap = (scale.detach() == 0).to(dtype=residual.dtype)
    return scale * residual + bootstrap * (residual - residual.detach())


class PVResidualAdapterWrapper(nn.Module):
    # TODO(Version 2): add optional agent, route and rule-state encoders here.
    def __init__(
        self,
        h_plan_dim: int,
        ego_state_dim: int = 0,
        hidden_dim: int = 256,
        num_ctrl: int = 4,
        max_delta_s: float = 1.5,
        max_delta_d: float = 0.75,
        max_delta_v: float = 1.0,
        dt: float = 0.5,
        enable_path_residual: bool = True,
        enable_direct_delta_s: Optional[bool] = None,
        enable_direct_delta_d: Optional[bool] = None,
        enable_velocity_residual: bool = True,
        enable_velocity_to_path_coupling: bool = False,
        max_vel_path_shift: float = 0.75,
        use_soft_vel_path_bound: bool = True,
        inference_scale_s: float = 1.0,
        inference_scale_d: float = 1.0,
        inference_temporal_envelope: Optional[Tuple[float, ...]] = None,
        tangent_min_displacement: float = 1e-3,
        enable_tangent_fallback: bool = False,
    ):
        super().__init__()
        self.dt = dt
        self.enable_path_residual = enable_path_residual
        self.enable_direct_delta_s = (
            enable_path_residual
            if enable_direct_delta_s is None
            else enable_path_residual and enable_direct_delta_s
        )
        self.enable_direct_delta_d = (
            enable_path_residual
            if enable_direct_delta_d is None
            else enable_path_residual and enable_direct_delta_d
        )
        self.enable_velocity_residual = enable_velocity_residual
        self.enable_velocity_to_path_coupling = enable_velocity_to_path_coupling
        self.max_vel_path_shift = max_vel_path_shift
        self.use_soft_vel_path_bound = use_soft_vel_path_bound
        self.inference_scale_s = float(inference_scale_s)
        self.inference_scale_d = float(inference_scale_d)
        self.inference_temporal_envelope = (
            None
            if inference_temporal_envelope is None
            else tuple(float(value) for value in inference_temporal_envelope)
        )
        self.tangent_min_displacement = float(tangent_min_displacement)
        self.enable_tangent_fallback = bool(enable_tangent_fallback)
        if not torch.isfinite(torch.tensor(self.inference_scale_s)):
            raise ValueError("inference_scale_s must be finite")
        if not torch.isfinite(torch.tensor(self.inference_scale_d)):
            raise ValueError("inference_scale_d must be finite")
        self.traj_encoder = TrajectoryEncoder(128)
        self.ego_encoder = (
            EgoStateEncoder(ego_state_dim, 64) if ego_state_dim > 0 else None
        )
        fusion_dim = h_plan_dim + 128 + (64 if self.ego_encoder is not None else 0)
        self.condition_fusion = ConditionFusion(fusion_dim, hidden_dim)
        self.adapter = SinglePVResidualAdapter(
            hidden_dim=hidden_dim,
            num_ctrl=num_ctrl,
            max_delta_s=max_delta_s,
            max_delta_d=max_delta_d,
            max_delta_v=max_delta_v,
        )
        self.gamma_path = nn.Parameter(torch.tensor(0.0))
        self.gamma_vel = nn.Parameter(torch.tensor(0.0))

    def forward(
        self,
        y0: torch.Tensor,
        h_plan: torch.Tensor,
        ego_state: Optional[torch.Tensor] = None,
    ) -> Tuple[torch.Tensor, torch.Tensor, Dict[str, torch.Tensor]]:
        if h_plan.ndim != 2 or h_plan.shape[0] != y0.shape[0]:
            raise ValueError(
                f"h_plan must have shape [B, C], got {tuple(h_plan.shape)}"
            )
        v0 = compute_velocity_from_traj(y0, self.dt)
        tangent, normal, frame_aux = build_anchor_frame_with_diagnostics(
            y0,
            min_displacement=self.tangent_min_displacement,
            enable_fallback=self.enable_tangent_fallback,
        )
        features = [h_plan, self.traj_encoder(y0, v0)]
        if self.ego_encoder is not None:
            if ego_state is None:
                raise ValueError("ego_state is required when ego_state_dim > 0")
            features.append(self.ego_encoder(ego_state))
        z = self.condition_fusion(*features)

        delta_s_ctrl, delta_d_ctrl, delta_v_ctrl = self.adapter(z)
        num_steps = y0.shape[1]
        delta_s = interpolate_ctrl(delta_s_ctrl, num_steps)
        delta_d = interpolate_ctrl(delta_d_ctrl, num_steps)
        delta_v = interpolate_ctrl(delta_v_ctrl, num_steps)
        if not self.enable_direct_delta_s:
            delta_s = torch.zeros_like(delta_s)
        if not self.enable_direct_delta_d:
            delta_d = torch.zeros_like(delta_d)
        if not self.enable_velocity_residual:
            delta_v = torch.zeros_like(delta_v)

        scale_path = torch.tanh(self.gamma_path)
        scale_vel = torch.tanh(self.gamma_vel)
        if self.enable_direct_delta_s:
            direct_delta_s_for_path = _scaled_residual_with_zero_bootstrap(
                delta_s, scale_path
            )
        else:
            direct_delta_s_for_path = torch.zeros_like(delta_s)
        if self.enable_direct_delta_d:
            direct_delta_d_for_path = _scaled_residual_with_zero_bootstrap(
                delta_d, scale_path
            )
        else:
            direct_delta_d_for_path = torch.zeros_like(delta_d)

        if self.enable_velocity_residual:
            effective_delta_v_for_path = _scaled_residual_with_zero_bootstrap(
                delta_v, scale_vel
            )
            v_hat = torch.clamp(
                v0 + effective_delta_v_for_path,
                min=0.0,
            )
        else:
            effective_delta_v_for_path = torch.zeros_like(delta_v)
            v_hat = v0
            scale_vel = torch.zeros_like(scale_vel)

        if self.enable_velocity_to_path_coupling and self.enable_velocity_residual:
            delta_s_from_v_raw = torch.cumsum(
                effective_delta_v_for_path * self.dt, dim=1
            )
            if self.max_vel_path_shift > 0:
                max_shift = delta_s_from_v_raw.new_tensor(self.max_vel_path_shift)
                if self.use_soft_vel_path_bound:
                    delta_s_from_v = max_shift * torch.tanh(
                        delta_s_from_v_raw / max_shift
                    )
                else:
                    delta_s_from_v = delta_s_from_v_raw.clamp(
                        min=-self.max_vel_path_shift,
                        max=self.max_vel_path_shift,
                    )
                fraction_vel_path_bound_saturated = (
                    delta_s_from_v_raw.abs() >= 0.95 * max_shift
                ).float().mean()
            else:
                delta_s_from_v = delta_s_from_v_raw
                fraction_vel_path_bound_saturated = y0.new_zeros(())
        else:
            delta_s_from_v_raw = torch.zeros_like(delta_v)
            delta_s_from_v = torch.zeros_like(delta_v)
            fraction_vel_path_bound_saturated = y0.new_zeros(())

        effective_delta_s = scale_path * delta_s
        effective_delta_d = scale_path * delta_d
        effective_delta_v = scale_vel * delta_v
        total_effective_delta_s = effective_delta_s + delta_s_from_v
        if self.inference_temporal_envelope is None:
            temporal_envelope = y0.new_ones(num_steps)
        else:
            if len(self.inference_temporal_envelope) != num_steps:
                raise ValueError(
                    "inference_temporal_envelope length must match trajectory "
                    f"steps ({num_steps}), got {len(self.inference_temporal_envelope)}"
                )
            temporal_envelope = y0.new_tensor(self.inference_temporal_envelope)
        if not torch.isfinite(temporal_envelope).all():
            raise ValueError("inference_temporal_envelope must contain finite values")
        temporal_envelope = temporal_envelope.view(1, num_steps)
        inference_scale_s = y0.new_tensor(self.inference_scale_s)
        inference_scale_d = y0.new_tensor(self.inference_scale_d)

        # These are the actual residual values applied to the path after gamma,
        # independent s/d inference scaling and the fixed temporal envelope.
        scaled_effective_delta_s = (
            temporal_envelope * inference_scale_s * effective_delta_s
        )
        scaled_effective_delta_d = (
            temporal_envelope * inference_scale_d * effective_delta_d
        )
        scaled_delta_s_from_v = (
            temporal_envelope * inference_scale_s * delta_s_from_v
        )
        scaled_total_effective_delta_s = (
            scaled_effective_delta_s + scaled_delta_s_from_v
        )
        scaled_direct_delta_s_for_path = (
            temporal_envelope * inference_scale_s * direct_delta_s_for_path
        )
        scaled_direct_delta_d_for_path = (
            temporal_envelope * inference_scale_d * direct_delta_d_for_path
        )
        y_hat = (
            y0
            + scaled_direct_delta_s_for_path.unsqueeze(-1) * tangent
            + scaled_direct_delta_d_for_path.unsqueeze(-1) * normal
            + scaled_delta_s_from_v.unsqueeze(-1) * tangent
        )
        loss_res = delta_s.square().mean() + delta_d.square().mean() + delta_v.square().mean()
        if num_steps > 1:
            loss_smooth_1 = (delta_d[:, 1:] - delta_d[:, :-1]).square().mean()
            loss_smooth_1 = loss_smooth_1 + (delta_v[:, 1:] - delta_v[:, :-1]).square().mean()
        else:
            loss_smooth_1 = y0.new_zeros(())
        if num_steps > 2:
            d2 = delta_d[:, 2:] - 2 * delta_d[:, 1:-1] + delta_d[:, :-2]
            v2 = delta_v[:, 2:] - 2 * delta_v[:, 1:-1] + delta_v[:, :-2]
            loss_smooth_2 = d2.square().mean() + v2.square().mean()
        else:
            loss_smooth_2 = y0.new_zeros(())
        loss_smooth = loss_smooth_1 + loss_smooth_2
        v_from_yhat = compute_velocity_from_traj(y_hat, self.dt)
        mean_abs_v_from_yhat_minus_vhat = (v_from_yhat - v_hat).abs().mean()

        aux = {
            "v0": v0,
            "v_hat": v_hat,
            "v_from_yhat": v_from_yhat,
            "tangent": tangent,
            "normal": normal,
            **frame_aux,
            "delta_s": delta_s,
            "delta_d": delta_d,
            "delta_v": delta_v,
            "effective_delta_s": effective_delta_s,
            "effective_delta_d": effective_delta_d,
            "effective_delta_v": effective_delta_v,
            "delta_s_from_v_raw": delta_s_from_v_raw,
            "delta_s_from_v": delta_s_from_v,
            "total_effective_delta_s": total_effective_delta_s,
            "inference_scale_s": inference_scale_s,
            "inference_scale_d": inference_scale_d,
            "temporal_envelope": temporal_envelope.expand(y0.shape[0], -1),
            "scaled_effective_delta_s": scaled_effective_delta_s,
            "scaled_effective_delta_d": scaled_effective_delta_d,
            "scaled_delta_s_from_v": scaled_delta_s_from_v,
            "scaled_total_effective_delta_s": scaled_total_effective_delta_s,
            "delta_s_ctrl": delta_s_ctrl,
            "delta_d_ctrl": delta_d_ctrl,
            "delta_v_ctrl": delta_v_ctrl,
            "gamma_path": self.gamma_path,
            "gamma_vel": self.gamma_vel,
            "scale_path": scale_path,
            "scale_vel": scale_vel,
            "loss_res": loss_res,
            "loss_smooth": loss_smooth,
            "mean_abs_delta_s": delta_s.abs().mean(),
            "mean_abs_delta_d": delta_d.abs().mean(),
            "mean_abs_delta_v": delta_v.abs().mean(),
            "mean_abs_delta_s_from_v": delta_s_from_v.abs().mean(),
            "mean_abs_delta_s_from_v_raw": delta_s_from_v_raw.abs().mean(),
            "mean_abs_total_effective_delta_s": total_effective_delta_s.abs().mean(),
            "fraction_vel_path_bound_saturated": fraction_vel_path_bound_saturated,
            "mean_abs_v_from_yhat_minus_vhat": mean_abs_v_from_yhat_minus_vhat,
            "max_abs_delta_d": delta_d.abs().amax(),
            "max_abs_delta_v": delta_v.abs().amax(),
            "max_abs_delta_s_from_v": delta_s_from_v.abs().amax(),
            "max_abs_delta_s_from_v_raw": delta_s_from_v_raw.abs().amax(),
            "max_abs_total_effective_delta_s": total_effective_delta_s.abs().amax(),
            "mean_abs_effective_delta_s": effective_delta_s.abs().mean(),
            "max_abs_effective_delta_s": effective_delta_s.abs().amax(),
            "mean_abs_effective_delta_d": effective_delta_d.abs().mean(),
            "max_abs_effective_delta_d": effective_delta_d.abs().amax(),
            "mean_abs_effective_delta_v": effective_delta_v.abs().mean(),
            "max_abs_effective_delta_v": effective_delta_v.abs().amax(),
            "mean_abs_scaled_delta_s": scaled_total_effective_delta_s.abs().mean(),
            "max_abs_scaled_delta_s": scaled_total_effective_delta_s.abs().amax(),
            "mean_abs_scaled_delta_d": scaled_effective_delta_d.abs().mean(),
            "max_abs_scaled_delta_d": scaled_effective_delta_d.abs().amax(),
            "sample_mean_abs_delta_s": delta_s.abs().mean(dim=1),
            "sample_mean_abs_delta_d": delta_d.abs().mean(dim=1),
            "sample_mean_abs_delta_v": delta_v.abs().mean(dim=1),
            "sample_mean_abs_delta_s_from_v": delta_s_from_v.abs().mean(dim=1),
            "sample_mean_abs_delta_s_from_v_raw": delta_s_from_v_raw.abs().mean(dim=1),
            "sample_mean_abs_total_effective_delta_s": total_effective_delta_s.abs().mean(dim=1),
            "sample_fraction_vel_path_bound_saturated": (
                delta_s_from_v_raw.abs()
                >= 0.95 * delta_s_from_v_raw.new_tensor(self.max_vel_path_shift)
            ).float().mean(dim=1)
            if self.max_vel_path_shift > 0
            else delta_s_from_v_raw.new_zeros(delta_s_from_v_raw.shape[0]),
            "sample_mean_abs_v_from_yhat_minus_vhat": (v_from_yhat - v_hat).abs().mean(dim=1),
            "sample_max_abs_delta_s": delta_s.abs().amax(dim=1),
            "sample_max_abs_delta_d": delta_d.abs().amax(dim=1),
            "sample_max_abs_delta_v": delta_v.abs().amax(dim=1),
            "sample_max_abs_delta_s_from_v": delta_s_from_v.abs().amax(dim=1),
            "sample_max_abs_delta_s_from_v_raw": delta_s_from_v_raw.abs().amax(dim=1),
            "sample_max_abs_total_effective_delta_s": total_effective_delta_s.abs().amax(dim=1),
            "sample_mean_abs_effective_delta_s": effective_delta_s.abs().mean(dim=1),
            "sample_max_abs_effective_delta_s": effective_delta_s.abs().amax(dim=1),
            "sample_mean_abs_effective_delta_d": effective_delta_d.abs().mean(dim=1),
            "sample_max_abs_effective_delta_d": effective_delta_d.abs().amax(dim=1),
            "sample_mean_abs_effective_delta_v": effective_delta_v.abs().mean(dim=1),
            "sample_max_abs_effective_delta_v": effective_delta_v.abs().amax(dim=1),
            "sample_mean_abs_scaled_delta_s": scaled_total_effective_delta_s.abs().mean(dim=1),
            "sample_max_abs_scaled_delta_s": scaled_total_effective_delta_s.abs().amax(dim=1),
            "sample_mean_abs_scaled_delta_d": scaled_effective_delta_d.abs().mean(dim=1),
            "sample_max_abs_scaled_delta_d": scaled_effective_delta_d.abs().amax(dim=1),
            "mean_y_l2": torch.linalg.vector_norm(y_hat - y0, dim=-1).mean(),
        }
        return y_hat, v_hat, aux
