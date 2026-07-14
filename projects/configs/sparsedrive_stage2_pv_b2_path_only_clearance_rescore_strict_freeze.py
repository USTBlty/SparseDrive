_base_ = ["./sparsedrive_stage2_pv_path_only_v15_rescore_strict_freeze.py"]

work_dir = "work_dirs/sparsedrive_stage2_pv_b2_path_only_clearance_rescore_strict_freeze"

model = dict(
    head=dict(
        motion_plan_head=dict(
            adapter_lambda_plan=0.5,
            adapter_lambda_safe=1.0,
            adapter_safe_beta=0.1,
            adapter_safe_margin=2.0,
            adapter_near_margin=5.0,
            adapter_ego_radius=2.25,
            # Inference-only residual controls. Defaults preserve the trained
            # B2 trajectory exactly and do not affect loss or checkpoint keys.
            adapter_inference_scale_s=1.0,
            adapter_inference_scale_d=1.0,
            adapter_inference_temporal_envelope=[1.0, 1.0, 1.0, 1.0, 1.0, 1.0],
            adapter_tangent_min_displacement=1e-3,
            adapter_enable_tangent_fallback=False,
        )
    )
)
