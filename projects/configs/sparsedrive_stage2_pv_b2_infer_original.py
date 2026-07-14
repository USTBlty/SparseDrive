_base_ = ["./sparsedrive_stage2_pv_b2_path_only_clearance_rescore_strict_freeze.py"]

model = dict(
    head=dict(
        motion_plan_head=dict(
            adapter_inference_scale_s=1.0,
            adapter_inference_scale_d=1.0,
            adapter_inference_temporal_envelope=[1.0, 1.0, 1.0, 1.0, 1.0, 1.0],
            adapter_enable_tangent_fallback=False,
        )
    )
)
