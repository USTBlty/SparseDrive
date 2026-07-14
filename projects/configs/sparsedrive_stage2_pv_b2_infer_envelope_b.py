_base_ = ["./sparsedrive_stage2_pv_b2_infer_original.py"]

model = dict(
    head=dict(
        motion_plan_head=dict(
            adapter_inference_temporal_envelope=[0.2, 0.35, 0.5, 0.65, 0.8, 1.0]
        )
    )
)
