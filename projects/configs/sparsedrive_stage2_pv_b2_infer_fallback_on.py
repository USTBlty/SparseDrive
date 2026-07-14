_base_ = ["./sparsedrive_stage2_pv_b2_infer_original.py"]

model = dict(
    head=dict(
        motion_plan_head=dict(adapter_enable_tangent_fallback=True)
    )
)
