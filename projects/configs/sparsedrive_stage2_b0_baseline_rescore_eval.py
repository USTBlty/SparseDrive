_base_ = ["./sparsedrive_stage2.py"]

work_dir = "work_dirs/sparsedrive_stage2_b0_baseline_rescore_eval"

model = dict(
    freeze_sparsedrive_backbone=False,
    head=dict(
        motion_plan_head=dict(
            enable_pv_residual_adapter=False,
        )
    ),
)
