_base_ = ["./sparsedrive_stage2_pv_path_only_rescore_strict_freeze.py"]

work_dir = "work_dirs/sparsedrive_stage2_pv_path_only_v15_rescore_strict_freeze"

model = dict(
    head=dict(
        motion_plan_head=dict(
            adapter_enable_path_residual=True,
            adapter_enable_direct_delta_s=True,
            adapter_enable_direct_delta_d=True,
            adapter_enable_velocity_residual=False,
            adapter_enable_velocity_to_path_coupling=False,
            adapter_max_delta_v=0.0,
            adapter_lambda_vel=0.0,
        )
    )
)
