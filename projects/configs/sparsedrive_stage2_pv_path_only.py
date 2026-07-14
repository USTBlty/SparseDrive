_base_ = ["./sparsedrive_stage2.py"]

work_dir = "work_dirs/sparsedrive_stage2_pv_adapter_path_only"
find_unused_parameters = True
num_epochs = 1
runner = dict(type="IterBasedRunner", max_iters=39128)
checkpoint_config = dict(interval=39128)
evaluation = dict(interval=39128)

model = dict(
    freeze_sparsedrive_backbone=True,
    head=dict(
        motion_plan_head=dict(
            enable_pv_residual_adapter=True,
            adapter_max_delta_s=0.5,
            adapter_max_delta_d=0.3,
            adapter_max_delta_v=0.0,
            adapter_lambda_res=1e-2,
            adapter_lambda_smooth=5e-2,
            adapter_lambda_vel=0.0,
            adapter_enable_path_residual=True,
            adapter_enable_velocity_residual=False,
        )
    ),
)

optimizer = dict(constructor="RequiresGradOptimizerConstructor")
