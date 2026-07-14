_base_ = ["./sparsedrive_stage2_pv_b2_infer_original.py"]

model = dict(head=dict(motion_plan_head=dict(adapter_inference_scale_s=0.25)))
