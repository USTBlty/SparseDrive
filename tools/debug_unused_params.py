import argparse
import importlib
import os
from collections import Counter

from mmcv import Config, DictAction
from mmcv.parallel import MMDataParallel
from mmcv.runner import wrap_fp16_model
from mmdet.datasets import build_dataset
from mmdet.models import build_detector


def parse_args():
    parser = argparse.ArgumentParser(
        description="Map DDP parameter indices and optionally find parameters with no gradient."
    )
    parser.add_argument("config")
    parser.add_argument(
        "--indices",
        default="",
        help="DDP parameter indices, separated by comma or space.",
    )
    parser.add_argument(
        "--check-grad",
        action="store_true",
        help="Run one train batch and list parameters whose grad is None.",
    )
    parser.add_argument("--gpu", type=int, default=0)
    parser.add_argument("--max-print", type=int, default=300)
    parser.add_argument("--no-fp16", action="store_true")
    parser.add_argument(
        "--cfg-options",
        nargs="+",
        action=DictAction,
        help="Override config options, same style as tools/train.py.",
    )
    return parser.parse_args()


def import_plugin(cfg):
    if cfg.get("custom_imports", None):
        from mmcv.utils import import_modules_from_strings

        import_modules_from_strings(**cfg["custom_imports"])

    if not getattr(cfg, "plugin", False):
        return
    if not hasattr(cfg, "plugin_dir"):
        return

    plugin_dir = cfg.plugin_dir
    module_dir = os.path.dirname(plugin_dir)
    module_path = module_dir.replace("/", ".").replace("\\", ".")
    print(module_path)
    importlib.import_module(module_path)


def parse_index_list(text):
    if not text:
        return []
    for ch in ",;":
        text = text.replace(ch, " ")
    return [int(x) for x in text.split()]


def named_trainable_params(model):
    return [
        (idx, name, param)
        for idx, (name, param) in enumerate(model.named_parameters())
        if param.requires_grad
    ]


def print_index_mapping(model, indices):
    params = named_trainable_params(model)
    by_idx = {idx: (name, param) for idx, name, param in params}
    print(f"trainable parameter tensors: {len(params)}")
    for idx in indices:
        if idx not in by_idx:
            print(f"{idx}: <not found among trainable parameters>")
            continue
        name, param = by_idx[idx]
        print(f"{idx}: {name} {tuple(param.shape)}")


def summarize(names):
    def prefix(name, n):
        return ".".join(name.split(".")[:n])

    print("\nby top-level:")
    for key, count in Counter(prefix(x, 2) for x in names).most_common():
        print(f"{count:4d}  {key}")

    print("\nby module prefix:")
    for key, count in Counter(prefix(x, 4) for x in names).most_common(60):
        print(f"{count:4d}  {key}")


def find_no_grad_params(cfg, model, args):
    import torch

    from projects.mmdet3d_plugin.datasets import build_dataloader

    torch.cuda.set_device(args.gpu)
    model.cuda(args.gpu)
    model.train()

    if cfg.get("fp16", None) is not None and not args.no_fp16:
        wrap_fp16_model(model)

    for param in model.parameters():
        param.grad = None

    dataset = build_dataset(cfg.data.train)
    runner_type = cfg.runner["type"] if "runner" in cfg else "EpochBasedRunner"
    data_loader = build_dataloader(
        dataset,
        samples_per_gpu=1,
        workers_per_gpu=0,
        num_gpus=1,
        dist=False,
        shuffle=False,
        runner_type=runner_type,
    )

    data = next(iter(data_loader))
    model = MMDataParallel(model, device_ids=[args.gpu])
    outputs = model.train_step(data, None)
    loss = outputs["loss"]
    print(f"loss: {float(loss.detach().cpu())}")
    loss.backward()

    params = named_trainable_params(model.module)
    no_grad = [
        (idx, name, param)
        for idx, name, param in params
        if param.grad is None
    ]

    print(f"\nno-grad parameter tensors: {len(no_grad)} / {len(params)}")
    names = [name for _, name, _ in no_grad]
    summarize(names)

    print("\nno-grad details:")
    for idx, name, param in no_grad[: args.max_print]:
        print(f"{idx}: {name} {tuple(param.shape)}")
    if len(no_grad) > args.max_print:
        print(f"... truncated, pass --max-print {len(no_grad)} to print all")


def main():
    args = parse_args()
    cfg = Config.fromfile(args.config)
    if args.cfg_options is not None:
        cfg.merge_from_dict(args.cfg_options)

    import_plugin(cfg)

    # Parameter order is architectural; checkpoint loading is not needed and
    # avoiding init_weights keeps this diagnostic from reloading ResNet weights.
    if "pretrained" in cfg.model:
        cfg.model.pretrained = None
    if "img_backbone" in cfg.model and "pretrained" in cfg.model.img_backbone:
        cfg.model.img_backbone.pretrained = None

    model = build_detector(
        cfg.model,
        train_cfg=cfg.get("train_cfg"),
        test_cfg=cfg.get("test_cfg"),
    )

    indices = parse_index_list(args.indices)
    if indices:
        print_index_mapping(model, indices)

    if args.check_grad:
        find_no_grad_params(cfg, model, args)
    elif not indices:
        print_index_mapping(model, [])
        print("Pass --indices to map DDP indices, or --check-grad to run one batch.")


if __name__ == "__main__":
    main()
