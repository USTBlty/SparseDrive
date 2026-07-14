"""Optimizer constructors used by SparseDrive experiments."""

from mmcv.runner.optimizer import DefaultOptimizerConstructor
from mmcv.runner.optimizer.builder import OPTIMIZER_BUILDERS, OPTIMIZERS
from mmcv.utils import build_from_cfg


@OPTIMIZER_BUILDERS.register_module()
class RequiresGradOptimizerConstructor(DefaultOptimizerConstructor):
    """Build an optimizer from trainable parameters only.

    MMCV's default constructor may retain frozen parameters in optimizer param
    groups. Filtering here makes adapter-only training explicit and auditable.
    """

    def __call__(self, model):
        if hasattr(model, "module"):
            model = model.module
        optimizer_cfg = self.optimizer_cfg.copy()
        trainable_params = [param for param in model.parameters() if param.requires_grad]
        if not trainable_params:
            raise ValueError("No trainable parameters were found for the optimizer")
        optimizer_cfg["params"] = trainable_params
        return build_from_cfg(optimizer_cfg, OPTIMIZERS)
