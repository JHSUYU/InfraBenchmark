




import torch
from ..config import FleetrainInferenceConfig

from fleetrain.ops.op_builder import InferenceBuilder


class BaseOp(torch.nn.Module):
    inference_module = None

    def __init__(self, config: FleetrainInferenceConfig):
        super(BaseOp, self).__init__()
        self.config = config
        if BaseOp.inference_module is None:
            builder = InferenceBuilder()
            BaseOp.inference_module = builder.load()
