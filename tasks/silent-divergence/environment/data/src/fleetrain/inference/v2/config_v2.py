




from typing import Optional
from fleetrain.pydantic_v1 import Field
from fleetrain.runtime.config_utils import FleetrainConfigModel
from .ragged import FTStateManagerConfig


class FleetrainTPConfig(FleetrainConfigModel):
    """ Configure tensor parallelism settings """

    tp_size: int = 1
    """ Number of devices to split the model across using tensor parallelism. """


class QuantizationConfig(FleetrainConfigModel):
    """ Configure tensor parallelism settings """

    quantization_mode: Optional[str] = None
    """ The quantization mode in string format. The supported modes are as follows:
        - 'wf6af16', weight-only quantization with FP6 weight and FP16 activation.
    """
    # TODO: may reuse the constants in fleetrain/compression/constants.py


class RaggedInferenceEngineConfig(FleetrainConfigModel):
    """ Sets parameters for Fleetrain Inference Engine. """

    tensor_parallel: FleetrainTPConfig = Field({}, alias="tp")
    """
    Configuration for tensor parallelism used to split the model across several
    GPUs. Expects a dictionary containing values for :any:`FleetrainTPConfig`.
    """

    state_manager: FTStateManagerConfig = Field({}, alias="manager")
    """
    Configuration for managing persistent state
    """

    quantization: QuantizationConfig = {}
