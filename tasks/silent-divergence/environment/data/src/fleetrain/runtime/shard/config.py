




import sys
from typing import Optional
from enum import Enum
from fleetrain.pydantic_v1 import Field, validator, root_validator
from fleetrain.runtime.config_utils import get_scalar_param, pp_int, FleetrainConfigModel
from fleetrain.utils import logger
from .offload_config import FleetrainShardOffloadParamConfig, FleetrainShardOffloadOptimizerConfig, OffloadDeviceEnum

# Shard optimization. By default, this optimization is not enabled.
# Users have to configure the desired optimization (0 means disabled) in params.json as below example:
SHARD_FORMAT = """
Shard optimization should be enabled as:
"session_params": {
  "shard_optimization": {
    "stage": [0|1|2],
    "stage3_max_live_parameters" : 1000000000,
    "stage3_max_reuse_distance" : 1000000000,
    "gather_slices": [true|false],
    "merge_dest_ranks_per_chunk": [true|false],
    "gather_chunk_numel": 500000000,
    "reduce_scatter": [true|false],
    "packed_grads" : [true|false]
    "async_grad_sync": [true|false],
    "sync_chunk_numel": 500000000,
    "load_from_fp32_weights": [true|false],
    "cpu_offload": [true|false] (deprecated),
    "cpu_offload_params" : [true|false] (deprecated),
    "cpu_offload_use_pin_memory": [true|false] (deprecated),
    "sub_group_size" : 1000000000000,
    "offload_param": {...},
    "offload_optimizer": {...},
    "ignore_unused_parameters": [true|false],
    "interleaved_gradients": [true|false],
    "shard_hpz_partition_size": 1,
    "shard_quantized_weights": [true|false],
    "shard_quantized_nontrainable_weights": [true|false],
    "shard_quantized_gradients": [true|false],
    "memory_efficient_linear": [true|false],
    "override_module_apply": [true|false],
    }
}
"""

SHARD_OPTIMIZATION = "shard_optimization"


def read_shard_config_deprecated(param_dict):
    shard_config_dict = {}
    shard_config_dict["stage"] = 1 if param_dict[SHARD_OPTIMIZATION] else 0
    if shard_config_dict["stage"] > 0:
        shard_config_dict["gather_chunk_numel"] = get_scalar_param(param_dict, "allgather_size", 5e8)
    logger.warning(
        "FleetrainConfig: this format of Shard optimization setup is deprecated. Please use the following format: {}".
        format(SHARD_FORMAT))
    return shard_config_dict


def get_shard_config(param_dict):
    if SHARD_OPTIMIZATION in param_dict:
        shard_config_dict = param_dict[SHARD_OPTIMIZATION]
        if isinstance(shard_config_dict, bool):
            shard_config_dict = read_shard_config_deprecated(param_dict)
    else:
        shard_config_dict = {}
    return FleetrainShardConfig(**shard_config_dict)


class ShardStageEnum(int, Enum):
    """ Enum class for possible shard stages """
    disabled = 0
    optimizer_states = 1
    gradients = 2
    weights = 3
    max_stage = 3


class FleetrainShardConfig(FleetrainConfigModel):
    """
    Sets parameters for Shard optimizations.
    """

    stage: ShardStageEnum = 0
    """
    Chooses different stages of Shard Optimizer. Stage 0, 1, 2, and 3 refer
    to disabled, optimizer state partitioning, and optimizer+gradient state
    partitioning, and optimizer+gradient+parameter partitioning, respectively.
    """

    packed_grads: bool = True
    """
    Copies the gradients to a contiguous buffer as they are produced. Avoids
    memory fragmentation during backward pass.
    """

    reduce_scatter: bool = True
    """
    Uses reduce or reduce scatter instead of allreduce to average gradients
    """

    sync_chunk_numel: int = Field(pp_int(5e8), ge=0)
    """
    Number of elements reduced/allreduced at a time. Limits the memory required
    for the allgather for large model sizes
    """

    merge_dest_ranks_per_chunk: bool = True
    """
    Combine the reduce buckets of the different ranks and do an All-Reduce instead of multiple Reduce ops.
    This feature is useful when the model is small and we want to scale it on too many GPUs which therefore
    reduces the message sizes of each packet.
    """

    gather_slices: bool = True
    """
    Chooses between allgather collective or a series of broadcast collectives
    to gather updated parameters from all the GPUs at the end of each step
    """

    gather_chunk_numel: int = Field(pp_int(5e8), ge=0)
    """
    Number of elements allgathered at a time. Limits the memory required for
    the allgather for large model sizes
    """

    async_grad_sync: bool = None  # None for dynamic default value (see validator `async_grad_sync_valid` below)
    """
    Attempts to overlap the reduction of the gradients with backward computation
    """

    load_from_fp32_weights: bool = True
    """
    Boolean indicating whether to initialize fp32 master weights from fp32
    copies in checkpoint (no precision loss) or from model's fp16 copies (with
    precision loss). This can be used to initialize optimizer state even when
    checkpoint is missing optimizer state.
    """

    elastic_checkpoint: bool = False
    """
    Enable loading checkpoint that was saved by job with different GPU count.
    No longer supported.
    """

    offload_param: Optional[FleetrainShardOffloadParamConfig] = None
    """
    Enable offloading of model parameters to CPU or NVMe. This frees up GPU
    memory for larger models or batch sizes. Valid only with stage 3. Expects a
    dictionary containing values for :any:`FleetrainShardOffloadParamConfig`.
    """

    offload_optimizer: Optional[FleetrainShardOffloadOptimizerConfig] = None
    """
    Enable offloading of optimizer state to CPU or NVMe, and optimizer
    computation to CPU. This frees up GPU memory for larger models or batch
    sizes. Valid for Shard stage 1, 2, 3. Expects a dictionary containing values
    for :any:`FleetrainShardOffloadOptimizerConfig`.
    """

    sub_group_size: int = Field(pp_int(1e9), ge=0)
    """
    Tile size for parameter processing to fit massive models (with trillions of
    parameters). Used by Shard3-Offload and Shard-Infinity
    """

    cpu_offload_param: bool = Field(
        None,
        deprecated=True,
        new_param="offload_param",
        new_param_fn=(lambda val: FleetrainShardOffloadParamConfig(device=OffloadDeviceEnum.cpu) if val else None),
    )
    """ Deprecated, please use ``offload_param`` """

    cpu_offload_use_pin_memory: bool = Field(
        None,
        deprecated=True,
        new_param="offload_param or offload_optimizer",
        set_new_param=False,
    )
    """ Deprecated, please use ``offload_param`` or ``offload_optimizer`` """

    cpu_offload: bool = Field(
        None,
        deprecated=True,
        new_param="offload_optimizer",
        new_param_fn=(lambda val: FleetrainShardOffloadOptimizerConfig(device=OffloadDeviceEnum.cpu) if val else None),
    )
    """ Deprecated, please use ``offload_optimizer`` """

    prefetch_bucket_size: int = Field(pp_int(5e7), ge=0, alias="stage3_prefetch_bucket_size")
    """
    Maximum number of parameter elements to fetch ahead of use. Used by Shard3,
    Shard3-Offload, Shard-Infinity, and Shard-Inference.
    """

    param_persistence_threshold: int = Field(pp_int(1e5), ge=0, alias="stage3_param_persistence_threshold")
    """
    Do not partition parameters smaller than this threshold. Smaller values use
    less memory, but can greatly increase communication (especially
    latency-bound messages).
    """

    model_persistence_threshold: int = Field(pp_int(sys.maxsize, "sys.maxsize"),
                                             ge=0,
                                             alias="stage3_model_persistence_threshold")
    """
    Maximum number of parameter elements that can be persisted in GPU and not
    partitioned. This imposes an upper bound on the number of unpartitioned
    parameters resulting from param_persistence_threshold setting. Used by
    Shard3-Offload, Shard-Infinity and Shard-Inference.
    """

    max_live_parameters: int = Field(pp_int(1e9), ge=0, alias="stage3_max_live_parameters")
    """
    The maximum number of parameters resident per GPU before releasing. Smaller
    values use less memory, but perform more communication.
    """

    max_reuse_distance: int = Field(pp_int(1e9), ge=0, alias="stage3_max_reuse_distance")
    """
    Do not release a parameter if it will be reused within this threshold of
    parameters. Smaller values use less memory, but perform more communication.
    """

    gather_16bit_weights_on_model_save: bool = Field(False, alias="stage3_gather_16bit_weights_on_model_save")
    """
    Consolidate the weights before saving the model by ``save_16bit_model()``.
    Since the weights are partitioned across GPUs, they aren’t part of
    ``state_dict``, so this function automatically gathers the weights when
    this option is enabled and then saves the fp16 model weights.
    """

    stage3_gather_fp16_weights_on_model_save: bool = Field(False,
                                                           deprecated=True,
                                                           new_param="gather_16bit_weights_on_model_save")
    """ Deprecated, please use ``gather_16bit_weights_on_model_save`` """

    ignore_unused_parameters: bool = True
    """
    Unused parameters in modules may be unexpected in static networks, but
    could be normal in dynamic networks. This controls whether or not training
    should terminate with an error message when unused parameters are detected.
    This is set to ``True`` by default, which means unused parameters are
    ignored and training continues. Now is just used in stage 2.
    """

    legacy_stage1: bool = False
    """
    For backward-compatibility enable old Shard stage 1 implementation. Use at
    your own risk, will be deprecated soon.
    """

    interleaved_gradients: bool = False
    """
    Stage 1 and 2 optimization for CPU offloading that parallelizes gradient
    copying to CPU memory among ranks by fine-grained gradient partitioning.
    Performance benefit grows with gradient accumulation steps (more copying
    between optimizer steps) or GPU count (increased parallelism).
    """
    shard_hpz_partition_size: int = Field(1, ge=0)
    """
    Number of ranks in shard parameters partitioning secondary group
    """
    shard_quantized_weights: bool = False
    """
    Boolean indicating whether to quantize shard parameters (weights)
    for efficient all_gather comm
    """
    shard_quantized_nontrainable_weights: bool = False
    """
    Boolean indicating whether to quantize non-trainable shard parameters (weights)
    for efficient memory usage and communication. Different from shard_quantized_weights
    that stores the weights in original precision and only perform quantization during communication,
    this flag will store the weights in quantized precision. This is useful for LoRA training.
    """
    shard_quantized_gradients: bool = False
    """
    Boolean indicating whether to use quantized zero gradients
    for efficient all_2_all_reduce comm
    """

    mics_shard_size: int = Field(-1, new_param="mics_shard_size")

    mics_hierarchical_params_gather: bool = False

    memory_efficient_linear: bool = True
    """
    Use memory efficient linear implementation, for Stage 3.
    """
    """
    Whether force load checkpoint in pipeline mode, current only for Stage 3.
    """
    pipeline_loading_checkpoint: bool = False

    override_module_apply: bool = True
    """
    Override nn.Module apply function, for Stage 3.
    """

    # Validators
    @validator("async_grad_sync")
    def async_grad_sync_valid(cls, field_value, values):
        if field_value is None:
            assert ("stage" in values), "FleetrainShardConfig: 'stage' must be defined before 'async_grad_sync'"
            field_value = values["stage"] == ShardStageEnum.weights
        return field_value

    @root_validator
    def offload_ratio_check(cls, values):
        offload_config = getattr(values, "offload_optimizer", {})
        if offload_config and offload_config.ratio < 1.0:
            assert values.get("stage") == ShardStageEnum.weights, "Partial offloading only supported for Shard Stage 3."
        return values
