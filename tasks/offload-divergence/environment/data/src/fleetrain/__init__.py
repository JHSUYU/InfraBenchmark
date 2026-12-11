import sys
import types
import json
from typing import Optional, Union
import torch
from torch.optim import Optimizer
from torch.optim.lr_scheduler import _LRScheduler
from packaging import version as pkg_version


if not (hasattr(torch.version, 'hip') and torch.version.hip is not None):
    try:
        import triton
        HAS_TRITON = True
    except ImportError:
        HAS_TRITON = False
else:
    HAS_TRITON = False

from . import ops
from . import module_inject

from .accelerator import get_accelerator
from .constants import TORCH_DISTRIBUTED_DEFAULT_PORT
from .runtime.engine import FleetrainEngine, FleetrainOptimizerCallable, FleetrainSchedulerCallable
from .runtime.engine import ADAM_OPTIMIZER, LAMB_OPTIMIZER
from .runtime.hybrid_engine import FleetrainHybridEngine
from .runtime.pipe.engine import PipelineEngine
from .inference.engine import InferenceEngine
from .inference.config import FleetrainInferenceConfig
from .runtime.lr_schedules import add_tuning_arguments
from .runtime.config import FleetrainConfig, FleetrainConfigError
from .runtime.activation_checkpointing import checkpointing
from .ops.transformer import FleetrainTransformerLayer, FleetrainTransformerConfig
from .module_inject import replace_transformer_layer, revert_transformer_layer

from .utils import log_dist, OnDevice, logger
from .comm.comm import init_distributed

from .runtime import shard
from .runtime.compiler import is_compile_supported

from .pipe import PipelineModule

from .git_version_info import version, git_hash, git_branch


def _parse_version(version_str):

    ver = pkg_version.parse(version_str)
    return ver.major, ver.minor, ver.micro


__version__ = version
__version_major__, __version_minor__, __version_patch__ = _parse_version(__version__)
__git_hash__ = git_hash
__git_branch__ = git_branch


dist = None


def initialize(args=None,
               model: torch.nn.Module = None,
               optimizer: Optional[Union[Optimizer, FleetrainOptimizerCallable]] = None,
               model_parameters: Optional[torch.nn.Module] = None,
               training_data: Optional[torch.utils.data.Dataset] = None,
               lr_scheduler: Optional[Union[_LRScheduler, FleetrainSchedulerCallable]] = None,
               distributed_port: int = TORCH_DISTRIBUTED_DEFAULT_PORT,
               mpu=None,
               dist_init_required: Optional[bool] = None,
               collate_fn=None,
               config=None,
               config_params=None):


    log_dist("Fleetrain info: version={}, git-hash={}, git-branch={}".format(__version__, __git_hash__,
                                                                             __git_branch__),
             ranks=[0])


    shard.param_slicing.shutdown_init_context()

    assert model is not None, "fleetrain.initialize requires a model"

    global dist
    from fleetrain import comm as dist
    dist_backend = get_accelerator().communication_backend_name()
    dist.init_distributed(dist_backend=dist_backend,
                          distributed_port=distributed_port,
                          dist_init_required=dist_init_required)


    if config is None and config_params is not None:
        config = config_params


    if hasattr(args, "deepscale_config") and args.deepscale_config is not None:
        logger.warning("************ --deepscale_config is deprecated, please use --fleetrain_config ************")
        if hasattr(args, "fleetrain_config"):
            assert (args.fleetrain_config is
                    None), "Not sure how to proceed, we were given both a deepscale_config and fleetrain_config"
        args.fleetrain_config = args.deepscale_config
        args.deepscale_config = None


    if hasattr(args, "fleetrain_config") and args.fleetrain_config is not None:
        assert config is None, "Not sure how to proceed, we were given fleetrain configs in the fleetrain arguments and fleetrain.initialize() function call"
        config = args.fleetrain_config
    assert config is not None, "Fleetrain requires --fleetrain_config to specify configuration file"

    if not isinstance(model, PipelineModule):
        config_class = FleetrainConfig(config, mpu)
        if config_class.hybrid_engine.enabled:
            engine = FleetrainHybridEngine(args=args,
                                           model=model,
                                           optimizer=optimizer,
                                           model_parameters=model_parameters,
                                           training_data=training_data,
                                           lr_scheduler=lr_scheduler,
                                           mpu=mpu,
                                           dist_init_required=dist_init_required,
                                           collate_fn=collate_fn,
                                           config=config,
                                           config_class=config_class)
        else:
            engine = FleetrainEngine(args=args,
                                     model=model,
                                     optimizer=optimizer,
                                     model_parameters=model_parameters,
                                     training_data=training_data,
                                     lr_scheduler=lr_scheduler,
                                     mpu=mpu,
                                     dist_init_required=dist_init_required,
                                     collate_fn=collate_fn,
                                     config=config,
                                     config_class=config_class)
    else:
        assert mpu is None, "mpu must be None with pipeline parallelism"
        mpu = model.mpu()
        config_class = FleetrainConfig(config, mpu)
        engine = PipelineEngine(args=args,
                                model=model,
                                optimizer=optimizer,
                                model_parameters=model_parameters,
                                training_data=training_data,
                                lr_scheduler=lr_scheduler,
                                mpu=mpu,
                                dist_init_required=dist_init_required,
                                collate_fn=collate_fn,
                                config=config,
                                config_class=config_class)


    shard.param_slicing.restore_init_context()

    return_items = [engine, engine.optimizer, engine.training_dataloader, engine.lr_scheduler]
    return tuple(return_items)


def _add_core_arguments(parser):


    group = parser.add_argument_group('Fleetrain', 'Fleetrain configurations')

    group.add_argument('--fleetrain',
                       default=False,
                       action='store_true',
                       help='Enable Fleetrain (helper flag for user code, no impact on Fleetrain backend)')

    group.add_argument('--fleetrain_config', default=None, type=str, help='Fleetrain json configuration file.')

    group.add_argument('--deepscale',
                       default=False,
                       action='store_true',
                       help='Deprecated enable Fleetrain (helper flag for user code, no impact on Fleetrain backend)')

    group.add_argument('--deepscale_config',
                       default=None,
                       type=str,
                       help='Deprecated Fleetrain json configuration file.')

    return parser


def add_config_arguments(parser):


    parser = _add_core_arguments(parser)

    return parser


def default_inference_config():


    return FleetrainInferenceConfig().dict()


def init_inference(model, config=None, **kwargs):


    log_dist("Fleetrain info: version={}, git-hash={}, git-branch={}".format(__version__, __git_hash__,
                                                                             __git_branch__),
             ranks=[0])


    if config is None:
        config = {}
    if isinstance(config, str):
        with open(config, "r") as f:
            config_dict = json.load(f)
    elif isinstance(config, dict):
        config_dict = config
    else:
        raise ValueError(f"'config' argument expected string or dictionary, got {type(config)}")


    overlap_keys = set(config_dict.keys()).intersection(kwargs.keys())

    for key in overlap_keys:
        if config_dict[key] != kwargs[key]:
            raise ValueError(f"Conflicting argument '{key}' in 'config':{config_dict[key]} and kwargs:{kwargs[key]}")
    config_dict.update(kwargs)

    ft_inference_config = FleetrainInferenceConfig(**config_dict)

    engine = InferenceEngine(model, config=ft_inference_config)

    return engine
