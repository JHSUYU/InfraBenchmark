import math
import os
import types
import weakref
from typing import Callable, Iterable
from enum import Enum
import functools
import itertools
from typing import List
from collections import defaultdict
import logging
import torch
from torch import Tensor
from fleetrain import comm as dist
from torch.nn import Module
from torch.nn import Parameter

from .linear import shard3_linear_wrap

from fleetrain.utils import groups
import fleetrain
from ..utils import log_memory_snapshot
from fleetrain.runtime.shard.config import FleetrainShardConfig
from fleetrain.runtime.shard.utils import assert_ints_same_as_other_ranks, is_shard_param
from fleetrain.runtime.shard.offload_config import OffloadDeviceEnum
from fleetrain.runtime.config_utils import get_config_default
from fleetrain.utils import instrument_w_nvtx, logger
from fleetrain.comm.comm import init_distributed
from fleetrain.utils.debug import (debug_param2name_id_shape, debug_param2name_id_shape_device, debug_module2name,
                                   debug_param2name_id, debug_param2name_id_shape_status)
from fleetrain.accelerator import get_accelerator
from ..swap_tensor.partitioned_param_swapper import AsyncPartitionedParameterSwapper, PartitionedParamStatus
from fleetrain.inference.quantization.utils import _quantize_param, WEIGHT_QUANTIZATION_LAYERS, wrap_quantized_functional, wrap_load_from_state_dict

partitioned_param_data_shape = [0]
shard_init_context = 0
top_level_context = None


class NoGatherHandle:

    def __init__(self, param: Parameter) -> None:
        if param.ft_status != ShardParamStatus.INFLIGHT:
            raise RuntimeError(f"expected param {param.ft_summary()} to be available")

        if hasattr(param.ft_tensor, "ft_quant_scale"):
            param.data = Init.quantizer_module.dequantize(param.ft_tensor.data, param.ft_tensor.ft_quant_scale).to(
                device=get_accelerator().current_device_name(), non_blocking=True).view(param.ft_shape)
        else:
            param.data = param.ft_tensor.data.to(device=get_accelerator().current_device_name(),
                                                 non_blocking=True).view(param.ft_shape)
        self.__param = param

    def wait(self) -> None:
        if not get_accelerator().is_synchronized_device():
            get_accelerator().current_stream().synchronize()
        self.__param.ft_status = ShardParamStatus.AVAILABLE


class NoGatherCoalescedHandle:

    def __init__(self, params: List[Parameter]) -> None:
        self.__params = params
        self.__complete = False

        for param in self.__params:
            if param.ft_status != ShardParamStatus.INFLIGHT:
                raise RuntimeError(f"expected param {param.ft_summary()} to not be available")
            if hasattr(param.ft_tensor, "ft_quant_scale"):
                param.data = Init.quantizer_module.dequantize(param.ft_tensor.data, param.ft_tensor.ft_quant_scale).to(
                    device=get_accelerator().current_device_name(), non_blocking=True).view(param.ft_shape)
            else:
                param.data = param.ft_tensor.data.to(device=get_accelerator().current_device_name(),
                                                     non_blocking=True).view(param.ft_shape)

    @instrument_w_nvtx
    def wait(self) -> None:
        if self.__complete:
            return

        if not get_accelerator().is_synchronized_device():
            get_accelerator().current_stream().synchronize()
        for param in self.__params:
            assert param.ft_status == ShardParamStatus.INFLIGHT, f"expected param {param.ft_summary()} to be inflight"
            param.ft_status = ShardParamStatus.AVAILABLE

        self.__complete = True


def _dist_allgather_fn(input_tensor: Tensor, output_tensor: Tensor, group=None):
    return instrument_w_nvtx(dist.allgather_fn)(output_tensor, input_tensor, group=group, async_op=True)


def print_rank_0(message, debug=False, force=False):
    rank = dist.get_rank()
    if rank == 0 and (debug or force):
        print(message)


def debug_rank0(msg: str) -> None:
    if dist.get_rank() == 0:
        logger.debug(msg)


def _init_external_params(module):
    if not hasattr(module, '_external_params'):
        module._external_params = {}

        def external_parameters(self):
            return self._external_params.items()

        def all_parameters(self):
            return itertools.chain(self.named_parameters(self, recurse=False), external_parameters(self))

        module.ft_external_parameters = types.MethodType(external_parameters, module)
        module.all_parameters = types.MethodType(all_parameters, module)


def register_external_parameter(module, parameter):


    if not isinstance(parameter, torch.nn.Parameter):
        raise RuntimeError('Parameter is not a torch.nn.Parameter')

    if not hasattr(module, '_external_params'):
        _init_external_params(module)

    key = id(parameter)
    module._external_params[key] = parameter


def unregister_external_parameter(module, parameter):


    if not isinstance(parameter, torch.nn.Parameter):
        raise RuntimeError('Parameter is not a torch.nn.Parameter')

    if not hasattr(module, '_external_params') or id(parameter) not in module._external_params:
        raise RuntimeError('Parameter is not a registered external parameter of module.')

    key = id(parameter)
    del module._external_params[key]


class ShardParamType(Enum):


    NORMAL = 1


    PARTITIONED = 2


    REMOTE = 3


class ShardParamStatus(Enum):

    AVAILABLE = 1


    NOT_AVAILABLE = 2


    INFLIGHT = 3


_orig_torch_tensor = torch.tensor
_orig_torch_empty = torch.empty
_orig_torch_zeros = torch.zeros
_orig_torch_ones = torch.ones
_orig_torch_full = torch.full
_orig_torch_arange = torch.arange
_orig_torch_eye = torch.eye
_orig_torch_randn = torch.randn


def shard_wrapper_for_fp_tensor_constructor(fn: Callable, target_fp_dtype: torch.dtype) -> Callable:

    def wrapped_fn(*args, **kwargs) -> Tensor:
        if kwargs.get("device", None) is None:
            kwargs['device'] = torch.device(get_accelerator().device_name(os.environ["LOCAL_RANK"]))
        tensor: Tensor = fn(*args, **kwargs)
        if tensor.is_floating_point():
            tensor.data = tensor.data.to(target_fp_dtype)

        return tensor

    return wrapped_fn


def get_new_tensor_fn_for_dtype(dtype: torch.dtype) -> Callable:

    def new_tensor(cls, *args, **kwargs) -> Tensor:
        device = torch.device(get_accelerator().device_name(os.environ["LOCAL_RANK"]))
        if not args:
            args = (0, )
        tensor = _orig_torch_empty(0, device=device).new_empty(*args, **kwargs)
        if tensor.is_floating_point():
            tensor = tensor.to(dtype)

        return tensor

    return new_tensor


def get_all_subclasses(cls):
    subclass_list = []

    def recurse(cl):
        for subclass in cl.__subclasses__():
            subclass_list.append(subclass)
            recurse(subclass)

    recurse(cls)

    return set(subclass_list)


@instrument_w_nvtx
def free_param(param: Parameter) -> None:

    assert not param.ft_active_sub_modules, param.ft_summary()
    if get_accelerator().on_accelerator(param.data):
        if reuse_buffers and param.data.is_contiguous() and param.data.numel() == param.ft_numel:


            gathered = getattr(param, "ft_gather_buffer", None)
            if gathered is None or gathered.tensor.data_ptr() != param.data.data_ptr():
                gathered = _GatherBuffer(param.data.view(-1))
            param.ft_gather_buffer = None
            event = get_accelerator().Event()
            event.record()
            _release_buffer(gathered, event)
        elif not get_accelerator().is_synchronized_device():


            param.data.record_stream(get_accelerator().current_stream())

    param.data = torch.empty(0, dtype=param.dtype, device=param.device)
    param.ft_status = ShardParamStatus.NOT_AVAILABLE


reuse_buffers = False
temp_contiguous_tensor = None
empty_buffers = []


class _GatherBuffer:


    __slots__ = ("tensor", "event", "held")

    def __init__(self, tensor, held=False):
        self.tensor = tensor
        self.event = None
        self.held = held


def _put_back(buffer, event):
    empty_buffers.append((buffer, event))


def _release_buffer(gathered, event):

    gathered.event = event
    if not gathered.held:
        _put_back(gathered.tensor, event)


def _return_held(buffers):

    for gathered in buffers:
        gathered.held = False
        if gathered.event is not None:
            _put_back(gathered.tensor, gathered.event)


def _take_empty_buffer(numel):


    for i in range(len(empty_buffers) - 1, -1, -1):
        buffer, event = empty_buffers[i]
        if buffer.numel() >= numel and event.query():
            del empty_buffers[i]
            return _GatherBuffer(buffer)
    return None


class InsertPostInitMethodToModuleSubClasses(object):
    num_module_parameters = 0
    num_module_elements = 0

    def __init__(self, enabled=True, mem_efficient_linear=True, ft_config=None, dtype=None):
        self.mem_efficient_linear = mem_efficient_linear
        self.enabled = enabled
        self._set_dtype(ft_config, dtype)
        assert self.dtype in [
            torch.half, torch.bfloat16, torch.float
        ], f"Invalid data type {self.dtype}, allowed values are [torch.half, torch.bfloat16, torch.float]"
        self.wrapped_cls = set()
        self.skip_init_depth = 0

        self.quantized_initialization = None
        if ft_config is not None and ft_config.weight_quantization_config and ft_config.weight_quantization_config.quantized_initialization:
            self.quantized_initialization = ft_config.weight_quantization_config.quantized_initialization

    def __enter__(self):
        if not self.enabled:
            return

        global shard_init_context
        if shard_init_context == 0:
            self.patch_init_and_builtins()
            global top_level_context
            top_level_context = self

        shard_init_context += 1

    def __exit__(self, exc_type, exc_value, traceback):
        if not self.enabled:
            return

        global shard_init_context
        shard_init_context -= 1


        if shard_init_context == 0:
            self.unpatch_init_and_builtins()
            global top_level_context
            top_level_context = None

            if dist.get_rank() == 0:
                billion_elems = InsertPostInitMethodToModuleSubClasses.num_module_elements / 1e9
                num_params = InsertPostInitMethodToModuleSubClasses.num_module_parameters
                logger.info(
                    f"finished initializing model - num_params = {num_params}, num_elems = {billion_elems:.2f}B")


        if exc_type is not None:
            return False


    def _post_init_method(self, module):
        pass

    def _set_dtype(self, ft_config, dtype):
        if ft_config is not None and dtype is None:
            if ft_config.bfloat16_enabled and ft_config.fp16_enabled:
                raise RuntimeError("bfloat16 and fp16 cannot be enabled at once")

            if ft_config.bfloat16_enabled:
                self.dtype = torch.bfloat16
            elif ft_config.fp16_enabled:
                self.dtype = torch.half
            else:
                self.dtype = torch.float
        else:
            self.dtype = dtype or torch.float16 if get_accelerator().is_fp16_supported(
            ) else torch.bfloat16 if get_accelerator().is_bf16_supported else torch.float32

    def patch_init_and_builtins(self):

        def apply_with_gather(orig_module_apply_fn: Callable) -> Callable:


            def get_wrapped_fn_to_apply(fn_to_apply: Callable) -> Callable:
                if hasattr(fn_to_apply, "wrapped"):
                    return fn_to_apply

                @functools.wraps(fn_to_apply)
                def wrapped_fn_to_apply(module_to_apply_fn_to: Module) -> None:


                    params_to_apply_fn_to: Iterable[Parameter] = list(
                        sorted([p for p in module_to_apply_fn_to.parameters(recurse=False) if is_shard_param(p)],
                               key=lambda p: p.ft_id))

                    for param in params_to_apply_fn_to:
                        param.all_gather()

                    fn_to_apply(module_to_apply_fn_to)

                    for param in params_to_apply_fn_to:
                        dist.broadcast(param.data, 0, group=param.ft_process_group)

                    for param in params_to_apply_fn_to:
                        param.partition(has_been_updated=True)

                wrapped_fn_to_apply.wrapped = True

                return wrapped_fn_to_apply

            @functools.wraps(orig_module_apply_fn)
            def wrapped_apply(module: Module, fn_to_apply: Callable) -> None:
                orig_module_apply_fn(module, get_wrapped_fn_to_apply(fn_to_apply))

            return wrapped_apply

        def hook_for_skip_init(module):


            def partition_after_empty_init(f):

                @functools.wraps(f)
                def wrapper(module, *args, **kwargs):
                    _module = f(module, *args, **kwargs)


                    self._post_init_method(_module)
                    return _module

                return wrapper

            def post_wrapper_to_empty(f):

                @functools.wraps(f)
                def wrapper(*args, **kwargs):
                    res = f(*args, **kwargs)

                    for subclass in get_all_subclasses(torch.nn.modules.module.Module):
                        _disable_class_apply(subclass)

                    module.to_empty = f
                    return res

                return wrapper

            def _enable_class_apply(cls):
                cls._old_apply_of_skip_init_hook = cls._apply
                cls._apply = partition_after_empty_init(cls._apply)

            def _disable_class_apply(cls):
                cls._apply = cls._old_apply_of_skip_init_hook


            for subclass in get_all_subclasses(torch.nn.modules.module.Module):
                _enable_class_apply(subclass)


            module.to_empty = post_wrapper_to_empty(module.to_empty)

        def partition_after(f):

            @functools.wraps(f)
            def wrapper(module, *args, **kwargs):


                print_rank_0(f'Before initializing {module.__class__.__name__}', force=False)

                is_child_module = False
                if not hasattr(module, "_ft_child_entered"):

                    is_child_module = True
                    setattr(module, "_ft_child_entered", True)

                init_on_meta = 'device' in kwargs and kwargs['device'] == 'meta'
                if init_on_meta:
                    self.skip_init_depth += 1

                f(module, *args, **kwargs)
                if init_on_meta and self.skip_init_depth == 1:

                    hook_for_skip_init(module)
                if is_child_module:

                    delattr(module, "_ft_child_entered")

                    print_rank_0(f'Running post_init for {module.__class__.__name__}', force=False)
                    if self.skip_init_depth == 0:
                        self._post_init_method(module)

                print_rank_0(f'After initializing followed by post init for {module.__class__.__name__}', force=False)
                if init_on_meta:
                    self.skip_init_depth -= 1

            return wrapper

        def _enable_class(cls):
            cls._old_init = cls.__init__
            cls.__init__ = partition_after(cls.__init__)

        def _init_subclass(cls, **kwargs):
            cls._old_init = cls.__init__
            cls.__init__ = partition_after(cls.__init__)


        for subclass in get_all_subclasses(torch.nn.modules.module.Module):
            _enable_class(subclass)


        torch.nn.modules.module.Module._old_init_subclass = torch.nn.modules.module.Module.__init_subclass__
        torch.nn.modules.module.Module._old_apply = torch.nn.modules.module.Module.apply
        torch.Tensor.__old_new__ = torch.Tensor.__new__


        torch.nn.modules.module.Module.__init_subclass__ = classmethod(_init_subclass)
        if Init.override_module_apply:
            torch.nn.modules.module.Module.apply = apply_with_gather(torch.nn.modules.module.Module._old_apply)

        self._add_tensor_creation_wrappers()

        if self.mem_efficient_linear:
            print_rank_0(
                "nn.functional.linear has been overridden with a more memory efficient version. This will persist unless manually reset.",
                force=False)
            self.linear_bk = torch.nn.functional.linear
            torch.nn.functional.linear = shard3_linear_wrap

            if self.quantized_initialization:
                print_rank_0("nn.functional.linear has been overridden with quantized linear version.", force=False)
                torch.nn.functional.linear = wrap_quantized_functional(torch.nn.functional.linear)
                torch.nn.functional.embedding = wrap_quantized_functional(torch.nn.functional.embedding)
                for cls in WEIGHT_QUANTIZATION_LAYERS:
                    cls._load_from_state_dict = wrap_load_from_state_dict(cls._load_from_state_dict)

                logger.info("Enable ShardOndemand engine with INT4 quantization.")

        self.patched = True

    def unpatch_init_and_builtins(self):
        if self.patched:

            def _disable_class(cls):
                cls.__init__ = cls._old_init

            for subclass in get_all_subclasses(torch.nn.modules.module.Module):
                _disable_class(subclass)


            torch.nn.modules.module.Module.__init_subclass__ = torch.nn.modules.module.Module._old_init_subclass
            if Init.override_module_apply:
                torch.nn.modules.module.Module.apply = torch.nn.modules.module.Module._old_apply

            self._remove_tensor_creation_wrappers()

            self.patched = False

    def _add_tensor_creation_wrappers(self):
        torch.Tensor.__new__ = get_new_tensor_fn_for_dtype(self.dtype)
        torch.tensor = shard_wrapper_for_fp_tensor_constructor(_orig_torch_tensor, self.dtype)
        torch.empty = shard_wrapper_for_fp_tensor_constructor(_orig_torch_empty, self.dtype)
        torch.zeros = shard_wrapper_for_fp_tensor_constructor(_orig_torch_zeros, self.dtype)
        torch.ones = shard_wrapper_for_fp_tensor_constructor(_orig_torch_ones, self.dtype)
        torch.full = shard_wrapper_for_fp_tensor_constructor(_orig_torch_full, self.dtype)
        torch.arange = shard_wrapper_for_fp_tensor_constructor(_orig_torch_arange, self.dtype)
        torch.eye = shard_wrapper_for_fp_tensor_constructor(_orig_torch_eye, self.dtype)
        torch.randn = shard_wrapper_for_fp_tensor_constructor(_orig_torch_randn, self.dtype)

    def _remove_tensor_creation_wrappers(self):
        torch.Tensor.__new__ = torch.Tensor.__old_new__
        torch.tensor = _orig_torch_tensor
        torch.empty = _orig_torch_empty
        torch.zeros = _orig_torch_zeros
        torch.ones = _orig_torch_ones
        torch.full = _orig_torch_full
        torch.arange = _orig_torch_arange
        torch.eye = _orig_torch_eye
        torch.randn = _orig_torch_randn


def shutdown_init_context():


    if top_level_context:
        top_level_context.unpatch_init_and_builtins()


def restore_init_context():


    if top_level_context:
        top_level_context.patch_init_and_builtins()


class AllGatherHandle:

    def __init__(self, handle, param: Parameter, quantization=None) -> None:
        if param.ft_status != ShardParamStatus.INFLIGHT:
            raise RuntimeError(f"expected param {param.ft_summary()} to be available")

        self.__handle = handle
        self.__param = param
        self.__quantization = quantization

        self.gather_buffers = []
        weakref.finalize(self, _return_held, self.gather_buffers)

    def wait(self) -> None:
        instrument_w_nvtx(self.__handle.wait)()
        if self.__quantization:
            instrument_w_nvtx(self.__quantization.quant_handle.wait)()
            self.__param.data = self.__quantization.backend.dequantize(
                self.__quantization.quantized_param, self.__quantization.scale_buffer).to(self.__param.device)
        self.__param.ft_status = ShardParamStatus.AVAILABLE


class AllGatherCoalescedHandle:

    def __init__(
        self,
        allgather_handle,
        params: List[Parameter],
        partitions: List[Tensor],
        world_size: int,
        use_secondary_tensor=False,
        quantization=None,
    ) -> None:
        self.allgather_handle = allgather_handle
        self.params = params
        self.partitions = partitions
        self.world_size = world_size
        self.use_secondary_tensor = use_secondary_tensor
        self.complete = False
        self.quantization = quantization


        self.gather_buffers = []
        weakref.finalize(self, _return_held, self.gather_buffers)

        for param in self.params:
            if param.ft_status != ShardParamStatus.INFLIGHT:
                raise RuntimeError(f"expected param {param.ft_summary()} to not be available")

    @instrument_w_nvtx
    def wait(self) -> None:
        if self.complete:
            return

        instrument_w_nvtx(self.allgather_handle.wait)()

        if self.quantization:
            instrument_w_nvtx(self.quantization.quant_handle.wait)()
            flat_tensor = self.quantization.backend.dequantize(
                self.quantization.quantized_param, self.quantization.scale_buffer).to(self.params[0].device)

            self.partitions: List[Parameter] = []
            for i in range(self.world_size):
                self.partitions.append(
                    flat_tensor.narrow(0, self.quantization.partition_sz * i, self.quantization.partition_sz))


        param_offset = 0
        for param in self.params:
            assert param.ft_status == ShardParamStatus.INFLIGHT, f"expected param {param.ft_summary()} to be inflight"
            partitions: List[Tensor] = []
            ft_tensor_numel = param.ft_tensor.ft_numel
            if self.use_secondary_tensor:
                ft_tensor_numel *= param.ft_secondary_tensor_num_of_groups
            for rank in range(self.world_size):
                param_start = rank * ft_tensor_numel
                if param_start < param.ft_numel:
                    part_to_copy = self.partitions[rank].narrow(0, param_offset,
                                                                min(param.ft_numel - param_start, ft_tensor_numel))
                    partitions.append(part_to_copy)
            gathered = _take_empty_buffer(param.ft_numel) if reuse_buffers else None
            param.ft_gather_buffer = gathered
            if gathered is None:
                param.data = instrument_w_nvtx(torch.cat)(partitions).view(param.ft_shape)
            else:
                gathered.held = True
                self.gather_buffers.append(gathered)
                param.data = instrument_w_nvtx(torch.cat)(partitions, out=gathered.tensor.narrow(
                    0, 0, param.ft_numel)).view(param.ft_shape)
            param.ft_status = ShardParamStatus.AVAILABLE

            for part_to_copy in partitions:
                if not get_accelerator().is_synchronized_device():
                    part_to_copy.record_stream(get_accelerator().current_stream())

            param_offset += ft_tensor_numel

        self.complete = True


class MultipleAllGatherHandles:

    def __init__(self, handles: List[AllGatherCoalescedHandle]):
        self.handles = handles

    def wait(self) -> None:
        for handle in self.handles:
            handle.wait()


class QuantizationInfo:

    def __init__(self) -> None:
        self.quantized_param = None
        self.backend = None
        self.quant_handle = None
        self.scale_buffer = None


class CUDAQuantizer:
    async_flag = True
    target_group_size = 8000
    group_size_cache = dict()
    quantizer_cuda_module = None

    def __init__(self) -> None:
        if CUDAQuantizer.quantizer_cuda_module is None:
            CUDAQuantizer.quantizer_cuda_module = fleetrain.ops.op_builder.QuantizerBuilder().load()

    def quantize(self, param, groups=None):
        if groups is None:
            try:
                groups = self.group_size_cache[param.numel()]
            except KeyError:
                groups = math.ceil(param.numel() / self.target_group_size)
                while groups < param.numel():
                    if param.numel() % (8 * groups) == 0:
                        break
                    groups += 1
                while True:
                    if param.numel() % (8 * groups * 2) == 0 and param.numel(
                    ) / groups > self.target_group_size:
                        groups *= 2
                    else:
                        break
                assert (
                    param.numel() % (8 * groups) == 0
                ), f"Qantized weight requires the number of weights be a multiple of 8. Yet {param.numel()} cannot be divided by 8*{groups}"
                assert (param.numel() / groups < 16000), f"{param.numel()} / {groups} is larger than 16k"
                assert param.numel(
                ) > groups, f"Adaptive grouping algorithm cannot find a group size for input tensor of size {param.numel()}"
                self.group_size_cache[param.numel()] = groups
        return self.quantizer_cuda_module.quantize(param.to(get_accelerator().device_name()), groups, 8,
                                                   self.quantizer_cuda_module.Symmetric)

    def dequantize(self, quantized_param, scale):
        return self.quantizer_cuda_module.dequantize(quantized_param, scale, scale.numel(), 8,
                                                     self.quantizer_cuda_module.Symmetric)


def _no_gather_coalesced(params: Iterable[Parameter]) -> AllGatherCoalescedHandle:
    for param in params:
        if param.ft_status != ShardParamStatus.NOT_AVAILABLE:
            raise RuntimeError(f"expect param.ft_status == ShardParamStatus.NOT_AVAILABLE, got{param.ft_summary()}")
        param.ft_status = ShardParamStatus.INFLIGHT

    params = sorted(params, key=lambda p: p.ft_id)
    if len(params) == 1:
        param, = params
        return NoGatherHandle(param)
    return NoGatherCoalescedHandle(params)


class Init(InsertPostInitMethodToModuleSubClasses):
    param_id = 0
    param_persistence_threshold = get_config_default(FleetrainShardConfig, "param_persistence_threshold")
    model_persistence_threshold = get_config_default(FleetrainShardConfig, "model_persistence_threshold")
    num_persisted_parameters = 0
    num_persisted_elements = 0
    apply_param_persistence = False
    override_module_apply = get_config_default(FleetrainShardConfig, "override_module_apply")

    def __init__(
        self,
        module=None,
        data_parallel_group=None,
        mem_efficient_linear=True,
        remote_device=None,
        pin_memory=False,
        config_dict_or_path=None,
        config=None,
        enabled=True,
        dtype=None,
        mpu=None,
        shard_param_parallel_group=None,
        shard_quantized_weights=False,
        shard_quantized_nontrainable_weights=False,
        sequence_data_parallel_group=None,
        param_swapper=None,
    ):


        if config is not None:
            config_dict_or_path = config
            logger.warning(
                f'shard.Init: the `config` argument is deprecated. Please use `config_dict_or_path` instead.')
        _ft_config = fleetrain.runtime.config.FleetrainConfig(config_dict_or_path,
                                                              mpu) if config_dict_or_path is not None else None
        if _ft_config is not None:
            if _ft_config.shard_config.memory_efficient_linear and _ft_config.compile_config.enabled:


                logger.warning(f'memory_efficient_linear is disabled when torch.compile is enabled.')
                mem_efficient_linear = False
            else:
                mem_efficient_linear = _ft_config.shard_config.memory_efficient_linear

        super().__init__(enabled=enabled, mem_efficient_linear=mem_efficient_linear, ft_config=_ft_config, dtype=dtype)
        if not dist.is_initialized():
            init_distributed()
            assert dist.is_initialized(), "Parameters cannot be scattered without initializing fleetrain.comm"

        if data_parallel_group is None and sequence_data_parallel_group is None:
            self.ft_process_group = dist.get_world_group()
        elif sequence_data_parallel_group is not None:
            self.ft_process_group = sequence_data_parallel_group
        elif data_parallel_group is not None:
            self.ft_process_group = data_parallel_group
        else:
            raise ValueError(
                "Both 'data_parallel_group' and 'sequence_data_parallel_group' were specified. Please provide only one of these arguments."
            )

        self.rank = dist.get_rank(group=self.ft_process_group)
        self.dp_world_size = dist.get_world_size(group=self.ft_process_group)

        self.shard_param_process_group = shard_param_parallel_group
        if _ft_config is not None and _ft_config.shard_config.shard_tier_partition_size > 1 and self.shard_param_process_group is None:
            groups._create_shard_param_parallel_group(_ft_config.shard_config.shard_tier_partition_size)
            self.shard_param_process_group = groups._get_shard_param_intra_parallel_group()

        self.num_ranks_in_param_group = self.dp_world_size
        self.rank_in_group = self.rank
        self.num_param_groups = 1

        if self.shard_param_process_group is not None:
            self.num_ranks_in_param_group = groups._get_shard_param_intra_parallel_group_world_size()
            self.num_param_groups = int(self.dp_world_size / self.num_ranks_in_param_group)
            self.rank_in_group = groups._get_shard_param_intra_parallel_rank_in_mygroup()
            print_rank_0(f"hpShard group size: {self.num_ranks_in_param_group}", force=True)

            logger.debug(
                "hpShard partition parameter my rank in world {} my rank in group {} ranks in my param partition group: {} "
                .format(self.rank, self.rank_in_group, groups._get_shard_param_intra_parallel_group_ranks()))


        self.local_device = torch.device(get_accelerator().device_name(os.environ["LOCAL_RANK"]))
        get_accelerator().set_device(self.local_device)

        self.quantized_weights = shard_quantized_weights
        if _ft_config is not None and _ft_config.shard_config.shard_quantized_weights and not self.quantized_weights:
            self.quantized_weights = _ft_config.shard_config.shard_quantized_weights
        self.quantized_nontrainable_weights = shard_quantized_nontrainable_weights
        if _ft_config is not None and _ft_config.shard_config.shard_quantized_nontrainable_weights and not self.quantized_nontrainable_weights:
            self.quantized_nontrainable_weights = _ft_config.shard_config.shard_quantized_nontrainable_weights

        self.module = module
        if (self.quantized_weights or self.quantized_nontrainable_weights):
            self.quantizer_module = CUDAQuantizer()
            print_rank_0(f'Using quantizer for weights: {self.quantizer_module.__class__.__name__}', force=True)

        if _ft_config is not None:
            Init.override_module_apply = _ft_config.shard_config.override_module_apply

            if _ft_config.shard_config.offload_param is not None:
                remote_device = _ft_config.shard_config.offload_param.device
                pin_memory = _ft_config.shard_config.offload_param.pin_memory

        self._validate_remote_device(remote_device, _ft_config)


        self.remote_device = self.local_device if remote_device in [None, OffloadDeviceEnum.none] else remote_device
        self.pin_memory = pin_memory if (self.remote_device in [OffloadDeviceEnum.cpu, OffloadDeviceEnum.nvme
                                                                ]) else False


        if self.remote_device == OffloadDeviceEnum.nvme:
            self.param_swapper = param_swapper or AsyncPartitionedParameterSwapper(_ft_config, self.dtype)
        else:
            self.param_swapper = None


        if module is not None:
            assert isinstance(module, torch.nn.Module)
            self._convert_to_shard_parameters(module.parameters(recurse=True))

        self.use_all_gather_into_tensor = dist.has_all_gather_into_tensor()
        if not self.use_all_gather_into_tensor:
            logger.info(f"all_gather_into_tensor API is not available in torch {torch.__version__}")

    def _update_persist_config(self, ft_config):
        Init.apply_param_persistence = True
        Init.param_persistence_threshold = ft_config.shard_config.param_persistence_threshold
        Init.model_persistence_threshold = ft_config.shard_config.model_persistence_threshold // self.num_partitions

    def _shard_init_param(self, param):
        self._convert_to_fleetrain_param(param)
        if dist.get_world_group() == self.get_dp_process_group():
            dist.broadcast(param.data, 0, self.get_dp_process_group())
        else:
            dist.broadcast(param.data, dist.get_global_rank(self.get_dp_process_group(), 0),
                           self.get_dp_process_group())
        param.partition()

    def _convert_to_shard_parameters(self, param_list):
        for param in param_list:
            if is_shard_param(param):
                continue

            param.data = param.data.to(self.local_device)
            self._shard_init_param(param)

    def _validate_remote_device(self, remote_device, ft_config):
        if ft_config is not None:
            if remote_device in [None, OffloadDeviceEnum.cpu]:
                if ft_config.shard_config.offload_param is not None:
                    offload_param_device = ft_config.shard_config.offload_param.device
                    assert offload_param_device != OffloadDeviceEnum.nvme, \
                        f"'device' in Fleetrain Config cannot be {offload_param_device} if remote device is {remote_device}."

            if remote_device == OffloadDeviceEnum.nvme:
                assert ft_config.shard_config.offload_param is not None, \
                f'"offload_param" must be defined in Fleetrain Config if remote device is {OffloadDeviceEnum.nvme}.'

                assert ft_config.shard_config.offload_param.nvme_path is not None, \
                f'"nvme_path" in Fleetrain Config cannot be None if remote device is {OffloadDeviceEnum.nvme}'

    def _post_init_method(self, module):

        print_rank_0(f'Converting Params in {module.__class__.__name__}', force=False)
        log_memory_snapshot(f"Before converting and partitioning params in {module.__class__.__name__}", force=False)

        for name, param in module.named_parameters(recurse=False):
            print_rank_0(f'Analyzing param {name} in {module.__class__.__name__}', force=False)
            InsertPostInitMethodToModuleSubClasses.num_module_parameters += 1
            InsertPostInitMethodToModuleSubClasses.num_module_elements += param.numel()
            if not is_shard_param(param):
                if not get_accelerator().on_accelerator(param):
                    param.data = param.data.to(self.local_device)

                if name == 'weight' and self.quantized_initialization and type(module) in WEIGHT_QUANTIZATION_LAYERS:
                    _quantize_param(param, self.quantized_initialization)

                self._shard_init_param(param)
                print_rank_0(
                    f"Partitioning param {debug_param2name_id_shape(param)} module={debug_module2name(module)}")

        log_memory_snapshot(
            f"Param count {InsertPostInitMethodToModuleSubClasses.num_module_elements}. After converting and partitioning params in {module.__class__.__name__}",
            force=False)

    def _convert_to_fleetrain_param(self, param):


        param.ft_param_type = ShardParamType.PARTITIONED


        param.ft_status = ShardParamStatus.AVAILABLE


        param.ft_shape = param.shape


        param.ft_numel = param.numel()


        param.ft_tensor = None


        param.ft_active_sub_modules = set()


        if Init.apply_param_persistence and param.ft_numel <= Init.param_persistence_threshold and Init.num_persisted_elements + param.ft_numel <= Init.model_persistence_threshold:
            param.ft_persist = True
            Init.num_persisted_parameters += 1
            Init.num_persisted_elements += param.ft_numel
        else:
            param.ft_persist = False

        param.is_external_param = False


        param.ft_process_group = self.ft_process_group


        param.ft_secondary_tensor = None


        param.ft_shard_param_process_group = self.shard_param_process_group
        param.ft_secondary_tensor_group_size = self.num_ranks_in_param_group
        param.ft_secondary_tensor_num_of_groups = self.num_param_groups


        param.nvme_swapper = self.param_swapper


        param.ft_id = Init.param_id
        Init.param_id += 1

        def all_gather(param_list=None, async_op=False, hierarchy=0):
            cls = param
            if param_list is None:
                param_list = [cls]
            return self._all_gather(param_list, async_op=async_op, hierarchy=hierarchy)

        def _all_gather_dtype(dtype, params, world_size, rank_in_group, ft_process_group):
            partition_sz = sum(p.ft_tensor.ft_numel for p in params)

            use_secondary_tensor = params[0].ft_secondary_tensor is not None

            if use_secondary_tensor:
                partition_sz = sum(p.ft_tensor.ft_numel * p.ft_secondary_tensor_num_of_groups for p in params)

            flat_tensor = torch.empty(partition_sz * world_size,
                                      dtype=dtype,
                                      device=get_accelerator().current_device_name(),
                                      requires_grad=False)

            partitions: List[Parameter] = []
            for i in range(world_size):
                partitions.append(flat_tensor.narrow(0, partition_sz * i, partition_sz))

            if use_secondary_tensor:
                instrument_w_nvtx(
                    torch.cat)([p.ft_secondary_tensor.to(get_accelerator().current_device_name()) for p in params],
                               out=partitions[rank_in_group])
            else:
                instrument_w_nvtx(torch.cat)([p.ft_tensor.to(get_accelerator().current_device_name()) for p in params],
                                             out=partitions[rank_in_group])
            handle = _dist_allgather_fn(partitions[rank_in_group], flat_tensor, ft_process_group)


            return AllGatherCoalescedHandle(
                allgather_handle=handle,
                params=params,
                partitions=partitions,
                world_size=world_size,
                use_secondary_tensor=use_secondary_tensor,
            )

        @instrument_w_nvtx
        def all_gather_coalesced(params: Iterable[Parameter],
                                 safe_mode: bool = False,
                                 quantize: bool = False) -> AllGatherCoalescedHandle:


            self._ensure_availability_of_partitioned_params(params)

            if self.num_partitions == 1:
                return _no_gather_coalesced(params)

            for param in params:
                if param.ft_status != ShardParamStatus.NOT_AVAILABLE:
                    raise RuntimeError(param.ft_summary())
                param.ft_status = ShardParamStatus.INFLIGHT


            ft_process_group = self.ft_process_group
            rank_in_group = self.rank
            world_size = self.dp_world_size
            use_secondary_tensor = params[0].ft_secondary_tensor is not None
            if self.shard_param_process_group and use_secondary_tensor:
                ft_process_group = self.shard_param_process_group
                rank_in_group = self.rank_in_group
                world_size = self.num_ranks_in_param_group


            params = sorted(params, key=lambda p: p.ft_id)

            if logger.isEnabledFor(logging.DEBUG):
                debug_rank0(f"-allgather_coalesced: {[p.ft_id for p in params]}")

            if safe_mode:


                assert_ints_same_as_other_ranks([p.ft_id for p in params])


                assert_ints_same_as_other_ranks([p.ft_tensor.ft_numel for p in params])

            if len(params) == 1:

                param = params[0]
                buffer_size = math.ceil(param.ft_numel / world_size) * world_size
                if use_secondary_tensor:
                    buffer_size = param.ft_secondary_tensor.shape[0] * world_size

                param_ft_tensor = param.ft_secondary_tensor if use_secondary_tensor else param.ft_tensor
                param_buffer = None
                param.ft_gather_buffer = None
                if reuse_buffers and not quantize and buffer_size == param.ft_numel:
                    gathered = _take_empty_buffer(buffer_size)
                    if gathered is None:
                        gathered = _GatherBuffer(
                            torch.empty(buffer_size,
                                        dtype=param_ft_tensor.dtype,
                                        device=get_accelerator().current_device_name(),
                                        requires_grad=False))
                    gathered.held = True
                    param.ft_gather_buffer = gathered
                    param_buffer = gathered.tensor.narrow(0, 0, buffer_size)
                if param_buffer is None:
                    param_buffer = torch.empty(
                        buffer_size,
                        dtype=param_ft_tensor.dtype if not quantize else torch.int8,
                        device=get_accelerator().current_device_name(),
                        requires_grad=False,
                    )
                if not quantize:
                    handles = _dist_allgather_fn(
                        param_ft_tensor.to(get_accelerator().current_device_name()),
                        param_buffer,
                        ft_process_group,
                    )
                    param.data = param_buffer.narrow(0, 0, param.ft_numel).view(param.ft_shape).to(param.device)
                    handle = AllGatherHandle(handles, param)
                    if param.ft_gather_buffer is not None:
                        handle.gather_buffers.append(param.ft_gather_buffer)
                    return handle
                else:
                    if hasattr(param_ft_tensor, "ft_quant_scale"):
                        scales = param_ft_tensor.ft_quant_scale
                        quantized_param = param_ft_tensor.data
                    else:
                        quantized_param, scales = self.quantizer_module.quantize(param_ft_tensor)
                    handle = _dist_allgather_fn(quantized_param.to(get_accelerator().current_device_name()),
                                                param_buffer, ft_process_group)

                    quant_scale_buffer = torch.empty(
                        scales.numel() * world_size,
                        dtype=scales.dtype,
                        device=get_accelerator().current_device_name(),
                        requires_grad=False,
                    )
                    quant_handle = _dist_allgather_fn(scales.to(get_accelerator().current_device_name()),
                                                      quant_scale_buffer, ft_process_group)
                    quant_info = QuantizationInfo()
                    quant_info.quantized_param = param_buffer.narrow(0, 0, param.ft_numel).view(param.ft_shape).to(
                        param.device)
                    quant_info.backend = self.quantizer_module
                    quant_info.quant_handle = quant_handle
                    quant_info.scale_buffer = quant_scale_buffer
                    return AllGatherHandle(handle, param, quantization=quant_info)

            else:
                if not quantize:
                    dtype_params = defaultdict(list)
                    for p in params:
                        dtype_params[p.ft_tensor.dtype].append(p)
                    handles = []
                    for dtype, params in dtype_params.items():
                        handles.append(_all_gather_dtype(dtype, params, world_size, rank_in_group, ft_process_group))

                    return MultipleAllGatherHandles(handles)

                else:
                    partition_sz = sum(p.ft_tensor.ft_numel for p in params)

                    if use_secondary_tensor:
                        partition_sz = sum(p.ft_tensor.ft_numel * p.ft_secondary_tensor_num_of_groups for p in params)

                    flat_tensor = torch.empty(partition_sz * world_size,
                                              dtype=torch.int8,
                                              device=get_accelerator().current_device_name(),
                                              requires_grad=False)

                    if use_secondary_tensor:
                        if hasattr(params[0].ft_secondary_tensor, "ft_quant_scale"):
                            quantized_param = instrument_w_nvtx(torch.cat)([
                                p.ft_secondary_tensor.data.to(get_accelerator().current_device_name()) for p in params
                            ])
                            scales = instrument_w_nvtx(torch.cat)([
                                p.ft_secondary_tensor.ft_quant_scale.to(get_accelerator().current_device_name())
                                for p in params
                            ])
                        else:
                            quantized_param, scales = self.quantizer_module.quantize(
                                instrument_w_nvtx(torch.cat)([
                                    p.ft_secondary_tensor.to(get_accelerator().current_device_name()) for p in params
                                ]))
                    else:
                        if hasattr(params[0].ft_tensor, "ft_quant_scale"):
                            quantized_param = instrument_w_nvtx(torch.cat)(
                                [p.ft_tensor.data.to(get_accelerator().current_device_name()) for p in params])
                            scales = instrument_w_nvtx(torch.cat)([
                                p.ft_tensor.ft_quant_scale.to(get_accelerator().current_device_name()) for p in params
                            ])
                        else:
                            quantized_param, scales = self.quantizer_module.quantize(
                                instrument_w_nvtx(torch.cat)(
                                    [p.ft_tensor.to(get_accelerator().current_device_name()) for p in params]))
                    quant_scale_buffer = torch.empty(
                        scales.numel() * world_size,
                        dtype=torch.float32,
                        device=get_accelerator().current_device_name(),
                        requires_grad=False,
                    )
                    handle = _dist_allgather_fn(quantized_param, flat_tensor, ft_process_group)
                    quant_handle = _dist_allgather_fn(scales, quant_scale_buffer, ft_process_group)
                    quant_info = QuantizationInfo()
                    quant_info.quantized_param = flat_tensor
                    quant_info.backend = self.quantizer_module
                    quant_info.quant_handle = quant_handle
                    quant_info.scale_buffer = quant_scale_buffer
                    quant_info.partition_sz = partition_sz
                    quant_info.world_size = world_size
                    return AllGatherCoalescedHandle(
                        allgather_handle=handle,
                        params=params,
                        partitions=None,
                        world_size=world_size,
                        use_secondary_tensor=use_secondary_tensor,
                        quantization=quant_info,
                    )

        def partition(param_list=None, hierarchy=0, has_been_updated=False):
            cls = param
            print_rank_0(f"{'--'*hierarchy}----Partitioning param {debug_param2name_id_shape_device(cls)}",
                         force=False)
            if param_list is None:
                param_list = [cls]
            self._partition(param_list, has_been_updated=has_been_updated)

        def reduce_gradients_at_owner(param_list=None, hierarchy=0):
            cls = param
            if param_list is None:
                param_list = [cls]
            print_rank_0(
                f"{'--'*hierarchy}----Reducing Gradients for param with ids {[param.ft_id for param in param_list]} to owner"
            )
            self._reduce_scatter_gradients(param_list)

        def partition_gradients(param_list=None, partition_buffers=None, hierarchy=0, accumulate=False):
            cls = param
            print_rank_0(
                f"{'--'*hierarchy}----Partitioning param gradient with id {debug_param2name_id_shape_device(cls)}")
            if param_list is None:
                param_list = [cls]
                if isinstance(partition_buffers, torch.Tensor):
                    partition_buffers = [partition_buffers]

            self._partition_gradients(param_list, partition_buffers=partition_buffers, accumulate=accumulate)

        def aligned_size():
            return self._aligned_size(param)

        def padding_size():
            return self._padding_size(param)

        def partition_numel():
            return self._partition_numel(param)

        def item_override():
            param.all_gather()
            return param._orig_item()

        def ft_summary(slf: torch.Tensor, use_debug_name: bool = False) -> dict:
            return {
                "id": debug_param2name_id(slf) if use_debug_name else slf.ft_id,
                "status": slf.ft_status.name,
                "numel": slf.numel(),
                "ft_numel": slf.ft_numel,
                "shape": tuple(slf.shape),
                "ft_shape": tuple(slf.ft_shape),
                "requires_grad": slf.requires_grad,
                "grad_shape": tuple(slf.grad.shape) if slf.grad is not None else None,
                "persist": slf.ft_persist,
                "active_sub_modules": slf.ft_active_sub_modules,
                "ft_tensor.shape": slf.ft_tensor.shape if slf.ft_tensor is not None else None
            }

        def convert_to_shard_parameters(param_list):
            self._convert_to_shard_parameters(param_list)

        def allgather_before(func: Callable) -> Callable:

            def wrapped(*args, **kwargs):
                param.all_gather()
                return func(*args, **kwargs)

            return wrapped


        param.all_gather = all_gather
        param.all_gather_coalesced = all_gather_coalesced
        param.partition = partition


        param.reduce_gradients_at_owner = reduce_gradients_at_owner
        param.partition_gradients = partition_gradients


        param.aligned_size = aligned_size
        param.padding_size = padding_size
        param.partition_numel = partition_numel
        param.ft_summary = types.MethodType(ft_summary, param)

        param.item = allgather_before(param.item)

        param.convert_to_shard_parameters = convert_to_shard_parameters

    def _aligned_size(self, param):
        return param.ft_numel + self._padding_size(param)

    def _padding_size(self, param):
        remainder = param.ft_numel % self.num_partitions
        return (self.num_partitions - remainder) if remainder else 0

    def _partition_numel(self, param):
        return param.ft_tensor.ft_numel

    def _ensure_availability_of_partitioned_params(self, params):
        swap_in_list = []
        swap_in_flight = []
        for param in params:
            if param.ft_tensor.status == PartitionedParamStatus.NOT_AVAILABLE:
                assert param.ft_tensor.final_location == OffloadDeviceEnum.nvme and param.ft_status == ShardParamStatus.NOT_AVAILABLE
                swap_in_list.append(param)
            if param.ft_tensor.status == PartitionedParamStatus.INFLIGHT:
                assert param.ft_tensor.final_location == OffloadDeviceEnum.nvme and param.ft_status == ShardParamStatus.NOT_AVAILABLE
                swap_in_flight.append(param)
        if len(swap_in_list) > 0:
            swap_in_list[0].nvme_swapper.swap_in(swap_in_list, async_op=False)
        elif len(swap_in_flight) > 0:
            swap_in_flight[0].nvme_swapper.synchronize_reads()

    @instrument_w_nvtx
    def _all_gather(self, param_list, async_op=False, hierarchy=None):


        self._ensure_availability_of_partitioned_params(param_list)

        handles = []
        all_gather_list = []
        for param in param_list:
            if param.ft_status == ShardParamStatus.NOT_AVAILABLE:
                if async_op:
                    handle = self._allgather_param(param, async_op=async_op, hierarchy=hierarchy)
                    param.ft_status = ShardParamStatus.INFLIGHT
                    handles.append(handle)
                else:
                    all_gather_list.append(param)

        if not async_op:
            if len(all_gather_list) == 1:
                ret_value = self._allgather_params(all_gather_list, hierarchy=hierarchy)
            else:
                all_gather_quantize_list = []
                all_gather_nonquantize_list = []
                for param in all_gather_list:
                    if hasattr(param.ft_tensor,
                               "ft_quant_scale") or (hasattr(param, "ft_secondary_tensor")
                                                     and hasattr(param.ft_secondary_tensor, "ft_quant_scale")):
                        all_gather_quantize_list.append(param)
                    else:
                        all_gather_nonquantize_list.append(param)

                self._allgather_params_coalesced(all_gather_nonquantize_list, hierarchy, quantize=False)
                self._allgather_params_coalesced(all_gather_quantize_list, hierarchy, quantize=True)
            for param in all_gather_list:
                param.ft_status = ShardParamStatus.AVAILABLE
            return None

        return handles

    def _partition(self, param_list, force=False, has_been_updated=False):
        for param in param_list:
            print_rank_0(f"Before Partitioning Param {param.ft_id}", force=False)
            if self.shard_param_process_group is not None:
                self._partition_param_sec(param)
            self._partition_param(param, has_been_updated=has_been_updated)

            param.ft_status = ShardParamStatus.NOT_AVAILABLE


    @instrument_w_nvtx
    def _partition_param(self, param, buffer=None, has_been_updated=False):
        assert param.ft_status is not ShardParamStatus.INFLIGHT, f" {param} Cannot partition a param in flight"
        global reuse_buffers
        print_rank_0(f"Param id {param.ft_id} status is {param.ft_status}", force=False)
        if param.ft_status is ShardParamStatus.AVAILABLE:
            print_rank_0(f"Partitioning param id {param.ft_id} reuse buffers {reuse_buffers}", force=False)


            if param.ft_tensor is not None and not has_been_updated:


                log_memory_snapshot(f'Before partitioning param {param.ft_id} {param.shape}', force=False)

                free_param(param)
                log_memory_snapshot(f'After partitioning param {param.ft_id} {param.shape}', force=False)

                if param.ft_tensor.final_location == OffloadDeviceEnum.nvme:
                    print_rank_0(f"Param {param.ft_id} partition released since it exists in nvme", force=False)
                    param.nvme_swapper.remove_partition_and_release_buffers([param])
                    print_rank_0(
                        f"after swap Param {param.ft_id} {param.ft_tensor.shape} partition released since it exists in nvme",
                        force=False)

                return

            tensor_size = self._aligned_size(param)
            partition_size = tensor_size // self.num_partitions
            if param.ft_tensor is None:
                final_location = None
                if self.remote_device == OffloadDeviceEnum.nvme and self.param_swapper.swappable_tensor(
                        numel=partition_size):
                    final_location = OffloadDeviceEnum.nvme
                    buffer = self.param_swapper.get_buffer(param, partition_size)
                    partitioned_tensor = torch.empty(0, dtype=param.dtype, device=buffer.device)
                    partitioned_tensor.data = buffer.data
                    print_rank_0(f"ID {param.ft_id} Initializing partition for the first time for nvme offload.")

                else:
                    if param.ft_persist:
                        device = self.local_device
                    elif self.remote_device == OffloadDeviceEnum.nvme:
                        device = OffloadDeviceEnum.cpu
                    else:
                        device = self.remote_device

                    partitioned_tensor = torch.empty(partition_size, dtype=param.dtype, device=device)

                    if not param.requires_grad and self.quantized_nontrainable_weights:
                        partitioned_tensor, partitioned_tensor.ft_quant_scale = self.quantizer_module.quantize(
                            partitioned_tensor)

                    if device == OffloadDeviceEnum.cpu and self.pin_memory:
                        partitioned_tensor = get_accelerator().pin_memory(partitioned_tensor)

                partitioned_tensor.requires_grad = False
                param.ft_tensor = partitioned_tensor
                param.ft_tensor.ft_numel = partition_size
                param.ft_tensor.status = PartitionedParamStatus.AVAILABLE
                param.ft_tensor.final_location = final_location

            start = partition_size * self.get_partition_rank()
            end = start + partition_size

            one_dim_param = param.contiguous().view(-1)

            if start < param.ft_numel and end <= param.ft_numel:
                src_tensor = one_dim_param.narrow(0, start, partition_size)

                with torch.no_grad():


                    param.ft_tensor.copy_(src_tensor)


            else:


                if start < param.ft_numel:
                    elems_to_copy = param.ft_numel - start
                    with torch.no_grad():


                        param.ft_tensor.narrow(0, 0,
                                               elems_to_copy).copy_(one_dim_param.narrow(0, start, elems_to_copy))


            log_memory_snapshot(f'Before partitioning param {param.ft_id} {param.shape}', force=False)
            free_param(param)
            log_memory_snapshot(f'After partitioning param {param.ft_id} {param.shape}', force=False)

            if param.ft_tensor.final_location == OffloadDeviceEnum.nvme:
                self.param_swapper.swap_out_and_release([param])
                print_rank_0(f"ID {param.ft_id} Offloaded to nvme offload and buffers released.")
                log_memory_snapshot(f"ID {param.ft_id} Offloaded to nvme offload and buffers released.", force=False)

            print_rank_0(f"ID {param.ft_id} partitioned type {param.dtype} dev {param.device} shape {param.shape}")

    @instrument_w_nvtx
    def _partition_param_sec(self, param, buffer=None, has_been_updated=False):
        assert param.ft_status is not ShardParamStatus.INFLIGHT, f" {param} Cannot partition a param in flight"
        global reuse_buffers


        if param.ft_status is ShardParamStatus.AVAILABLE:

            tensor_size = self._aligned_size(param)
            partition_size = tensor_size // self.dp_world_size

            secondary_partition_size = int(tensor_size // self.num_ranks_in_param_group)
            if param.ft_secondary_tensor is None:
                final_location = None
                secondary_partitioned_tensor = torch.empty(secondary_partition_size,
                                                           dtype=param.dtype,
                                                           device=self.remote_device)

                if self.pin_memory:
                    secondary_partitioned_tensor = secondary_partitioned_tensor.pin_memory()

                if not param.requires_grad and self.quantized_nontrainable_weights:
                    secondary_partitioned_tensor, secondary_partitioned_tensor.ft_quant_scale = self.quantizer_module.quantize(
                        secondary_partitioned_tensor)
                secondary_partitioned_tensor.requires_grad = False
                param.ft_secondary_tensor = secondary_partitioned_tensor
                param.ft_secondary_tensor.ft_numel = secondary_partition_size
                param.ft_secondary_tensor.status = PartitionedParamStatus.AVAILABLE
                param.ft_secondary_tensor.final_location = final_location


            secondary_start = secondary_partition_size * self.rank_in_group

            secondary_end = secondary_start + secondary_partition_size

            one_dim_param = param.contiguous().view(-1)


            sec_numel = param.ft_numel - secondary_start if secondary_end > param.ft_numel else secondary_partition_size


            param.ft_secondary_tensor.narrow(0, 0,
                                             sec_numel).copy_(one_dim_param.narrow(0, secondary_start, sec_numel))


            get_accelerator().current_stream().synchronize()

            print_rank_0(f"{param.ft_id} partitioned type {param.dtype} dev {param.device} shape {param.shape}",
                         force=False)

    def _param_status(self, param):
        if param.ft_tensor is not None:
            print_rank_0(
                f"Param id {param.ft_id}, param status: {param.ft_status}, param numel {param.ft_numel}, partitioned numel {param.ft_tensor.numel()}, data numel {param.data.numel()}"
            )
        else:
            print_rank_0(
                f"Param id {param.ft_id}, param status: {param.ft_status}, param numel {param.ft_numel}, partitioned ft_tensor {param.ft_tensor}, data numel {param.data.numel()}"
            )

    def _allgather_param(self, param, async_op=False, hierarchy=0):

        partition_size = param.ft_tensor.ft_numel

        tensor_size = partition_size * self.num_partitions
        aligned_param_size = self._aligned_size(param)
        assert tensor_size == aligned_param_size, f'param id {param.ft_id} aligned size {aligned_param_size} does not match tensor size {tensor_size}'

        print_rank_0(
            f"{'--'* hierarchy}---- Before allocating allgather param {debug_param2name_id_shape_status(param)} partition size={partition_size}"
        )

        log_memory_snapshot(
            f'Before allocate allgather param {debug_param2name_id_shape_status(param)} partition_size={partition_size} ',
            force=False)
        flat_tensor = torch.zeros(aligned_param_size, dtype=param.dtype, device=param.device).view(-1)
        log_memory_snapshot(
            f'After allocate allgather param {debug_param2name_id_shape_status(param)} {aligned_param_size} {partition_size} ',
            force=False)

        get_accelerator().synchronize()

        print_rank_0(
            f"{'--'* hierarchy}----allgather param with {debug_param2name_id_shape_status(param)} partition size={partition_size}"
        )


        if self.use_all_gather_into_tensor:
            handle = dist.all_gather_into_tensor(flat_tensor,
                                                 param.ft_tensor.to(get_accelerator().device_name()),
                                                 group=self.get_partition_dp_group(param),
                                                 async_op=async_op)
        else:
            partitions = []
            for i in range(self.num_partitions):
                partitions.append(flat_tensor.narrow(0, partition_size * i, partition_size))

                if i == dist.get_rank(group=self.get_partition_dp_group(param)):
                    partitions[i].data.copy_(param.ft_tensor.data, non_blocking=True)

            handle = dist.all_gather(partitions,
                                     partitions[self.get_partition_rank()],
                                     group=self.get_partition_dp_group(param),
                                     async_op=async_op)

        replicated_tensor = flat_tensor.narrow(0, 0, param.ft_numel).view(param.ft_shape)
        param.data = replicated_tensor.data
        return handle

    def _allgather_params_coalesced(self, param_list, hierarchy=0, quantize=False):


        if len(param_list) == 0:
            return

        if self.num_partitions == 1:
            handle = _no_gather_coalesced(param_list)
            handle.wait()
            return None


        partition_sizes = []
        local_tensors = []
        if quantize:
            quantize_scale_sizes = []
            quantize_scale_tensors = []
        for param in param_list:
            partition_sizes.append(param.ft_tensor.ft_numel)
            local_tensors.append(param.ft_tensor.to(get_accelerator().device_name()))
            if quantize:
                quantize_scale_sizes.append(param.ft_tensor.ft_quant_scale.numel())
                quantize_scale_tensors.append(param.ft_tensor.ft_quant_scale.to(get_accelerator().device_name()))

        allgather_params = []
        if quantize:
            allgather_quantize_scale = []
        for psize in partition_sizes:
            tensor_size = psize * self.num_partitions
            flat_tensor = torch.empty(tensor_size, dtype=param_list[0].ft_tensor.dtype,
                                      device=self.local_device).view(-1)
            flat_tensor.requires_grad = False
            allgather_params.append(flat_tensor)
        if quantize:
            for psize in quantize_scale_sizes:
                tensor_size = psize * self.num_partitions
                flat_tensor = torch.empty(tensor_size,
                                          dtype=param_list[0].ft_tensor.ft_quant_scale.dtype,
                                          device=self.local_device).view(-1)
                flat_tensor.requires_grad = False
                allgather_quantize_scale.append(flat_tensor)


        launch_handles = []
        launch_quantize_handles = []
        for param_idx, param in enumerate(param_list):
            input_tensor = local_tensors[param_idx].view(-1)

            if self.use_all_gather_into_tensor:

                h = dist.all_gather_into_tensor(allgather_params[param_idx],
                                                input_tensor,
                                                group=self.get_partition_dp_group(param),
                                                async_op=True)
                if quantize:
                    quantize_handle = dist.all_gather_into_tensor(allgather_quantize_scale[param_idx],
                                                                  quantize_scale_tensors[param_idx],
                                                                  group=self.get_partition_dp_group(param),
                                                                  async_op=True)
                    launch_quantize_handles.append(quantize_handle)
            else:
                output_list = []
                for i in range(self.num_partitions):
                    psize = partition_sizes[param_idx]
                    partition = allgather_params[param_idx].narrow(0, i * psize, psize)
                    output_list.append(partition)
                    if not get_accelerator().on_accelerator(partition):
                        logger.warning(
                            f'param {param_idx}, partition {i} is not on CUDA, partition shape {partition.size()}')


                h = dist.all_gather(output_list, input_tensor, group=self.get_partition_dp_group(param), async_op=True)
                if quantize:
                    output_scale_list = []
                    for i in range(self.num_partitions):
                        psize = quantize_scale_sizes[param_idx]
                        partition = allgather_quantize_scale[param_idx].narrow(0, i * psize, psize)
                        output_scale_list.append(partition)
                    quant_handle = dist.all_gather(output_scale_list,
                                                   quantize_scale_tensors[param_idx],
                                                   group=self.get_partition_dp_group(param),
                                                   async_op=True)
                    launch_quantize_handles.append(quant_handle)
            launch_handles.append(h)


        launch_handles[-1].wait()
        if quantize:
            for quant_handle in launch_quantize_handles:
                quant_handle.wait()


        for i, param in enumerate(param_list):
            gathered_tensor = allgather_params[i]
            if quantize:
                gathered_tensor = self.quantizer_module.dequantize(gathered_tensor, allgather_quantize_scale[i])
            param.data = gathered_tensor.narrow(0, 0, param.ft_numel).view(param.ft_shape).data


        get_accelerator().synchronize()

        return None

    def _allgather_params(self, param_list, hierarchy=0):
        if len(param_list) == 0:
            return

        partition_size = sum([param.ft_tensor.ft_numel for param in param_list])

        tensor_size = partition_size * self.num_partitions
        flat_tensor = torch.empty(tensor_size, dtype=param_list[0].ft_tensor.dtype, device=self.local_device)
        flat_tensor.requires_grad = False
        partitions = []
        for i in range(self.num_partitions):
            start = partition_size * i

            partitions.append(flat_tensor.narrow(0, start, partition_size))

            if i == self.get_partition_rank():
                offset = 0
                for param in param_list:
                    param_numel = param.ft_tensor.ft_numel

                    partitions[i].narrow(0, offset, param_numel).copy_(param.ft_tensor.data)

                    offset += param_numel

        if hasattr(param_list[0], 'ft_quant_scale'):
            scale_size = sum([param.ft_tensor.ft_quant_scale.numel() for param in param_list])
            scale_tensor_size = scale_size * self.world_size
            flat_scale_tensor = torch.empty(scale_tensor_size,
                                            dtype=param_list[0].ft_tensor.ft_quant_scale.dtype,
                                            device=self.local_device)
            flat_scale_tensor.requires_grad = False
            scale_partitions = []
            for i in range(self.world_size):
                start = scale_tensor_size * i
                scale_partitions.append(flat_scale_tensor.narrow(0, start, scale_tensor_size))
                if i == self.rank:
                    offset = 0
                    for param in param_list:
                        param_scale_numel = param.ft_tensor.ft_quant_scale.ft_numel

                        scale_partitions[i].narrow(0, offset,
                                                   param_scale_numel).copy_(param.ft_tensor.ft_quant_scale.data)

                        offset += param_scale_numel

        dist.all_gather_into_tensor(flat_tensor,
                                    partitions[self.get_partition_rank()],
                                    group=self.get_partition_dp_group(param),
                                    async_op=False)
        if hasattr(param_list[0], 'ft_quant_scale'):
            dist.all_gather(flat_scale_tensor,
                            param_list[0].ft_quant_scale,
                            group=self.get_partition_dp_group(param),
                            async_op=False)
        param_offset = 0

        for param in param_list:
            param_partition_size = param.ft_tensor.ft_numel
            param_size = param.ft_numel
            replicated_tensor = torch.empty(param.ft_shape, dtype=param.ft_tensor.dtype, device=self.local_device)

            for i in range(self.num_partitions):

                start = i * partition_size

                param_start = i * param_partition_size

                if param_start < param_size:
                    numel_to_copy = min(param_size - param_start, param_partition_size)

                    part_to_copy = partitions[i].narrow(0, param_offset, numel_to_copy)

                    replicated_tensor.view(-1).narrow(0, param_start, numel_to_copy).copy_(part_to_copy)

            param_offset += param.ft_tensor.ft_numel
            if hasattr(param_list[0], 'ft_quant_scale'):
                replicated_tensor = self.quantizer_module.dequantize(replicated_tensor, flat_scale_tensor)
            param.data = replicated_tensor.data

        return None

    def _reduce_scatter_gradients(self, param_list):


        handles_and_reduced_partitions = []
        for param in param_list:
            assert param.grad.numel(
            ) == param.ft_numel, f"{param.grad.numel()} != {param.ft_numel} Cannot reduce scatter gradients whose size is not same as the params"

            handles_and_reduced_partitions.append(self._reduce_scatter_gradient(param))

        for param, (handle, reduced_partition) in zip(param_list, handles_and_reduced_partitions):
            if handle is not None:
                handle.wait()


            partition_size = param.ft_tensor.ft_numel
            start = self.get_partition_rank() * partition_size
            end = start + partition_size

            if start < param.ft_numel < end:
                elements = param.ft_numel - start
                param.grad.view(-1).narrow(0, start, elements).copy_(reduced_partition.narrow(0, 0, elements))

    def _reduce_scatter_gradient(self, param):

        partition_size = param.ft_tensor.ft_numel


        total_size = partition_size * self.num_partitions
        input_list = []

        for i in range(self.num_partitions):

            start = i * partition_size
            end = start + partition_size


            if start < param.ft_numel and end <= param.ft_numel:
                input = param.grad.view(-1).narrow(0, start, partition_size)
            else:
                input = torch.zeros(partition_size, dtype=param.dtype, device=param.device)

                if start < param.ft_numel:
                    elements = param.ft_numel - start
                    input.narrow(0, 0, elements).copy_(param.grad.view(-1).narrow(0, start, elements))

            input_list.append(input)

        rank = dist.get_rank(group=self.get_partition_dp_group(param))
        handle = dist.reduce_scatter(input_list[rank],
                                     input_list,
                                     group=self.get_partition_dp_group(param),
                                     async_op=True)

        return handle, input_list[rank]

    def _partition_gradients(self, param_list, partition_buffers=None, accumulate=False):
        if partition_buffers is None:
            partition_buffers = [None] * len(param_list)

        for param, partition_buffer in zip(param_list, partition_buffers):
            self._partition_gradient(param, partition_buffer=partition_buffer, accumulate=accumulate)

    def _partition_gradient(self, param, partition_buffer=None, accumulate=False):


        print_rank_0(
            f"Partitioning param {param.ft_id} gradient of size {param.grad.numel()} type {param.grad.dtype} part_size {param.ft_tensor.ft_numel}"
        )
        log_memory_snapshot("Before partitioning gradients", force=False)
        partition_size = param.ft_tensor.ft_numel

        if partition_buffer is None:
            assert not accumulate, "No buffer to accumulate to"
            partition_buffer = torch.zeros(partition_size, dtype=param.dtype, device=param.device)
        else:
            assert partition_buffer.numel(
            ) >= partition_size, f"The partition buffer size {partition_buffer.numel()} should match the size of param.ft_tensor {partition_size}"

        rank = dist.get_rank(group=self.get_partition_dp_group(param))
        start = partition_size * rank
        end = start + partition_size

        dest_tensor_full_buffer = partition_buffer.view(-1).narrow(0, 0, partition_size)


        if start < param.ft_numel:
            elements = min(param.ft_numel - start, partition_size)

            dest_tensor = dest_tensor_full_buffer.narrow(0, 0, elements)
            src_tensor = param.grad.view(-1).narrow(0, start, elements)


            if not accumulate:
                dest_tensor.copy_(src_tensor)


            elif src_tensor.device == dest_tensor.device:
                dest_tensor.add_(src_tensor)


            else:
                acc_tensor = torch.empty(src_tensor.numel(), dtype=param.dtype, device=param.device)

                acc_tensor.copy_(dest_tensor)
                acc_tensor.add_(src_tensor)
                dest_tensor.copy_(acc_tensor)


        param.grad.data = dest_tensor_full_buffer.data
        log_memory_snapshot("After partitioning gradients", force=False)

    def get_partition_dp_group(self, param):
        return param.ft_process_group

    def get_partition_rank(self):


        return self.rank

    @property
    def num_partitions(self):
        return self.dp_world_size

    def get_dp_process_group(self):

        return self.ft_process_group


class GatheredParameters:

    def __init__(self, params, modifier_rank=None, fwd_module=None, enabled=True):


        self.enabled = enabled
        if not enabled:
            return

        if isinstance(params, Iterable) and not isinstance(params, torch.Tensor):


            params = list(params)
        else:

            params = [params]

        if not any(is_shard_param(p) for p in params):
            self.enabled = False
            return

        self.params = [p for p in params if hasattr(p, "ft_id")]
        self.params = sorted(
            set(self.params), key=lambda x: x.ft_id
        )
        self.src_rank = None
        if modifier_rank is not None:
            if self.params[0].ft_process_group == dist.get_world_group():
                self.src_rank = modifier_rank
            else:

                self.src_rank = dist.get_global_rank(self.params[0].ft_process_group, modifier_rank)
        self.fwd_module = fwd_module
        if self.fwd_module is not None:

            for p in self.params:
                register_external_parameter(self.fwd_module, p)

    def __enter__(self):
        if not self.enabled:
            return
        self.params[0].all_gather(param_list=self.params)

    def __exit__(self, *exc):
        if not self.enabled:
            return
        if self.src_rank is None:
            self.params[0].partition(param_list=self.params, has_been_updated=False)
            return

        handles = [dist.broadcast(p.data, self.src_rank, group=p.ft_process_group, async_op=True) for p in self.params]
        for h in handles:
            h.wait()
        self.params[0].partition(param_list=self.params, has_been_updated=True)
