




import torch
from fleetrain import comm as dist
from packaging import version as pkg_version
from collections import OrderedDict
from torch._utils import _flatten_dense_tensors, _unflatten_dense_tensors

from fleetrain.runtime.base_optimizer import ShardOptimizer
from fleetrain.runtime.fp16.loss_scaler import CreateLossScaler
from fleetrain.runtime.utils import (empty_cache, log_memory_snapshot, inf, is_model_parallel_parameter,
                                     pad_to_alignment, gather_slices_from_ranks)
from fleetrain.runtime.shard.config import ShardStageEnum
from fleetrain.runtime.shard.offload_config import OffloadDeviceEnum
from fleetrain.ops.adam import FleetrainCPUAdam
from fleetrain.utils import logger
from fleetrain.utils.bwc import bwc_tensor_model_parallel_rank
from fleetrain.moe.utils import is_moe_param
from fleetrain.git_version_info import version

from fleetrain.runtime.constants import PIPE_REPLICATED
from fleetrain.accelerator import get_accelerator

from fleetrain.checkpoint.constants import (FT_VERSION, GROUP_PADDINGS, PARTITION_COUNT, LOSS_SCALER,
                                            OWNED_MASTER_SLICES, BASE_OPTIMIZER_STATE,
                                            BASE_OPTIMIZER_STATE_STEP, CLIP_GRAD, SHARD_STAGE, PARAM_SLICE_MAPPINGS)
from fleetrain.utils import link_hp_params, lazy_init_hp_params_optimizer_state
from fleetrain.checkpoint import enable_universal_checkpoint

from fleetrain.utils import groups
# Toggle this to true to enable correctness test
# with gradient partitioning and without
slice_correctness_check = False

OPTIMIZER_ALLGATHER_TIMER = 'optimizer_allgather'
OPTIMIZER_GRADIENTS_TIMER = 'optimizer_gradients'
OPTIMIZER_STEP_TIMER = 'optimizer_step'
OPTIMIZER_TIMERS = [OPTIMIZER_ALLGATHER_TIMER, OPTIMIZER_GRADIENTS_TIMER, OPTIMIZER_STEP_TIMER]


def input(msg):
    return


def group_by_tensor_type(tensors):
    device_type = get_accelerator().device_name()
    dtypes = [
        "torch.{}.HalfTensor".format(device_type), "torch.{}.FloatTensor".format(device_type),
        "torch.{}.DoubleTensor".format(device_type), "torch.{}.BFloat16Tensor".format(device_type)
    ]
    buckets = []
    for i, dtype in enumerate(dtypes):
        bucket = [t for t in tensors if t.type() == dtype]
        if bucket:
            buckets.append(bucket)
    return buckets


def isclose(a, b, rtol=1e-09, atol=0.0):
    return abs(a - b) <= max(rtol * max(abs(a), abs(b)), atol)


def lcm(x, y):
    from fractions import gcd  # or can import gcd from `math` in Python 3
    return x * y // gcd(x, y)


def get_alignment_padding(tensor_list, alignment):
    num_elements = sum([tensor.numel() for tensor in tensor_list])
    remainder = num_elements % alignment
    return (alignment - remainder) if remainder else remainder


def print_rank_msg(msg):
    print(f"rank {dist.get_rank()} - {msg}")


def _get_padded_tensor(src_tensor, size):
    if src_tensor.numel() >= size:
        return src_tensor
    padded_tensor = torch.zeros(size, dtype=src_tensor.dtype, device=src_tensor.device)
    slice_tensor = torch.narrow(padded_tensor, 0, 0, src_tensor.numel())
    slice_tensor.data.copy_(src_tensor.data)
    return padded_tensor


def _pad_tensor_by_size(src_tensor, pad_size, dtype, device):
    padded_tensor = torch.zeros(src_tensor.numel() + pad_size, dtype=dtype, device=device)
    padded_tensor.data[:src_tensor.numel()].copy_(src_tensor.data)
    return padded_tensor


class FleetrainShardOptimizer(ShardOptimizer):
    """
    FleetrainShardOptimizer designed to reduce the memory footprint
    required for training large deep learning models.

    For more details please see the internal design notes


    For usage examples, refer to TODO: Fleetrain Tutorial

    """

    def __init__(self,
                 init_optimizer,
                 param_names,
                 timers,
                 static_loss_scale=1.0,
                 dynamic_loss_scale=False,
                 dynamic_loss_args=None,
                 verbose=True,
                 packed_grads=True,
                 sync_chunk_numel=500000000,
                 merge_dest_ranks_per_chunk=True,
                 gather_chunk_numel=5000000000,
                 dp_process_group=None,
                 expert_parallel_group=None,
                 expert_data_parallel_group=None,
                 reduce_scatter=True,
                 async_grad_sync=False,
                 offload_optimizer_config=None,
                 mpu=None,
                 clip_grad=0.0,
                 gradient_accumulation_dtype=torch.float32,
                 communication_data_type=torch.float16,
                 postscale_gradients=True,
                 gradient_predivide_factor=1.0,
                 gradient_accumulation_steps=1,
                 ignore_unused_parameters=True,
                 partition_grads=True,
                 interleaved_gradients=False,
                 has_moe_layers=False,
                 fp16_master_weights_and_gradients=False,
                 elastic_checkpoint=False):

        if offload_optimizer_config is not None and offload_optimizer_config.device != OffloadDeviceEnum.none:
            self.cpu_offload = True
            self.cpu_offload_pin_memory = offload_optimizer_config.pin_memory
        else:
            self.cpu_offload = False
            self.cpu_offload_pin_memory = False

        if dist.get_rank() == 0:
            logger.info(f"Sync chunk size {sync_chunk_numel}")
            logger.info(f"Gather chunk size {gather_chunk_numel}")
            logger.info(f"CPU Offload: {self.cpu_offload}")
            logger.info(f'Interleaved gradient slicing: {interleaved_gradients}')
        # The fused optimizer does all the work. We need this layer for two reason:
        # 1. maintain same user API from apex.fp16_utils
        # 2. keep common stuff here in case we need to add ne552w fused optimizer later

        self.elastic_checkpoint = elastic_checkpoint
        self.param_names = param_names
        self.mpu = mpu
        # differences from apex.fp16_utils:
        # - assume all model params in fp16
        # - assume all params requires grad
        # - flat by groups, not keeping state. TODO: remove state explicitly?
        # - master grad and unflat master weight never exist. TODO: a way to save out unflat master?
        if not get_accelerator().is_available():
            raise SystemError("Accelerator is not detected, cannot perform low precision training (e.g., fp16, bf16).")
        self.optimizer = init_optimizer

        # Use torch (un)flatten ops
        self.flatten = _flatten_dense_tensors
        self.unflatten = _unflatten_dense_tensors

        # Shard stage 1 (False) or 2 (True)
        self.partition_gradients = partition_grads
        self.shard_stage_string = "Shard-2" if partition_grads else "Shard-1"

        self.timers = timers

        self.reduce_scatter = reduce_scatter

        self.async_grad_sync = async_grad_sync

        self.fleetrain_adam_offload = self.cpu_offload

        self.device = get_accelerator().current_device_name() if not self.cpu_offload else 'cpu'

        self.dp_process_group = dp_process_group
        self.sequence_parallel_size = groups._get_sequence_parallel_world_size()
        #expert parallel group
        self.ep_process_group = expert_parallel_group

        #data parallel group for experts
        self.expert_dp_process_group = expert_data_parallel_group

        #data parallel size for non-experts
        dp_size = dist.get_world_size(group=self.dp_process_group)

        #For MoE models this maybe different for different param group
        #It will be modified during MoE setup later in the init
        self.group_dp_process_groups = [dp_process_group for i in range(len(self.optimizer.param_groups))]
        self.partition_count = [dp_size for i in range(len(self.optimizer.param_groups))]

        self.is_gradient_accumulation_boundary = True

        # CPU-Offload requires contiguous gradients
        self.packed_grads = packed_grads or self.cpu_offload

        self.has_moe_layers = has_moe_layers
        if self.has_moe_layers:
            self._configure_moe_settings()
        self._global_grad_norm = 0.

        if mpu is None:
            self.model_parallel_group = None
            self.model_parallel_world_size = 1
            self.model_parallel_rank = 0
        else:
            self.model_parallel_group = mpu.get_model_parallel_group()
            self.model_parallel_world_size = mpu.get_model_parallel_world_size()
            self.model_parallel_rank = bwc_tensor_model_parallel_rank(mpu)

        self.overflow = False
        self.clip_grad = clip_grad
        self.communication_data_type = communication_data_type
        self.gradient_predivide_factor = gradient_predivide_factor
        self.postscale_gradients = postscale_gradients
        self.gradient_accumulation_steps = gradient_accumulation_steps
        self.micro_step_id = 0
        self.ignore_unused_parameters = ignore_unused_parameters
        self.interleaved_gradients = interleaved_gradients

        self.oversize_param_to_sync = None
        self.fp16_master_weights_and_gradients = fp16_master_weights_and_gradients

        if self.fp16_master_weights_and_gradients:
            assert self.cpu_offload and type(self.optimizer) in [FleetrainCPUAdam], \
            f"fp16_master_and_gradients requires optimizer to support keeping fp16 master and gradients while keeping the optimizer states in fp32."\
            f"Currently only supported using Shard-Offload with FleetrainCPUAdam. But current setting is Shard-Offload:{self.cpu_offload} and optimizer type {type(self.optimizer)}." \
            f"Either disable fp16_master_weights_and_gradients or enable {self.shard_stage_string} Offload with FleetrainCPUAdam."

        if self.reduce_scatter and self.partition_gradients:
            valid_reduce_scatter_dtypes = (torch.float16, torch.bfloat16, torch.float32)
            assert self.communication_data_type in valid_reduce_scatter_dtypes, f"{self.shard_stage_string} supports {valid_reduce_scatter_dtypes} communication_data_type with reduce scatter enabled. Got: '{self.communication_data_type}'"
            assert self.gradient_predivide_factor == 1.0, f"gradient_predivide_factor != 1.0 is not yet supported with {self.shard_stage_string} with reduce scatter enabled"
            assert self.postscale_gradients, f"pre-scale gradients is not yet supported with {self.shard_stage_string} with reduce scatter enabled"

        # param flattened by groups
        self.lowp_groups = []
        self.lowp_groups_flat = []

        # param partitioned by data parallel degree
        # this will contain a list of equal sized tensors
        # each of which will be updated by a different process
        self.lowp_group_slices = []

        # a single 32-bit partition of the parallel partitioned parameters
        # that this process will update
        self.owned_master_slices = []

        # param partition info

        # These are the parameters in each group that will not be updated by this process directly
        self.foreign_params = []

        # These are the parameters that will be updated by this process directly
        self.owned_params = []

        # Offset from the first parameter in the self.owned_params
        # the parameter boundaries may not align with partition boundaries
        # so we need to keep track of the offset
        self.first_offset = []

        # number of elements per partition in each group
        self.partition_size = []

        # align nccl all-gather send buffers to 4-byte boundary
        self.comm_align_factor = 2  # 4-byte alignment/sizeof(fp16) = 2

        assert (
            gather_chunk_numel % self.comm_align_factor == 0
        ), f"gather_chunk_numel must be a multiple of comm_align_factor, {self.comm_align_factor} "

        self.all_reduce_print = False
        self.dtype = self.optimizer.param_groups[0]['params'][0].dtype
        self.gradient_accumulation_dtype = gradient_accumulation_dtype

        if self.dtype != self.gradient_accumulation_dtype:
            self.separate_accum_dtype = True
        else:
            self.separate_accum_dtype = False
        if self.separate_accum_dtype and not self.partition_gradients:
            self.use_side_grad_accum = True
        else:
            self.use_side_grad_accum = False

        self.interleaved_lowp_groups = []
        self.interleaved_lowp_indices = []
        self.interleaved_lowp_meta = []

        # Use different parallel to do all_to_all_reduce related things
        # padding on each partition for alignment purposes
        self.groups_padding = []
        # loop to deal with groups
        for i, param_group in enumerate(self.optimizer.param_groups):
            partition_id = dist.get_rank(group=self.group_dp_process_groups[i])

            # push this group to list before modify
            # TODO: Explore simplification that avoids the extra book-keeping by pushing the reordered group
            trainable_parameters = []
            for param in param_group['params']:
                if param.requires_grad:
                    param.grad_accum = None
                    trainable_parameters.append(param)
            self.lowp_groups.append(trainable_parameters)

            # not sure why apex was cloning the weights before flattening
            # removing cloning here

            log_memory_snapshot(f"Before moving param group {i} to CPU")
            # move all the parameters to cpu to free up GPU space for creating flat buffer

            # Create temp CPU param copies, free accelerator tensors
            orig_group_numel = 0
            for param in self.lowp_groups[i]:
                orig_group_numel += param.numel()
                param.cpu_data = param.data.cpu()
                param.data = torch.empty(1).to(param.device)

            empty_cache()
            log_memory_snapshot(f"After moving param group {i} to CPU", force=False)

            # Reorder group parameters for load balancing of gradient partitioning during backward among ranks.
            # This ensures that gradients are reduced in a fashion such that ownership round robins among the ranks.
            # For example, rather than 3 gradients (g_n+2, g_n+1, g_n) that are reduced consecutively belonging
            # to the same rank, instead they will belong to 3 ranks (r_m+2, r_m+1, r_m).
            if self.interleaved_gradients:
                interleaved_tensors, interleaved_indices = self._interleaved_reorder(
                    self.lowp_groups[i], dist.get_world_size(group=self.group_dp_process_groups[i]))
            else:
                interleaved_tensors = self.lowp_groups[i]
                interleaved_indices = list(range(len(self.lowp_groups[i])))

            self.interleaved_lowp_groups.append(interleaved_tensors)
            self.interleaved_lowp_indices.append(interleaved_indices)

            # Create meta tensors list, ordered according to interleaved_tensors
            meta_tensors = []
            for param in interleaved_tensors:
                meta_tensors.append(torch.zeros_like(param.cpu_data, device="meta"))
            self.interleaved_lowp_meta.append(meta_tensors)

            # create flat buffer in CPU
            flattened_buffer = self.flatten_with_alignment(
                self.interleaved_lowp_groups[i],
                self.comm_align_factor * dist.get_world_size(group=self.group_dp_process_groups[i]),
                use_cpu_data=True)

            # free temp CPU params
            for param in self.lowp_groups[i]:
                del param.cpu_data

            # Move CPU flat tensor to the accelerator memory.
            self.lowp_groups_flat.append(flattened_buffer.to(get_accelerator().current_device_name()))
            del flattened_buffer

            log_memory_snapshot(f"After flattening and moving param group {i} to GPU", force=False)

            # Record padding required for alignment
            if partition_id == dist.get_world_size(group=self.group_dp_process_groups[i]) - 1:
                padding = self.lowp_groups_flat[i].numel() - orig_group_numel
            else:
                padding = 0
            self.groups_padding.append(padding)

            if dist.get_rank(group=self.group_dp_process_groups[i]) == 0:
                log_memory_snapshot(f"After Flattening and after emptying param group {i} cache", force=False)

            # set model lowp weight to slices of flattened buffer
            self._update_model_lowp_weights(i)

            # divide the flat weights into near equal partition equal to the data parallel degree
            # each process will compute on a different part of the partition
            data_parallel_partitions = self.slice_across_ranks(self.lowp_groups_flat[i], i)
            self.lowp_group_slices.append(data_parallel_partitions)

            # verify that data partition start locations are 4-byte aligned
            for partitioned_data in data_parallel_partitions:
                assert (partitioned_data.data_ptr() % (2 * self.comm_align_factor) == 0)

            # A partition of the fp32 master weights that will be updated by this process.
            # Note that the params in owned_master_slices is cloned and detached
            # from the origin params of the model.
            if not fp16_master_weights_and_gradients:
                weights_partition = self.lowp_group_slices[i][partition_id].to(
                    self.device).clone().float().detach()
            else:
                weights_partition = self.lowp_group_slices[i][partition_id].to(
                    self.device).clone().half().detach()

            if self.cpu_offload:
                weights_partition = get_accelerator().pin_memory(weights_partition)

            self.owned_master_slices.append(weights_partition)

            # Set local optimizer to have flat params of its own partition.
            # After this, the local optimizer will only contain its own partition of params.
            # In that case, the local optimizer only saves the states(momentum, variance, etc.) related to its partition's params(shard stage1).
            self.owned_master_slices[
                i].requires_grad = True  # keep this in case internal optimizer uses it
            param_group['params'] = [self.owned_master_slices[i]]

            partition_size = len(self.lowp_groups_flat[i]) / dist.get_world_size(group=self.group_dp_process_groups[i])
            owned_params, foreign_params, first_offset = self.split_params_by_owner(
                self.interleaved_lowp_groups[i], partition_size, partition_id)

            self.partition_size.append(partition_size)
            self.owned_params.append(owned_params)
            self.foreign_params.append(foreign_params)
            self.first_offset.append(first_offset)

        self.sync_chunk_numel = int(sync_chunk_numel)
        self.merge_dest_ranks_per_chunk = merge_dest_ranks_per_chunk
        self.gather_chunk_numel = int(gather_chunk_numel)

        self.sync_stream = None if get_accelerator().is_synchronized_device() else get_accelerator().Stream()
        #self.copy_grad_stream = get_accelerator().Stream()
        self.callback_queued = False

        self.param_dict = {}

        # map between param_id and bool to specify if a param is in this partition
        self.param_is_owned = {}

        self.grad_queue_tensors = []
        self.grad_queue_params = []
        self.grad_queue_numel = 0
        self.param_synced_flags = []
        self._release_grad_queue_buffers()
        self.deferred_grad_drops = None
        self.grad_queue_has_moe_params = False

        # simplified param id
        self.param_id = {}

        #interesting code: unique ids being assigned to individual parameters
        largest_param_numel = 0
        count = 0
        for i, params_group in enumerate(self.lowp_groups):
            for param in params_group:
                unique_id = id(param)
                self.param_id[unique_id] = count
                self.param_dict[count] = param
                self.param_synced_flags.append(False)
                if param.numel() > largest_param_numel:
                    largest_param_numel = param.numel()
                count = count + 1

        for param_group in self.owned_params:
            for param in param_group:
                self.param_is_owned[self.get_param_id(param)] = True

        for param_group in self.foreign_params:
            for param in param_group:
                self.param_is_owned[self.get_param_id(param)] = False

        if self.cpu_offload:
            self.host_grad_accum = {}
            self.param_grad_norms = {}
            self.local_overflow = False
            self.grad_position = {}
            self.host_grad_scratch = torch.zeros(largest_param_numel,
                                                                device=self.device,
                                                                dtype=self.dtype)
            if self.cpu_offload_pin_memory:
                self.host_grad_scratch = get_accelerator().pin_memory(
                    self.host_grad_scratch)
            self.device_grad_scratch = torch.zeros(largest_param_numel,
                                                                device=get_accelerator().current_device_name(),
                                                                dtype=self.dtype)
            for i, params_group in enumerate(self.lowp_groups):
                self.get_grad_position(i, self.owned_params[i], self.first_offset[i], self.partition_size[i])

        # mapping from parameter to partition that it belongs to
        self.param_owner_ids = {}

        # stores if a partition has been reduced in this step
        self.owner_synced_flags = {}

        # number of grads in partition that still need to be computed
        self.owned_grads_outstanding = {}

        # total number of grads in partition
        self.owned_grads_expected = {}

        # stores if a grad in a partition has been computed or not
        self.grad_seen_flags = {}

        # stores the offset at which a parameter gradient needs to be inserted in a partition
        self.grad_store_offset = {}

        # the offset in the gradient at which it must be inserted at the beginning of the partition
        self.grad_owner_offset = {}

        # will store the averaged gradients required by this partition
        self.owned_mean_grads = {}

        # For cpu_offload, will store the averaged gradients required by this partition
        self.host_grad_views = {}

        # store index of first parameter in each partition
        self.first_owned_param_index = {}

        # initializes all data structures for implementing gradient partitioning
        self.init_grad_slice_tables()

        # resets the data structure value for the next backward propagation
        self.reset_grad_slice_tables()

        # creates backward hooks for gradient partitioning
        self._grad_acc_hooks = []
        if self.partition_gradients or self.async_grad_sync:
            self.install_grad_ready_hooks()

        self.custom_loss_scaler = False
        self.external_loss_scale = None

        # we may have a way of fusing dynamic scale. Do not support for now
        self.loss_scaler = CreateLossScaler(dtype=self.dtype,
                                            static_loss_scale=static_loss_scale,
                                            dynamic_scaling=dynamic_loss_scale,
                                            dynamic_loss_args=dynamic_loss_args)
        self.dynamic_loss_scale = self.loss_scaler.dynamic

        if self.dtype != torch.float16:
            # Only fp16 should use dynamic loss scaling
            assert self.loss_scaler.cur_scale == 1.0
            assert not self.dynamic_loss_scale

        log_memory_snapshot("Before initializing optimizer states", force=True)
        self.initialize_optimizer_states()
        log_memory_snapshot("After initializing optimizer states", force=True)

        if dist.get_rank() == 0:
            logger.info(f"optimizer state initialized")

        if dist.get_rank(group=self.dp_process_group) == 0:
            log_memory_snapshot(f"After initializing Shard optimizer", force=True)

        self._link_all_hp_params()
        self._hp_optimizer_states_linked = False

        self._enable_universal_checkpoint()
        self._param_slice_mappings = self._create_param_mapping()

    def destroy(self):
        for hook in self._grad_acc_hooks:
            hook.remove()
        self.print_rank_0("Removed grad acc hooks")

    def _enable_universal_checkpoint(self):
        for lp_param_group in self.lowp_groups:
            enable_universal_checkpoint(param_list=lp_param_group)

    def _create_param_mapping(self):
        param_mapping = []
        for i, _ in enumerate(self.optimizer.param_groups):
            param_mapping_per_group = OrderedDict()
            for lp in self.lowp_groups[i]:
                if lp._hp_mapping is not None:
                    lp_name = self.param_names[lp]
                    param_mapping_per_group[lp_name] = lp._hp_mapping.get_hp_fragment_address()
            param_mapping.append(param_mapping_per_group)

        return param_mapping

    def _link_all_hp_params(self):
        dp_world_size = dist.get_world_size(group=self.dp_process_group)
        if self.cpu_offload:
            self._get_host_grad_views()

        for i, _ in enumerate(self.optimizer.param_groups):
            # Link lowp and fp32 params in partition
            partition_id = dist.get_rank(group=self.group_dp_process_groups[i])
            partition_size = self.lowp_groups_flat[i].numel() // dp_world_size
            flat_hp_partition = self.owned_master_slices[i]
            link_hp_params(lp_param_list=self.lowp_groups[i],
                           flat_hp_partition=flat_hp_partition,
                           gradient_dict=self.owned_mean_grads,
                           host_grad_views=self.host_grad_views,
                           use_offload=self.cpu_offload,
                           param_group_index=i,
                           partition_start=partition_id * partition_size,
                           partition_size=partition_size,
                           dp_group=self.group_dp_process_groups[i])

    def _lazy_init_hp_params_optimizer_state(self):
        if not self._hp_optimizer_states_linked:
            for i, _ in enumerate(self.optimizer.param_groups):
                lazy_init_hp_params_optimizer_state(self.lowp_groups[i], self.owned_master_slices[i],
                                                    self.optimizer.state)
            self._hp_optimizer_states_linked = True

    def is_moe_group(self, group):
        return 'moe' in group and group['moe']

    def _configure_moe_settings(self):
        # if we're using Shard stage 2, ensure contiguous gradients are used
        if self.partition_gradients:
            assert self.packed_grads, "Contiguous Gradients in Shard Stage 2 must be set to True for MoE. Other code paths are not tested with MoE"
        # NOTE: To run Shard stage 1 with MoE, we need to set self.packed_grads to True or ignore the assertion
        if not self.partition_gradients and not self.packed_grads:
            logger.warn(
                "Shard Stage 1 has not been thoroughly tested with MoE. This configuration is still experimental.")
        assert self.reduce_scatter, "Reduce Scatter in Shard Stage 2 must be set to True for MoE. Other code paths are not tested with MoE"

        assert any(
            [self.is_moe_group(group) for group in self.optimizer.param_groups]
        ), "The model has moe layers, but None of the param groups are marked as MoE. Create a param group with 'moe' key set to True before creating optimizer"
        self.is_moe_param_group = []
        for i, group in enumerate(self.optimizer.param_groups):
            if self.is_moe_group(group):
                assert all([is_moe_param(param)
                            for param in group['params']]), "All params in MoE group must be MoE params"
                self.group_dp_process_groups[i] = self.expert_dp_process_group[group['name']]
                self.partition_count[i] = dist.get_world_size(group=self.expert_dp_process_group[group['name']])
                self.is_moe_param_group.append(True)
            else:
                self.is_moe_param_group.append(False)

        assert self.expert_dp_process_group is not None, "Expert data parallel group should be configured with MoE"
        assert self.ep_process_group is not None, "Expert parallel group should be configured with MoE"

    def _update_model_lowp_weights(self, group_index):
        updated_params = self.unflatten(self.lowp_groups_flat[group_index], self.interleaved_lowp_meta[group_index])
        for p, q in zip(self.interleaved_lowp_groups[group_index], updated_params):
            p.data = q.data

        # set model fp16 weight to slices of reordered flattened buffer
        for param_index, param in enumerate(self.lowp_groups[group_index]):
            new_index = self.interleaved_lowp_indices[group_index][param_index]
            param.data = self.interleaved_lowp_groups[group_index][new_index].data

    def _interleaved_reorder(self, tensor_list, num_partitions):

        # disable round robin if need to debug something
        # return tensor_list, list(range(len(tensor_list)))

        partition_tensors = {}

        for i, tensor in enumerate(tensor_list):
            j = i % num_partitions
            if not j in partition_tensors:
                partition_tensors[j] = []
            partition_tensors[j].append((i, tensor))

        reordered_tensors = []
        reordered_indices = {}

        for partition_index in partition_tensors.keys():
            for i, (original_index, tensor) in enumerate(partition_tensors[partition_index]):
                reordered_indices[original_index] = len(reordered_tensors)
                reordered_tensors.append(tensor)

        return reordered_tensors, reordered_indices

    def _release_grad_queue_buffers(self):
        if self.packed_grads:
            self.grad_queue_buffers = None
            self.owned_grad_store = None
            self.owned_grad_cursor = 0

    def initialize_optimizer_states(self):

        for i, group in enumerate(self.lowp_groups):
            single_grad_partition = torch.zeros(int(self.partition_size[i]),
                                                dtype=self.owned_master_slices[i].dtype,
                                                device=self.device)
            self.owned_master_slices[i].grad = get_accelerator().pin_memory(
                single_grad_partition) if self.cpu_offload_pin_memory else single_grad_partition

        # Initialize the optimizer states with the flattened fp32 partition.
        # State initialization for the Adagrad optimizer occurs at construction as opposed to other optimizers
        # which do lazy initialization of the state at the first call to step.
        if isinstance(self.optimizer, torch.optim.Adagrad):
            self.optimizer = torch.optim.Adagrad(self.owned_master_slices, **self.optimizer.defaults)

        if not self.cpu_offload:
            for group in self.owned_master_slices:
                group.grad = None  #class init

        return

    #########################################################################
    #################### Shard Stage 1 - reduce gradients ####################
    #########################################################################
    def reduce_gradients(self, pipeline_parallel=False):
        world_size = dist.get_world_size(self.dp_process_group)
        my_rank = dist.get_rank(self.dp_process_group)

        # with PP we must create grad_queue buffer, since backward is handled outside shard
        if pipeline_parallel and self.packed_grads:
            self.grad_queue_buffers = []
            buf_0 = torch.empty(int(self.sync_chunk_numel),
                                dtype=self.dtype,
                                device=get_accelerator().current_device_name())
            self.grad_queue_buffers.append(buf_0)
            self.grad_queue_slot = 0

        if not self.async_grad_sync:
            for i, group in enumerate(self.lowp_groups):
                for param in group:
                    sync_grad = self.grad_for_sync(param)
                    if sync_grad is not None:
                        self.on_param_grad_ready(param, i)
        # reduce any pending grads in either hook/non-hook case
        self.finish_grad_sync()

    #########################################################################
    #########################Shard Partition Gradients########################
    #########################################################################

    def get_first_param_index(self, group_id, param_group, partition_id):
        for index, param in enumerate(param_group):
            param_id = self.get_param_id(param)
            if partition_id in self.param_owner_ids[group_id][param_id]:
                return index
        return None

    def init_grad_slice_tables(self):

        for i, param_group in enumerate(self.interleaved_lowp_groups):
            total_partitions = dist.get_world_size(group=self.group_dp_process_groups[i])

            self.param_owner_ids[i] = {}
            self.owner_synced_flags[i] = {}
            self.owned_grads_expected[i] = {}
            self.owned_grads_outstanding[i] = {}
            self.grad_seen_flags[i] = {}
            self.grad_store_offset[i] = {}
            self.grad_owner_offset[i] = {}
            self.first_owned_param_index[i] = {}

            for partition_id in range(total_partitions):
                self.grad_seen_flags[i][partition_id] = {}
                self.grad_store_offset[i][partition_id] = {}
                self.grad_owner_offset[i][partition_id] = {}
                self.owned_grads_expected[i][partition_id] = 0
                self.init_grad_slice_layout(i, param_group, partition_id)
                self.owner_synced_flags[i][partition_id] = False
                self.first_owned_param_index[i][partition_id] = self.get_first_param_index(
                    i, param_group, partition_id)

    def finish_grad_collection(self):
        self.report_grad_queue_memory(f"In grad_queue_wrapup before flush_grad_queue", 0)
        self.flush_grad_queue()
        self.report_grad_queue_memory(f"In grad_queue_wrapup after flush_grad_queue", 0)

        # if dist.get_rank() == 0:
        #    logger.info("Params already reduced %s", self.param_synced_flags)
        for i in range(len(self.param_synced_flags)):
            self.param_synced_flags[i] = False

        if self.async_grad_sync:
            if not get_accelerator().tracks_stream_order():
                get_accelerator().synchronize()
            # It is safe to clear previously reduced grads of other partitions
            self._run_deferred_grad_drops()

        if self.cpu_offload is False:
            for i, _ in enumerate(self.lowp_groups):

                if not i in self.owned_mean_grads or self.owned_mean_grads[i] is None:
                    self.owned_mean_grads[i] = self.build_flat_slice(
                        self.owned_params[i],
                        self.first_offset[i],
                        self.partition_size[i],
                        dtype=self.gradient_accumulation_dtype,
                        device=get_accelerator().current_device_name(),
                        return_tensor_list=True)
                else:
                    avg_new = self.build_flat_slice(self.owned_params[i],
                                                      self.first_offset[i],
                                                      self.partition_size[i],
                                                      dtype=self.gradient_accumulation_dtype,
                                                      device=get_accelerator().current_device_name(),
                                                      return_tensor_list=True)

                    for accumulated_grad, new_avg_grad in zip(self.owned_mean_grads[i], avg_new):
                        accumulated_grad.add_(new_avg_grad)

        self._release_grad_queue_buffers()

        # No need to keep the gradients anymore.
        # All gradients required by the step
        # are in self.owned_mean_grads
        self.zero_grad(set_to_none=True)
        log_memory_snapshot(f"End grad_queue_wrapup")

    # resets all partition to no reduced
    # sets remaining grads to the total number of grads in each partition
    # set is grad computed to false for all grads in partition
    def reset_grad_slice_tables(self):
        for i, _ in enumerate(self.lowp_groups):
            total_partitions = dist.get_world_size(group=self.group_dp_process_groups[i])
            for partition_id in range(total_partitions):
                self.owner_synced_flags[i][partition_id] = False
                self.owned_grads_outstanding[i][partition_id] = self.owned_grads_expected[i][partition_id]

                for param_id in self.grad_seen_flags[i][partition_id]:
                    self.grad_seen_flags[i][partition_id][param_id] = False

    def init_grad_slice_layout(self, i, param_group, partition_id):

        def set_key_value_list(dictionary, key, value):
            if key in dictionary:
                dictionary[key].append(value)
            else:
                dictionary[key] = [value]

        def increment_value(dictionary, key):
            if key in dictionary:
                dictionary[key] += 1
            else:
                dictionary[key] = 1

        partition_size = self.partition_size[i]

        start_index = partition_size * partition_id
        end_index = partition_size * (partition_id + 1)

        current_index = 0
        first_offset = 0

        for param in param_group:

            param_size = param.numel()
            param_id = self.get_param_id(param)

            if start_index <= current_index < end_index:
                set_key_value_list(self.param_owner_ids[i], param_id, partition_id)
                increment_value(self.owned_grads_expected[i], partition_id)

                self.grad_seen_flags[i][partition_id][param_id] = False

                self.grad_store_offset[i][partition_id][param_id] = current_index - start_index
                self.grad_owner_offset[i][partition_id][param_id] = 0

            elif current_index < start_index < (current_index + param_size):
                assert (first_offset == 0
                        ), "This can happen either zero or only once as this must be the first tensor in the partition"
                first_offset = start_index - current_index

                set_key_value_list(self.param_owner_ids[i], param_id, partition_id)
                increment_value(self.owned_grads_expected[i], partition_id)

                self.grad_seen_flags[i][partition_id][param_id] = False

                self.grad_store_offset[i][partition_id][param_id] = 0
                self.grad_owner_offset[i][partition_id][param_id] = first_offset

            current_index = current_index + param_size

    def finish_grad_sync(self):
        self.finish_grad_collection()

    def fold_grad_into_accum(self):
        for group in self.lowp_groups:
            for param in group:
                if param.grad is not None:
                    if param.grad_accum is None:
                        param.grad_accum = param.grad.to(self.gradient_accumulation_dtype)
                    else:
                        param.grad_accum.add_(
                            param.grad.to(self.gradient_accumulation_dtype).view(param.grad_accum.shape))
                    param.grad = None

    def grad_for_sync(self, param):
        if self.use_side_grad_accum:
            return param.grad_accum.to(self.dtype) if param.grad_accum is not None else None
        else:
            return param.grad

    def param_grad_ref(self, param):
        return param.grad_accum if self.use_side_grad_accum else param.grad

    # Clear the tensor the reduction gradient attribute is pointing to
    def drop_param_grad(self, param):
        if self.use_side_grad_accum:
            param.grad_accum = None
        else:
            param.grad = None

    def install_grad_ready_hooks(self):
        self.grad_accs = []
        for i, param_group in enumerate(self.lowp_groups):
            for param in param_group:
                if param.requires_grad:

                    def wrapper(param, i):
                        param_tmp = param.expand_as(param)
                        grad_acc = param_tmp.grad_fn.next_functions[0][0]

                        def grad_ready_hook(*notneeded):
                            self.on_param_grad_ready(param, i)

                        self._grad_acc_hooks.append(grad_acc.register_hook(grad_ready_hook))
                        self.grad_accs.append(grad_acc)

                    wrapper(param, i)

    def get_param_id(self, param):
        unique_id = id(param)
        return self.param_id[unique_id]

    def report_grad_queue_memory(self, tag, param_elems):
        elem_count = self.grad_queue_numel + param_elems
        percent_of_bucket_size = (100.0 * elem_count) // self.sync_chunk_numel
        log_memory_snapshot(
            f"{tag}: elems in_bucket {self.grad_queue_numel} param {param_elems} max_percent {percent_of_bucket_size}"
        )

    # create a flat tensor aligned at the alignment boundary
    def flatten_with_alignment(self, tensor_list, alignment, use_cpu_data=False):
        tensor_list = [param.cpu_data for param in tensor_list] if use_cpu_data else tensor_list
        return self.flatten(pad_to_alignment(tensor_list, alignment))

    ############### Gradient Queue ########################
    def push_grad_to_queue(self, param, i):

        sync_grad = self.grad_for_sync(param)
        if self.grad_queue_numel + param.numel() > self.sync_chunk_numel:
            self.report_grad_queue_memory("In grad_queue_push before flush_grad_queue", param.numel())
            self.flush_grad_queue()
            if self.packed_grads and self.async_grad_sync:
                # Swap grad_queue_slot between 0 and 1
                self.grad_queue_slot = 1 - self.grad_queue_slot
            self.report_grad_queue_memory("In grad_queue_push after flush_grad_queue", param.numel())

        param_id = self.get_param_id(param)
        assert self.param_synced_flags[param_id] == False, \
            f"The parameter {param_id} has already been reduced. \
            Gradient computed twice for this partition. \
            Multiple gradient reduction is currently not supported"

        if self.packed_grads:
            if param.numel() > self.sync_chunk_numel:
                self.oversize_param_to_sync = param
            else:
                # keeping the gradients contiguous to prevent memory fragmentation, and avoid flattening
                new_grad_tensor = self.grad_queue_buffers[self.grad_queue_slot].narrow(0, self.grad_queue_numel, param.numel())
                new_grad_tensor.copy_(sync_grad.view(-1))
                sync_grad.data = new_grad_tensor.data.view_as(sync_grad)

        self.grad_queue_numel += param.numel()

        assert sync_grad is not None, f"rank {dist.get_rank()} - Invalid to reduce Param {param_id} with None gradient"

        self.grad_queue_tensors.append(sync_grad)
        self.grad_queue_params.append((i, param, param_id))

        #make sure the average tensor function knows how to average the gradients
        if is_moe_param(param):
            self.grad_queue_has_moe_params = True

        self.report_grad_queue_memory("End grad_queue_push", 0)

    def print_rank_0(self, message):
        if dist.get_rank() == 0:
            logger.info(message)

    def sync_with_prescale(self, tensor):

        dp_world_size = dist.get_world_size(group=self.dp_process_group)

        tensor_to_allreduce = tensor

        if self.communication_data_type != tensor.dtype:
            tensor_to_allreduce = tensor.to(self.communication_data_type)

        if self.postscale_gradients:
            if self.gradient_predivide_factor != 1.0:
                tensor_to_allreduce.mul_(1. / self.gradient_predivide_factor)

            dist.all_reduce(tensor_to_allreduce, group=self.dp_process_group)

            if self.gradient_predivide_factor != dp_world_size:
                tensor_to_allreduce.mul_(self.gradient_predivide_factor /
                                         (dp_world_size / float(self.sequence_parallel_size)))
        else:
            tensor_to_allreduce.div_(dp_world_size / float(self.sequence_parallel_size))
            dist.all_reduce(tensor_to_allreduce, group=self.dp_process_group)

        if self.communication_data_type != tensor.dtype and tensor is not tensor_to_allreduce:
            tensor.copy_(tensor_to_allreduce)

        return tensor

    def sync_chunk_multi_dest(self,
                                               small_bucket,
                                               log=None,
                                               divide=True,
                                               process_group=None,
                                               bucket_ranks=None):
        process_group = self.dp_process_group if process_group is None else process_group
        allreduced = self.sync_chunk(small_bucket, log=log, divide=divide, process_group=process_group)
        for buf, synced, bucket_rank in zip(small_bucket, self.unflatten(allreduced, small_bucket), bucket_ranks):
            if dist.get_rank(group=process_group) == bucket_rank:
                buf.copy_(synced)

    def sync_and_distribute(self, bucket, numel_per_bucket=500000000, log=None, divide=True, process_group=None):
        small_bucket = []
        small_bucket_ranks = []
        numel = 0
        allreduce_sizes = []

        for i, bucket_elem in enumerate(bucket):
            rank, tensor = bucket_elem
            small_bucket.append(tensor)
            small_bucket_ranks.append(rank)
            numel = numel + tensor.numel()
            if numel > numel_per_bucket:
                self.sync_chunk_multi_dest(small_bucket,
                                                            log=None,
                                                            divide=divide,
                                                            process_group=process_group,
                                                            bucket_ranks=small_bucket_ranks)
                small_bucket = []
                small_bucket_ranks = []
                numel = 0

        if len(small_bucket) > 0:
            self.sync_chunk_multi_dest(small_bucket,
                                                        log=None,
                                                        divide=divide,
                                                        process_group=process_group,
                                                        bucket_ranks=small_bucket_ranks)

    def sync_flat_grads(self, tensor):
        if self.async_grad_sync:
            stream = self.sync_stream
            if not get_accelerator().tracks_stream_order():
                stream.wait_stream(get_accelerator().current_stream())
        else:
            stream = get_accelerator().current_stream()

        with get_accelerator().stream(stream):
            if not self.reduce_scatter:
                self.sync_with_prescale(tensor)
                return

            # Accumulate destination ranks and bucket offsets for each gradient slice.
            # Note: potential future optimization, record access pattern of parameters
            # in backward pass and partition gradients w.r.t. access pattern so that our
            # bucket is guaranteed to be contiguous w.r.t. ranks
            dest_spans = []
            group_dp_process_groups = []
            curr_size = 0
            prev_id, prev_process_group = -1, None

            process_group = self.dp_process_group
            # count = 0
            for i, param, param_id in self.grad_queue_params:

                process_group = self.dp_process_group
                sync_grad = self.grad_for_sync(param)
                #Averages gradients at parameter level if grad_queue has a moe param
                #Otherwise averaging is done at the entire buffer level at the end of the loop
                # MoE param have different groups
                if self.grad_queue_has_moe_params:
                    process_group = self.expert_dp_process_group[param.group_name] if is_moe_param(
                        param) else self.dp_process_group
                    sync_grad.data.div_(dist.get_world_size(group=process_group) / float(self.sequence_parallel_size))

                partition_ids = self.param_owner_ids[i][param_id]
                assert all([p_id < dist.get_world_size(group=process_group) for p_id in partition_ids
                            ]), f"world size {dist.get_world_size(group=process_group)} and p_ids: {partition_ids}"
                partition_size = self.partition_size[i]
                # Get all partition ids + their offsets
                owner_offsets = []
                for partition_id in partition_ids:
                    offset = self.grad_owner_offset[i][partition_id][param_id]
                    owner_offsets.append((partition_id, offset))
                owner_offsets.sort(key=lambda t: t[1])

                # Calculate rank and offsets for grad slices
                for idx in range(len(owner_offsets)):
                    partition_id, offset = owner_offsets[idx]

                    # if dist.get_rank() == 0 and count < 100:
                    #     print(f"Rank {dist.get_rank()} rank offset id {idx} calculated dp size {dist.get_world_size(group=process_group)} real dp size {dist.get_world_size(self.group_dp_process_groups[i])} and dst: {partition_id}")
                    # count += 1

                    # Calculate numel for grad slice depending on partition location
                    if idx == len(owner_offsets) - 1:
                        # Last partition_id uses its own offset
                        numel = param.numel() - offset
                    else:
                        # Set numel to next partition's offset
                        numel = owner_offsets[idx + 1][1] - offset

                    # Merge bucket ranges if they belong to the same rank
                    if partition_id == prev_id and process_group == prev_process_group:
                        prev_pid, prev_size, prev_numel = dest_spans[-1]
                        dest_spans[-1] = (prev_pid, prev_size, prev_numel + numel)
                    else:
                        dest_spans.append((partition_id, curr_size, numel))
                        group_dp_process_groups.append(process_group)
                    curr_size += numel
                    prev_id, prev_process_group = partition_id, process_group

            if not self.grad_queue_has_moe_params:
                tensor.div_(dist.get_world_size(group=self.dp_process_group) / float(self.sequence_parallel_size))

            buckets = {}
            for i, (dst, bucket_offset, numel) in enumerate(dest_spans):
                grad_slice = tensor.narrow(0, int(bucket_offset), int(numel))
                bucket_key = group_dp_process_groups[i] if self.merge_dest_ranks_per_chunk else (
                    dst, group_dp_process_groups[i])
                if bucket_key not in buckets:
                    buckets[bucket_key] = []
                if self.merge_dest_ranks_per_chunk:
                    buckets[bucket_key].append((dst, grad_slice))
                else:
                    buckets[bucket_key].append(grad_slice)

            for bucket_key in buckets:
                if self.merge_dest_ranks_per_chunk:
                    self.sync_and_distribute(buckets[bucket_key],
                                               numel_per_bucket=self.sync_chunk_numel,
                                               divide=False,
                                               process_group=bucket_key)
                else:
                    dst, process_group = bucket_key
                    self.sync_in_chunks(buckets[bucket_key],
                                             numel_per_bucket=self.sync_chunk_numel,
                                             rank=dst,
                                             divide=False,
                                             process_group=process_group)

    ##############################################################################
    ############################# CPU Offload Methods#############################
    ##############################################################################
    def get_grad_position(self, group_id, tensor_list, first_offset, partition_size):
        current_offset = 0

        for i, tensor in enumerate(tensor_list):
            param_id = self.get_param_id(tensor)
            param_start_offset = 0

            num_elements = tensor.numel()

            # we need to offset to get to the right element
            if i == 0 and first_offset > 0:
                tensor_offset = first_offset
                num_elements = num_elements - tensor_offset
                param_start_offset = first_offset

            # we dont need all elements of the tensor
            if num_elements > (partition_size - current_offset):
                num_elements = partition_size - current_offset

            self.grad_position[param_id] = [
                int(group_id), int(param_start_offset),
                int(current_offset), int(num_elements)
            ]
            current_offset += num_elements

    def track_grad_overflow(self, param):
        grad_accum = self.param_grad_ref(param)
        if grad_accum is not None and self._has_inf_or_nan(grad_accum.data):
            self.local_overflow = True

    def _get_host_grad_views(self):
        for param_group_index, _ in enumerate(self.optimizer.param_groups):
            self.host_grad_views[param_group_index] = []
            for lp_param in self.owned_params[param_group_index]:
                param_id = self.get_param_id(lp_param)
                [_, _, dest_offset, num_elements] = self.grad_position[param_id]
                dest_tensor = self.owned_master_slices[param_group_index].grad.view(-1).narrow(
                    0, dest_offset, num_elements)
                self.host_grad_views[param_group_index].append(dest_tensor)

    def host_accumulate_grad_async(self, param):
        param_id = self.get_param_id(param)

        [i, source_offset, dest_offset, num_elements] = self.grad_position[param_id]

        # copy to a preexisiting buffer to avoid memory allocation penalty
        dest_buffer = self.device_grad_scratch.view(-1).narrow(0, 0, param.numel())

        #buffer for storing gradients for this parameter in CPU
        def buffer_to_accumulate_to_in_cpu():
            if not self.fp16_master_weights_and_gradients:
                buffer = torch.zeros(param.numel(), dtype=param.dtype, device=self.device)
                return get_accelerator().pin_memory(buffer) if self.cpu_offload_pin_memory else buffer
            else:
                return self.owned_master_slices[i].grad.view(-1).narrow(0, dest_offset, num_elements)

        #accumulate gradients into param.grad_accum or parts of it that belongs to this partition
        def accumulate_gradients():
            grad_accum = self.param_grad_ref(param)
            if not self.fp16_master_weights_and_gradients:
                dest_buffer.copy_(self.host_grad_accum[param_id].view(-1), non_blocking=True)
                grad_accum.data.view(-1).add_(dest_buffer)
            else:
                dest_buffer.narrow(0, source_offset,
                                   num_elements).copy_(self.host_grad_accum[param_id].view(-1),
                                                       non_blocking=True)
                grad_accum.data.view(-1).narrow(0, source_offset,
                                                num_elements).add_(dest_buffer.narrow(0, source_offset, num_elements))

        #move accumulated gradients back to CPU
        def copy_gradients_to_cpu():
            grad_accum = self.param_grad_ref(param)
            if not self.fp16_master_weights_and_gradients:
                self.host_grad_accum[param_id].data.copy_(grad_accum.data.view(-1), non_blocking=True)
            else:
                self.host_grad_accum[param_id].data.copy_(grad_accum.data.view(-1).narrow(
                    0, source_offset, num_elements),
                                                                   non_blocking=True)

        if param_id not in self.host_grad_accum:
            self.host_grad_accum[param_id] = buffer_to_accumulate_to_in_cpu()

        if self.micro_step_id > 0:
            accumulate_gradients()

        # at the boundary we will send 32bit directly
        if not self.is_gradient_accumulation_boundary:
            copy_gradients_to_cpu()

    def record_grad_norm(self, param):
        param_id = self.get_param_id(param)
        grad_accum = self.param_grad_ref(param)
        accumulated_grad = self.host_grad_accum[
            param_id] if self.gradient_accumulation_steps > 1 else grad_accum

        [i, source_offset, dest_offset, num_elements] = self.grad_position[param_id]

        start = source_offset
        accumulated_grad = accumulated_grad.view(-1).narrow(0, start, num_elements)

        self.param_grad_norms[param_id] = accumulated_grad.data.double().norm(2)

    def record_grad_norm_on_device(self, param):
        param_id = self.get_param_id(param)
        grad_accum = self.param_grad_ref(param)
        if grad_accum is None:
            accumulated_grad = param.grad
        else:
            accumulated_grad = grad_accum

        [i, source_offset, dest_offset, num_elements] = self.grad_position[param_id]

        start = source_offset
        accumulated_grad = accumulated_grad.view(-1).narrow(0, start, num_elements)

        self.param_grad_norms[param_id] = accumulated_grad.data.double().norm(2)

    def host_copy_grad_to_master_async(self, param):
        param_id = self.get_param_id(param)

        [i, source_offset, dest_offset, num_elements] = self.grad_position[param_id]

        dest_tensor = self.owned_master_slices[i].grad.view(-1).narrow(0, dest_offset, num_elements)

        grad_accum = self.param_grad_ref(param)
        if grad_accum is None:
            src_tensor = grad_accum.view(-1).narrow(0, source_offset, num_elements)
        else:
            src_tensor = grad_accum.view(-1).narrow(0, source_offset, num_elements)
        if not self.fp16_master_weights_and_gradients:
            src_tensor = src_tensor.float()

        dest_tensor.copy_(src_tensor, non_blocking=True)
        param.grad = None  #offload only

    def host_finish_grad_norm(self, params):
        total_norm = 0.0
        norm_type = 2.0
        for p in params:
            # Pipeline parallelism may replicate parameters. Avoid multi-counting.
            if hasattr(p, PIPE_REPLICATED) and p.ft_pipe_replicated:
                continue

            if is_model_parallel_parameter(p) or (self.model_parallel_rank == 0):
                param_id = self.get_param_id(p)
                # as some model have trainable parameters but skipped in training,
                # their backward hooks in self.install_grad_ready_hooks() will not run,
                # so they have no param_grad_norms
                if param_id in self.param_grad_norms:
                    param_norm = self.param_grad_norms[param_id]
                    total_norm += param_norm.item()**2
                else:
                    # As unused parameters in modules may not be expected sometimes,
                    # add an explicit error msg when it occurred and an option to
                    # avoid the error
                    assert self.ignore_unused_parameters, """
                        This assert indicates that your module has parameters that
                        were not used in producing loss.
                        You can avoid this assert by
                        (1) enable ignore_unused_parameters option in shard_optimization config;
                        (2) making sure all trainable parameters and `forward` function
                            outputs participate in calculating loss.
                    """

        # Sum across all model parallel GPUs.
        total_norm_cuda = get_accelerator().FloatTensor([float(total_norm)])
        dist.all_reduce(total_norm_cuda, op=dist.ReduceOp.SUM, group=self.dp_process_group)

        self._model_parallel_all_reduce(tensor=total_norm_cuda, op=dist.ReduceOp.SUM)

        total_norm = total_norm_cuda[0].item()**(1. / norm_type)

        if total_norm == float('inf') or total_norm == -float('inf') or total_norm != total_norm:
            total_norm = -1

        return total_norm

    ############################################################################################
    def keep_owned_grad(self, param):
        if self.cpu_offload:

            if self.gradient_accumulation_steps > 1:
                self.host_accumulate_grad_async(param)

            if self.is_gradient_accumulation_boundary:
                self.record_grad_norm_on_device(param)

                self.track_grad_overflow(param)

                self.host_copy_grad_to_master_async(param)

            return
        #print(f"ID {self.get_param_id(param)} grad norm {param.grad.norm()}")
        if self.owned_grad_store is None:
            self.owned_grad_cursor = 0
            total_size = 0
            for group in self.owned_params:
                for param_in_partition in group:
                    total_size += param_in_partition.numel()

            log_memory_snapshot(f"before copying {total_size} gradients into partition")
            self.owned_grad_store = torch.empty(int(total_size),
                                                  dtype=self.dtype,
                                                  device=get_accelerator().current_device_name())
            log_memory_snapshot(f"after copying {total_size} gradients into partition")

        sync_grad = self.grad_for_sync(param)
        # The allreduce buffer will be rewritten. Copy the gradients in partition to a new buffer
        new_grad_tensor = self.owned_grad_store.view(-1).narrow(0, self.owned_grad_cursor, param.numel())
        new_grad_tensor.copy_(sync_grad.view(-1))
        sync_grad.data = new_grad_tensor.data.view_as(sync_grad)
        #print(f"Grad norm after copy to contiguous_buffer {param.grad.data.norm()}")
        self.owned_grad_cursor += param.numel()

    def flush_grad_queue(self):
        if self.packed_grads:
            if self.oversize_param_to_sync is not None:
                assert len(self.grad_queue_params) == 1, "more than 1 param in grad_queue bucket, this shouldn't happen"
                _, _, param_id = self.grad_queue_params[0]
                assert self.get_param_id(self.oversize_param_to_sync
                                         ) == param_id, "param in grad_queue bucket does not match extra-large param"
                extra_large_sync_grad = self.grad_for_sync(self.oversize_param_to_sync)
                self.sync_flat_grads(extra_large_sync_grad.view(-1))
                self.oversize_param_to_sync = None
            else:
                self.sync_flat_grads(self.grad_queue_buffers[self.grad_queue_slot].narrow(0, 0, self.grad_queue_numel))
        else:
            self.sync_ungrouped_grads(None,
                                          self.grad_queue_tensors,
                                          elements_per_buffer=self.grad_queue_numel)

        if self.async_grad_sync:
            stream = self.sync_stream
        elif self.cpu_offload:
            # TODO: copy_grad_stream is disabled because of race with reduce. This hurts perf and should be fixed.
            #            get_accelerator().synchronize()
            #            stream = self.copy_grad_stream
            stream = get_accelerator().current_stream()
        else:
            stream = get_accelerator().current_stream()

        with get_accelerator().stream(stream):
            for _, param, param_id in self.grad_queue_params:

                assert self.param_synced_flags[param_id] == False, \
                    f"The parameter {param_id} has already been reduced. \
                    Gradient computed twice for this partition. \
                    Multiple gradient reduction is currently not supported"

                self.param_synced_flags[param_id] = True
                if self.partition_gradients:
                    if not self.param_is_owned[param_id]:
                        if self.async_grad_sync and self.packed_grads is False:
                            # Clear grads of other partitions during the next reduction
                            # to avoid clearing them before the reduction is complete.
                            if self.deferred_grad_drops is None:
                                self.deferred_grad_drops = []
                            self.deferred_grad_drops.append(param)
                        else:
                            self.drop_param_grad(param)
                    elif self.packed_grads:
                        self.keep_owned_grad(param)
                else:  # shard stage 1 - partition only optimizer state
                    if self.packed_grads and self.param_is_owned[param_id]:
                        self.keep_owned_grad(param)

        self.grad_queue_tensors = []
        self.grad_queue_params = []
        self.grad_queue_has_moe_params = False
        self.grad_queue_numel = 0
        #####################################################################

    def on_param_grad_ready(self, param, i):
        if self.partition_gradients or self.is_gradient_accumulation_boundary:
            self.push_grad_to_queue(param, i)

    def clear_synced_grads(self, partition_id, i):

        def are_all_related_partitions_reduced(params_id):
            for partition_id in self.param_owner_ids[i][params_id]:
                if not self.owner_synced_flags[i][partition_id]:
                    return False
            return True

        for params_id in self.grad_seen_flags[i][partition_id]:
            if are_all_related_partitions_reduced(params_id):
                self.param_dict[params_id].grad = None  # dead code

    def flatten_and_print(self, message, tensors, start=0, n=5):
        flatten_tensor = self.flatten(tensors)

        def print_func():
            logger.info(flatten_tensor.contiguous().view(-1).narrow(0, start, n))

        self.sequential_execution(print_func, message)

    def collect_grads_to_sync(self, i, partition_id):

        def syncable_part(key):
            grad = self.param_dict[key].grad
            total_elements = grad.numel()
            start = self.grad_owner_offset[i][partition_id][key]
            num_elements = min(total_elements - start,
                               self.partition_size[i] - self.grad_store_offset[i][partition_id][key])
            if not slice_correctness_check:
                if num_elements == total_elements:
                    return grad
                else:
                    return grad.contiguous().view(-1).narrow(0, int(start), int(num_elements))
            else:
                if num_elements == total_elements:
                    return grad.clone()
                else:
                    return grad.clone().contiguous().view(-1).narrow(0, int(start), int(num_elements))

        grads_to_reduce = []
        for key in self.grad_seen_flags[i][partition_id]:
            grad = syncable_part(key)
            grads_to_reduce.append(grad)
        return grads_to_reduce

    def sequential_execution(self, function, message, group=None):
        if group is None:
            group = self.dp_process_group
        if dist.get_rank(group=group) == 0:
            logger.info(message)
        for id in range(dist.get_world_size(group=group)):
            if id == dist.get_rank(group=group):
                function()
            dist.barrier(group=group)

    def fill_missing_grads(self, i, partition_id):
        for param_id in self.grad_seen_flags[i][partition_id]:
            param = self.param_dict[param_id]
            if param.grad is None:
                param.grad = torch.zero_like(param)

    ######################Reduction Related Methods##############################
    def sync_chunk(self, bucket, rank=None, log=None, divide=True, process_group=None):
        tensor = self.flatten(bucket)

        process_group = self.dp_process_group if process_group is None else process_group

        tensor_to_allreduce = tensor

        if slice_correctness_check or self.sequence_parallel_size > 1:
            communication_data_type = torch.float32
        else:
            communication_data_type = self.communication_data_type

        if communication_data_type != tensor.dtype:
            tensor_to_allreduce = tensor.to(communication_data_type)

        if divide:
            tensor_to_allreduce.div_(dist.get_world_size(group=process_group) / float(self.sequence_parallel_size))

        if rank is None:
            #    "All Reducing"
            dist.all_reduce(tensor_to_allreduce, group=process_group)
        else:
            global_rank = dist.get_global_rank(process_group, rank)
            dist.reduce(tensor_to_allreduce, global_rank, group=process_group)

        if communication_data_type != tensor.dtype and tensor is not tensor_to_allreduce:
            if rank is None or rank == dist.get_rank(group=process_group):
                tensor.copy_(tensor_to_allreduce)

        return tensor

    def _run_deferred_grad_drops(self):
        if self.deferred_grad_drops is not None:
            for param in self.deferred_grad_drops:
                self.drop_param_grad(param)
            self.deferred_grad_drops = None

    # if rank is specified do a reduction instead of an allreduce
    def sync_chunk_and_store(self, small_bucket, rank=None, log=None, divide=True, process_group=None):
        process_group = self.dp_process_group if process_group is None else process_group
        if self.async_grad_sync:
            if not get_accelerator().tracks_stream_order():
                get_accelerator().synchronize()
            # It is safe to clear the previously reduced grads of other partitions
            self._run_deferred_grad_drops()
            stream = self.sync_stream
        else:
            stream = get_accelerator().current_stream()

        with get_accelerator().stream(stream):
            allreduced = self.sync_chunk(
                small_bucket,
                rank=rank,
                log=log,
                divide=divide,
                process_group=process_group,
            )
            if rank is None or rank == dist.get_rank(group=self.dp_process_group):
                for buf, synced in zip(small_bucket, self.unflatten(allreduced, small_bucket)):
                    buf.copy_(synced)

    def sync_in_chunks(
        self,
        bucket,
        numel_per_bucket=500000000,
        rank=None,
        log=None,
        divide=True,
        process_group=None,
    ):
        small_bucket = []
        numel = 0
        for tensor in bucket:
            small_bucket.append(tensor)
            numel = numel + tensor.numel()
            if numel > numel_per_bucket:
                self.sync_chunk_and_store(small_bucket, rank=rank, log=None, divide=divide, process_group=process_group)
                small_bucket = []
                numel = 0

        if len(small_bucket) > 0:
            self.sync_chunk_and_store(small_bucket, rank=rank, log=log, divide=divide, process_group=process_group)

    # allows using reduction of gradients instead of using all_reduce

    def sync_ungrouped_grads(self, rank, grads, elements_per_buffer=500000000, log=None):
        split_buckets = group_by_tensor_type(grads)

        for i, bucket in enumerate(split_buckets):
            self.sync_in_chunks(bucket, numel_per_bucket=elements_per_buffer, rank=rank, log=log)

    #############################################################################
    #############################################################################
    #############################################################################

    # views the tensor as multiple partitions and returns
    # those partitions
    def slice_across_ranks(self, tensor, group_id):
        partitions = []

        dp = dist.get_world_size(group=self.group_dp_process_groups[group_id])
        # dp_id = dist.get_rank(group=self.group_dp_process_groups[group_id])

        total_num_elements = tensor.numel()

        base_size = total_num_elements // dp
        remaining = total_num_elements % dp

        start = 0
        for id in range(dp):
            partition_size = base_size
            if id < remaining:
                partition_size = partition_size + 1
            partitions.append(tensor.narrow(0, start, partition_size))
            start = start + partition_size
        return partitions

    def split_params_by_owner(self, tensor_list, partition_size, partition_id):
        owned_params = []
        foreign_params = []

        start_index = partition_size * partition_id
        end_index = partition_size * (partition_id + 1)

        current_index = 0
        first_offset = 0

        for tensor in tensor_list:

            tensor_size = tensor.numel()

            if start_index <= current_index < end_index:
                owned_params.append(tensor)

            elif current_index < start_index < (current_index + tensor_size):
                owned_params.append(tensor)

                assert (first_offset == 0
                        ), "This can happen either zero or only once as this must be the first tensor in the partition"
                first_offset = start_index - current_index

            else:
                foreign_params.append(tensor)

            current_index = current_index + tensor_size

        return owned_params, foreign_params, first_offset

    def zero_grad(self, set_to_none=True):
        """
        Zero FP16 parameter grads.
        """
        # FP32 grad should never exist.
        # For speed, set model fp16 grad to None by default
        # zero all pointers to grad tensors
        for group in self.lowp_groups:
            for p in group:
                if set_to_none:
                    p.grad = None  # epilogue and in step
                    p.grad_accum = None
                else:
                    if p.grad is not None:
                        p.grad.detach_()
                        p.grad.zero_()

    def _model_parallel_all_reduce(self, tensor, op):
        """ Perform all reduce within model parallel group, if any.
        """
        if self.model_parallel_group is None or self.model_parallel_world_size == 1:
            pass
        else:
            dist.all_reduce(tensor=tensor, op=op, group=self.model_parallel_group)

    def get_grad_norm_direct(self, gradients, params, norm_type=2):
        """Clips gradient norm of an iterable of parameters.

        This is adapted from torch.nn.utils.clip_grad.clip_grad_norm_ and
        added functionality to handle model parallel parameters. Note that
        the gradients are modified in place.

        Arguments:
            parameters (Iterable[Tensor] or Tensor): an iterable of Tensors or a
                single Tensor that will have gradients normalized
            max_norm (float or int): max norm of the gradients
            norm_type (float or int): type of the used p-norm. Can be ``'inf'`` for
                infinity norm.

        Returns:
            Total norm of the parameters (viewed as a single vector).
        """
        norm_type = float(norm_type)
        all_norms = []
        if norm_type == inf:
            for g in gradients:
                all_norms.append(g.data.abs().max().float())
            total_norm = torch.stack(all_norms).max()
            dist.all_reduce(total_norm, op=dist.ReduceOp.MAX, group=self.dp_process_group)

            # Take max across all GPUs.
            self._model_parallel_all_reduce(tensor=total_norm, op=dist.ReduceOp.MAX)
        else:
            # if dist.get_rank() == 0:
            #    logger.info(f"Total Norm beginning {total_norm}")
            for g, p in zip(gradients, params):
                # Pipeline parallelism may replicate parameters. Avoid multi-counting.
                if hasattr(p, PIPE_REPLICATED) and p.ft_pipe_replicated:
                    continue
                if is_model_parallel_parameter(p) or (self.model_parallel_rank == 0):
                    all_norms.append(
                        torch.norm(g.data.double().detach(), norm_type).to(get_accelerator().current_device_name()))
            if len(all_norms) > 0:
                total_norm = torch.stack(all_norms).square().sum().float()
            else:
                total_norm = torch.tensor(0.0, dtype=torch.float32).to(self.device)
            # Sum across all model parallel Device.
            dist.all_reduce(total_norm, op=dist.ReduceOp.SUM, group=self.dp_process_group)

            self._model_parallel_all_reduce(tensor=total_norm, op=dist.ReduceOp.SUM)

            total_norm = total_norm.pow(1. / norm_type)

        norm_is_inf = total_norm.isinf()
        norm_is_nan = total_norm.isnan()
        inf_or_nan = norm_is_nan.logical_or(norm_is_inf)

        err = torch.tensor(-1.0, device=self.device, dtype=torch.float)
        total_norm = inf_or_nan * err + inf_or_nan.logical_not() * total_norm
        return total_norm

    # creates a flat fused tensor from the tensor list starting at the first_offset
    # in the first tensor of the list. If there are not enough elements in the tensor
    # list then the flat tensor will be padded with zeros
    def build_flat_slice(self, tensor_list, first_offset, partition_size, dtype, device, return_tensor_list=False):
        flat_tensor_list = []
        current_size = 0

        for i, tensor in enumerate(tensor_list):
            grad_accum = self.param_grad_ref(tensor)
            if grad_accum is None:
                grad_accum = torch.zeros_like(tensor, dtype=dtype)

            tensor = grad_accum
            num_elements = tensor.numel()
            tensor_offset = 0

            # we need to offset to get to the right element
            if i == 0 and first_offset > 0:
                tensor_offset = first_offset
                num_elements = num_elements - tensor_offset

            # we dont need all elements of the tensor
            if num_elements > (partition_size - current_size):
                num_elements = partition_size - current_size

            # we need a narrow view of the tensor based on the tensor offset and number of elements that
            # we need from this tensor
            if tensor_offset > 0 or num_elements < tensor.numel():
                flat_tensor_list.append(tensor.contiguous().view(-1).narrow(0, int(tensor_offset), int(num_elements)))
            else:
                flat_tensor_list.append(tensor)

            current_size = current_size + num_elements

        # this means its the last partition and does not align with the dp boundary. We need to pad before flattening
        if current_size < partition_size:
            flat_tensor_list.append(torch.zeros(int(partition_size - current_size), dtype=dtype, device=device))

        if return_tensor_list:
            return flat_tensor_list

        return self.flatten(flat_tensor_list)

    def drop_grads_in(self, param_list):
        for p in param_list:
            p.grad = None  # in step
            p.grad_accum = None

    def reset_cpu_buffers(self):
        self.param_grad_norms = {}
        self.local_overflow = False

    def set_lr(self, lr):
        """Set the learning rate."""
        for param_group in self.optimizer.param_groups:
            param_group["lr"] = lr

    def get_lr(self):
        """Return the current learning rate."""
        return self.optimizer.param_groups[0]["lr"]

    def override_loss_scale(self, loss_scale):
        if loss_scale != self.external_loss_scale:
            logger.info(f'[fleetrain] setting loss scale from {self.external_loss_scale} -> {loss_scale}')
        self.custom_loss_scaler = True
        self.external_loss_scale = loss_scale

    def scaled_global_norm(self, norm_type=2):
        assert norm_type == 2, "only L2 norm supported"
        norm_groups = []
        for i, group in enumerate(self.lowp_groups):
            if self.cpu_offload:
                # complete host_finish_grad_norm return python float, moving back to
                # torch.tensor as else statement returns tensor as well
                norm = torch.tensor(self.host_finish_grad_norm(self.owned_params[i]),
                                    device=self.device)
                norm_groups.append(norm)
            else:
                norm_groups.append(self.get_grad_norm_direct(self.owned_mean_grads[i], self.owned_params[i]))

        if self.has_moe_layers:
            self._average_expert_grad_norms(norm_groups)

        # calculating L2 norm
        return torch.norm(torch.stack(norm_groups), p=norm_type)

    def get_lowp_param_group(self, group_no):
        lowp_partitions = self.lowp_group_slices[group_no]
        partition_id = dist.get_rank(group=self.group_dp_process_groups[group_no])
        return [lowp_partitions[dist.get_rank(group=self.group_dp_process_groups[group_no])]]

    def _optimizer_step(self, group_no):
        original_param_groups = self.optimizer.param_groups
        self.optimizer.param_groups = [original_param_groups[group_no]]
        # Disabling this as the C++ side copy & synchronize is not working correctly
        #from fleetrain.ops.adam import FleetrainCPUAdam
        #if type(self.optimizer) == FleetrainCPUAdam and self.dtype == torch.half:
        #    self.optimizer.step(fp16_param_groups=[self.get_lowp_param_group(group_no)])
        #else:
        #    self.optimizer.step()
        self.optimizer.step()
        self.optimizer.param_groups = original_param_groups

        # We need to link optimizer state after the first step() call
        self._lazy_init_hp_params_optimizer_state()

    def step(self, closure=None):
        """
        Not supporting closure.
        """
        self.micro_step_id = -1

        log_memory_snapshot(f"In step before checking overflow")

        # First compute norm for all group so we know if there is overflow
        if self.dtype == torch.float16:
            self.check_overflow()

        prev_scale = self.loss_scale
        self._update_scale(self.overflow)
        if self.overflow:
            log_memory_snapshot('After overflow before clearing gradients')
            self.zero_grad(set_to_none=True)
            if self.cpu_offload:
                self.reset_cpu_buffers()
            else:
                self.owned_mean_grads = {}

            log_memory_snapshot('After overflow after clearing gradients')

            for timer in OPTIMIZER_TIMERS:
                self.timers(timer).start()
                self.timers(timer).stop()
            return

        # Step 1:- Calculate gradient norm using bit-16 grads
        log_memory_snapshot('Before norm calculation')
        scaled_global_grad_norm = self.scaled_global_norm()
        self._global_grad_norm = scaled_global_grad_norm / prev_scale
        log_memory_snapshot('After norm before optimizer')

        # Step 2:- run optimizer and upscaling simultaneously
        for i, group in enumerate(self.lowp_groups):
            self.timers(OPTIMIZER_GRADIENTS_TIMER).start()
            partition_id = dist.get_rank(group=self.group_dp_process_groups[i])
            if self.cpu_offload:
                single_grad_partition = self.owned_master_slices[i].grad
                self.unscale_and_clip_grads([single_grad_partition], scaled_global_grad_norm)

                self.timers(OPTIMIZER_GRADIENTS_TIMER).stop()
                self.timers(OPTIMIZER_STEP_TIMER).start()
                self._optimizer_step(i)

                # Disabled, this is not currently working
                #from fleetrain.ops.adam import FleetrainCPUAdam
                #if not (type(self.optimizer) == FleetrainCPUAdam and self.dtype == torch.half):
                #    lowp_partitions = self.lowp_group_slices[i]
                #    fp32_partition = self.owned_master_slices[i]
                #    lowp_partitions[partition_id].data.copy_(fp32_partition.data)
                lowp_partitions = self.lowp_group_slices[i]
                fp32_partition = self.owned_master_slices[i]
                lowp_partitions[partition_id].data.copy_(
                    fp32_partition.to(get_accelerator().current_device_name()).data)

                self.timers(OPTIMIZER_STEP_TIMER).stop()
            else:
                # free gradients for all the parameters that are not updated by this process(Shard stage2)
                self.drop_grads_in(self.foreign_params[i])

                # create a flat gradients for parameters updated by this process
                # If we are last partition, ensure we have same size grads and partition size, if not pad with zero tensors
                if partition_id == dist.get_world_size(group=self.group_dp_process_groups[i]) - 1:
                    single_grad_partition = self.flatten_with_alignment(
                        self.owned_mean_grads[i],
                        int(self.partition_size[i])).to(self.owned_master_slices[i].dtype)
                else:
                    single_grad_partition = self.flatten(self.owned_mean_grads[i]).to(
                        self.owned_master_slices[i].dtype)
                assert single_grad_partition.numel() == self.partition_size[i], \
                    "averaged gradients have different number of elements that partition size {} {} {} {}".format(
                        single_grad_partition.numel(), self.partition_size[i], i, partition_id)

                self.owned_master_slices[i].grad = single_grad_partition
                # release all the gradient since we have already created a necessary copy in dp_grad_partition(Shard stage2)
                self.drop_grads_in(self.owned_params[i])

                self.owned_mean_grads[i] = None

                self.unscale_and_clip_grads([single_grad_partition], scaled_global_grad_norm)

                self.timers(OPTIMIZER_GRADIENTS_TIMER).stop()

                # Step 3:- run the optimizer if no offloading
                self.timers(OPTIMIZER_STEP_TIMER).start()
                self._optimizer_step(i)
                # Step 4:- get rid of the fp32 gradients. Not needed anymore
                self.owned_master_slices[i].grad = None
                del single_grad_partition
                lowp_partitions = self.lowp_group_slices[i]
                fp32_partition = self.owned_master_slices[i]
                lowp_partitions[partition_id].data.copy_(fp32_partition.data)
                self.timers(OPTIMIZER_STEP_TIMER).stop()

        log_memory_snapshot('After optimizer before all-gather')
        if self.cpu_offload:
            self.reset_cpu_buffers()

        self.timers(OPTIMIZER_ALLGATHER_TIMER).start()
        # Gather the updated weights from everyone.
        # Then all partitions of the model parameters are updated and ready for next round forward.
        gather_slices_from_ranks(groups_flat=self.lowp_groups_flat,
                             partitioned_param_groups=self.lowp_group_slices,
                             dp_process_group=self.group_dp_process_groups,
                             start_alignment_factor=self.comm_align_factor,
                             gather_chunk_numel=self.gather_chunk_numel)
        self.timers(OPTIMIZER_ALLGATHER_TIMER).stop()

        # TODO: we probably don't need this? just to be safe
        for i in range(len(self.lowp_groups)):
            self._update_model_lowp_weights(i)

        self.timers.log(OPTIMIZER_TIMERS)
        log_memory_snapshot('After shard_optimizer step')

        return

    @torch.no_grad()
    def update_lp_params(self):
        for i, (lowp_partitions, fp32_partition) in enumerate(
                zip(self.lowp_group_slices, self.owned_master_slices)):
            partition_id = dist.get_rank(group=self.group_dp_process_groups[i])
            lowp_partitions[partition_id].data.copy_(fp32_partition.data)
            # print_rank_0(f'update_lp_params {i=} {partition_id=}', force=True)
            # if i == 0:
            #     print_rank_0(f'{fp32_partition[:10]=}', force=True)
        gather_slices_from_ranks(groups_flat=self.lowp_groups_flat,
                             partitioned_param_groups=self.lowp_group_slices,
                             dp_process_group=self.group_dp_process_groups,
                             start_alignment_factor=self.comm_align_factor,
                             gather_chunk_numel=self.gather_chunk_numel)

    def _average_expert_grad_norms(self, norm_groups):
        for i, norm in enumerate(norm_groups):
            if self.is_moe_param_group[i]:
                scaled_norm_tensor = norm * 1.0 / dist.get_world_size(group=self.group_dp_process_groups[i])
                if self.device == 'cpu':
                    scaled_norm_tensor = scaled_norm_tensor.to(get_accelerator().current_device_name())
                dist.all_reduce(scaled_norm_tensor, group=self.group_dp_process_groups[i])
                norm_groups[i] = scaled_norm_tensor.to(self.device)

    def unscale_and_clip_grads(self, grad_groups_flat, total_norm):
        # compute combined scale factor for this group
        combined_scale = self.loss_scale
        if self.clip_grad > 0.:
            # norm is in fact norm*scale
            clip = ((total_norm / self.loss_scale) + 1e-6) / self.clip_grad
            if clip > 1:
                combined_scale = clip * self.loss_scale

        for grad in grad_groups_flat:
            if isinstance(grad, list):
                sub_partitions = grad
                for g in sub_partitions:
                    g.data.mul_(1. / combined_scale)
            else:
                grad.data.mul_(1. / combined_scale)

    def _check_overflow(self, partition_gradients=True):
        self.overflow = self.has_overflow(partition_gradients)

    # `params` is a list / generator of torch.Variable
    def has_overflow_serial(self, params):
        invalid_grad_count = torch.zeros([1], dtype=torch.float, device=get_accelerator().current_device_name())
        for p in params:
            if p.grad is not None:
                invalid_grad_count += self._has_inf_or_nan(p.grad)
        return invalid_grad_count.bool()

    def has_overflow_partitioned_grads_serial(self):
        invalid_grad_count = torch.zeros([1], dtype=torch.float, device=get_accelerator().current_device_name())
        for i in range(len(self.lowp_groups)):
            for j, grad in enumerate(self.owned_mean_grads[i]):
                if grad is not None:
                    invalid_grad_count += self._has_inf_or_nan(grad)
        return invalid_grad_count.bool()

    def has_overflow(self, partition_gradients=True):
        if partition_gradients:
            overflow = self.local_overflow if self.cpu_offload else self.has_overflow_partitioned_grads_serial()
            overflow_gpu = get_accelerator().ByteTensor([overflow]) if self.cpu_offload else overflow.byte().to(
                get_accelerator().current_device_name())
            '''This will capture overflow across all data parallel and expert parallel process
            Since expert parallel process are a subset of data parallel process'''
            dist.all_reduce(overflow_gpu, op=dist.ReduceOp.MAX, group=self.dp_process_group)

        else:
            params = []
            for group in self.lowp_groups:
                for param in group:
                    params.append(param)
            overflow_gpu = self.has_overflow_serial(params).byte().to(get_accelerator().current_device_name())

        # Since each model parallel GPU carries only part of the model,
        # make sure overflow flag is synced across all the model parallel GPUs
        self._model_parallel_all_reduce(tensor=overflow_gpu, op=dist.ReduceOp.MAX)

        overflow = overflow_gpu[0].item()
        return bool(overflow)

    # `x` is a torch.Tensor
    @staticmethod
    def _has_inf_or_nan(x, j=None):
        float_x = x.float()
        nan = float_x.isnan()
        inf = float_x.isinf()
        inf_or_nan = nan.logical_or(inf)
        return inf_or_nan.float().max()

    def backward(self, loss, retain_graph=False):
        """
        :attr:`backward` performs the following steps:

        1. fp32_loss = loss.float()
        2. scaled_loss = fp32_loss*loss_scale
        3. scaled_loss.backward(), which accumulates scaled gradients into the ``.grad`` attributes of the model's fp16 leaves
        """
        self.micro_step_id += 1

        if self.packed_grads:
            self.grad_queue_buffers = []
            buf_0 = torch.empty(int(self.sync_chunk_numel),
                                dtype=self.dtype,
                                device=get_accelerator().current_device_name())
            self.grad_queue_buffers.append(buf_0)

            # Use double buffers to avoid data access conflict when async_grad_sync is enabled.
            if self.async_grad_sync:
                buf_1 = torch.empty(int(self.sync_chunk_numel),
                                    dtype=self.dtype,
                                    device=get_accelerator().current_device_name())
                self.grad_queue_buffers.append(buf_1)
            self.grad_queue_slot = 0

        if self.custom_loss_scaler:
            scaled_loss = self.external_loss_scale * loss
            scaled_loss.backward()
        else:
            self.loss_scaler.backward(loss.float(), retain_graph=retain_graph)

        # Only for Stage 1, Mode 2
        if self.use_side_grad_accum:
            self.fold_grad_into_accum()

    def check_overflow(self, partition_gradients=True):
        self._check_overflow(partition_gradients)

    def _update_scale(self, has_overflow=False):
        self.loss_scaler.update_scale(has_overflow)

    # Promote state so it can be retrieved or set via "fp16_optimizer_instance.state"
    def _get_state(self):
        return self.optimizer.state

    def _set_state(self, value):
        self.optimizer.state = value

    state = property(_get_state, _set_state)

    # Promote param_groups so it can be retrieved or set via "fp16_optimizer_instance.param_groups"
    # (for example, to adjust the learning rate)
    def _get_param_groups(self):
        return self.optimizer.param_groups

    def _set_param_groups(self, value):
        self.optimizer.param_groups = value

    param_groups = property(_get_param_groups, _set_param_groups)

    # Promote loss scale so it can be retrieved or set via "fp16_optimizer_instance.loss_scale"
    def _get_loss_scale(self):
        if self.custom_loss_scaler:
            return self.external_loss_scale
        else:
            return self.loss_scaler.cur_scale

    def _set_loss_scale(self, value):
        self.loss_scaler.cur_scale = value

    loss_scale = property(_get_loss_scale, _set_loss_scale)
    cur_scale = property(_get_loss_scale, _set_loss_scale)

    # Return group tensor after removing paddings that are added for alignment to DP world size.
    # This method works on the assumption that each group contains a single flattened tensor.
    def _get_groups_without_padding(self, groups_with_padding):
        groups_without_padding = []
        for i, group in enumerate(groups_with_padding):
            lean_length = group.numel() - self.groups_padding[i]
            groups_without_padding.append(group[:lean_length])

        return groups_without_padding

    # Return optimizer state after removing paddings that are added for alignment.
    def _get_state_without_padding(self, state_with_padding, padding):
        lean_state = {}
        for key, value in state_with_padding.items():
            if torch.is_tensor(value):
                lean_length = value.numel() - padding
                lean_state[key] = value[:lean_length]
            else:
                lean_state[key] = value

        return lean_state

    # Return base optimizer states.
    # This method assumes that each param group contains a single flattened tensor.
    def _get_base_optimizer_state(self):
        optimizer_groups_state = []
        for i, group in enumerate(self.optimizer.param_groups):
            p = group['params'][0]
            lean_optimizer_state = self._get_state_without_padding(self.optimizer.state[p], self.groups_padding[i])
            optimizer_groups_state.append(lean_optimizer_state)

        return optimizer_groups_state

    def state_dict(self):
        """
        Returns a dict containing the current state of this :class:`FP16_Optimizer` instance.
        This dict contains attributes of :class:`FP16_Optimizer`, as well as the state_dict
        of the contained Pytorch optimizer.
        Example::
            checkpoint = {}
            checkpoint['model'] = model.state_dict()
            checkpoint['optimizer'] = optimizer.state_dict()
            torch.save(checkpoint, "saved.pth")
        """
        state_dict = {}
        state_dict[LOSS_SCALER] = self.loss_scaler
        state_dict['dynamic_loss_scale'] = self.dynamic_loss_scale
        state_dict['overflow'] = self.overflow
        state_dict[CLIP_GRAD] = self.clip_grad

        if self.elastic_checkpoint:
            state_dict[BASE_OPTIMIZER_STATE] = self._get_base_optimizer_state()

            if "step" in self.optimizer.param_groups[0]:
                # Assuming "step" is the only item that changes through training iterations
                assert all(group["step"] == self.optimizer.param_groups[0]["step"]
                           for group in self.optimizer.param_groups), "All param groups must have the same step value"
                state_dict[BASE_OPTIMIZER_STATE_STEP] = self.optimizer.param_groups[0]["step"]
        else:
            state_dict[BASE_OPTIMIZER_STATE] = self.optimizer.state_dict()

        # Remove paddings for DP alignment to enable loading for other alignment values
        fp32_groups_without_padding = self._get_groups_without_padding(self.owned_master_slices)
        state_dict[OWNED_MASTER_SLICES] = fp32_groups_without_padding

        state_dict[
            SHARD_STAGE] = ShardStageEnum.gradients if self.partition_gradients else ShardStageEnum.optimizer_states
        state_dict[GROUP_PADDINGS] = self.groups_padding
        state_dict[PARTITION_COUNT] = self.partition_count

        state_dict[FT_VERSION] = version
        state_dict[PARAM_SLICE_MAPPINGS] = self._param_slice_mappings

        return state_dict

    # Restore base optimizer fp32 weights from elastic checkpoint by:
    # 1) Merging fp32 weights from checkpoints of all partitions
    # 2) Extracting fp32 weights for current partition from merged weights
    # 3) Using extracted weights to update base optimizer weights directly.
    def _restore_from_elastic_fp32_weights(self, all_state_dict):
        merged_owned_master_slices = []

        for i in range(len(self.owned_master_slices)):
            partition_id = dist.get_rank(group=self.group_dp_process_groups[i])
            merged_partitions = [sd[OWNED_MASTER_SLICES][i] for sd in all_state_dict]
            if self.is_moe_group(self.optimizer.param_groups[i]):
                ranks = self.get_ep_ranks(group_name=self.optimizer.param_groups[i]['name'])
                merged_partitions = [merged_partitions[i] for i in ranks]
            flat_merged_partitions = self.flatten_with_alignment(
                merged_partitions,
                self.comm_align_factor * dist.get_world_size(group=self.group_dp_process_groups[i]))
            dp_partitions = self.slice_across_ranks(flat_merged_partitions, i)
            merged_owned_master_slices.append(dp_partitions[partition_id])

        for current, saved in zip(self.owned_master_slices, merged_owned_master_slices):
            current.data.copy_(saved.data)

    # Restore base optimizer fp32 weights from Shard fp16 or bfloat16 weights
    def _restore_from_lowp_weights(self):
        for group_id, (lowp_partitions, fp32_partition) in enumerate(
                zip(self.lowp_group_slices, self.owned_master_slices)):
            partition_id = dist.get_rank(group=self.group_dp_process_groups[group_id])
            fp32_partition.data.copy_(lowp_partitions[partition_id].data)

    # Refresh the fp32 master params from the fp16 or bfloat16 copies.
    def refresh_fp32_params(self):
        self._restore_from_lowp_weights()

    # Extract optimizer state for current partition from merged states of all partitions
    def _partition_base_optimizer_state(self, state_key, all_partition_states, group_id):
        partition_id = dist.get_rank(group=self.group_dp_process_groups[group_id])
        alignment = self.comm_align_factor * dist.get_world_size(group=self.group_dp_process_groups[group_id])
        if torch.is_tensor(all_partition_states[0]):
            flat_merged_partitions = self.flatten_with_alignment(all_partition_states, alignment)
            dp_partitions = self.slice_across_ranks(flat_merged_partitions, group_id)
            return dp_partitions[partition_id]
        else:
            # Assume non-tensor states are not partitioned and equal across ranks, so return first one
            return all_partition_states[0]

    def _restore_step_from_elastic_checkpoint(self, all_state_dict):
        assert BASE_OPTIMIZER_STATE_STEP in all_state_dict[0]
        assert all(sd[BASE_OPTIMIZER_STATE_STEP] == all_state_dict[0][BASE_OPTIMIZER_STATE_STEP]
                   for sd in all_state_dict), "State dicts of all partitions must have the same step value"
        return all_state_dict[0][BASE_OPTIMIZER_STATE_STEP]

    def _restore_base_optimizer_state(self, base_optimizer_group_states, base_optimizer_state_step, group_paddings):
        if type(base_optimizer_group_states) == dict:
            base_optimizer_group_states = base_optimizer_group_states['state']

        saved_keys = base_optimizer_group_states[0].keys()

        for i, group in enumerate(self.optimizer.param_groups):
            p = group['params'][0]
            padding = 0 if group_paddings is None else group_paddings[i]
            for key in saved_keys:
                saved = base_optimizer_group_states[i][key]

                if torch.is_tensor(saved):
                    if key in self.optimizer.state[p]:
                        dst_tensor = self.optimizer.state[p][key]
                        src_tensor = _get_padded_tensor(saved, dst_tensor.numel())
                        self.optimizer.state[p][key].data.copy_(src_tensor.data)
                    else:
                        self.optimizer.state[p][key] = _pad_tensor_by_size(
                            saved, padding, torch.float32,
                            torch.device('cpu') if self.cpu_offload else self.device)
                else:
                    self.optimizer.state[p][key] = saved

        for param_group in self.optimizer.param_groups:
            param_group['step'] = base_optimizer_state_step

    def get_ep_ranks(self, rank=0, group_name=None):
        from fleetrain.utils import groups
        expert_parallel_size_ = groups._get_expert_parallel_world_size(group_name)
        world_size = groups._get_data_parallel_world_size()
        rank = groups._get_expert_parallel_rank(group_name)
        ranks = range(rank, world_size, expert_parallel_size_)
        return list(ranks)

    # Restore base optimizer state from elastic checkpoint by
    # 1) Merging optimizer state from checkpoints of all partitions
    # 2) Extracting optimizer state for current partition from the merged state
    # 3) Using the extracted value to directly update the base optimizer.
    def _restore_elastic_base_optimizer_state(self, all_state_dict):
        base_optimizer_group_states = []
        for i in range(len(self.optimizer.param_groups)):
            partition_states = {}
            all_partition_group_states = [sd[BASE_OPTIMIZER_STATE][i] for sd in all_state_dict]

            if self.is_moe_group(self.optimizer.param_groups[i]):
                ranks = self.get_ep_ranks(group_name=self.optimizer.param_groups[i]['name'])
                all_partition_group_states = [all_partition_group_states[i] for i in ranks]

            for key in all_partition_group_states[0].keys():
                all_partition_states = [all_states[key] for all_states in all_partition_group_states]
                partition_states[key] = self._partition_base_optimizer_state(key, all_partition_states, i)
            base_optimizer_group_states.append(partition_states)

        self._restore_base_optimizer_state(base_optimizer_group_states,
                                           self._restore_step_from_elastic_checkpoint(all_state_dict), None)

    def load_state_dict(self,
                        state_dict_list,
                        load_optimizer_states=True,
                        load_from_fp32_weights=False,
                        checkpoint_folder=None,
                        load_serial=None):
        if checkpoint_folder:
            self._load_universal_checkpoint(checkpoint_folder, load_optimizer_states, load_from_fp32_weights)
        else:
            self._load_legacy_checkpoint(state_dict_list, load_optimizer_states, load_from_fp32_weights)

    def _load_universal_checkpoint(self, checkpoint_folder, load_optimizer_states, load_from_fp32_weights):
        self.load_hp_checkpoint_state_from_checkpoint_dir("lowp_groups", checkpoint_folder)

    @property
    def param_groups(self):
        """Forward the wrapped optimizer's parameters."""
        return self.optimizer.param_groups

    def _load_global_state(self, sd):
        self.loss_scaler = sd.get(LOSS_SCALER, self.loss_scaler)
        self.dynamic_loss_scale = sd.get('dynamic_loss_scale', self.dynamic_loss_scale)
        self.overflow = sd.get('overflow', self.overflow)
        self.clip_grad = sd.get(CLIP_GRAD, self.clip_grad)

        ckpt_version = sd.get(FT_VERSION, False)
        assert ckpt_version, f"Empty ft_version in checkpoint, not clear how to proceed"
        ckpt_version = pkg_version.parse(ckpt_version)

        # shard stage 1 mode
        if not self.partition_gradients:
            required_version = pkg_version.parse("0.3.17")
            error_str = f"Shard stage 1 changed in {required_version} and is not backwards compatible " \
                "with older stage 1 checkpoints. If you'd like to load an old Shard-1 checkpoint " \
                "please use an older version of Fleetrain (<= 0.5.8) and set 'legacy_stage1': true in your shard config json."
            assert required_version <= ckpt_version, f"Old version: {ckpt_version} {error_str}"

    def _load_legacy_checkpoint(self, state_dict_list, load_optimizer_states=True, load_from_fp32_weights=False):
        r"""Loading Shard checkpoint

        Arguments:
            state_dict_list: List of all saved Shard checkpoints, one for each saved partition.
                Note that the number of saved partitions may differ from number of loading partitions to support
                changing GPU count, specifically DP world size, between saving and loading checkpoints.
            load_optimizer_states: Boolean indicating whether or not to load base optimizer states
            load_from_fp32_weights: Boolean indicating whether to initialize fp32 master weights from fp32
            copies in checkpoints (no precision loss) or from model's fp16 copies (with precision loss).
        """
        """
        Loads a state_dict created by an earlier call to state_dict().
        If ``fp16_optimizer_instance`` was constructed from some ``init_optimizer``,
        whose parameters in turn came from ``model``, it is expected that the user
        will call ``model.load_state_dict()`` before
        ``fp16_optimizer_instance.load_state_dict()`` is called.
        Example::
            model = torch.nn.Linear(D_in, D_out).to(get_accelerator().device_name()).half()
            optimizer = torch.optim.SGD(model.parameters(), lr=1e-3)
            optimizer = FP16_Optimizer(optimizer, static_loss_scale = 128.0)
            ...
            checkpoint = torch.load("saved.pth")
            model.load_state_dict(checkpoint['model'])
            optimizer.load_state_dict(checkpoint['optimizer'])
        """

        # I think it should actually be ok to reload the optimizer before the model.
        dp_rank = dist.get_rank(group=self.dp_process_group)
        current_rank_sd = state_dict_list[dp_rank]
        self._load_global_state(current_rank_sd)

        ckpt_is_rigid = isinstance(current_rank_sd[BASE_OPTIMIZER_STATE], dict)

        # padding is always at the last rank/partition
        # if DP=1024 and param-group elems=16 -> padding will be 1024-16 across all but one rank
        # scenario-1 (shrink): saving w. 4 gpus -> loading w. 2 gpus
        # scenario-2 (expand): saving w. 2 gpus -> loading w. 4 gpus
        # if load_optimizer_states:
        #     if new_dp_size:
        #         self.strip_padding()
        #         self.add_padding_w_new_dp_size()
        #     self.optimizer.load_state_dict(current_rank_sd[BASE_OPTIMIZER_STATE])

        if load_optimizer_states:
            if ckpt_is_rigid:
                # loading rigid ckpt into either rigid or elastic exec
                self.optimizer.load_state_dict(current_rank_sd[BASE_OPTIMIZER_STATE])
            else:
                if self.elastic_checkpoint:
                    # loading elastic into elastic exec
                    self._restore_elastic_base_optimizer_state(state_dict_list)
                else:
                    # loading an elastic checkpoint into rigid exec
                    self._restore_base_optimizer_state(current_rank_sd[BASE_OPTIMIZER_STATE],
                                                       current_rank_sd[BASE_OPTIMIZER_STATE_STEP],
                                                       current_rank_sd[GROUP_PADDINGS])

        # At this point, the optimizer's references to the model's fp32 parameters are up to date.
        # The optimizer's hyperparameters and internal buffers are also up to date.
        # However, the fp32 master copies of the model's fp16 params stored by the optimizer are still
        # out of date.  There are two options.
        # 1:  Refresh the master params from the model's fp16 params.
        # This requires less storage but incurs precision loss.
        # 2:  Save and restore the fp32 master copies separately.
        # We choose option 1 if changing DP degree and option 2 otherwise.
        #
        # Pytorch Optimizer.load_state_dict casts saved buffers (e.g. momentum) to the type and device
        # of their associated parameters, because it's possible those buffers might not exist yet in
        # the current optimizer instance.  In our case, as long as the current FP16_Optimizer has been
        # constructed in the same way as the one whose state_dict we are loading, the same master params
        # are guaranteed to exist, so we can just copy_() from the saved master params.

        if load_from_fp32_weights:
            # option 2 from above
            if self.elastic_checkpoint and not ckpt_is_rigid:
                self._restore_from_elastic_fp32_weights(state_dict_list)
            else:
                # For non-elastic checkpoint, simply copying from saved weights of current rank is sufficient.
                for current, saved in zip(self.owned_master_slices,
                                          current_rank_sd[OWNED_MASTER_SLICES]):
                    src_tensor = _get_padded_tensor(saved, current.numel())
                    current.data.copy_(src_tensor.data)
        else:
            # option 1 from above
            self._restore_from_lowp_weights()

        if load_optimizer_states:
            self._link_all_hp_params()


def _handle_overflow(cpu_sum, x, i):
    import math
    rank = dist.get_rank()
    if rank == 0:
        t_i = -1
        for v_i, v in enumerate(x.data.contiguous().view(-1)):
            if not math.isfinite(float(v)):
                t_i = v_i
                break
        logger.info(f"rank {rank} detected overflow {cpu_sum} in tensor {i}:{t_i} shape {x.shape}")


def estimate_shard2_model_states_mem_needs(total_params,
                                          num_gpus_per_node=1,
                                          num_nodes=1,
                                          cpu_offload=True,
                                          additional_buffer_factor=1.5):

    total_gpus = num_nodes * num_gpus_per_node

    if cpu_offload:
        gpu_mem = 2 * total_params
        cpu_mem = total_params * max(4 * total_gpus, 16) * additional_buffer_factor
    else:
        gpu_mem = 4 * total_params + int(16 * total_params / total_gpus)
        cpu_mem = total_params * 4 * num_gpus_per_node * additional_buffer_factor

    return int(cpu_mem), int(gpu_mem)


def model_to_params(model):
    # shared params calculated only once
    total_params = sum(dict((p.data_ptr(), p.numel()) for p in model.parameters()).values())
    return total_params


def estimate_shard2_model_states_mem_needs_all_live(model,
                                                   num_gpus_per_node=1,
                                                   num_nodes=1,
                                                   additional_buffer_factor=1.5):
    """
    Print out estimates on memory usage requirements for Shard 2 params, optim states and gradients
    for a given ``model`` and hardware setup.

    If you have an actual model object, use this function and everything will be derived
    automatically.

    If it's a hypothetical model, use ``estimate_shard2_model_states_mem_needs_all_cold`` where you have to pass
    the ``total_params`` explicitly.

    Args:
        - ``model``: ``nn.Module`` object
        - ``num_gpus_per_node``: how many gpus per node (defaults to 1)
        - ``num_nodes``: how many nodes (defaults to 1),
        - ``additional_buffer_factor``: estimation factor (defaults to 1.5):

    """

    total_params = model_to_params(model)

    estimate_shard2_model_states_mem_needs_all_cold(total_params=total_params,
                                                   num_gpus_per_node=num_gpus_per_node,
                                                   num_nodes=num_nodes,
                                                   additional_buffer_factor=additional_buffer_factor)


def estimate_shard2_model_states_mem_needs_all_cold(total_params,
                                                   num_gpus_per_node=1,
                                                   num_nodes=1,
                                                   additional_buffer_factor=1.5):
    """
    Print out estimates on memory usage requirements for Shard 2 params, optim states and gradients
    for a given ``model`` and hardware setup.

    If it's a hypothetical model, use this function where you have to pass
    the ``total_params`` and ``largest_layer_params`` explicitly.

    If you have an actual model object, use ``estimate_shard2_model_states_mem_needs_all_live`` and everything
    will be derived automatically.

    Args:
        - ``total_params``: total  model params
        - ``num_gpus_per_node``: how many gpus per node (defaults to 1)
        - ``num_nodes``: how many nodes (defaults to 1),
        - ``additional_buffer_factor``: estimation factor (defaults to 1.5):

    """

    def format_options(cpu_offload):
        enabled = []
        device = f'{OffloadDeviceEnum.cpu:4}' if cpu_offload else "none"
        enabled.append(f"offload_optimizer={device}")
        return ", ".join(enabled)

    nodes_str = "nodes" if num_nodes > 1 else "node"
    gpus_str = "GPUs" if num_gpus_per_node > 1 else "GPU"
    print("Estimated memory needed for params, optim states and gradients for a:\n"
          f"HW: Setup with {num_nodes} {nodes_str}, {num_gpus_per_node} {gpus_str} per node.\n"
          f"SW: Model with {int(total_params/1e6)}M total params.")
    print("  per CPU  |  per GPU |   Options")
    for cpu_offload in [True, False]:
        cpu_mem, gpu_mem = estimate_shard2_model_states_mem_needs(total_params=total_params,
                                                                 num_gpus_per_node=num_gpus_per_node,
                                                                 num_nodes=num_nodes,
                                                                 cpu_offload=cpu_offload,
                                                                 additional_buffer_factor=additional_buffer_factor)

        options_str = format_options(cpu_offload=cpu_offload)
        print(f" {cpu_mem/2**30:7.2f}GB | {gpu_mem/2**30:6.2f}GB | {options_str}")
