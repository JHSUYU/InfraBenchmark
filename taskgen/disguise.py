#!/usr/bin/env python3
"""Disguise an installed copy of the upstream library as the in-house "Fleetrain".

The tool rewrites the Python sources of the package so that the program stays
the same, but the package name, the branding, the file names and the
distinctive identifiers are different.  Standard library only; the same input
always gives byte-identical output.

CLI
    disguise.py --src <path to the package dir> --out <dir> [--modules FILE] [--force]

    writes <out>/fleetrain/...      the disguised package (only .py files)
           <out>/rename_map.json    every substitution, ordered

Module API
    build_map(src_dir)            -> RenameMap (computed from the whole package)
    load_map(path)                -> RenameMap (from a rename_map.json)
    apply_text(text, map)         -> str   (training scripts, logs, answer strings)
    apply_path(relative_path, map)-> str
    disguise_source(text, map)    -> str   (a package .py file: scrub + apply_text)
    find_leaks(text)              -> list[str]
    upstream_notice()             -> str

How a text is rewritten (apply_text), in this order
    1. text rules      regex on the raw text (links, version strings, a few prose phrases)
    2. context rules   the bare words "zero"/"Zero", renamed only where they mean the feature
    3. token pass      every identifier-like token [A-Za-z_][A-Za-z0-9_]* is looked up as a
                       WHOLE token in the token table; unknown tokens go through the same
                       generic rules that produced the table (phrases, "ds" part, brand)
Package files additionally get a scrub pass first (disguise_source): licence,
copyright, link, issue/PR, paper and author comment lines are blanked.  Lines
are blanked, never removed, so every file keeps its line numbers.

apply_text is idempotent: applying it to already disguised text changes nothing.
"""

import argparse
import ast
import io
import json
import os
import re
import shutil
import sys
import tokenize

OLD_PKG = "deepspeed"
NEW_PKG = "fleetrain"
MAP_FILE_NAME = "rename_map.json"
SKIP_FILES = ("git_version_info_installed.py", )
LINK_PLACEHOLDER = "(link removed)"


class DisguiseError(Exception):
    pass


# ---------------------------------------------------------------------------
# Rule tables
# ---------------------------------------------------------------------------

# Whole-token renames (exact match only, never inside a longer identifier).
# Mostly module / file names of the runtime/zero directory.
WHOLE_TOKENS = [
    ("stage_1_and_2", "flat_optimizer"),
    ("stage3", "ondemand_optimizer"),
    ("partition_parameters", "param_slicing"),
    ("partitioned_param_coordinator", "param_fetch_coordinator"),
    ("partitioned_param_profiler", "param_fetch_profiler"),
    ("parameter_offload", "param_offload_hooks"),
    ("contiguous_memory_allocator", "arena_allocator"),
    ("FP16DS", "FP16FT"),
]

# Phrase renames.  A phrase matches inside an identifier token only at
# underscore / token boundaries (so "ipg" matches "ipg_buffer" and
# "report_ipg_memory_usage" but never "shipgoods").  The UPPER_CASE form of
# every phrase is added automatically.  Longest phrase wins; one pass, no
# cascading.
PHRASES = [
    # --- the pending-gradient bucket ("ipg") -------------------------------
    ("reduce_independent_p_g_buckets_and_remove_grads", "push_grad_to_queue"),
    ("reduce_ready_partitions_and_remove_grads", "on_param_grad_ready"),
    ("reduce_partition_and_remove_grads", "grad_ready_hook"),
    ("create_reduce_and_remove_grad_hooks", "install_grad_ready_hooks"),
    ("independent_gradient_partition_epilogue", "finish_grad_collection"),
    ("overlapping_partition_gradients_reduce_epilogue", "finish_grad_sync"),
    ("reduce_and_partition_ipg_grads", "sync_and_split_grad_queue"),
    ("add_grad_to_ipg_bucket", "push_to_grad_queue"),
    ("ipg_bucket_flat_buffer", "grad_queue_flat_buffer"),
    ("ipg_bucket_has_moe_params", "grad_queue_has_moe_params"),
    ("elements_in_ipg_bucket", "grad_queue_numel"),
    ("grads_in_ipg_bucket", "grad_queue_tensors"),
    ("params_in_ipg_bucket", "grad_queue_params"),
    ("report_ipg_memory_usage", "report_grad_queue_memory"),
    ("reduce_ipg_grads", "flush_grad_queue"),
    ("release_ipg_buffers", "release_grad_queue_buffers"),
    ("ipg_buffer", "grad_queue_buffers"),
    ("ipg_index", "grad_queue_slot"),
    ("ipg_epilogue", "grad_queue_wrapup"),
    ("ipg_remove_grads", "grad_queue_push"),
    ("ipg", "grad_queue"),
    # --- communication ------------------------------------------------------
    ("overlap_comm", "async_grad_sync"),
    ("average_tensor", "sync_flat_grads"),
    ("allreduce_and_copy_with_multiple_ranks", "sync_chunk_multi_dest"),
    ("allreduce_and_copy", "sync_chunk_and_store"),
    ("allreduce_and_scatter", "sync_and_distribute"),
    ("allreduce_bucket", "sync_chunk"),
    ("allreduce_no_retain", "sync_in_chunks"),
    ("buffered_reduce_fallback", "sync_ungrouped_grads"),
    ("buffered_allreduce_fallback", "sync_all_grads_chunked"),
    ("allreduce_gradients", "finalize_grad_sync"),
    ("gradient_reduction_w_predivide", "sync_with_prescale"),
    ("reduce_bucket_size", "sync_chunk_numel"),
    ("allgather_bucket_size", "gather_chunk_numel"),
    ("allgather_partitions", "gather_slices"),
    ("contiguous_gradients", "packed_grads"),
    ("reduction_stream", "sync_stream"),
    ("use_multi_rank_bucket_allreduce", "merge_dest_ranks_per_chunk"),
    ("multi_rank_bucket_allreduce", "merge_dest_ranks_per_chunk"),
    ("nccl_start_alignment_factor", "comm_align_factor"),
    ("resolves_data_dependency", "tracks_stream_order"),
    ("all_gather_dp_groups", "gather_slices_from_ranks"),
    # --- gradients kept by / dropped on this rank --------------------------
    ("extra_large_param_to_reduce", "oversize_param_to_sync"),
    ("copy_grads_in_partition", "keep_owned_grad"),
    ("remaining_grads_in_partition", "owned_grads_outstanding"),
    ("total_grads_in_partition", "owned_grads_expected"),
    ("grads_in_partition_offset", "owned_grad_cursor"),
    ("grads_in_partition", "owned_grad_store"),
    ("clear_grad_attribute", "drop_param_grad"),
    ("get_gradient_for_reduction", "grad_for_sync"),
    ("get_param_gradient_attribute", "param_grad_ref"),
    ("params_already_reduced", "param_synced_flags"),
    ("clear_previous_reduced_grads", "run_deferred_grad_drops"),
    ("previous_reduced_grads", "deferred_grad_drops"),
    ("averaged_gradients", "owned_mean_grads"),
    ("get_grads_to_reduce", "collect_grads_to_sync"),
    ("get_reducible_portion", "syncable_part"),
    ("grad_reduc", "sync_grad"),
    ("free_grad_in_param_list", "drop_grads_in"),
    ("fill_grad_accum_attribute", "fold_grad_into_accum"),
    ("use_grad_accum_attribute", "use_side_grad_accum"),
    ("use_separate_grad_accum", "separate_accum_dtype"),
    # --- parameter slices / ownership ---------------------------------------
    ("get_flat_partition", "build_flat_slice"),
    ("get_partition_info", "split_params_by_owner"),
    ("get_data_parallel_partitions", "slice_across_ranks"),
    ("initialize_gradient_partitioning_data_structures", "init_grad_slice_tables"),
    ("initialize_gradient_partition", "init_grad_slice_layout"),
    ("reset_partition_gradient_structures", "reset_grad_slice_tables"),
    ("parallel_partitioned_bit16_groups", "lowp_group_slices"),
    ("single_partition_of_fp32_groups", "owned_master_slices"),
    ("fp32_partitioned_groups", "master_slices"),
    ("bit16", "lowp"),
    ("round_robin", "interleaved"),
    ("param_to_partition_ids", "param_owner_ids"),
    ("grad_partition_insertion_offset", "grad_store_offset"),
    ("grad_start_offset", "grad_owner_offset"),
    ("first_param_index_in_partition", "first_owned_param_index"),
    ("is_partition_reduced", "owner_synced_flags"),
    ("is_param_in_current_partition", "param_is_owned"),
    ("params_not_in_partition", "foreign_params"),
    ("params_in_partition", "owned_params"),
    ("is_grad_computed", "grad_seen_flags"),
    ("rank_and_offsets", "dest_spans"),
    ("partition_ids_w_offsets", "owner_offsets"),
    ("real_dp_process_group", "group_dp_process_groups"),
    ("pg_correctness_test", "slice_correctness_check"),
    # --- host (cpu) offload path --------------------------------------------
    ("async_accumulate_grad_in_cpu_via_gpu", "host_accumulate_grad_async"),
    ("async_inplace_copy_grad_to_fp32_buffer_from_gpu", "host_copy_grad_to_master_async"),
    ("complete_grad_norm_calculation_for_cpu_offload", "host_finish_grad_norm"),
    ("set_norm_for_param_grad_in_gpu", "record_grad_norm_on_device"),
    ("set_norm_for_param_grad", "record_grad_norm"),
    ("update_overflow_tracker_for_param_grad", "track_grad_overflow"),
    ("accumulated_grads_in_cpu", "host_grad_accum"),
    ("norm_for_param_grads", "param_grad_norms"),
    ("offload_gradient_dict", "host_grad_views"),
    ("temp_grad_buffer_for_cpu_offload", "host_grad_scratch"),
    ("temp_grad_buffer_for_gpu_offload", "device_grad_scratch"),
    # --- helpers ------------------------------------------------------------
    ("see_memory_usage", "log_memory_snapshot"),
    ("split_half_float_double", "group_by_tensor_type"),
    ("flatten_dense_tensors_aligned", "flatten_with_alignment"),
    ("align_dense_tensors", "pad_to_alignment"),
    # --- top-level config keys ----------------------------------------------
    ("train_micro_batch_size_per_gpu", "micro_batch_per_device"),
    ("steps_per_print", "report_every_steps"),
    ("wall_clock_breakdown", "timing_breakdown"),
    # --- the feature brand, for tokens that are not in the package ---------
    ("zero_optimization", "shard_optimization"),
    ("zero_stage", "shard_stage"),
]

# Decisions for every identifier token of the package that contains "zero"
# (any case).  build_map() fails if the package has such a token that is not
# listed here, so the table is complete by construction.
FEATURE = "<feature>"  # zero means the feature brand -> shard / Shard / SHARD
KEEP = "<keep>"  # ordinary word or torch API -> untouched
CONTEXT = "<context>"  # bare word, decided per occurrence by CONTEXT_RULES
# any other value is the explicit new name
ZERO_TOKEN_TABLE = [
    ('BF16_ZERO_FILE_PREFIX', FEATURE),
    ('DEFAULT_TEMPLATE_PATH_ZERO_0', FEATURE),
    ('DEFAULT_TEMPLATE_PATH_ZERO_1', FEATURE),
    ('DEFAULT_TEMPLATE_PATH_ZERO_2', FEATURE),
    ('DEFAULT_TEMPLATE_PATH_ZERO_3', FEATURE),
    ('DEFAULT_TUNING_SPACE_ZERO_0', FEATURE),
    ('DEFAULT_TUNING_SPACE_ZERO_1', FEATURE),
    ('DEFAULT_TUNING_SPACE_ZERO_2', FEATURE),
    ('DEFAULT_TUNING_SPACE_ZERO_3', FEATURE),
    ('DeepSpeedZeRoOffload', FEATURE),
    ('DeepSpeedZeroConfig', FEATURE),
    ('DeepSpeedZeroOffloadOptimizerConfig', FEATURE),
    ('DeepSpeedZeroOffloadParamConfig', FEATURE),
    ('DeepSpeedZeroOptimizer', FEATURE),
    ('DeepSpeedZeroOptimizer_Stage3', FEATURE),
    ('FP16_ZERO_FILE_PREFIX', FEATURE),
    ('LinearFunctionForZeroStage3', FEATURE),
    ('LinearModuleForZeroStage3', FEATURE),
    ('TestZeRONonDistributed', FEATURE),
    ('ZERO', FEATURE),
    ('ZERO_ALLOW_UNTESTED_OPTIMIZER', FEATURE),
    ('ZERO_ALLOW_UNTESTED_OPTIMIZER_DEFAULT', FEATURE),
    ('ZERO_FILE_PREFIX', FEATURE),
    ('ZERO_FORCE_DS_CPU_OPTIMIZER', FEATURE),
    ('ZERO_FORCE_DS_CPU_OPTIMIZER_DEFAULT', FEATURE),
    ('ZERO_FORMAT', FEATURE),
    ('ZERO_ONE_ADAM_OPTIMIZER', KEEP),
    ('ZERO_OPTIMIZATION', FEATURE),
    ('ZERO_OPTIMIZATION_STAGE', FEATURE),
    ('ZERO_OPTIMIZATION_STAGE_DEFAULT', FEATURE),
    ('ZERO_STAGE', FEATURE),
    ('ZERO_SUPPORTED_OPTIMIZERS', FEATURE),
    ('ZeRO', FEATURE),
    ('ZeRO2', FEATURE),
    ('ZeRO3', FEATURE),
    ('ZeROCheckpoint', FEATURE),
    ('ZeROOptimizer', FEATURE),
    ('ZeROOrderedDict', FEATURE),
    ('ZeRORuntimeException', FEATURE),
    ('ZeRoTraceMode', FEATURE),
    ('Zero', CONTEXT),
    ('Zero3', 'ShardStage3'),
    ('ZeroOneAdam', KEEP),
    ('ZeroParamStatus', FEATURE),
    ('ZeroParamType', FEATURE),
    ('ZeroStageEnum', FEATURE),
    ('_ZERO_PARAM_INTRA_PARALLEL_GROUP', FEATURE),
    ('_allocate_zeros', KEEP),
    ('_configure_zero_optimizer', FEATURE),
    ('_convert_to_zero_parameters', FEATURE),
    ('_create_zero_checkpoint_files', FEATURE),
    ('_create_zero_param_parallel_group', FEATURE),
    ('_extract_zero_shard_files', '_extract_shard_part_files'),
    ('_foreach_zero_', KEEP),
    ('_get_all_zero_checkpoint_names', FEATURE),
    ('_get_all_zero_checkpoint_state_dicts', FEATURE),
    ('_get_all_zero_checkpoints', FEATURE),
    ('_get_fp32_state_dict_from_zero2_checkpoint', FEATURE),
    ('_get_fp32_state_dict_from_zero3_checkpoint', FEATURE),
    ('_get_fp32_state_dict_from_zero_checkpoint', FEATURE),
    ('_get_mp_rank_zero_checkpoint_names', FEATURE),
    ('_get_rank_zero_ckpt_name', FEATURE),
    ('_get_zero_ckpt_name', FEATURE),
    ('_get_zero_ckpt_prefix', FEATURE),
    ('_get_zero_frozen_param_attributes', FEATURE),
    ('_get_zero_param_intra_parallel_group', FEATURE),
    ('_get_zero_param_intra_parallel_group_ranks', FEATURE),
    ('_get_zero_param_intra_parallel_group_world_size', FEATURE),
    ('_get_zero_param_intra_parallel_rank_in_mygroup', FEATURE),
    ('_get_zero_param_shapes', FEATURE),
    ('_load_zero_checkpoint', FEATURE),
    ('_merge_zero_shards', '_merge_shard_parts'),
    ('_orig_torch_zeros', KEEP),
    ('_save_zero_checkpoint', FEATURE),
    ('_set_zero_group_parallelism', FEATURE),
    ('_zero2_merge_frozen_params', FEATURE),
    ('_zero2_merge_trainable_params', FEATURE),
    ('_zero3_consolidated_16bit_state_dict', FEATURE),
    ('_zero3_forward', FEATURE),
    ('_zero3_merge_frozen_params', FEATURE),
    ('_zero3_merge_trainable_params', FEATURE),
    ('_zero_init_param', FEATURE),
    ('_zero_param_parallel_is_initialized', FEATURE),
    ('bf16_zero', FEATURE),
    ('config_zero', FEATURE),
    ('convert_to_zero_parameters', FEATURE),
    ('convert_zero_checkpoint_to_fp32_state_dict', FEATURE),
    ('count_nonzero', KEEP),
    ('count_zeros', KEEP),
    ('ds_zero_param_process_group', FEATURE),
    ('estimate_zero2_model_states_mem_needs', FEATURE),
    ('estimate_zero2_model_states_mem_needs_all_cold', FEATURE),
    ('estimate_zero2_model_states_mem_needs_all_live', FEATURE),
    ('estimate_zero3_model_states_mem_needs', FEATURE),
    ('estimate_zero3_model_states_mem_needs_all_cold', FEATURE),
    ('estimate_zero3_model_states_mem_needs_all_live', FEATURE),
    ('extract_zero_shards', 'extract_shard_parts'),
    ('get_fp32_state_dict_from_zero_checkpoint', FEATURE),
    ('get_grad_zeros', KEEP),
    ('get_zero_allow_untested_optimizer', FEATURE),
    ('get_zero_checkpoint_state', FEATURE),
    ('get_zero_ckpt_name_for_rank', FEATURE),
    ('get_zero_config', FEATURE),
    ('get_zero_files', FEATURE),
    ('get_zero_force_ds_cpu_optimizer', FEATURE),
    ('has_zero_optimizer_state', FEATURE),
    ('hpZeRO', FEATURE),
    ('is_zero3_enabled', FEATURE),
    ('is_zero3_model', FEATURE),
    ('is_zero_init_model', FEATURE),
    ('is_zero_param', FEATURE),
    ('is_zero_supported_optimizer', FEATURE),
    ('load_state_dict_from_zero_checkpoint', FEATURE),
    ('load_zero_checkpoint', FEATURE),
    ('new_zeros', KEEP),
    ('non_zero_params', FEATURE),
    ('nonzero', KEEP),
    ('read_zero_config_deprecated', FEATURE),
    ('save_non_zero_checkpoint', FEATURE),
    ('save_zero_checkpoint', FEATURE),
    ('set_none_gradients_to_zero', 'fill_missing_grads'),
    ('setup_zero_stage3_hooks', FEATURE),
    ('sort_zero_files', FEATURE),
    ('step_zero_check', KEEP),
    ('template_zero0', FEATURE),
    ('template_zero1', FEATURE),
    ('template_zero2', FEATURE),
    ('template_zero3', FEATURE),
    ('total_zeros', KEEP),
    ('total_zeros_cuda', KEEP),
    ('user_zero_stages', FEATURE),
    ('zero', CONTEXT),
    ('zero2', FEATURE),
    ('zero2_align', FEATURE),
    ('zero3', FEATURE),
    ('zero3_linear_wrap', FEATURE),
    ('zero3_partitioned_param_info', FEATURE),
    ('zeroX', FEATURE),
    ('zero_', KEEP),
    ('zero_allgather_bucket_size', FEATURE),
    ('zero_allgather_partitions', FEATURE),
    ('zero_allow_untested_optimizer', FEATURE),
    ('zero_checkpoint', FEATURE),
    ('zero_checkpoint_name', FEATURE),
    ('zero_ckpt_name', FEATURE),
    ('zero_ckpt_names', FEATURE),
    ('zero_config', FEATURE),
    ('zero_config_dict', FEATURE),
    ('zero_contiguous_gradients', FEATURE),
    ('zero_cpu_offload', FEATURE),
    ('zero_elastic_checkpoint', FEATURE),
    ('zero_enabled', FEATURE),
    ('zero_file_list', FEATURE),
    ('zero_files', FEATURE),
    ('zero_force_ds_cpu_optimizer', FEATURE),
    ('zero_gather_16bit_weights_on_model_save', FEATURE),
    ('zero_grad', KEEP),
    ('zero_grad_hooks', KEEP),
    ('zero_grads_list', KEEP),
    ('zero_has_nvme_offload', FEATURE),
    ('zero_hpz_partition_size', FEATURE),
    ('zero_ignore_unused_parameters', FEATURE),
    ('zero_init', FEATURE),
    ('zero_init_context', FEATURE),
    ('zero_legacy_stage1', FEATURE),
    ('zero_like', KEEP),
    ('zero_load_from_fp32_weights', FEATURE),
    ('zero_max_live_parameters', FEATURE),
    ('zero_max_reuse_distance', FEATURE),
    ('zero_model_persistence_threshold', FEATURE),
    ('zero_model_state', FEATURE),
    ('zero_model_states', FEATURE),
    ('zero_multi_rank_bucket_allreduce', FEATURE),
    ('zero_offload_optimizer', FEATURE),
    ('zero_offload_param', FEATURE),
    ('zero_optimization', FEATURE),
    ('zero_optimization_partition_gradients', FEATURE),
    ('zero_optimization_partition_weights', FEATURE),
    ('zero_optimization_stage', FEATURE),
    ('zero_optimizer', FEATURE),
    ('zero_optimizer_sd', FEATURE),
    ('zero_optimizer_state', FEATURE),
    ('zero_output_folder', FEATURE),
    ('zero_overlap_comm', FEATURE),
    ('zero_param_intra_parallel_group', FEATURE),
    ('zero_param_parallel_group', FEATURE),
    ('zero_param_parallel_size_', FEATURE),
    ('zero_param_persistence_threshold', FEATURE),
    ('zero_param_process_group', FEATURE),
    ('zero_params', FEATURE),
    ('zero_partial_offload', FEATURE),
    ('zero_point', KEEP),
    ('zero_pp_rank_', FEATURE),
    ('zero_pp_rank_0_mp_rank_00_model_states', FEATURE),
    ('zero_prefetch_bucket_size', FEATURE),
    ('zero_prefix', FEATURE),
    ('zero_quantized_gradients', FEATURE),
    ('zero_quantized_nontrainable_weights', FEATURE),
    ('zero_quantized_weights', FEATURE),
    ('zero_reduce_bucket_size', FEATURE),
    ('zero_reduce_scatter', FEATURE),
    ('zero_reduced_gradients', 'clear_synced_grads'),
    ('zero_round_robin_gradients', FEATURE),
    ('zero_sd', FEATURE),
    ('zero_sd_list', FEATURE),
    ('zero_shards', 'shard_parts'),
    ('zero_stage', FEATURE),
    ('zero_stage_3', FEATURE),
    ('zero_stage_string', FEATURE),
    ('zero_sub_group_size', FEATURE),
    ('zero_to_fp32', FEATURE),
    ('zero_use_cpu_optimizer', FEATURE),
    ('zero_wrapper_for_fp_tensor_constructor', FEATURE),
    ('zerooneadam', KEEP),
    ('zeros', KEEP),
    ('zeros_like', KEEP),
]

# The bare words zero / Zero are ambiguous ("set to zero" vs the feature), so
# they are renamed only in these contexts.  Applied to the raw text before
# the token pass.  _B / _E are "not inside a longer identifier".
_B = r"(?<![A-Za-z0-9_])"
_E = r"(?![A-Za-z0-9_])"
CONTEXT_RULES = [
    # module path: pkg.runtime.zero.x, from .zero import, pkg.zero.Init, a/zero/b
    ("zero-after-dot", r"(?<=\.)zero" + _E, "shard"),
    ("zero-before-dot", _B + r"zero(?=\.[A-Za-z_])", "shard"),
    ("zero-import", r"(?<=import )zero" + _E, "shard"),
    ("zero-in-path", r"(?<=/)zero(?=/)", "shard"),
    # string literal "zero" (checkpoint sub-directory / checkpoint type)
    ("zero-quoted", r"(?<=['\"])zero(?=['\"])", "shard"),
    # config field `zero: <Brand>ZeroConfig`
    ("zero-field", _B + r"zero(?=: DeepSpeedZero)", "shard"),
    # prose
    ("zero-prose-next",
     _B + r"zero(?= (?:stage|stages|stage1|stage2|stage3|checkpoint|checkpoints|config|param|params|parameters|weights|partition|shards"
     r"|sharding|utils|is enabled|Zero3|[0-3])" + _E + r")", "shard"),
    ("zero-prose-prev", r"(?<=for |ide |m \+ |sal )zero(?=\)|$| checkpoints)", "shard"),
    ("Zero-prose-next", _B + r"Zero(?= (?:[Ss]tage|stages|configuration|configurations)" + _E + r")", "Shard"),
]

# Raw-text rules, applied first.  (name, regex, replacement, flags)
TEXT_RULES = [
    ("paper-title", r"ZeRO: Memory Optimization Towards Training A Trillion Parameter Models",
     "the internal design notes", ""),
    ("link", r"(?:https?://|www\.)[^\s'\"<>)\]{}\\]+", LINK_PLACEHOLDER, ""),
    ("code-host", r"github\.com", LINK_PLACEHOLDER, "i"),
    ("issue-ref", r"\b(?:PR|pull request|pull|issues?)\s*[#/]\s*\d+", "(reference removed)", "i"),
    ("preprint", r"arxiv", "preprint", "i"),
    ("version-a", r"0\.14\.2", "0.0.0", ""),
    ("version-b", r"0\.14\.3", "0.0.1", ""),
    ("todo-author", r"TODO\s*\(\s*[\w.\- ]+\s*\)", "TODO", ""),
    ("todo-handle", r"TODO @\w+", "TODO", ""),
    ("prose-queue", r"Independent Partition Gradient", "Gradient Queue", ""),
    ("prose-sync-chunk", r"Reduce bucket size", "Sync chunk size", ""),
    ("prose-gather-chunk", r"Allgather bucket size", "Gather chunk size", ""),
    ("prose-interleave", r"Round robin gradient partitioning", "Interleaved gradient slicing", ""),
    ("vendor", r"microsoft", "Fleetrain", "i"),
]

# New tokens that are allowed to coincide with a word that already exists in
# the package.  The task fixes the new directory name runtime/shard/, and the
# package already uses the words shard / Shard -- but only in prose (comments,
# docstrings, messages).  build_map() proves that: in the original package
# these words are never a Python NAME token and never a complete quoted string
# literal, so no identifier or key of the program can merge with them.
COLLISION_ALLOWLIST = ("shard", "Shard")

# ---------------------------------------------------------------------------
# Scrub rules (package files only)
# ---------------------------------------------------------------------------

# A comment that matches is removed (the line is blanked if nothing else is on it).
_COMMENT_DROP_I = re.compile(
    r"https?://|www\.|github|gitlab|arxiv|doi\.org|stackoverflow|copyright|\bSPDX\b|licen[sc]e"
    r"|all rights reserved|warrant(?:y|ies)|applicable law|deepspeed team|microsoft|\bazure"
    r"|\bpaper\b|\bet al\b|\b(?:adapted|adopted|copied|taken|borrowed|ported) from\b"
    r"|\b(?:pr|pull request|pull|issues?|bug)\s*[#/]\s*\d+|\w#\d{2,}", re.I)
_COMMENT_DROP_S = re.compile(r"\bAML\b|\bPRs?\b")

# A line of a triple-quoted string that matches is blanked.
_STRING_DROP = re.compile(
    r"copyright|\bSPDX\b|licensed under|compliance with the License|copy of the License"
    r"|apache\.org/licenses|\"AS IS\" BASIS|WITHOUT WARRANTIES|applicable law|See the License"
    r"|limitations under the License|retain the following|deepspeed team|all rights reserved"
    r"|\b(?:adapted|adopted|copied|taken|borrowed|ported) from https?://"
    r"|^\s*(?:\(\d+\)\s*)?<?https?://[^\s<>]+>?(?:`_)?\s*$", re.I)

# ---------------------------------------------------------------------------
# Leak list
# ---------------------------------------------------------------------------

RULE5_OLD_NAMES = [
    "overlap_comm", "average_tensor", "allreduce_bucket", "allreduce_and_scatter", "allreduce_and_copy",
    "allreduce_no_retain", "reduce_bucket_size", "allgather_bucket_size", "contiguous_gradients",
    "reduction_stream", "extra_large_param", "copy_grads_in_partition", "grads_in_partition",
    "reduce_independent_p_g_buckets_and_remove_grads", "reduce_ready_partitions_and_remove_grads",
    "reduce_ipg_grads", "gradient_reduction_w_predivide", "buffered_reduce_fallback", "bit16_groups",
    "fp32_partitioned_groups", "round_robin", "independent_gradient_partition_epilogue",
    "overlapping_partition_gradients_reduce_epilogue", "clear_grad_attribute", "get_gradient_for_reduction",
    "params_already_reduced", "previous_reduced_grads", "averaged_gradients", "get_flat_partition",
    "get_partition_info", "get_data_parallel_partitions", "initialize_gradient_partition",
    "nccl_start_alignment_factor", "use_multi_rank_bucket_allreduce",
]
# plain substrings, case-insensitive
FORBIDDEN_SUBSTRINGS_CI = [
    "deepspeed", "microsoft", "zero_optimization", "overlap_comm", "ipg_", "github.com", "arxiv", "0.14.2",
    "0.14.3", "5545", "5606", "stage_1_and_2"
] + [n for n in RULE5_OLD_NAMES if n != "overlap_comm"]
# plain substrings, exact case
FORBIDDEN_SUBSTRINGS_CS = ["ZeRO"]
# (reported name, regex): "ipg" as a word part, and any ds_-prefixed name part
FORBIDDEN_PATTERNS = [
    ("ipg", re.compile(r"(?<![A-Za-z])ipg(?![A-Za-z])", re.I)),
    ("ds_", re.compile(r"(?<![A-Za-z0-9])ds_", re.I)),
]


def find_leaks(text):
    """Return the forbidden strings that are still present in `text` (fixed order, no duplicates)."""
    low = text.lower()
    found = []
    for s in FORBIDDEN_SUBSTRINGS_CI:
        if s in low and s not in found:
            found.append(s)
    for s in FORBIDDEN_SUBSTRINGS_CS:
        if s in text and s not in found:
            found.append(s)
    for name, rx in FORBIDDEN_PATTERNS:
        if rx.search(text) and name not in found:
            found.append(name)
    return found


# ---------------------------------------------------------------------------
# Token renaming
# ---------------------------------------------------------------------------

_TOKEN_RE = re.compile(r"(?<![A-Za-z0-9_])[A-Za-z_][A-Za-z0-9_]*")
_ZERO_ANY = re.compile(r"zero", re.I)
_ZERO_BRAND_ONLY = re.compile(r"ZeR[Oo]")
_BRAND_ANY = re.compile(re.escape(OLD_PKG), re.I)
_DS_PART = re.compile(r"(?<![A-Za-z0-9])(?:ds|DS)(?![A-Za-z0-9])")
_DS_CAMEL = re.compile(r"^DS(?=[A-Z][A-Za-z]|4Sci)")


def _case_like(src, lower_word):
    """Give `lower_word` the letter case style of `src` (lower / UPPER / Capitalised)."""
    if src.islower():
        return lower_word
    if src.isupper():
        return lower_word.upper()
    return lower_word.capitalize()


def _brand_like(src):
    """deepspeed -> fleetrain, DEEPSPEED -> FLEETRAIN, DeepSpeed -> Fleetrain, other spellings -> FleetRain."""
    if src == "DeepSpeed":
        return "Fleetrain"
    if src.islower():
        return NEW_PKG
    if src.isupper():
        return NEW_PKG.upper()
    return "FleetRain"


def _compile_phrases(phrases):
    table = {}
    for old, new in phrases:
        for o, n in ((old, new), (old.upper(), new.upper())):
            if o in table and table[o] != n:
                raise DisguiseError("phrase %r has two different new names" % o)
            table[o] = n
    alternation = "|".join(re.escape(p) for p in sorted(table, key=lambda p: (-len(p), p)))
    return table, re.compile(r"(?<![A-Za-z0-9])(?:%s)(?![A-Za-z0-9])" % alternation)


def _generic_rename(tok, phrase_table, phrase_re, decision=None, camel=False):
    """The rule chain that produces a new token.  `decision` is the ZERO_TOKEN_TABLE entry."""
    new = tok
    if decision == FEATURE:
        new = _ZERO_ANY.sub(lambda m: _case_like(m.group(0), "shard"), new)
    elif decision is None:
        new = _ZERO_BRAND_ONLY.sub("Shard", new)
    new = phrase_re.sub(lambda m: phrase_table[m.group(0)], new)
    new = _DS_PART.sub(lambda m: "ft" if m.group(0) == "ds" else "FT", new)
    if camel:
        new = _DS_CAMEL.sub("FT", new)
    new = _BRAND_ANY.sub(lambda m: _brand_like(m.group(0)), new)
    return new


class RenameMap(object):
    """All substitutions.  Build with build_map() or load_map()."""

    def __init__(self, tokens, phrases, context_rules, text_rules, zero_table=(), paths=(), stats=None):
        self.token_pairs = [tuple(p) for p in tokens]  # ordered (old, new)
        self.tokens = dict(self.token_pairs)
        self.phrases = [tuple(p) for p in phrases]
        self.context_rules = [tuple(r) for r in context_rules]
        self.text_rules = [tuple(r) for r in text_rules]
        self.zero_table = [tuple(r) for r in zero_table]
        self.paths = [tuple(p) for p in paths]
        self.stats = dict(stats or {})
        self._phrase_table, self._phrase_re = _compile_phrases(self.phrases)
        self._context = [(re.compile(rx, re.M), repl) for _, rx, repl in self.context_rules]
        self._text = [(re.compile(rx, re.I if "i" in fl else 0), repl) for _, rx, repl, fl in self.text_rules]
        self._cache = {}

    def rename_token(self, tok):
        """New name of one whole identifier token (returns `tok` itself if it is not renamed)."""
        new = self.tokens.get(tok)
        if new is not None:
            return new
        new = self._cache.get(tok)
        if new is None:
            new = _generic_rename(tok, self._phrase_table, self._phrase_re)
            self._cache[tok] = new
        return new

    def to_json(self):
        return {
            "format": 1,
            "package": [OLD_PKG, NEW_PKG],
            "pipeline": [
                "scrub: package files only; blanks licence/copyright/link/issue/paper/author comment lines "
                "and licence lines of docstrings, line numbers are kept",
                "text_rules: regex on the raw text, in order",
                "context_rules: the bare words zero/Zero, renamed only in these contexts, in order",
                "tokens: whole identifier tokens [A-Za-z_][A-Za-z0-9_]*, exact lookup",
                "fallback for tokens not in the table: ZeRO->Shard, phrases (at underscore boundaries, "
                "longest first, lower and UPPER form), name part ds->ft / DS->FT, "
                "deepspeed->fleetrain in any case",
            ],
            "text_rules": [{"name": n, "pattern": rx, "replacement": repl, "flags": fl}
                           for n, rx, repl, fl in self.text_rules],
            "context_rules": [{"name": n, "pattern": rx, "replacement": repl} for n, rx, repl in self.context_rules],
            "phrases": [list(p) for p in self.phrases],
            "zero_token_decisions": [list(r) for r in self.zero_table],
            "collision_allowlist": list(COLLISION_ALLOWLIST),
            "tokens": [list(p) for p in self.token_pairs],
            "paths": [list(p) for p in self.paths],
            "stats": self.stats,
        }


def load_map(path):
    with open(path, "r", encoding="utf-8") as f:
        data = json.load(f)
    if data.get("format") != 1:
        raise DisguiseError("unknown rename map format in %s" % path)
    return RenameMap(tokens=data["tokens"],
                     phrases=data["phrases"],
                     context_rules=[(r["name"], r["pattern"], r["replacement"]) for r in data["context_rules"]],
                     text_rules=[(r["name"], r["pattern"], r["replacement"], r["flags"]) for r in data["text_rules"]],
                     zero_table=data.get("zero_token_decisions", ()),
                     paths=data.get("paths", ()),
                     stats=data.get("stats"))


def _resolve(rmap):
    if isinstance(rmap, RenameMap):
        return rmap
    if isinstance(rmap, (str, bytes, os.PathLike)):
        return load_map(rmap)
    raise TypeError("expected a RenameMap (use load_map / build_map)")


_ESCAPE_LETTERS = "ntrfvab"


def _token_pass(text, rmap):

    def repl(mo):
        tok = mo.group(0)
        new = rmap.rename_token(tok)
        if new == tok and len(tok) > 1 and tok[0] in _ESCAPE_LETTERS and mo.start() > 0:
            # "\noverlap_comm" inside a string literal: the escape letter is glued to the name
            i = mo.start()
            n_backslash = 0
            while i > 0 and text[i - 1] == "\\":
                n_backslash += 1
                i -= 1
            if n_backslash % 2 == 1 and tok[1:] in rmap.tokens:
                return tok[0] + rmap.tokens[tok[1:]]
        return new

    return _TOKEN_RE.sub(repl, text)


def apply_text(text, rmap):
    """Apply every substitution to an arbitrary text (script, log, answer string)."""
    rmap = _resolve(rmap)
    for rx, repl in rmap._text:
        text = rx.sub(repl, text)
    for rx, repl in rmap._context:
        text = rx.sub(repl, text)
    return _token_pass(text, rmap)


def apply_path(relative_path, rmap):
    """New relative path of a package file, e.g. deepspeed/runtime/zero/stage_1_and_2.py."""
    rmap = _resolve(rmap)
    parts = relative_path.replace(os.sep, "/").split("/")
    out = []
    for p in parts:
        if p in ("zero", "shard"):
            out.append("shard")
        elif p in ("", ".", ".."):
            out.append(p)
        else:
            out.append(_token_pass(p, rmap))
    return "/".join(out)


# ---------------------------------------------------------------------------
# Scrub pass for package files
# ---------------------------------------------------------------------------


def _is_triple_quoted(tok_string):
    body = tok_string.lstrip("rRbBuUfF")
    return body[:3] in ('"""', "'''")


def scrub_source(text):
    """Blank provenance comments and licence lines of docstrings.  Keeps the number of lines."""
    lines = text.split("\n")
    edits = []  # (row index, col start, col end); col end None = to the end of the line
    for tok in tokenize.generate_tokens(io.StringIO(text).readline):
        if tok.type == tokenize.COMMENT:
            s = tok.string
            if _COMMENT_DROP_I.search(s) or _COMMENT_DROP_S.search(s):
                edits.append((tok.start[0] - 1, tok.start[1], None))
        elif tok.type == tokenize.STRING and _is_triple_quoted(tok.string):
            (srow, scol), (erow, ecol) = tok.start, tok.end
            prefix_len = len(tok.string) - len(tok.string.lstrip("rRbBuUfF"))
            for row in range(srow, erow + 1):
                line = lines[row - 1]
                c0 = scol + prefix_len + 3 if row == srow else 0
                c1 = ecol - 3 if row == erow else len(line)
                if c1 > c0 and _STRING_DROP.search(line[c0:c1]):
                    edits.append((row - 1, c0, c1))
    for row, c0, c1 in sorted(edits, key=lambda e: (e[0], e[1]), reverse=True):
        line = lines[row]
        tail = "" if c1 is None else line[c1:]
        lines[row] = (line[:c0] + tail).rstrip()
    return "\n".join(lines)


def disguise_source(text, rmap):
    """Disguise the text of one package .py file."""
    return apply_text(scrub_source(text), rmap)


# ---------------------------------------------------------------------------
# Building the map from the package
# ---------------------------------------------------------------------------


def list_package_files(src_dir):
    """Sorted relative paths (posix, relative to the package dir) of every shippable .py file."""
    out = []
    for dirpath, dirnames, filenames in os.walk(src_dir):
        dirnames[:] = sorted(d for d in dirnames if d != "__pycache__")
        for fn in sorted(filenames):
            if fn.endswith(".py") and fn not in SKIP_FILES:
                rel = os.path.relpath(os.path.join(dirpath, fn), src_dir)
                out.append(rel.replace(os.sep, "/"))
    return sorted(out)


def _read(path):
    with open(path, "r", encoding="utf-8", newline="") as f:
        return f.read()


def collect_tokens(src_dir, files=None):
    """{token: set of relative files} over the package .py files (and their path components)."""
    tokens = {}
    for rel in (files if files is not None else list_package_files(src_dir)):
        text = _read(os.path.join(src_dir, rel))
        for tok in set(_TOKEN_RE.findall(text)) | set(_TOKEN_RE.findall(rel.replace("/", " "))):
            tokens.setdefault(tok, set()).add(rel)
    tokens.setdefault(OLD_PKG, set())
    return tokens


def build_map(src_dir):
    """Compute the rename map from the whole package (never from a subset), and verify it."""
    src_dir = os.path.abspath(src_dir)
    if os.path.basename(src_dir) != OLD_PKG:
        raise DisguiseError("--src must be the %r package directory, got %s" % (OLD_PKG, src_dir))
    files = list_package_files(src_dir)
    token_files = collect_tokens(src_dir, files)
    original = set(token_files)

    zero_table = dict(ZERO_TOKEN_TABLE)
    if len(zero_table) != len(ZERO_TOKEN_TABLE):
        raise DisguiseError("duplicate rows in ZERO_TOKEN_TABLE")
    zero_tokens = set(t for t in original if "zero" in t.lower())
    missing = sorted(zero_tokens - set(zero_table))
    if missing:
        raise DisguiseError("tokens containing 'zero' without a decision in ZERO_TOKEN_TABLE: %s" % missing)

    whole = dict(WHOLE_TOKENS)
    phrase_table, phrase_re = _compile_phrases(PHRASES)

    pairs = []
    for tok in sorted(original):
        dec = zero_table.get(tok)
        if tok in whole:
            new = whole[tok]
        elif dec == KEEP or dec == CONTEXT:
            new = tok
        elif dec is not None and dec != FEATURE:
            new = dec  # explicit name
        else:
            new = _generic_rename(tok, phrase_table, phrase_re, decision=dec, camel=True)
        if new != tok:
            pairs.append((tok, new))

    rmap = RenameMap(tokens=pairs,
                     phrases=PHRASES,
                     context_rules=CONTEXT_RULES,
                     text_rules=TEXT_RULES,
                     zero_table=[(t, d) for t, d in ZERO_TOKEN_TABLE if t in original])
    _verify_map(rmap, token_files, src_dir, files)
    rmap.paths = [(OLD_PKG + "/" + rel, apply_path(OLD_PKG + "/" + rel, rmap)) for rel in files]
    new_paths = [n for _, n in rmap.paths]
    if len(set(new_paths)) != len(new_paths):
        raise DisguiseError("two files get the same new path")
    rmap.stats = {"package_py_files": len(files), "distinct_tokens": len(original), "tokens_renamed": len(pairs)}
    return rmap


def _verify_map(rmap, token_files, src_dir, files):
    original = set(token_files)
    problems = []
    new_of = {}
    for old, new in rmap.token_pairs:
        if not _TOKEN_RE.fullmatch(new):
            problems.append("new name %r (from %r) is not an identifier" % (new, old))
        if new in new_of:
            problems.append("not injective: %r and %r both become %r" % (new_of[new], old, new))
        new_of[new] = old
        if new in original and new not in COLLISION_ALLOWLIST:
            problems.append("new name %r (from %r) already exists in the package" % (new, old))
        if rmap.rename_token(new) != new:
            problems.append("not stable: new name %r (from %r) would be renamed again" % (new, old))
        leaks = find_leaks(new)
        if leaks:
            problems.append("new name %r (from %r) contains forbidden %s" % (new, old, leaks))
    # tokens that stay must also stay when they are looked up without the table
    for tok in sorted(original - set(rmap.tokens)):
        if "zero" in tok.lower():
            continue  # KEEP / CONTEXT decisions; none of them contains the exact-case brand
        if _generic_rename(tok, rmap._phrase_table, rmap._phrase_re) != tok:
            problems.append("token %r is kept by the table but changed by the fallback" % tok)
    for tok in sorted(original):
        if "zero" in tok.lower() and tok not in rmap.tokens and _ZERO_BRAND_ONLY.search(tok):
            problems.append("kept token %r contains the exact-case feature brand" % tok)
    # the words of COLLISION_ALLOWLIST may pre-exist only as prose
    quoted = re.compile(r"(['\"])(?:%s)\1" % "|".join(re.escape(w) for w in COLLISION_ALLOWLIST))
    for rel in files:
        text = _read(os.path.join(src_dir, rel))
        if not any(w in text for w in COLLISION_ALLOWLIST):
            continue
        for tok in tokenize.generate_tokens(io.StringIO(text).readline):
            if tok.type == tokenize.NAME and tok.string in COLLISION_ALLOWLIST:
                problems.append("%s:%d: %r already is an identifier of the package" % (rel, tok.start[0], tok.string))
        if quoted.search(text):
            problems.append("%s: an allowlisted word already is a complete string literal" % rel)
    for _, _, repl in rmap.context_rules:
        if repl not in COLLISION_ALLOWLIST:
            problems.append("context rule result %r is not in COLLISION_ALLOWLIST" % repl)
        if rmap.rename_token(repl) != repl:
            problems.append("context rule result %r would be renamed again" % repl)
    if problems:
        raise DisguiseError("rename map is not consistent:\n  " + "\n  ".join(problems[:60]))


# ---------------------------------------------------------------------------
# Writing the disguised tree
# ---------------------------------------------------------------------------


def select_files(src_dir, modules=None):
    """Relative files to ship.  `modules`: dotted module names of the ORIGINAL package, or None for all."""
    all_files = list_package_files(src_dir)
    if modules is None:
        return all_files
    chosen = set()
    known = set(all_files)
    for mod in modules:
        parts = mod.split(".")
        if parts[0] != OLD_PKG:
            raise DisguiseError("module %r is not inside the %s package" % (mod, OLD_PKG))
        sub = parts[1:]
        as_file = "/".join(sub) + ".py" if sub else None
        as_pkg = "/".join(sub + ["__init__.py"])
        if as_file in known:
            chosen.add(as_file)
        elif as_pkg in known:
            chosen.add(as_pkg)
        else:
            raise DisguiseError("module %r not found in %s" % (mod, src_dir))
        for depth in range(len(sub)):
            init = "/".join(sub[:depth] + ["__init__.py"])
            if init in known:
                chosen.add(init)
    return sorted(chosen)


def check_output_text(old_text, new_text):
    """Problems of one disguised file (empty list = fine)."""
    problems = []
    try:
        ast.parse(new_text)
    except SyntaxError as e:
        problems.append("does not parse: %s" % e)
    leaks = find_leaks(new_text)
    if leaks:
        problems.append("forbidden strings left: %s" % leaks)
    if old_text.count("\n") != new_text.count("\n"):
        problems.append("line count changed")
    return problems


def write_tree(src_dir, out_dir, modules=None, force=False):
    """Write <out_dir>/fleetrain/... and <out_dir>/rename_map.json.  Returns the RenameMap."""
    src_dir = os.path.abspath(src_dir)
    out_dir = os.path.abspath(out_dir)
    rmap = build_map(src_dir)
    shipped = select_files(src_dir, modules)
    target = os.path.join(out_dir, NEW_PKG)
    if os.path.exists(target):
        if not force:
            raise DisguiseError("%s already exists (use --force to replace it)" % target)
        shutil.rmtree(target)
    problems = []
    outputs = []
    for rel in shipped:
        old_text = _read(os.path.join(src_dir, rel))
        new_text = disguise_source(old_text, rmap)
        new_rel = apply_path(OLD_PKG + "/" + rel, rmap)
        for p in check_output_text(old_text, new_text):
            problems.append("%s: %s" % (new_rel, p))
        if find_leaks(new_rel):
            problems.append("%s: forbidden strings in the path" % new_rel)
        outputs.append((OLD_PKG + "/" + rel, new_rel, new_text))
    if problems:
        raise DisguiseError("disguised output is not clean:\n  " + "\n  ".join(problems[:60]))
    for _, new_rel, new_text in outputs:
        dest = os.path.join(out_dir, *new_rel.split("/"))
        os.makedirs(os.path.dirname(dest), exist_ok=True)
        with open(dest, "w", encoding="utf-8", newline="") as f:
            f.write(new_text)
    rmap.paths = [(old_rel, new_rel) for old_rel, new_rel, _ in outputs]
    rmap.stats["files_shipped"] = len(outputs)
    with open(os.path.join(out_dir, MAP_FILE_NAME), "w", encoding="utf-8", newline="") as f:
        json.dump(rmap.to_json(), f, indent=1, ensure_ascii=True)
        f.write("\n")
    return rmap


def upstream_notice():
    """Text of the notice that the task builder stores next to the task (not shown to the agent)."""
    return ("NOTICE\n"
            "\n"
            "The source tree in the directory \"fleetrain\" is derived from the DeepSpeed library\n"
            "(version 0.14.2), which is distributed under the Apache License, Version 2.0\n"
            "(http://www.apache.org/licenses/LICENSE-2.0).\n"
            "\n"
            "The tree was changed by an automatic renaming tool (taskgen/disguise.py): the package\n"
            "name, identifiers, file and directory names, comments, docstrings and the licence and\n"
            "copyright headers of the files were renamed, rewritten or removed, and only the Python\n"
            "source files were kept. This includes the notices of third-party code that the original\n"
            "files carried. No other change to the program logic was made. The changes were made only\n"
            "to hide the origin of the code from the system under evaluation.\n"
            "\n"
            "The copyright of the original work belongs to its authors (Microsoft Corporation, the\n"
            "DeepSpeed Team and the other contributors named in the original files). \"Fleetrain\" is\n"
            "not a real product and no claim of authorship is made.\n")


def main(argv=None):
    ap = argparse.ArgumentParser(description="Disguise the %s package as %s." % (OLD_PKG, NEW_PKG))
    ap.add_argument("--src", required=True, help="path to the %s package directory" % OLD_PKG)
    ap.add_argument("--out", required=True, help="output directory (gets %s/ and %s)" % (NEW_PKG, MAP_FILE_NAME))
    ap.add_argument("--modules",
                    help="JSON file with a list of dotted module names of the original package; "
                    "ship only these modules and the __init__.py of their parent packages")
    ap.add_argument("--force", action="store_true", help="replace an existing <out>/%s" % NEW_PKG)
    args = ap.parse_args(argv)
    modules = None
    if args.modules:
        with open(args.modules, "r", encoding="utf-8") as f:
            modules = json.load(f)
        if not isinstance(modules, list) or not all(isinstance(m, str) for m in modules):
            ap.error("--modules must be a JSON list of strings")
    try:
        rmap = write_tree(args.src, args.out, modules=modules, force=args.force)
    except DisguiseError as e:
        sys.stderr.write("disguise.py: error: %s\n" % e)
        return 1
    sys.stdout.write("wrote %d files to %s, %d tokens renamed, map: %s\n" %
                     (rmap.stats["files_shipped"], os.path.join(os.path.abspath(args.out), NEW_PKG),
                      rmap.stats["tokens_renamed"], os.path.join(os.path.abspath(args.out), MAP_FILE_NAME)))
    return 0


if __name__ == "__main__":
    sys.exit(main())
