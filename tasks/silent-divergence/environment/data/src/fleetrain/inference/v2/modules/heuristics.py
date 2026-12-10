




from ..config_v2 import RaggedInferenceEngineConfig
from ..inference_utils import NormTypeEnum

from .module_registry import ConfigBundle
from ..modules.configs import (
    FTEmbeddingsConfig,
    FTLinearConfig,
    FTMoEConfig,
    FTNormConfig,
    FTSelfAttentionConfig,
    FTUnembedConfig,
)
from ..modules.interfaces import (
    FTEmbeddingBase,
    FTEmbeddingRegistry,
    FTLinearBase,
    FTLinearRegistry,
    FTMoEBase,
    FTMoERegistry,
    FTPostNormBase,
    FTPostNormRegistry,
    FTPreNormBase,
    FTPreNormRegistry,
    FTSelfAttentionBase,
    FTSelfAttentionRegistry,
    FTUnembedBase,
    FTUnembedRegistry,
)


def instantiate_attention(attention_config: FTSelfAttentionConfig,
                          engine_config: RaggedInferenceEngineConfig) -> FTSelfAttentionBase:
    """
    Choose an appropriate attention implementation based on the given configurations. This
    method is currently a stub, but as more implementations may be developed  we can centralize
    the logic for choosing between them here.

    Arguments:
        attention_config (FTSelfAttentionConfig): Configuration for the attention module.
        engine_config (RaggedInferenceEngineConfig): Configuration for the inference engine.

    Returns:
        An attention module implementing the given configuration.
    """

    # Currently, we only have one implementation, so we just return it.
    config = ConfigBundle(name="dense_blocked_attention", config=attention_config)
    return FTSelfAttentionRegistry.instantiate_config(config)


def instantiate_embed(embed_config: FTEmbeddingsConfig, engine_config: RaggedInferenceEngineConfig) -> FTEmbeddingBase:
    """
    Choose an appropriate embedding implementation based on the given configurations. This
    method is currently a stub, but as more implementations may be developed  we can centralize
    the logic for choosing between them here.

    Arguments:
        embed_config (FTEmbeddingsConfig): Configuration for the embedding module.
        engine_config (RaggedInferenceEngineConfig): Configuration for the inference engine.

    Returns:
        An embedding module implementing the given configuration.
    """

    # Currently, we only have one implementation, so we just return it.
    config = ConfigBundle(name="ragged_embedding", config=embed_config)
    return FTEmbeddingRegistry.instantiate_config(config)


def instantiate_linear(linear_config: FTLinearConfig, engine_config: RaggedInferenceEngineConfig) -> FTLinearBase:
    """
    Choose an appropriate linear implementation based on the given configurations. This
    method is currently a stub, but as more implementations may be developed  we can centralize
    the logic for choosing between them here.

    Arguments:
        linear_config (FTLinearConfig): Configuration for the linear module.
        engine_config (RaggedInferenceEngineConfig): Configuration for the inference engine.

    Returns:
        A linear module implementing the given configuration.
    """

    quantization_mode = engine_config.quantization.quantization_mode
    if quantization_mode is None:
        config = ConfigBundle(name="blas_fp_linear", config=linear_config)
    else:
        # Currently, we only support ``quantized_wf6af16_linear`` on NVIDIA Ampere GPUs.
        if quantization_mode == "wf6af16":
            import torch
            if not torch.cuda.is_available():  #ignore-cuda
                raise ValueError("WF6AF16 quantization is only supported on CUDA")
            else:
                is_rocm_pytorch = hasattr(torch.version, 'hip') and torch.version.hip is not None
                if is_rocm_pytorch:
                    raise ValueError("WF6AF16 quantization is only supported on NVIDIA GPUs")
                elif torch.cuda.get_device_properties(0).major != 8:  #ignore-cuda
                    raise ValueError("WF6AF16 quantization is only supported on Ampere architectures")
            config = ConfigBundle(name="quantized_wf6af16_linear", config=linear_config)
        else:
            raise ValueError(f"Unsupported quantization mode: {quantization_mode}")
    return FTLinearRegistry.instantiate_config(config)


def instantiate_moe(moe_config: FTMoEConfig, engine_config: RaggedInferenceEngineConfig) -> FTMoEBase:
    """
    Choose an appropriate MoE implementation based on the given configurations. This
    method is currently a stub, but as more implementations may be developed  we can centralize
    the logic for choosing between them here.

    Arguments:
        moe_config (FTMoEConfig): Configuration for the MoE module.
        engine_config (RaggedInferenceEngineConfig): Configuration for the inference engine.

    Returns:
        A MoE module implementing the given configuration.
    """

    moe_type = "cutlass_multi_gemm_moe"

    if moe_type == "cutlass_multi_gemm_moe":
        # TODO: Get this off an engine config
        implementation_config = {
            "weight_dtype": moe_config.input_dtype,
        }

    # Currently, we only have one implementation, so we just return it.
    config = ConfigBundle(name="cutlass_multi_gemm_moe",
                          config=moe_config,
                          implementation_config=implementation_config)
    return FTMoERegistry.instantiate_config(config)


def instantiate_post_norm(norm_config: FTNormConfig, engine_config: RaggedInferenceEngineConfig) -> FTPostNormBase:
    """
    Choose an appropriate post-norm implementation based on the given configurations. This
    method is currently a stub, but as more implementations may be developed  we can centralize
    the logic for choosing between them here.

    Arguments:
        norm_config (FTNormConfig): Configuration for the post-norm module.
        engine_config (RaggedInferenceEngineConfig): Configuration for the inference engine.

    Returns:
        A post-norm module implementing the given configuration.
    """

    # Currently, we only have one implementation, so we just return it.
    config = ConfigBundle(name="cuda_post_ln", config=norm_config)
    return FTPostNormRegistry.instantiate_config(config)


def instantiate_pre_norm(norm_config: FTNormConfig, engine_config: RaggedInferenceEngineConfig) -> FTPreNormBase:
    """
    Choose an appropriate pre-norm implementation based on the given configurations. Currently,
    this will select between two CUDA implementations, one for LayerNorm and one for RMSNorm.

    Arguments:
        norm_config (FTNormConfig): Configuration for the pre-norm module.
        engine_config (RaggedInferenceEngineConfig): Configuration for the inference engine.

    Returns:
        A pre-norm module implementing the given configuration.
    """
    if NormTypeEnum(norm_config.type) == NormTypeEnum.LayerNorm:
        module_name = "cuda_pre_ln"
    elif NormTypeEnum(norm_config.type) == NormTypeEnum.RMSNorm:
        module_name = "cuda_pre_rms"

    config = ConfigBundle(name=module_name, config=norm_config)
    return FTPreNormRegistry.instantiate_config(config)


def instantiate_unembed(unembed_config: FTUnembedConfig, engine_config: RaggedInferenceEngineConfig) -> FTUnembedBase:
    """
    Choose an appropriate unembedding implementation based on the given configurations. This
    method is currently a stub, but as more implementations may be developed  we can centralize
    the logic for choosing between them here.

    Arguments:
        unembed_config (FTUnembedConfig): Configuration for the unembed module.
        engine_config (RaggedInferenceEngineConfig): Configuration for the inference engine.

    Returns:
        An unembed module implementing the given configuration.
    """

    # Currently, we only have one implementation, so we just return it.
    config = ConfigBundle(name="ragged_unembed", config=unembed_config)
    return FTUnembedRegistry.instantiate_config(config)
