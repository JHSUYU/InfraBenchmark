




from fleetrain.model_implementations.transformers.ft_transformer import FleetrainTransformerInference


class FleetrainBERTInference(FleetrainTransformerInference):
    """Initialize the Fleetrain BERT Transformer Layer.
    """

    def __init__(self,
                 config,
                 mp_group=None,
                 quantize_scales=None,
                 quantize_groups=1,
                 merge_count=1,
                 mlp_extra_grouping=False):
        super().__init__(config, mp_group, quantize_scales, quantize_groups, merge_count, mlp_extra_grouping)
