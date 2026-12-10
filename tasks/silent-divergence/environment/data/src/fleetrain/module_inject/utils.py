




from fleetrain.utils import log_dist


# helper function to map between FT policies and FT containers
def policy_to_ft_container(**kwargs):
    from .containers import HFGPT2LayerPolicy, FT_GPT2Container
    from .containers import HFBertLayerPolicy, FT_BERTContainer
    from .containers import BLOOMLayerPolicy, FT_BloomContainer
    from .containers import HFGPTJLayerPolicy, FT_GPTJContainer
    from .containers import HFGPTNEOLayerPolicy, FT_GPTNEOContainer
    from .containers import GPTNEOXLayerPolicy, FT_GPTNEOXContainer
    from .containers import HFOPTLayerPolicy, FT_OPTContainer
    from .containers import MegatronLayerPolicy, FT_MegatronGPTContainer
    from .containers import HFDistilBertLayerPolicy, FT_DistilBERTContainer
    from .containers import LLAMALayerPolicy, FT_LLAMAContainer
    from .containers import LLAMA2LayerPolicy, FT_LLAMA2Container
    from .containers import InternLMLayerPolicy, FT_InternLMContainer

    policy_to_container = {
        HFGPT2LayerPolicy: FT_GPT2Container,
        HFBertLayerPolicy: FT_BERTContainer,
        BLOOMLayerPolicy: FT_BloomContainer,
        HFGPTJLayerPolicy: FT_GPTJContainer,
        HFGPTNEOLayerPolicy: FT_GPTNEOContainer,
        GPTNEOXLayerPolicy: FT_GPTNEOXContainer,
        HFOPTLayerPolicy: FT_OPTContainer,
        MegatronLayerPolicy: FT_MegatronGPTContainer,
        HFDistilBertLayerPolicy: FT_DistilBERTContainer,
        LLAMALayerPolicy: FT_LLAMAContainer,
        LLAMA2LayerPolicy: FT_LLAMA2Container,
        InternLMLayerPolicy: FT_InternLMContainer
    }

    container = None
    policy = kwargs['policy']
    assert policy is not None, "Policy cannot be None"
    policy_type = type(policy)

    if policy_type not in policy_to_container:
        log_dist(f"Policy type {policy_type} not supported", [0])
    else:
        container = policy_to_container[policy_type](**kwargs)

    return container
