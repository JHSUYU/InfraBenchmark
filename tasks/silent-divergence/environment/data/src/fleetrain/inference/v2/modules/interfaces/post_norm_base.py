




from abc import abstractmethod
from typing import Any, Dict, Optional, Tuple, Type

import torch

from fleetrain.runtime.config_utils import FleetrainConfigModel
from ..ft_module import FTModuleBase
from ..configs.norm_config import FTNormConfig
from ..module_registry import FTModuleRegistryBase
from ...inference_parameter import InferenceParameter


class FTPostNormBase(FTModuleBase):
    """
    Base MixIn for all Post-Normalization modules. The interface represented by this
    module is:

    residual, hidden_out = norm(residual + hidden_in)

    If residual and hidden_out are the same data type, then they may alias each other.
    Furthermore, residual should be updated in-place.
    """

    @staticmethod
    def config_class() -> Type[FleetrainConfigModel]:
        return FTNormConfig

    def __init__(self, config: FTNormConfig, implementation_config: Dict[str, Any]) -> None:
        super().__init__(config, implementation_config)

    @abstractmethod
    def transform_param(self, param: torch.Tensor) -> InferenceParameter:
        """
        Transform a gamma/beta parameter. It is assumed that both transformations are
        the same.

        Parameters:
            param (torch.Tensor): Gamma or beta parameter.
        """
        ...

    def forward(self,
                residual: torch.Tensor,
                hidden_states: torch.Tensor,
                gamma: torch.Tensor,
                beta: Optional[torch.Tensor] = None) -> Tuple[torch.Tensor, torch.Tensor]:
        """
        Parameters:
            residual (torch.Tensor): Residual tensor.
            hidden_states (torch.Tensor): Hidden states tensor.

        Returns:
            (torch.Tensor, torch.Tensor): Tuple of residual and hidden states.
                Hidden states may alias with residual.
        """
        raise NotImplementedError()


class FTPostNormRegistry(FTModuleRegistryBase):
    registry: Dict = {}

    @staticmethod
    def associated_class() -> Type[FTModuleBase]:
        return FTPostNormBase
