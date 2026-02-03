"""Model registry for plug-and-play architectures."""

from typing import Dict, Type

import torch.nn as nn

MODEL_REGISTRY: Dict[str, Type[nn.Module]] = {}


def register_model(name: str):
    """Decorator to register models in the registry.

    Usage:
        @register_model("tds_conv")
        class TDSConvEncoder(nn.Module):
            ...
    """

    def decorator(cls: Type[nn.Module]) -> Type[nn.Module]:
        if name in MODEL_REGISTRY:
            raise ValueError(f"Model '{name}' already registered")
        MODEL_REGISTRY[name] = cls
        return cls

    return decorator


def get_model(name: str, **kwargs) -> nn.Module:
    """Instantiate a model from the registry.

    Args:
        name: Registered model name
        **kwargs: Arguments passed to model constructor

    Returns:
        Instantiated model

    Raises:
        ValueError: If model name not found in registry
    """
    if name not in MODEL_REGISTRY:
        available = list(MODEL_REGISTRY.keys())
        raise ValueError(f"Unknown model: '{name}'. Available: {available}")
    return MODEL_REGISTRY[name](**kwargs)


def list_models() -> list[str]:
    """Return list of registered model names."""
    return list(MODEL_REGISTRY.keys())
