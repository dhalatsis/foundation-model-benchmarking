"""Tests for model registry."""

import pytest
import torch.nn as nn

from emgbench.models.registry import (
    MODEL_REGISTRY,
    get_model,
    list_models,
    register_model,
)


class TestModelRegistry:
    def setup_method(self):
        # Clear registry before each test
        MODEL_REGISTRY.clear()

    def test_register_model(self):
        @register_model("test_model")
        class TestModel(nn.Module):
            def __init__(self):
                super().__init__()

        assert "test_model" in MODEL_REGISTRY
        assert MODEL_REGISTRY["test_model"] == TestModel

    def test_register_duplicate_raises(self):
        @register_model("duplicate")
        class Model1(nn.Module):
            pass

        with pytest.raises(ValueError, match="already registered"):

            @register_model("duplicate")
            class Model2(nn.Module):
                pass

    def test_get_model(self):
        @register_model("get_test")
        class GetTestModel(nn.Module):
            def __init__(self, hidden_dim=64):
                super().__init__()
                self.hidden_dim = hidden_dim

        model = get_model("get_test", hidden_dim=128)
        assert isinstance(model, GetTestModel)
        assert model.hidden_dim == 128

    def test_get_unknown_model_raises(self):
        with pytest.raises(ValueError, match="Unknown model"):
            get_model("nonexistent")

    def test_list_models(self):
        @register_model("model_a")
        class ModelA(nn.Module):
            pass

        @register_model("model_b")
        class ModelB(nn.Module):
            pass

        models = list_models()
        assert "model_a" in models
        assert "model_b" in models
