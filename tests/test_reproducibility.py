"""Tests for reproducibility utilities."""

import random

import numpy as np
import torch

from emgbench.utils.reproducibility import set_seed


class TestReproducibility:
    def test_set_seed_random(self):
        set_seed(42)
        val1 = random.random()

        set_seed(42)
        val2 = random.random()

        assert val1 == val2

    def test_set_seed_numpy(self):
        set_seed(42)
        arr1 = np.random.rand(10)

        set_seed(42)
        arr2 = np.random.rand(10)

        np.testing.assert_array_equal(arr1, arr2)

    def test_set_seed_torch(self):
        set_seed(42)
        t1 = torch.rand(10)

        set_seed(42)
        t2 = torch.rand(10)

        torch.testing.assert_close(t1, t2)

    def test_different_seeds_produce_different_values(self):
        set_seed(42)
        val1 = random.random()

        set_seed(123)
        val2 = random.random()

        assert val1 != val2
