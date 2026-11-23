"""Tests for zero-copy bit-identical in-place row permutation in kilosort.utils."""
import numpy as np
import torch

from kilosort.utils import permute_rows_inplace


def test_permute_rows_inplace_torch_and_numpy():
    rng = np.random.default_rng(123)
    for shape in [(0, 4, 3), (1, 4, 3), (7, 5, 6), (500, 10, 6)]:
        x = rng.standard_normal(shape).astype(np.float32)
        perm = rng.permutation(shape[0])
        # Torch prefix view (matches tF[:k] in template_matching.extract)
        buf = torch.empty((shape[0] + 5,) + shape[1:], dtype=torch.float32)
        if shape[0] > 0:
            buf[:shape[0]] = torch.from_numpy(x)
        view = buf[:shape[0]]
        expected = x[perm].copy()
        out = permute_rows_inplace(view, perm)
        assert out.data_ptr() == view.data_ptr()
        assert np.array_equal(out.numpy(), expected)

        # NumPy array directly
        x_np = x.copy()
        out_np = permute_rows_inplace(x_np, perm)
        assert out_np is x_np
        assert np.array_equal(out_np, expected)
