"""Fast-mode loading keeps one form of the weights in memory, and the command
line passes the modes on."""
import gc
import json
import weakref

import mlx.core as mx
import mlx.nn as nn
import numpy as np
import pytest

from mlx_ternary_pack import cli, to_fast
from mlx_ternary_pack.fast import FastLinear, rows_for
from mlx_ternary_pack.layers import TritLinear


def layer(n=64, k=256, bias=False):
    rng = np.random.default_rng(0)
    return TritLinear.from_trits(rng.integers(-1, 2, size=(n, k)), mx.array(rng.random((n, 2)).astype(np.float16)),
                                 bias=mx.ones((n,), mx.float16) if bias else None)


@pytest.mark.parametrize("bias", [False, True])
@pytest.mark.parametrize("dtype", [mx.float32, mx.float16])
def test_fast_layer(bias, dtype):
    p = layer(bias=bias)
    f = p.to_fast()
    x = mx.random.normal((2, 3, 256)).astype(dtype)
    y = f(x)
    assert isinstance(f, FastLinear) and y.shape == (2, 3, 64) and y.dtype == dtype
    assert mx.allclose(y, p(x), atol=1e-2 if dtype == mx.float16 else 1e-4)
    assert f.weight.nbytes + f.scales.nbytes == 64 * 256 * 2.125 / 8


def test_layers_with_offsets_stay_stock():
    rng = np.random.default_rng(1)
    s = mx.array(rng.random((8, 1)).astype(np.float16))
    p = TritLinear.from_trits(rng.integers(-1, 2, size=(8, 128)), s, biases=-0.5 * s)
    assert isinstance(p.to_fast(), nn.QuantizedLinear)


def test_to_fast_releases_each_packed_layer(monkeypatch):
    m = nn.Module()
    m.layers = [layer() for _ in range(4)]
    refs = [weakref.ref(x) for x in m.layers]
    alive = []
    real = TritLinear.to_fast
    monkeypatch.setattr(TritLinear, "to_fast", lambda self: (alive.append(sum(r() is not None for r in refs)), real(self))[1])
    assert to_fast(m) == 4
    gc.collect()
    assert alive == [4, 3, 2, 1] and all(r() is None for r in refs)


def test_model_file_lets_go_of_the_packed_arrays(tmp_path, monkeypatch):
    """mlx-lm keeps the loaded tensors in a dict while our model unpacks them."""
    from mlx_lm import utils
    from test_model_file_cpu import _build

    from mlx_ternary_pack.model_file import add_model_file

    dst, _, _ = _build(tmp_path)
    add_model_file(dst)
    seen = []
    real = nn.Module.load_weights

    def spy(self, weights, strict=True):
        seen.append(weights)
        return real(self, weights, strict)

    monkeypatch.setattr(nn.Module, "load_weights", spy)
    for mode, left in (("small", True), ("fast", False)):
        monkeypatch.setenv("MLX_TERNARY_MODE", mode)
        m, _ = utils.load_model(dst, trust_remote_code=True)
        assert bool(seen[-1]) == left and m._loaded is None


@pytest.mark.parametrize("xb,ib,m", [((1, 3, 1), (1, 3, 2), 3), ((1, 3, 2), (1, 3, 2), 6), ((1, 1, 1), (1, 1, 4), 1),
                                     ((7,), (7,), 7), ((1, 1, 2), (1, 3, 2), 6), ((1,), (2, 3), 1)])
def test_rows_for(xb, ib, m):
    x = mx.arange(int(np.prod(xb)) * 4).reshape(*xb, 1, 4)
    batch = mx.broadcast_shapes(xb, ib)
    y = rows_for(x, batch)
    want = mx.broadcast_to(x, (*batch, 1, 4)).reshape(-1, 4)
    assert y.shape == (m, 4)
    assert mx.array_equal(mx.repeat(y, want.shape[0] // m, axis=0), want)


@pytest.mark.parametrize("mode,given,want", [("small", [], "512"), ("small", ["--prefill-step-size", "64"], "64"), ("fast", [], None)])
def test_cli_prompt_step(monkeypatch, mode, given, want):
    import importlib
    import sys

    g = importlib.import_module("mlx_lm.generate")
    got = {}
    monkeypatch.setattr(g, "main", lambda: got.update(argv=list(sys.argv)))
    monkeypatch.setattr(sys, "argv", ["x"])
    monkeypatch.setattr("mlx_ternary_pack.model.patch_mlx_lm", lambda: None)
    monkeypatch.setenv("MLX_TERNARY_MODE", "small")
    cli.main(["generate", "--model", "m", "--mode", mode, *given])
    a = got["argv"]
    assert a.count("--prefill-step-size") == (want is not None)
    assert want is None or a[a.index("--prefill-step-size") + 1] == want
    with pytest.raises(SystemExit):
        cli.main(["generate", "--mode", "quick"])
