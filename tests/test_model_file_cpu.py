"""A 1.75-bit directory with the shipped model file loads in plain mlx-lm
(trust_remote_code) and gives the same logits as the kit loader."""
import json
import os
import sys

import mlx.core as mx
import mlx.nn as nn
import numpy as np
import pytest

pytest.importorskip("mlx_lm")
from mlx_lm import utils as lm_utils  # noqa: E402
from mlx_lm.models import llama  # noqa: E402

from mlx_ternary_pack import convert_model, load_model, save_model  # noqa: E402
from mlx_ternary_pack.model_file import FILE_NAME, add_model_file  # noqa: E402

from test_model_cpu import CFG, ternarise  # noqa: E402


def _build(tmp_path):
    rng = np.random.default_rng(0)
    model = llama.Model(llama.ModelArgs.from_dict(CFG))
    nn.quantize(
        model,
        class_predicate=lambda p, m: (
            {"group_size": 64, "bits": 8} if p == "lm_head" else
            ({"group_size": 128, "bits": 2} if isinstance(m, nn.Linear) else False)
        ),
    )
    for _, m in model.named_modules():
        if isinstance(m, nn.QuantizedLinear) and m.bits == 2:
            ternarise(m, rng)
    mx.eval(model.parameters())
    toks = mx.array([[1, 5, 9, 42, 7]])
    ref = model(toks)
    src = tmp_path / "src"
    src.mkdir()
    cfg = dict(CFG, quantization={"group_size": 128, "bits": 2, "lm_head": {"group_size": 64, "bits": 8}})
    (src / "config.json").write_text(json.dumps(cfg))
    conv = convert_model(model, verbose=False)
    dst = save_model(model, src, tmp_path / "t5", conv, group_size=128)
    return dst, toks, ref


def test_plain_mlx_lm_loads_model_file(tmp_path, monkeypatch):
    dst, toks, ref = _build(tmp_path)
    f = add_model_file(dst)
    assert f.name == FILE_NAME
    cfg = json.loads((dst / "config.json").read_text())
    assert cfg["model_file"] == FILE_NAME
    src = f.read_text()
    assert "mlx_ternary_pack" in src and "def _runtime" in src

    with pytest.raises(ValueError):
        lm_utils.load_model(dst)  # needs trust_remote_code

    m, _ = lm_utils.load_model(dst, trust_remote_code=True)
    down = m.model.layers[0].mlp.down_proj
    assert type(down).__name__ == "TritLinear"
    assert type(down).__module__.startswith("_mlx_ternary_pack_")
    assert mx.allclose(ref, m(toks), atol=1e-3)

    monkeypatch.setenv("MLX_TERNARY_MODE", "fast")
    m2, _ = lm_utils.load_model(dst, trust_remote_code=True)
    assert type(m2.model.layers[0].mlp.down_proj).__name__ == "FastLinear"
    assert mx.allclose(ref, m2(toks), atol=1e-3)
    monkeypatch.setenv("MLX_TERNARY_MODE", "stock")
    m2, _ = lm_utils.load_model(dst, trust_remote_code=True)
    assert isinstance(m2.model.layers[0].mlp.down_proj, nn.QuantizedLinear)
    assert mx.array_equal(ref, m2(toks))
    monkeypatch.delenv("MLX_TERNARY_MODE")

    # installed kit ignores the model file
    m3, _ = load_model(dst)
    assert type(m3.model.layers[0].mlp.down_proj).__module__ == "mlx_ternary_pack.layers"
    assert mx.allclose(ref, m3(toks), atol=1e-3)
