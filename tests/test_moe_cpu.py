"""Mixture-of-experts layers: lossless, same outputs, save / load / fast, and a
model that ships its own code (no Metal needed)."""
import json
import sys
import types

import mlx.core as mx
import mlx.nn as nn
import numpy as np
import pytest

pytest.importorskip("mlx_lm")
from mlx_lm.models import nemotron_h  # noqa: E402
from mlx_lm.models.switch_layers import QuantizedSwitchLinear, SwitchGLU  # noqa: E402

from mlx_ternary_pack.fast import FastSwitchLinear  # noqa: E402
from mlx_ternary_pack import TritSwitchLinear, convert_model, load_model, planar, save_model  # noqa: E402
from mlx_ternary_pack.model_file import add_model_file  # noqa: E402
from mlx_ternary_pack.moe import pack_q2  # noqa: E402


def words(t):
    c = (t + 1).astype(np.uint32).reshape(*t.shape[:-1], -1, 16)
    return (c << (np.arange(16, dtype=np.uint32) * 2)).sum(-1).astype(np.uint32)


def ternarise(m, rng, row=False):
    *lead, w = m.weight.shape
    k, g = w * 16, m.group_size
    m.weight = mx.array(words(rng.integers(-1, 2, size=(*lead, k), dtype=np.int8)))
    s = (rng.random((*lead, 1 if row else k // g)) * 0.05 + 0.01).astype(np.float16)
    s = np.broadcast_to(s, (*lead, k // g))
    m.scales, m.biases = mx.array(s), mx.array(-s)


def switch(e, n, k, g, rng, row=False, bias=False):
    q = QuantizedSwitchLinear(k, n, e, bias=bias, group_size=g, bits=2)
    ternarise(q, rng, row)
    if bias:
        q.bias = mx.array(rng.standard_normal((e, n)).astype(np.float32))
    return q


@pytest.mark.parametrize("g", [32, 64, 128])
def test_pack_q2_matches_numpy(g):
    rng = np.random.default_rng(g)
    t = rng.integers(-1, 2, size=(6, 5 * g), dtype=np.int8)
    assert np.array_equal(np.array(pack_q2(mx.array(words(t)), 5 * g, g)), planar.pack_trits(t, g))
    w = words(t)
    w[3, 1] |= 3
    with pytest.raises(ValueError):
        pack_q2(mx.array(w), 5 * g, g)


@pytest.mark.parametrize("g,row,bias", [(64, False, False), (128, True, False), (128, False, True)])
def test_layer_exact_and_same_output(g, row, bias):
    rng = np.random.default_rng(1)
    q = switch(5, 24, 3 * g, g, rng, row, bias)
    t = TritSwitchLinear.from_quantized_switch(q, chunk=2)
    assert t.row_scale == row and t.tscales.shape == (5, 24, 1 if row else 3)
    b = t.to_quantized_switch()
    for a in ("weight", "scales", "biases"):
        assert mx.array_equal(getattr(b, a), getattr(q, a))
    # unsorted (batch, tokens, experts) and sorted (pairs) call shapes
    x = mx.array(rng.standard_normal((2, 3, 1, 1, 3 * g)).astype(np.float32))
    idx = mx.array(rng.integers(0, 5, size=(2, 3, 2)).astype(np.uint32))
    y = t(x, idx)
    assert y.shape == (2, 3, 2, 1, 24) and mx.allclose(y, q(x, idx), atol=1e-4)
    xs, i2 = x.reshape(6, 1, -1), mx.array([0, 1, 1, 3, 4, 4], dtype=mx.uint32)
    assert mx.allclose(t(xs, i2, sorted_indices=True), q(xs, i2, sorted_indices=True), atol=1e-4)


def test_not_ternary_or_not_symmetric_is_kept():
    rng = np.random.default_rng(2)
    glu = SwitchGLU(128, 256, 4)
    nn.quantize(glu, group_size=64, bits=2)
    ternarise(glu.up_proj, rng)
    ternarise(glu.down_proj, rng)
    glu.down_proj.biases = glu.down_proj.biases * 0.5
    conv = convert_model(glu, verbose=False, verify=True)  # gate_proj: plain 2-bit with code 3
    assert list(conv) == ["up_proj"] and conv["up_proj"]["mismatch"] == 0


CFG = dict(
    model_type="nemotron_h", vocab_size=128, hidden_size=128, intermediate_size=64, num_hidden_layers=4,
    max_position_embeddings=512, num_attention_heads=4, num_key_value_heads=2, attention_bias=False,
    mamba_num_heads=4, mamba_head_dim=64, mamba_proj_bias=False, ssm_state_size=16, conv_kernel=4, n_groups=2,
    mlp_bias=False, layer_norm_epsilon=1e-5, use_bias=False, use_conv_bias=True, head_dim=32, chunk_size=16,
    hybrid_override_pattern=["M", "E", "*", "E"], moe_intermediate_size=192, moe_shared_expert_intermediate_size=128,
    n_group=1, n_routed_experts=8, n_shared_experts=1, topk_group=1, num_experts_per_tok=2, norm_topk_prob=True,
    routed_scaling_factor=2.5, time_step_limit=[0.0, float("inf")], time_step_min=0.001, time_step_max=0.1,
    expand=2,
)


def build(arch, cfg, rng, g, row=False):
    model = arch.Model(arch.ModelArgs.from_dict(cfg))
    nn.quantize(model, group_size=g, bits=2)
    for _, m in model.named_modules():
        if isinstance(m, (nn.QuantizedLinear, nn.QuantizedEmbedding, QuantizedSwitchLinear)):
            ternarise(m, rng, row and isinstance(m, QuantizedSwitchLinear))
    mx.eval(model.parameters())
    return model


def test_nemotron_h_roundtrip(tmp_path):
    model = build(nemotron_h, CFG, np.random.default_rng(3), 64)
    toks = mx.array([[1, 5, 9, 42, 7]])
    ref = model(toks)
    src = tmp_path / "src"
    src.mkdir()
    (src / "config.json").write_text(json.dumps(dict(CFG, quantization={"group_size": 64, "bits": 2})))
    conv = convert_model(model, verbose=False, verify=True)
    assert sum(v.get("kind") == "switch" for v in conv.values()) == 4
    assert all(v["mismatch"] == 0 for v in conv.values())
    assert mx.allclose(ref, model(toks), atol=1e-3)
    dst = save_model(model, src, tmp_path / "out", conv, group_size=64)
    m2, _ = load_model(dst)
    assert any(isinstance(m, TritSwitchLinear) for _, m in m2.named_modules())
    assert mx.allclose(ref, m2(toks), atol=1e-3)
    m3, _ = load_model(dst, mode="fast")
    assert not any(isinstance(m, TritSwitchLinear) for _, m in m3.named_modules())
    assert any(isinstance(m, FastSwitchLinear) for _, m in m3.named_modules())
    assert mx.allclose(ref, m3(toks), atol=1e-3)
    stock, _ = load_model(dst, mode="stock")
    assert mx.array_equal(ref, stock(toks))
    # plain mlx-lm with the shipped file
    from mlx_lm import utils

    add_model_file(dst)
    m4, _ = utils.load_model(dst, trust_remote_code=True)
    assert mx.allclose(ref, m4(toks), atol=1e-3)


OWN = '''"""A model file as shipped by a third party (an architecture mlx-lm does not have)."""
from dataclasses import dataclass

import mlx.core as mx
import mlx.nn as nn
from mlx_lm.models.base import BaseModelArgs
from mlx_lm.models.switch_layers import SwitchGLU


@dataclass
class ModelArgs(BaseModelArgs):
    model_type: str = "own_arch"
    dims: int = 256
    vocab: int = 64


class Model(nn.Module):
    def __init__(self, args):
        super().__init__()
        self.embed = nn.Embedding(args.vocab, args.dims)
        self.experts = SwitchGLU(args.dims, 256, 6)
        self.lm_head = nn.Linear(args.dims, args.vocab, bias=False)

    def __call__(self, ids, cache=None):
        x = self.embed(ids)
        idx = mx.broadcast_to(mx.array([4, 1], dtype=mx.uint32), (*ids.shape, 2))
        return self.lm_head(x + self.experts(x, idx).sum(-2))
'''


def test_source_with_its_own_model_file(tmp_path):
    from mlx_lm import utils

    src = tmp_path / "src"
    src.mkdir()
    (src / "own.py").write_text(OWN)
    mod = types.ModuleType("own_arch_test")
    sys.modules["own_arch_test"] = mod
    exec(OWN, mod.__dict__)
    cfg = dict(model_type="own_arch", dims=256, vocab=64, model_file="own.py")
    model = build(mod, cfg, np.random.default_rng(5), 128, row=True)
    toks = mx.array([[1, 5, 9]])
    ref = model(toks)
    (src / "config.json").write_text(json.dumps(dict(cfg, quantization={"group_size": 128, "bits": 2})))
    conv = convert_model(model, verbose=False, verify=True)
    assert all(v["mismatch"] == 0 for v in conv.values()) and model.experts.up_proj.row_scale
    dst = save_model(model, src, tmp_path / "out", conv)
    add_model_file(dst)
    c = json.loads((dst / "config.json").read_text())
    assert c["trit"]["base_model_file"] == "own.py" and c["model_file"] == "mlx_ternary_pack_model.py"
    with pytest.raises(ValueError):
        load_model(dst)  # third-party code never runs without consent
    m2, _ = load_model(dst, trust_remote_code=True)
    assert mx.allclose(ref, m2(toks), atol=1e-3)
    m2, _ = load_model(dst, mode="fast", trust_remote_code=True)
    assert m2.experts.up_proj.scales.shape[-1] == 1  # one scale per row, also when unpacked
    assert mx.allclose(ref, m2(toks), atol=1e-3)
    (dst / "own.py").unlink()  # the shipped file carries the source's code itself
    m3, _ = utils.load_model(dst, trust_remote_code=True)
    assert mx.allclose(ref, m3(toks), atol=1e-3)
