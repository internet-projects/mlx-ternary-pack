"""End to end on a tiny random mlx-lm model: ternary 2-bit layers ->
convert_model -> save -> load -> same logits."""
import json

import mlx.core as mx
import mlx.nn as nn
import numpy as np
import pytest

pytest.importorskip("mlx_lm")
from mlx_lm.models import llama  # noqa: E402

from mlx_ternary_pack.fast import FastLinear  # noqa: E402
from mlx_ternary_pack import TritLinear, convert_model, load_model, save_model  # noqa: E402

CFG = dict(
    model_type="llama",
    hidden_size=256,
    num_hidden_layers=2,
    intermediate_size=512,
    num_attention_heads=4,
    num_key_value_heads=2,
    rms_norm_eps=1e-5,
    vocab_size=300,
    tie_word_embeddings=False,
)


def ternarise(ql, rng):
    n = ql.weight.shape[0]
    k = ql.weight.shape[1] * 16
    g = ql.group_size
    t = rng.integers(-1, 2, size=(n, k))
    s = (rng.random((n, k // g)) * 0.05 + 0.01).astype(np.float16)
    codes = (t + 1).astype(np.uint32).reshape(n, k // 16, 16)
    packed = (codes << (np.arange(16, dtype=np.uint32) * 2)).sum(2).astype(np.uint32)
    ql.weight = mx.array(packed)
    ql.scales = mx.array(s)
    ql.biases = mx.array(-s)


def test_convert_save_load(tmp_path):
    rng = np.random.default_rng(0)
    model = llama.Model(llama.ModelArgs.from_dict(CFG))
    # layers 2-bit ternary, head 8-bit (like a real ternary build)
    nn.quantize(
        model,
        class_predicate=lambda p, m: (
            {"group_size": 64, "bits": 8} if p == "lm_head" else
            ({"group_size": 128, "bits": 2} if isinstance(m, nn.Linear) else False)
        ),
    )
    for p, m in model.named_modules():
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
    assert len(conv) == 2 * 7  # q,k,v,o,gate,up,down per layer
    out1 = model(toks)
    assert mx.allclose(ref, out1, atol=1e-3)

    dst = save_model(model, src, tmp_path / "t5", conv, group_size=128)
    cfg2 = json.loads((dst / "config.json").read_text())
    assert cfg2["trit"]["format"] == "t5" and len(cfg2["trit"]["layers"]) == 14

    m2, _ = load_model(dst)
    assert isinstance(m2.model.layers[0].mlp.down_proj, TritLinear)
    assert isinstance(m2.lm_head, nn.QuantizedLinear) and m2.lm_head.bits == 8
    out2 = m2(toks)
    assert mx.allclose(ref, out2, atol=1e-3)

    stock, _ = load_model(dst, mode="stock")
    assert isinstance(stock.model.layers[0].mlp.down_proj, nn.QuantizedLinear)
    assert mx.array_equal(ref, stock(toks))
    m3, _ = load_model(dst, mode="fast")
    assert isinstance(m3.model.layers[0].mlp.down_proj, FastLinear)
    out3 = m3(toks)
    assert mx.allclose(ref, out3, atol=1e-3)


def test_to_quantized_linear_exact():
    rng = np.random.default_rng(3)
    ql = nn.QuantizedLinear(256, 64, bias=False, group_size=128, bits=2)
    ternarise(ql, rng)
    tl = TritLinear.from_quantized_linear(ql)
    back = tl.to_quantized_linear()
    assert np.array_equal(np.array(back.weight), np.array(ql.weight))
    assert np.array_equal(np.array(back.biases), np.array(ql.biases))


def test_hadamard_layer_lossless():
    from mlx_lm.models.prism_hadamard_qwen35 import HadamardQuantizedLinear

    from mlx_ternary_pack.hadamard import HadamardTritLinear, from_hadamard_linear

    rng = np.random.default_rng(4)
    for block in (0, 512):
        h = HadamardQuantizedLinear(1024, 96, block)
        h.unfreeze()
        ternarise(h, rng)
        if block:
            h.signs = mx.array(rng.choice([-1.0, 1.0], size=1024).astype(np.float32))
        x = mx.array(rng.standard_normal((3, 1024)).astype(np.float16))
        ref = h(x)
        t = from_hadamard_linear(h)
        assert isinstance(t, HadamardTritLinear)
        out = t(x)
        assert mx.allclose(ref.astype(mx.float32), out.astype(mx.float32), atol=2e-2, rtol=2e-3)


def test_layouts_roundtrip(tmp_path):
    """Both layouts save/load and give the same logits; config records the layout."""
    import mlx_ternary_pack.layers as L

    rng = np.random.default_rng(9)
    outs = {}
    for lay in ("t5", "p5"):
        old = L.DEFAULT_LAYOUT
        L.DEFAULT_LAYOUT = lay
        try:
            model = llama.Model(llama.ModelArgs.from_dict(CFG))
            nn.quantize(model, group_size=128, bits=2, class_predicate=lambda p, m: isinstance(m, nn.Linear) and p != "lm_head")
            for p, m in model.named_modules():
                if isinstance(m, nn.QuantizedLinear) and m.bits == 2:
                    ternarise(m, np.random.default_rng(1))
            mx.eval(model.parameters())
            toks = mx.array([[1, 5, 9, 42, 7]])
            ref = model(toks)
            src = tmp_path / f"src{lay}"
            src.mkdir()
            (src / "config.json").write_text(json.dumps(dict(CFG, quantization={"group_size": 128, "bits": 2})))
            conv = convert_model(model, verbose=False)
            dst = save_model(model, src, tmp_path / f"out{lay}", conv)
        finally:
            L.DEFAULT_LAYOUT = old
        cfg = json.loads((dst / "config.json").read_text())
        assert cfg["trit"]["layout"] == lay
        m2, _ = load_model(dst)
        assert m2.model.layers[0].mlp.down_proj.layout == lay
        outs[lay] = m2(toks)
        assert mx.allclose(ref, outs[lay], atol=1e-3)


def test_fused_model_same_logits_and_cache(tmp_path):
    from mlx_lm.models.cache import make_prompt_cache

    from mlx_ternary_pack import fuse_siblings, to_fast

    rng = np.random.default_rng(3)
    model = llama.Model(llama.ModelArgs.from_dict(CFG))
    nn.quantize(model, class_predicate=lambda p, m: isinstance(m, nn.Linear) and p != "lm_head" and {"group_size": 128, "bits": 2})
    for p, m in model.named_modules():
        if isinstance(m, nn.QuantizedLinear) and m.bits == 2:
            ternarise(m, rng)
    mx.eval(model.parameters())
    toks = mx.array([[1, 5, 9, 42, 7]])

    def decode(mdl):
        c = make_prompt_cache(mdl)
        out = [mdl(toks, cache=c)[:, -1]]
        t = mx.argmax(out[-1], -1)[:, None]
        for _ in range(4):
            out.append(mdl(t, cache=c)[:, -1])
            t = mx.argmax(out[-1], -1)[:, None]
        return mx.concatenate(out)

    ref = decode(model)
    convert_model(model, verbose=False)
    assert fuse_siblings(model) == 2 * 2  # qkv + gate/up per layer
    assert mx.allclose(decode(model), ref, atol=1e-3).item()
    to_fast(model)  # fused cores become fused 2-bit
    assert isinstance(model.model.layers[0].mlp.gate_proj.core.lin, FastLinear)
    assert mx.allclose(decode(model), ref, atol=1e-3).item()
