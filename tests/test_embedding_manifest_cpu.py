"""Packed embedding (tied head), bit-exact verify in convert_model, and the manifest."""
import json

import mlx.core as mx
import mlx.nn as nn
import numpy as np
import pytest

pytest.importorskip("mlx_lm")
from mlx_lm import utils as lm_utils  # noqa: E402
from mlx_lm.models import llama  # noqa: E402

from mlx_ternary_pack.fast import FastEmbedding  # noqa: E402
from mlx_ternary_pack import convert_model, load_model, save_model  # noqa: E402
from mlx_ternary_pack.layers import TritEmbedding  # noqa: E402
from mlx_ternary_pack.manifest import verify_manifest, write_manifest  # noqa: E402
from mlx_ternary_pack.model_file import add_model_file  # noqa: E402

from test_model_cpu import CFG, ternarise  # noqa: E402

TCFG = dict(CFG, tie_word_embeddings=True)


def _build(tmp_path):
    rng = np.random.default_rng(5)
    model = llama.Model(llama.ModelArgs.from_dict(TCFG))
    nn.quantize(model, group_size=128, bits=2)
    for _, m in model.named_modules():
        if isinstance(m, (nn.QuantizedLinear, nn.QuantizedEmbedding)):
            ternarise(m, rng)
    mx.eval(model.parameters())
    toks = mx.array([[1, 5, 9, 42, 7]])
    ref = model(toks)
    src = tmp_path / "src"
    src.mkdir()
    (src / "config.json").write_text(json.dumps(dict(TCFG, quantization={"group_size": 128, "bits": 2})))
    conv = convert_model(model, verbose=False, verify=True)
    return model, conv, src, toks, ref


def test_embedding_packed_and_exact(tmp_path):
    model, conv, src, toks, ref = _build(tmp_path)
    assert conv["model.embed_tokens"]["kind"] == "embedding"
    assert all(v["mismatch"] == 0 for v in conv.values())
    assert isinstance(model.model.embed_tokens, TritEmbedding)
    assert mx.allclose(ref, model(toks), atol=1e-3)

    dst = save_model(model, src, tmp_path / "t5", conv)
    cfg = json.loads((dst / "config.json").read_text())
    assert "mismatch" not in json.dumps(cfg["trit"])
    for mode in ("small", "fast", "stock"):
        m2, _ = load_model(dst, mode=mode)
        want = {"small": TritEmbedding, "fast": FastEmbedding, "stock": nn.QuantizedEmbedding}[mode]
        assert isinstance(m2.model.embed_tokens, want)
        assert mx.allclose(ref, m2(toks), atol=1e-3)
    add_model_file(dst)
    m3, _ = lm_utils.load_model(dst, trust_remote_code=True)
    assert type(m3.model.embed_tokens).__name__ == "TritEmbedding"
    assert mx.allclose(ref, m3(toks), atol=1e-3)


def test_verify_catches_a_flipped_code(tmp_path):
    rng = np.random.default_rng(6)
    ql = nn.QuantizedLinear(256, 32, bias=False, group_size=128, bits=2)
    ternarise(ql, rng)
    from mlx_ternary_pack.model import _verify
    from mlx_ternary_pack.layers import TritLinear

    t = TritLinear.from_quantized_linear(ql)
    assert _verify(ql, t, "linear") == 0
    t.tscales = t.tscales * 2
    assert _verify(ql, t, "linear") > 0


def test_manifest_roundtrip_and_tamper(tmp_path):
    model, conv, src, toks, ref = _build(tmp_path)
    dst = save_model(model, src, tmp_path / "t5", conv)
    write_manifest(dst, check={"bit_exact": {"mismatching_elements": 0}})
    ok, probs = verify_manifest(dst)
    assert ok, probs
    (dst / "README.md").write_text("cards may change\n")
    assert verify_manifest(dst)[0]
    w = dict(mx.load(str(dst / "model.safetensors")))
    k = next(k for k in w if k.endswith(".tscales"))
    w[k] = w[k] * 1.5
    mx.save_safetensors(str(dst / "model.safetensors"), w)
    ok, probs = verify_manifest(dst)
    assert not ok and any(k in p for p in probs)
