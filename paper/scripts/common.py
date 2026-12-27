"""Shared by the scripts: memory limits, loading, the three modes. Needs mlx-ternary-pack 0.2.0 on PYTHONPATH (see run_all.sh)."""
import mlx.core as mx
mx.set_cache_limit(2 << 30); mx.set_memory_limit(40 << 30)
from mlx.utils import tree_flatten


def source(path):
    from mlx_lm import load
    model, tok = load(path, trust_remote_code=True)
    mx.eval(model.parameters())
    return model, tok


def cast_scales(model, dtype):
    """Cast FP16 scales and biases once. FP32 keeps every value; BF16 rounds them."""
    n = 0
    for _, m in model.named_modules():
        s = m.get("scales") if hasattr(m, "get") else None
        if s is not None and s.dtype == mx.float16:
            m.scales = s.astype(dtype)
            if m.get("biases") is not None: m.biases = m.biases.astype(dtype)
            n += 1
    mx.eval(model.parameters())
    return n


def pack(model):
    """Source -> packed layers in memory; every layer compared with its source."""
    from mlx_ternary_pack import convert_model
    conv = convert_model(model, verify=True)
    bad = sum(v["mismatch"] for v in conv.values())
    assert conv and bad == 0, f"{bad} mismatches in {len(conv)} layers"
    mx.eval(model.parameters()); mx.clear_cache()
    return len(conv)


def fast(model):
    from mlx_ternary_pack import to_fast
    n = to_fast(model); mx.eval(model.parameters()); mx.clear_cache()
    return n


def weight_gb(model):
    return round(sum(v.nbytes for _, v in tree_flatten(model.parameters())) / 1e9, 2)
