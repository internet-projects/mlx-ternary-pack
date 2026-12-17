"""With the kit, mlx-vlm must ignore the text-only model file our repos ship."""
import pytest


def test_vlm_ignores_model_file(tmp_path):
    vlm_utils = pytest.importorskip("mlx_vlm.utils")
    from mlx_ternary_pack import patch_mlx_vlm

    (tmp_path / "mlx_ternary_pack_model.py").write_text("raise RuntimeError('must not run')\n")
    cfg = {"model_type": "qwen3_5", "model_file": "mlx_ternary_pack_model.py", "trit": {"layers": {}}}
    with pytest.raises(ValueError):
        vlm_utils.get_model_and_args(config=dict(cfg), model_path=tmp_path)
    patch_mlx_vlm()
    mod, kind = vlm_utils.get_model_and_args(config=dict(cfg), model_path=tmp_path)
    assert kind != "custom" and "qwen3_5" in mod.__name__
    # repos that are not ours still need trust_remote_code
    other = {k: v for k, v in cfg.items() if k != "trit"}
    with pytest.raises(ValueError):
        vlm_utils.get_model_and_args(config=other, model_path=tmp_path)
