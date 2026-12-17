# Added to PYTHONPATH by `mlx-ternary-pack server / vlm-server`, so that any
# worker processes the servers start also load 1.75-bit models.
import os

if os.environ.get("MLX_TERNARY_PATCH") == "1":
    try:
        from mlx_ternary_pack.model import patch_mlx_lm, patch_mlx_vlm

        patch_mlx_lm()
        try:
            patch_mlx_vlm()
        except ImportError:
            pass
    except Exception as e:  # never break interpreter start-up
        print(f"[mlx-ternary-pack] patch skipped: {e}")
