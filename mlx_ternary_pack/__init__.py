"""mlx-ternary-pack: ternary models in 1.75 bits per weight on Apple silicon (MLX + Metal)."""

from .layers import TritLinear, dequantize_ref
from .model import convert_model, load, load_model, patch_mlx_lm, patch_mlx_vlm, save_model, to_fast
from .fuse import fuse_siblings
from .moe import TritSwitchLinear
from . import pack, gguf_ternary

__version__ = "0.2.0"
__all__ = [
    "TritLinear",
    "TritSwitchLinear",
    "dequantize_ref",
    "convert_model",
    "load",
    "load_model",
    "save_model",
    "to_fast",
    "fuse_siblings",
    "patch_mlx_lm",
    "patch_mlx_vlm",
    "pack",
    "gguf_ternary",
]
