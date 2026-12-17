"""Vision check: original ternary MLX build (stock mlx-vlm) vs our 1.75-bit repack
(mlx-vlm + patch_mlx_vlm), small and fast modes, same image and prompt, greedy.

Usage: python vlm_check.py ORIG_DIR REPACK_DIR OUT.json
"""

from __future__ import annotations

import gc
import json
import os
import sys
import time

import mlx.core as mx

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))


def make_image(path):
    from PIL import Image, ImageDraw

    im = Image.new("RGB", (448, 448), "white")
    d = ImageDraw.Draw(im)
    d.ellipse((40, 40, 220, 220), fill="red")
    d.rectangle((250, 250, 410, 410), fill="blue")
    d.polygon([(320, 40), (260, 200), (380, 200)], fill="green")
    im.save(path)


def run(path, img, label):
    from mlx_vlm import generate, load
    from mlx_vlm.prompt_utils import apply_chat_template

    mx.reset_peak_memory()
    t0 = time.perf_counter()
    model, proc = load(path)
    load_s = time.perf_counter() - t0
    prompt = apply_chat_template(proc, model.config, "Describe the shapes and colors in this image.", num_images=1)
    out = generate(model, proc, prompt, image=[img], max_tokens=60, temperature=0.0, verbose=False)
    row = dict(text=out.text, load_s=round(load_s, 1), gen_tps=round(getattr(out, "generation_tps", 0.0), 2),
               prompt_tps=round(getattr(out, "prompt_tps", 0.0), 1), peak_gb=round(mx.get_peak_memory() / 1e9, 2))
    print(f"[vlm] {label}: {row}")
    del model, proc
    gc.collect()
    mx.clear_cache()
    return row


def main():
    orig, rep, out = sys.argv[1:4]
    img = os.path.join(os.path.dirname(os.path.abspath(out)), "vlm-test.png")
    make_image(img)
    res = {"orig": run(orig, img, "orig")}
    from mlx_ternary_pack import patch_mlx_vlm

    patch_mlx_vlm()
    for mode in ("small", "fast"):
        os.environ["MLX_TERNARY_MODE"] = mode
        res[mode] = run(rep, img, mode)
        res[mode]["same_text"] = res[mode]["text"] == res["orig"]["text"]
        print(f"[check] vlm {mode}: same text as original = {res[mode]['same_text']}")
    json.dump(res, open(out, "w"), indent=1)


if __name__ == "__main__":
    main()
