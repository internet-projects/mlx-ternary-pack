"""mlx-ternary-pack command line.

  mlx-ternary-pack generate --model REPO_OR_DIR --prompt "..." [--mode small|fast|stock]
  mlx-ternary-pack chat     --model REPO_OR_DIR [--mode small|fast|stock]
  mlx-ternary-pack server   --model REPO_OR_DIR [--mode small|fast|stock] [--port 8080]
  mlx-ternary-pack repack   SRC_DIR_OR_REPO DST_DIR
  mlx-ternary-pack add-model-file DIR [DIR ...]   (let plain mlx-lm load a 1.75-bit dir)
  mlx-ternary-pack verify DIR_OR_REPO [--files-only] (check files and tensors against trit-manifest.json)
  mlx-ternary-pack vlm-generate --model REPO_OR_DIR --image IMG --prompt "..."   (vision, via mlx-vlm)
  mlx-ternary-pack vlm-chat / vlm-server                                         (vision, via mlx-vlm)

generate / chat / server are mlx-lm's own tools (same options) with 1.75-bit
loading added.
  --mode small  keeps the weights packed: least memory (default). Prompts are
                read 512 tokens at a time instead of 2,048, which needs less
                work memory; --prefill-step-size changes that.
  --mode fast   unpacks them to 2 bits at load: more memory, faster on most models.
  --mode stock  unpacks them to MLX's own 2-bit layers: exactly the source model.
"""

from __future__ import annotations

import os
import sys


def _take_mode(argv):
    out, mode = [], None
    i = 0
    while i < len(argv):
        a = argv[i]
        if a == "--mode" and i + 1 < len(argv):
            mode = argv[i + 1]
            i += 2
            continue
        if a.startswith("--mode="):
            mode = a.split("=", 1)[1]
            i += 1
            continue
        out.append(a)
        i += 1
    if mode is not None:
        from .model import MODES

        if mode not in MODES:
            sys.exit(f"--mode must be one of {', '.join(MODES)}")
        os.environ["MLX_TERNARY_MODE"] = mode
    return out


def main(argv=None):
    argv = list(sys.argv[1:] if argv is None else argv)
    if not argv or argv[0] in ("-h", "--help"):
        print(__doc__)
        return 0
    cmd, rest = argv[0], _take_mode(argv[1:])
    if cmd == "repack":
        from .repack import main as repack_main

        return repack_main(rest)
    if cmd == "verify":
        from pathlib import Path

        from .manifest import verify_manifest

        paths = [a for a in rest if not a.startswith("--")]
        if len(paths) != 1:
            sys.exit("usage: mlx-ternary-pack verify DIR_OR_REPO [--files-only]")
        d = Path(paths[0])
        if not d.exists():
            from huggingface_hub import snapshot_download

            d = Path(snapshot_download(paths[0]))
        ok, problems = verify_manifest(d, files_only="--files-only" in rest)
        for p in problems:
            print(p)
        print("OK: every file and tensor matches trit-manifest.json" if ok else f"FAILED: {len(problems)} differences")
        return 0 if ok else 1
    if cmd == "add-model-file":
        from .model_file import add_model_file

        if not rest:
            sys.exit("usage: mlx-ternary-pack add-model-file DIR [DIR ...]")
        for d in rest:
            print(add_model_file(d))
        return 0
    import importlib

    if cmd in ("server", "vlm-server"):
        hook = os.path.join(os.path.dirname(os.path.abspath(__file__)), "_hook")
        os.environ["MLX_TERNARY_PATCH"] = "1"
        os.environ["PYTHONPATH"] = hook + os.pathsep + os.environ.get("PYTHONPATH", "")

    if cmd in ("vlm-generate", "vlm-chat", "vlm-server"):
        from .model import patch_mlx_vlm

        patch_mlx_vlm()
        mod = importlib.import_module("mlx_vlm." + cmd[4:])
    elif cmd in ("generate", "chat", "server"):
        from .model import patch_mlx_lm

        patch_mlx_lm()
        step = "--prefill-step-size"
        if os.environ.get("MLX_TERNARY_MODE", "small") == "small" and not any(a.split("=")[0] == step for a in rest):
            rest += [step, "512"]
        mod = importlib.import_module(f"mlx_lm.{cmd}")
    else:
        sys.exit(f"unknown command {cmd!r}; see mlx-ternary-pack --help")
    sys.argv = [f"mlx-ternary-pack {cmd}"] + rest
    return mod.main()


if __name__ == "__main__":
    sys.exit(main())
