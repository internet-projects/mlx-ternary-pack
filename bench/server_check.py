"""Server smoke: start `mlx-ternary-pack server` or `vlm-server` on a free local
port, send one chat request (with an image for vlm), print the reply, stop it.

Usage: python server_check.py CLI_PATH {server|vlm-server} MODEL_DIR MODE [IMAGE]
"""

from __future__ import annotations

import base64
import json
import os
import socket
import subprocess
import sys
import time
import urllib.request


def free_port():
    s = socket.socket()
    s.bind(("127.0.0.1", 0))
    p = s.getsockname()[1]
    s.close()
    return p


def main():
    cli, cmd, model, mode = sys.argv[1:5]
    image = sys.argv[5] if len(sys.argv) > 5 else None
    port = free_port()
    proc = subprocess.Popen([cli, cmd, "--model", model, "--mode", mode, "--host", "127.0.0.1", "--port", str(port)],
                            stdout=subprocess.PIPE, stderr=subprocess.STDOUT, start_new_session=True)
    ok = False
    try:
        content = "Name three primary colors."
        if image:
            b64 = base64.b64encode(open(image, "rb").read()).decode()
            content = [{"type": "text", "text": "Describe the shapes and colors in this image."},
                       {"type": "image_url", "image_url": {"url": f"data:image/png;base64,{b64}"}}]
        body = json.dumps({"model": model, "messages": [{"role": "user", "content": content}],
                           "max_tokens": 40, "temperature": 0}).encode()
        t0 = time.time()
        while time.time() - t0 < 600:
            if proc.poll() is not None:
                break
            try:
                req = urllib.request.Request(f"http://127.0.0.1:{port}/v1/chat/completions", data=body,
                                             headers={"Content-Type": "application/json"})
                r = json.loads(urllib.request.urlopen(req, timeout=600).read())
                msg = r["choices"][0]["message"]
                text = msg.get("content") or msg.get("reasoning") or msg.get("reasoning_content")
                print(f"[server] {cmd} {mode}: {text!r}")
                ok = bool(text and text.strip())
                break
            except Exception as e:  # not up yet
                last = e
                time.sleep(3)
        else:
            print(f"[server] {cmd} {mode}: no answer ({last})")
    finally:
        try:
            os.killpg(proc.pid, 15)
        except Exception:
            pass
        out = proc.communicate(timeout=60)[0].decode(errors="replace")
        print("\n".join(out.splitlines()[-15:]))
    print(f"[check] server {cmd} {mode} ok={ok}")
    sys.exit(0 if ok else 1)


if __name__ == "__main__":
    main()
