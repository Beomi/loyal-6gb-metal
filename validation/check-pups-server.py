"""Exercise the actual Pack-of-Pups GGUF and verify the Metal dispatch log."""
import argparse
import json
import os
from pathlib import Path
import re
import socket
import subprocess
import tempfile
import time
import urllib.request

root = Path(__file__).resolve().parents[1]
parser = argparse.ArgumentParser(description=__doc__)
parser.add_argument("model", nargs="?", type=Path, default=root / "model/pack-of-pups.gguf")
args = parser.parse_args()
with socket.socket() as s:
    s.bind(("127.0.0.1", 0))
    port = s.getsockname()[1]

api = urllib.request.build_opener(urllib.request.ProxyHandler({}))
url = f"http://127.0.0.1:{port}"


def chat(question, expected):
    body = json.dumps({
        "model": "pack-of-pups",
        "messages": [{"role": "user", "content": question}],
        "chat_template_kwargs": {"enable_thinking": False},
        "temperature": 0,
        "max_tokens": 32,
    }).encode()
    request = urllib.request.Request(url + "/v1/chat/completions", body, {"Content-Type": "application/json"})
    with api.open(request, timeout=180) as response:
        result = json.load(response)
    answer = result["choices"][0]["message"]["content"]
    assert expected in answer.lower(), answer
    print(result["usage"]["prompt_tokens"], "prompt tokens:", answer, flush=True)


cmd = [root / "llama.cpp/build/bin/llama-server", "-m", args.model, "--alias", "pack-of-pups",
       "--host", "127.0.0.1", "--port", str(port), "-ngl", "99", "-c", "8192", "-np", "1",
       "--flash-attn", "on", "--jinja", "--reasoning-format", "deepseek", "--verbose"]
with tempfile.TemporaryFile() as log:
    server = subprocess.Popen(cmd, stdout=log, stderr=log, env=dict(os.environ, GGML_METAL_PUPS_BIT_LINEAR="1"))
    try:
        deadline = time.monotonic() + 180
        while server.poll() is None and time.monotonic() < deadline:
            try:
                with api.open(url + "/health", timeout=2) as response:
                    if json.load(response)["status"] == "ok":
                        break
            except OSError:
                pass
            time.sleep(0.25)
        else:
            log.seek(0)
            raise RuntimeError(log.read().decode(errors="replace")[-4000:])
        chat("What is 8 times 7?", "56")
        chat("대한민국의 수도는 어디인가요? 한 문장으로 답해 주세요.", "서울")
        chat("Read the list and state only the final word. " + "red green yellow blue "*151 + "orange.", "orange")
    finally:
        server.terminate()
        try:
            server.wait(timeout=15)
        except subprocess.TimeoutExpired:
            server.kill()
            server.wait()
    log.seek(0)
    kernels = set(re.findall(r"loaded (kernel_\S+)", log.read().decode(errors="replace")))
    for prefix in ("kernel_bit_linear_f16", "kernel_bit_linear_f32", "kernel_fwht_f32_512", "kernel_mul_mv_id_pups_f32"):
        assert any(k.startswith(prefix) for k in kernels), prefix
    dense = [k for k in kernels if k.startswith(("kernel_mul_mm_", "kernel_mul_mv_")) and not k.startswith("kernel_mul_mv_id_pups_")]
    assert not dense, dense
    print("Pack-of-Pups Metal dispatch passed")

# Check actual buffer selection too. A standalone dot test bypasses CPU repacking.
subprocess.run([root / "llama.cpp/build/bin/llama-bench", "-m", args.model,
                "-ngl", "0", "-dev", "none", "-nkvo", "1", "-nopo", "1",
                "-p", "3", "-n", "2", "-r", "1"], check=True)
