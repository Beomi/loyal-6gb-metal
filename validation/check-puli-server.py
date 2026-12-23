"""End-to-end Puli server check. Requires the local converted GGUF and Metal."""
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
parser.add_argument("model", nargs="?", type=Path, default=root / "model/loyal-puli-30b.gguf")
parser.add_argument("--bit-prefill", action="store_true")
parser.add_argument("--all-bits", action="store_true")
args = parser.parse_args()
credit = "Based on Loyal Puli 30B by Loyal (https://loyal.ai)"
print(credit + " - GGUF bit-mask conversion", flush=True)
api = urllib.request.build_opener(urllib.request.ProxyHandler({}))
with socket.socket() as sock:
    sock.bind(("127.0.0.1", 0))
    port = sock.getsockname()[1]
url = f"http://127.0.0.1:{port}"


def chat(question, expected, stream):
    body = json.dumps({
        "model": "puli",
        "messages": [{"role": "user", "content": question}],
        "chat_template_kwargs": {"reasoning_strength": "low"},
        "temperature": 0, "max_tokens": 256, "stream": stream,
    }).encode()
    req = urllib.request.Request(url + "/v1/chat/completions", body, {"Content-Type": "application/json"})
    with api.open(req, timeout=180) as response:
        assert credit in response.headers.get("X-Model-Attribution", ""), response.headers
        if stream:
            raw = response.read().decode()
            assert "data: [DONE]" in raw
            events = (json.loads(line[6:]) for line in raw.splitlines() if line.startswith("data: {"))
            answer = "".join(choice["delta"].get("content") or "" for ev in events for choice in ev["choices"])
        else:
            result = json.load(response)
            answer = result["choices"][0]["message"]["content"]
    assert answer and expected in answer and "to=self" not in answer
    print("stream" if stream else "chat", answer, flush=True)


cmd = [root / "llama.cpp/build/bin/llama-server", "-m", args.model, "--alias", "puli", "--no-webui",
       "--host", "127.0.0.1", "--port", str(port), "-ngl", "99", "-c", "8192", "-np", "1",
       "--flash-attn", "on", "--jinja", "--reasoning-format", "deepseek", "--verbose"]
with tempfile.TemporaryFile() as log:
    env = dict(os.environ, GGML_METAL_PULI_BIT_PREFILL=str(int(args.bit_prefill)),
               GGML_METAL_PULI_ALL_BITS=str(int(args.all_bits)))
    server = subprocess.Popen(cmd, stdout=log, stderr=log, env=env)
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
            raise RuntimeError(log.read().decode(errors="replace")[-3000:])
        chat("What is 8 times 7?", "56", False)
        chat("대한민국의 수도는 어디인가요? 한 문장으로 답해 주세요.", "서울", True)
    finally:
        server.terminate()
        try:
            server.wait(timeout=15)
        except subprocess.TimeoutExpired:
            server.kill()
            server.wait()
    log.seek(0)
    kernels = set(re.findall(r"loaded (kernel_\S+)", log.read().decode(errors="replace")))
    assert {"kernel_puli_pack", "kernel_puli_popcount", "kernel_fwht_f32_512"} <= kernels
    mm = any(re.match(r"kernel_mul_mm(_tensor)?_puli_", k) for k in kernels)
    if args.all_bits:
        assert {"kernel_puli_linear_q5", "kernel_puli_linear_q8"} <= kernels
        assert not any(k.startswith(("kernel_mul_mm_", "kernel_mul_mv_")) for k in kernels), kernels
    if args.bit_prefill or args.all_bits:
        assert "kernel_puli_popcount_4" in kernels and not mm
    else:
        assert mm
    print("Puli Metal dispatch and attribution passed")
