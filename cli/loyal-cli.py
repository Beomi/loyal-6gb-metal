"""Per-invocation loopback bridge for the single-system-message Loyal template."""
import http.client
import http.server
import hmac
import json
import os
from pathlib import Path
import secrets
import shutil
import signal
import subprocess
import sys
import threading
from urllib.parse import urlsplit

ROOT = Path(__file__).resolve().parent
UPSTREAM = ("127.0.0.1", 18080)
MAX_BODY = 64 * 1024 * 1024
ROUTES = {"/v1/messages", "/v1/messages/count_tokens", "/v1/responses",
          "/v1/responses/input_tokens", "/v1/responses/compact", "/v1/models",
          "/v1/chat/completions", "/health"}


def text_parts(value):
    if value is None:
        return []
    if isinstance(value, str):
        return [value]
    if not isinstance(value, list):
        raise ValueError("Unsupported instruction format")
    result = []
    for part in value:
        if isinstance(part, str):
            result.append(part)
        elif isinstance(part, dict) and isinstance(part.get("text"), str):
            result.append(part["text"])
        else:
            raise ValueError("The local model accepts text instructions only")
    return result


def normalize(route, body):
    if route.startswith("/v1/responses"):
        top, field = "instructions", "input"
    elif route.startswith("/v1/messages"):
        top, field = "system", "messages"
    else:
        return body
    messages = body.get(field)
    if isinstance(messages, list):
        instructions = text_parts(body.get(top))
        other = []
        for item in messages:
            if isinstance(item, dict) and item.get("role") in ("developer", "system"):
                instructions.extend(text_parts(item.get("content")))
            else:
                other.append(item)
        if instructions:
            body[top] = "\n\n".join(instructions)
        body[field] = other
    return body


class LocalHandler(http.server.BaseHTTPRequestHandler):
    def log_message(self, *args):
        pass

    def fail(self, status, reason):
        data = json.dumps({"type": "error", "error": {"type": "invalid_request_error", "message": reason}}).encode()
        self.send_response(status)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(data)))
        self.end_headers()
        self.wfile.write(data)

    def forward(self):
        route = urlsplit(self.path).path
        if route not in ROUTES:
            return self.fail(404, "Unsupported local model endpoint")
        token = self.server.key
        auth = self.headers.get("Authorization", "")
        key = self.headers.get("x-api-key", "")
        if not (hmac.compare_digest(auth, "Bearer " + token) or hmac.compare_digest(key, token)):
            return self.fail(401, "Missing local session key")
        payload = None
        if self.command == "POST":
            try:
                n = int(self.headers.get("Content-Length", "-1"))
                if n < 0 or n > MAX_BODY or self.headers.get("Content-Encoding", "identity") != "identity":
                    return self.fail(400, "Expected a plain JSON request up to 64 MiB")
                request = json.loads(self.rfile.read(n))
                if not isinstance(request, dict):
                    raise ValueError("Invalid request")
                payload = json.dumps(normalize(route, request), ensure_ascii=False).encode()
            except (TypeError, ValueError):
                return self.fail(400, "Invalid request or unsupported instruction format")
        conn = http.client.HTTPConnection(*UPSTREAM, timeout=900)
        sent = False
        try:
            conn.request(self.command, route, body=payload, headers={
                "Content-Type": "application/json", "Accept": self.headers.get("Accept", "*/*"),
                "Connection": "close"})
            response = conn.getresponse()
            sent = True
            self.send_response(response.status)
            for k in ("Content-Type", "Content-Length", "Cache-Control", "X-Request-ID"):
                if response.getheader(k) is not None:
                    self.send_header(k, response.getheader(k))
            self.send_header("Connection", "close")
            self.end_headers()
            while True:
                chunk = response.read1(65536)
                if not chunk:
                    break
                self.wfile.write(chunk)
        except (OSError, http.client.HTTPException):
            if not sent:
                self.fail(502, "Loyal is unavailable at 127.0.0.1:18080")
        finally:
            conn.close()

    do_GET = forward
    do_POST = forward


def main():
    if len(sys.argv) < 2 or sys.argv[1] not in ("codex", "claude"):
        raise SystemExit("Expected codex or claude")
    cli, args = sys.argv[1], sys.argv[2:]
    exe = shutil.which(cli)
    if not exe:
        raise SystemExit(cli + " is not on PATH")
    env = os.environ.copy()
    with http.server.ThreadingHTTPServer(("127.0.0.1", 0), LocalHandler) as server:
        server.key = secrets.token_hex(24)
        url = "http://127.0.0.1:" + str(server.server_port)
        env["NO_PROXY"] = env["no_proxy"] = ",".join(filter(None, (
            env.get("NO_PROXY"), env.get("no_proxy"), "localhost", "127.0.0.1", "::1")))
        if cli == "codex":
            for k in ("OPENAI_API_KEY", "CODEX_API_KEY", "OPENAI_BASE_URL"):
                env.pop(k, None)
            env.update(CODEX_HOME=str(ROOT / "codex"), LOYAL_CLI_TOKEN=server.key)
            flags = ["-c", 'model_providers.loyal_local.base_url="' + url + '/v1"']
        else:
            for k in ("CLAUDE_CODE_OAUTH_TOKEN", "CLAUDE_CODE_OAUTH_TOKEN_FILE_DESCRIPTOR",
                      "ANTHROPIC_API_KEY", "CLAUDE_CODE_USE_BEDROCK", "CLAUDE_CODE_USE_VERTEX",
                      "CLAUDE_CODE_USE_FOUNDRY"):
                env.pop(k, None)
            env.update(CLAUDE_CONFIG_DIR=str(ROOT / "claude"), ANTHROPIC_BASE_URL=url,
                       CLAUDE_CODE_MAX_CONTEXT_TOKENS="262144",
                       ANTHROPIC_CUSTOM_MODEL_OPTION="loyal",
                       ANTHROPIC_CUSTOM_MODEL_OPTION_NAME="Loyal 6GB (local)",
                       ANTHROPIC_MODEL="loyal", CLAUDE_CODE_SUBAGENT_MODEL="loyal",
                       CLAUDE_CODE_DISABLE_NONESSENTIAL_TRAFFIC="1")
            if "--bare" in args:
                env.pop("ANTHROPIC_AUTH_TOKEN", None)
                env["ANTHROPIC_API_KEY"] = server.key
            else:
                env["ANTHROPIC_AUTH_TOKEN"] = server.key
            for family in ("HAIKU", "SONNET", "OPUS", "FABLE"):
                env["ANTHROPIC_DEFAULT_" + family + "_MODEL"] = "loyal"
            flags = ["--model", "loyal", "--effort", "low"]
        threading.Thread(target=server.serve_forever, args=(0.1,), daemon=True).start()
        proc = subprocess.Popen([exe, *flags, *args], env=env)
        def signal_child(signum, frame):
            if proc.poll() is None:
                proc.send_signal(signum)
        signal.signal(signal.SIGHUP, signal_child)
        signal.signal(signal.SIGTERM, signal_child)
        # The child receives Ctrl-C from its terminal process group.
        signal.signal(signal.SIGINT, signal.SIG_IGN)
        try:
            return proc.wait()
        finally:
            server.shutdown()


if __name__ == "__main__":
    sys.exit(main())
