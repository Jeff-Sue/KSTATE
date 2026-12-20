"""Thread-safe clients for the two frozen vLLM policy servers."""
import http.client
import json
import math
from pathlib import Path
import threading
import time
from urllib.parse import urlsplit

from KState.GRPO.policy import _prompt_ids


class FixedPolicies:
    def __init__(self, pre_path, post_path, pre_url, post_url, max_length, max_new_tokens,
                 timeout=300):
        from transformers import AutoTokenizer

        if max_length < 2 or max_new_tokens < 1 or not math.isfinite(timeout) or timeout <= 0:
            raise ValueError("Invalid generation limits or HTTP timeout")
        self.max_length, self.max_new_tokens, self.timeout = max_length, max_new_tokens, timeout
        self.paths = {}
        self.servers, self.tokenizers, self.locks = {}, {}, {}
        for role, path, url in (("pre_policy", pre_path, pre_url), ("post_policy", post_path, post_url)):
            addr = urlsplit(url)
            if (addr.scheme != "http" or addr.hostname not in ("127.0.0.1", "localhost", "::1")
                    or addr.username is not None or addr.query or addr.fragment
                    or addr.path.rstrip("/") != "/v1" or not addr.port):
                raise ValueError(f"{role} requires a local http://127.0.0.1:PORT/v1 endpoint")
            self.servers[role] = (addr.hostname, addr.port)
            self.paths[role] = Path(path).expanduser().resolve()
            self.tokenizers[role] = AutoTokenizer.from_pretrained(str(path), local_files_only=True)
            self.locks[role] = threading.Lock()

    def _request(self, role, payload=None):
        # Each request uses its own connection. Never proxy prompt IDs or follow redirects.
        conn = http.client.HTTPConnection(*self.servers[role], timeout=self.timeout)
        try:
            if payload is None:
                conn.request("GET", "/v1/models")
            else:
                conn.request("POST", "/v1/completions", json.dumps(payload).encode(),
                             {"Content-Type": "application/json"})
            response = conn.getresponse()
            if response.status != 200:
                raise RuntimeError(f"{role} vLLM returned HTTP {response.status}")
            result = json.loads(response.read())
        except (OSError, http.client.HTTPException, ValueError) as exc:
            raise RuntimeError(f"{role} vLLM request failed ({type(exc).__name__})") from exc
        finally:
            conn.close()
        if not isinstance(result, dict) or result.get("error"):
            raise RuntimeError(f"{role} vLLM returned an invalid response")
        return result

    def check(self):
        for role in self.servers:
            models = self._request(role).get("data")
            selected = [m for m in models if isinstance(m, dict) and m.get("id") == role] \
                if isinstance(models, list) else []
            if len(selected) != 1:
                raise RuntimeError(f"Local vLLM server does not advertise --served-model-name {role}")
            root = selected[0].get("root")
            if root and Path(root).is_absolute() and Path(root).resolve() != self.paths[role]:
                raise RuntimeError(f"{role} loaded a different SFT path. Restart run.sh serve.")

    def __call__(self, role, prompt, inputs):
        if role not in self.servers:
            raise ValueError(f"Unexpected fixed policy role: {role}")
        started = time.perf_counter()
        # Protect shared tokenizer state only. HTTP requests can overlap across dialogues.
        with self.locks[role]:
            ids = _prompt_ids(self.tokenizers[role], prompt, inputs)
        if not ids or len(ids) >= self.max_length:
            raise ValueError(f"{role} prompt has {len(ids)} tokens, context limit {self.max_length}")
        budget = min(self.max_new_tokens, self.max_length - len(ids))
        response = self._request(role, dict(
            model=role, prompt=ids, max_tokens=budget, temperature=0.0, top_p=1.0,
            top_k=-1, repetition_penalty=1.0, n=1, stream=False))
        try:
            choice = response["choices"][0]
            text, reason = choice["text"], choice["finish_reason"]
            actual = response["usage"]["prompt_tokens"]
            count = response["usage"]["completion_tokens"]
        except (KeyError, TypeError, IndexError) as exc:
            raise RuntimeError(f"{role} vLLM returned incomplete choices or usage") from exc
        if not isinstance(text, str) or reason not in ("stop", "length"):
            raise RuntimeError(f"{role} vLLM completion failed")
        if actual != len(ids) or type(count) is not int or not 0 < count <= budget:
            raise RuntimeError(f"{role} vLLM token counts disagree with the local input or budget")
        usage = dict(prompt_tokens=len(ids), completion_tokens=count, total_tokens=len(ids) + count)
        # Pass length finishes back to KWorld as malformed outputs for normal repair handling.
        return text, dict(usage=usage, finish_reason=reason, elapsed_seconds=time.perf_counter() - started)
