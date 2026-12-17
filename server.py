import asyncio
import json
import secrets
import time
from collections import deque
from pathlib import Path
from typing import Any, AsyncIterator, Dict, List, Optional, Tuple

import httpx
import uvicorn
from fastapi import FastAPI, HTTPException, Request
from fastapi.responses import HTMLResponse, JSONResponse, StreamingResponse

from history_trimmer import DEFAULT_TRIMMER_CONFIG, trim_messages

BASE_DIR = Path(__file__).resolve().parent
CONFIG_PATH = BASE_DIR / "config.json"

RETRYABLE_STATUSES = {401, 402, 403, 408, 429, 500, 502, 503, 504}
MODEL_STEP_SKIP_STATUSES = {400, 404, 413, 422}

PROVIDER_PREFIX_MAP = {
    "sk-or-v1-": ("openrouter", "https://openrouter.ai/api/v1", "openai"),
    "gsk_": ("groq", "https://api.groq.com/openai/v1", "openai"),
    "AIza": ("google", "https://generativelanguage.googleapis.com/v1beta", "google"),
    "AQ.": ("google", "https://generativelanguage.googleapis.com/v1beta", "google"),
    "nvapi-": ("nvidia", "https://integrate.api.nvidia.com/v1", "openai"),
    "ghp_": ("github", "https://models.inference.ai.azure.com", "openai"),
    "github_": ("github", "https://models.inference.ai.azure.com", "openai"),
}

_rr_lock = asyncio.Lock()
_rr_index = 0
_recent_logs: deque[dict[str, Any]] = deque(maxlen=200)
_provider_cooldowns: Dict[str, float] = {}
_key_cooldowns: Dict[str, float] = {}
_total_tokens_used: int = 0

def extract_usage_tokens(data: Any) -> int:
    """Ekstrak total token dari response usage (OpenAI / OpenRouter / Google format)."""
    if not isinstance(data, dict):
        return 0
    usage = data.get("usage") or data.get("usageMetadata") or {}
    if isinstance(usage, dict):
        total = usage.get("total_tokens")
        if total is not None:
            try:
                return int(total)
            except (TypeError, ValueError):
                pass
        prompt = usage.get("prompt_tokens", 0) or 0
        completion = usage.get("completion_tokens", 0) or 0
        try:
            return int(prompt) + int(completion)
        except (TypeError, ValueError):
            return 0
    return 0


def process_chunk_tokens(chunk: bytes) -> None:
    """Coba extract token dari SSE chunk bytes dan tambah ke total global."""
    global _total_tokens_used
    try:
        text = chunk.decode("utf-8", errors="replace")
        for line in text.splitlines():
            if line.startswith("data: "):
                payload = line[6:].strip()
                if payload and payload != "[DONE]":
                    try:
                        j = json.loads(payload)
                    except Exception:
                        continue
                    u = j.get("usage") or {}
                    if isinstance(u, dict):
                        total = u.get("total_tokens")
                        if total is not None:
                            try:
                                _total_tokens_used += int(total)
                            except (TypeError, ValueError):
                                pass
                        else:
                            p = u.get("prompt_tokens", 0) or 0
                            c = u.get("completion_tokens", 0) or 0
                            try:
                                _total_tokens_used += int(p) + int(c)
                            except (TypeError, ValueError):
                                pass
    except Exception:
        pass


app = FastAPI(title="Multi-Provider AI Gateway", version="2.2.0")


def detect_provider_from_key(api_key: str) -> Tuple[Optional[str], Optional[str], Optional[str]]:
    for prefix, (provider, base_url, compatible) in PROVIDER_PREFIX_MAP.items():
        if api_key.startswith(prefix):
            return provider, base_url, compatible
    return None, None, None


def load_config() -> Dict[str, Any]:
    if not CONFIG_PATH.exists():
        return {
            "host": "127.0.0.1",
            "port": 38123,
            "gateway_api_key": "",
            "gateway_keys": [],
            "openrouter_keys": [],
            "multi_provider_enabled": True,
            "failover_on": [401, 402, 403, 408, 429, 500, 502, 503, 504],
            "max_retries_per_provider": 0,
            "provider_cooldown_minutes": 5,
            "key_cooldown_minutes": 5,
            "providers": [],
            "cascade_routes": {},
            "model_aliases": {},
            "model_registry": {},
            "models": ["openrouter/free"],
        }
    cfg = json.loads(CONFIG_PATH.read_text(encoding="utf-8"))
    cfg.setdefault("gateway_keys", [])
    cfg.setdefault("openrouter_keys", [])
    cfg.setdefault("multi_provider_enabled", False)
    cfg.setdefault("failover_on", [401, 402, 403, 408, 429, 500, 502, 503, 504])
    cfg.setdefault("max_retries_per_provider", 0)
    cfg.setdefault("provider_cooldown_minutes", 5)
    cfg.setdefault("key_cooldown_minutes", 5)
    cfg.setdefault("providers", [])
    cfg.setdefault("cascade_routes", {})
    cfg.setdefault("model_aliases", {})
    cfg.setdefault("model_registry", {})
    cfg.setdefault("history_trimmer", dict(DEFAULT_TRIMMER_CONFIG))
    return cfg


def save_config(cfg: Dict[str, Any]) -> None:
    CONFIG_PATH.write_text(json.dumps(cfg, indent=2, ensure_ascii=False), encoding="utf-8")


def mask_key(key: str) -> str:
    if len(key) <= 12:
        return "***"
    return f"{key[:8]}...{key[-4:]}"


def _clean_gemini_schema(schema: Any) -> Any:
    """Keep only JSON Schema fields supported by Gemini functionDeclarations."""
    if isinstance(schema, list):
        return [_clean_gemini_schema(x) for x in schema]
    if not isinstance(schema, dict):
        return schema

    # Handle anyOf / oneOf by taking the first non-null branch
    for union_key in ("anyOf", "oneOf"):
        if isinstance(schema.get(union_key), list) and schema[union_key]:
            non_null = [b for b in schema[union_key] if not (isinstance(b, dict) and b.get("type") == "null")]
            chosen = non_null[0] if non_null else schema[union_key][0]
            merged = dict(chosen) if isinstance(chosen, dict) else {}
            if "description" in schema and "description" not in merged:
                merged["description"] = schema["description"]
            return _clean_gemini_schema(merged)

    allowed = {"type", "description", "enum", "items", "properties", "required", "nullable"}
    out: Dict[str, Any] = {}
    for k, v in schema.items():
        if k not in allowed:
            continue
        if k == "type" and isinstance(v, list):
            non_null = [t for t in v if t != "null"]
            out["type"] = non_null[0] if non_null else "string"
            if "null" in v:
                out["nullable"] = True
        elif k == "properties" and isinstance(v, dict):
            out["properties"] = {pk: _clean_gemini_schema(pv) for pk, pv in v.items()}
        elif k == "items":
            out["items"] = _clean_gemini_schema(v)
        else:
            out[k] = v

    if out.get("type") == "object" and not out.get("properties"):
        out["properties"] = {"_placeholder": {"type": "string"}}
    return out


class BaseProvider:
    def __init__(self, name: str, pconfig: Dict[str, Any]):
        self.name = name
        self.cfg = pconfig
        self.enabled = bool(pconfig.get("enabled", False))
        self.priority = int(pconfig.get("priority", 999))
        self.base_url = pconfig.get("base_url", "")
        self.compatible = pconfig.get("compatible", "openai")
        self.api_keys: List[str] = [k for k in pconfig.get("api_keys", []) if k]
        self.models: List[str] = pconfig.get("models", [])
        self.key_index = int(pconfig.get("key_index", 0))
        self.fail_count = 0

    def _key_id(self, key: str) -> str:
        return f"{self.name}:{key}"

    def is_key_cooldown(self, key: str) -> bool:
        return time.time() < _key_cooldowns.get(self._key_id(key), 0)

    def set_key_cooldown(self, key: str, minutes: Optional[int] = None) -> None:
        mins = minutes if minutes is not None else 5
        _key_cooldowns[self._key_id(key)] = time.time() + mins * 60

    def clear_key_cooldown(self, key: str) -> None:
        _key_cooldowns.pop(self._key_id(key), None)

    def healthy_keys(self) -> List[str]:
        if not self.api_keys:
            return []
        n = len(self.api_keys)
        start = self.key_index % n
        rotated = self.api_keys[start:] + self.api_keys[:start]
        self.key_index = (self.key_index + 1) % n
        return [k for k in rotated if not self.is_key_cooldown(k)]

    def next_key(self) -> Optional[str]:
        hk = self.healthy_keys()
        return hk[0] if hk else None

    def is_cooldown(self) -> bool:
        expiry = _provider_cooldowns.get(self.name, 0)
        return time.time() < expiry

    def set_cooldown(self, minutes: Optional[int] = None) -> None:
        mins = minutes if minutes is not None else 5
        _provider_cooldowns[self.name] = time.time() + mins * 60

    def clear_cooldown(self) -> None:
        _provider_cooldowns.pop(self.name, None)

    @property
    def healthy(self) -> bool:
        return self.enabled and len(self.healthy_keys()) > 0 and not self.is_cooldown()

    def supports_model(self, model: str) -> bool:
        if not self.models:
            return True
        if model in self.models:
            return True
        if self.compatible == "google" and "/" in model:
            return model.split("/", 1)[1] in self.models
        return False

    async def build_request(self, body: Dict[str, Any], key: str) -> Tuple[str, Dict[str, str], Dict[str, Any]]:
        raise NotImplementedError

    async def parse_response(self, resp: httpx.Response, model: str = "") -> Dict[str, Any]:
        return resp.json()

    async def stream_openai_chunks(self, resp: httpx.Response, model: str = "") -> AsyncIterator[bytes]:
        try:
            async for chunk in resp.aiter_bytes():
                yield chunk
        except (httpx.ReadTimeout, httpx.HTTPError) as exc:
            # Kirim SSE error agar client tidak hang, lalu tutup stream dengan rapi
            error_payload = json.dumps(
                {"error": {"message": f"Upstream read timeout: {str(exc)[:200]}", "type": "upstream_timeout"}}
            )
            yield f"data: {error_payload}\n\n".encode("utf-8")
            yield b"data: [DONE]\n\n"

    def is_quota_exhausted(self, resp: httpx.Response) -> bool:
        if resp.status_code in RETRYABLE_STATUSES:
            return True
        try:
            text = resp.text.lower()
            if "quota" in text or "rate limit" in text or "exceeded" in text:
                return True
        except Exception:
            pass
        return False


class OpenAICompatibleProvider(BaseProvider):
    async def build_request(self, body: Dict[str, Any], key: str) -> Tuple[str, Dict[str, str], Dict[str, Any]]:
        url = f"{self.base_url}/chat/completions"
        headers = {
            "Authorization": f"Bearer {key}",
            "Content-Type": "application/json",
            "HTTP-Referer": "http://localhost:38123",
            "X-Title": "Local AI Gateway",
        }
        return url, headers, body


class GoogleProvider(BaseProvider):
    @staticmethod
    def _extract_text(content: Any) -> str:
        if isinstance(content, str):
            return content
        if isinstance(content, list):
            parts = []
            for item in content:
                if isinstance(item, dict) and item.get("type") == "text":
                    parts.append(item.get("text", ""))
                elif isinstance(item, str):
                    parts.append(item)
            return "".join(parts)
        return str(content or "")

    async def build_request(self, body: Dict[str, Any], key: str) -> Tuple[str, Dict[str, str], Dict[str, Any]]:
        model = body.get("model", "gemini-3.5-flash")
        if "/" in model:
            model = model.split("/", 1)[1]
        is_stream = bool(body.get("stream", False))
        if is_stream:
            url = f"{self.base_url}/models/{model}:streamGenerateContent?alt=sse&key={key}"
        else:
            url = f"{self.base_url}/models/{model}:generateContent?key={key}"

        system_parts: List[Dict[str, str]] = []
        contents: List[Dict[str, Any]] = []
        tool_call_names: Dict[str, str] = {}

        for msg in body.get("messages", []):
            role = msg.get("role", "user")
            if role == "system":
                txt = self._extract_text(msg.get("content", ""))
                if txt:
                    system_parts.append({"text": txt})
            elif role == "assistant":
                parts: List[Dict[str, Any]] = []
                txt = self._extract_text(msg.get("content", ""))
                if txt:
                    parts.append({"text": txt})
                for tc in msg.get("tool_calls") or []:
                    fn = tc.get("function") or {}
                    fname = fn.get("name", "")
                    if tc.get("id") and fname:
                        tool_call_names[tc["id"]] = fname
                    raw_args = fn.get("arguments", "{}")
                    try:
                        parsed_args = json.loads(raw_args) if isinstance(raw_args, str) else (raw_args or {})
                    except Exception:
                        parsed_args = {}
                    parts.append({"functionCall": {"name": fname, "args": parsed_args}})
                if parts:
                    contents.append({"role": "model", "parts": parts})
            elif role == "tool":
                tc_id = msg.get("tool_call_id", "")
                fname = msg.get("name") or tool_call_names.get(tc_id) or "tool"
                txt = self._extract_text(msg.get("content", ""))
                contents.append({
                    "role": "user",
                    "parts": [{"functionResponse": {"name": fname, "response": {"result": txt}}}],
                })
            else:
                txt = self._extract_text(msg.get("content", ""))
                contents.append({"role": "user", "parts": [{"text": txt}]})

        headers = {"Content-Type": "application/json"}
        json_body: Dict[str, Any] = {"contents": contents}
        if system_parts:
            json_body["systemInstruction"] = {"parts": system_parts}

        gen_cfg: Dict[str, Any] = {}
        if body.get("max_tokens"):
            gen_cfg["maxOutputTokens"] = body["max_tokens"]
        if body.get("temperature") is not None:
            gen_cfg["temperature"] = body["temperature"]
        if gen_cfg:
            json_body["generationConfig"] = gen_cfg

        tools = body.get("tools") or []
        if tools:
            decls = []
            for t in tools:
                if t.get("type") == "function" and isinstance(t.get("function"), dict):
                    fn = t["function"]
                    decl: Dict[str, Any] = {"name": fn["name"]}
                    if fn.get("description"):
                        decl["description"] = fn["description"]
                    if fn.get("parameters"):
                        decl["parameters"] = _clean_gemini_schema(fn["parameters"])
                    decls.append(decl)
            if decls:
                json_body["tools"] = [{"functionDeclarations": decls}]

        return url, headers, json_body

    async def parse_response(self, resp: httpx.Response, model: str = "") -> Dict[str, Any]:
        data = resp.json()
        text_parts: List[str] = []
        tool_calls: List[Dict[str, Any]] = []
        candidates = data.get("candidates", [])
        if candidates:
            parts = candidates[0].get("content", {}).get("parts", [])
            for idx, p in enumerate(parts):
                if "text" in p:
                    text_parts.append(p["text"])
                if "functionCall" in p:
                    fc = p["functionCall"]
                    tool_calls.append({
                        "id": f"call_{int(time.time() * 1000)}_{idx}",
                        "type": "function",
                        "function": {
                            "name": fc.get("name", ""),
                            "arguments": json.dumps(fc.get("args", {}), ensure_ascii=False),
                        },
                    })

        message: Dict[str, Any] = {"role": "assistant", "content": "".join(text_parts) or None}
        if tool_calls:
            message["tool_calls"] = tool_calls

        return {
            "id": f"google-{int(time.time() * 1000)}",
            "object": "chat.completion",
            "created": int(time.time()),
            "model": model or data.get("modelVersion", "gemini"),
            "choices": [
                {
                    "index": 0,
                    "message": message,
                    "finish_reason": "tool_calls" if tool_calls else "stop",
                }
            ],
            "usage": data.get("usageMetadata", {}),
        }

    async def stream_openai_chunks(self, resp: httpx.Response, model: str = "") -> AsyncIterator[bytes]:
        stream_id = f"google-{int(time.time() * 1000)}"
        created = int(time.time())
        sent_role = False
        has_tool_call = False
        tc_index = 0

        try:
            async for line in resp.aiter_lines():
                if not line or not line.startswith("data:"):
                    continue
                raw = line[5:].strip()
                if not raw or raw == "[DONE]":
                    continue
                try:
                    data = json.loads(raw)
                except Exception:
                    continue

                candidates = data.get("candidates") or []
                if not candidates:
                    continue
                cand = candidates[0]
                parts = cand.get("content", {}).get("parts", [])
                for p in parts:
                    delta: Dict[str, Any] = {}
                    if not sent_role:
                        delta["role"] = "assistant"
                        sent_role = True
                    if "text" in p and p["text"]:
                        delta["content"] = p["text"]
                    if "functionCall" in p:
                        fc = p["functionCall"]
                        has_tool_call = True
                        delta["tool_calls"] = [{
                            "index": tc_index,
                            "id": f"call_{int(time.time() * 1000)}_{tc_index}",
                            "type": "function",
                            "function": {
                                "name": fc.get("name", ""),
                                "arguments": json.dumps(fc.get("args", {}), ensure_ascii=False),
                            },
                        }]
                        tc_index += 1
                    if delta:
                        chunk = {
                            "id": stream_id,
                            "object": "chat.completion.chunk",
                            "created": created,
                            "model": model or "gemini",
                            "choices": [{"index": 0, "delta": delta, "finish_reason": None}],
                        }
                        yield f"data: {json.dumps(chunk, ensure_ascii=False)}\n\n".encode("utf-8")
        except (httpx.ReadTimeout, httpx.HTTPError) as exc:
            error_payload = json.dumps(
                {"error": {"message": f"Upstream read timeout: {str(exc)[:200]}", "type": "upstream_timeout"}}
            )
            yield f"data: {error_payload}\n\n".encode("utf-8")

        final_chunk = {
            "id": stream_id,
            "object": "chat.completion.chunk",
            "created": created,
            "model": model or "gemini",
            "choices": [{
                "index": 0,
                "delta": {},
                "finish_reason": "tool_calls" if has_tool_call else "stop",
            }],
        }
        yield f"data: {json.dumps(final_chunk, ensure_ascii=False)}\n\n".encode("utf-8")
        yield b"data: [DONE]\n\n"

    def is_quota_exhausted(self, resp: httpx.Response) -> bool:
        if resp.status_code == 429:
            return True
        try:
            err = resp.json()
            msg = str(err.get("error", {}).get("message", "")).lower()
            if "quota" in msg or "rate" in msg or "exceeded" in msg:
                return True
        except Exception:
            pass
        return False


def create_provider(name: str, pconfig: Dict[str, Any]) -> BaseProvider:
    compatible = pconfig.get("compatible", "openai")
    if compatible == "google":
        return GoogleProvider(name, pconfig)
    return OpenAICompatibleProvider(name, pconfig)


def resolve_model(model: str, cfg: Dict[str, Any]) -> str:
    aliases = cfg.get("model_aliases", {})
    return aliases.get(model, model)


def add_log(req_model: str, target_model: str, key_name: str, status: int, latency_ms: int, note: str = "") -> None:
    _recent_logs.appendleft({
        "time": time.strftime("%H:%M:%S"),
        "requested_model": req_model,
        "target_model": target_model,
        "key": key_name,
        "status": status,
        "latency_ms": latency_ms,
        "note": note,
    })


def is_free_model(item: Dict[str, Any]) -> bool:
    mid = item.get("id", "")
    if mid == "openrouter/free" or mid.endswith(":free"):
        return True
    pricing = item.get("pricing") or {}
    try:
        return float(pricing.get("prompt", 1)) == 0.0 and float(pricing.get("completion", 1)) == 0.0
    except (TypeError, ValueError):
        return False


async def ordered_keys(cfg: Dict[str, Any]) -> List[Dict[str, Any]]:
    global _rr_index
    keys = [k for k in cfg.get("openrouter_keys", []) if k.get("enabled", True) and k.get("key")]
    if not keys:
        return []
    async with _rr_lock:
        start = _rr_index % len(keys)
        _rr_index = (_rr_index + 1) % len(keys)
    return keys[start:] + keys[:start]


def get_valid_gateway_keys(cfg: Dict[str, Any]) -> set[str]:
    valid: set[str] = set()
    legacy = cfg.get("gateway_api_key", "").strip()
    if legacy:
        valid.add(legacy)
    for item in cfg.get("gateway_keys", []):
        if item.get("enabled", True) and item.get("key"):
            valid.add(item["key"].strip())
    return valid


def verify_gateway_auth(request: Request, cfg: Dict[str, Any]) -> None:
    valid = get_valid_gateway_keys(cfg)
    if not valid:
        return
    auth = request.headers.get("authorization", "")
    token = auth[7:].strip() if auth.startswith("Bearer ") else ""
    if token not in valid:
        raise HTTPException(status_code=401, detail="Invalid gateway API key")


async def fetch_available_models(provider_name: str, base_url: str, compatible: str, api_key: str) -> Tuple[List[str], Optional[str]]:
    """Ambil daftar model asli dari provider, untuk digunakan sebagai daftar uji coba.

    Mengembalikan (list_model, error_detail). Jika permintaan gagal, list_model
    akan kosong dan error_detail berisi kode status HTTP + pesan error asli
    sehingga pemanggil bisa melaporkannya dengan jelas alih-alih menyembunyikannya.
    """
    try:
        if compatible == "google":
            url = f"{base_url}/models?key={api_key}"
            headers = {"Content-Type": "application/json"}
        else:
            url = f"{base_url}/models"
            headers = {
                "Authorization": f"Bearer {api_key}",
                "Content-Type": "application/json",
            }

        async with httpx.AsyncClient(timeout=httpx.Timeout(connect=30.0, read=None, write=60.0, pool=None)) as client:
            resp = await client.get(url, headers=headers)

        if not resp.is_success:
            err_msg = ""
            try:
                err_msg = resp.json().get("error", {}).get("message", "") or resp.text[:120]
            except Exception:
                err_msg = resp.text[:120]
            detail = err_msg[:120] if err_msg else f"HTTP {resp.status_code}"
            return [], f"Gagal ambil daftar model ({detail})"

        data = resp.json()
        models: List[str] = []

        if compatible == "google":
            for item in data.get("models", []):
                name = item.get("name", "")
                if name.startswith("models/"):
                    models.append(name.replace("models/", "", 1))
        else:
            for item in data.get("data", []):
                mid = item.get("id", "")
                if mid:
                    models.append(mid)

        return models, None
    except httpx.HTTPError as exc:
        return [], f"Koneksi ke provider gagal: {str(exc)[:120]}"
    except Exception as exc:
        return [], f"Kesalahan saat mengambil daftar model: {str(exc)[:120]}"


async def test_single_key(provider_name: str, base_url: str, compatible: str, api_key: str, model: str = None) -> Dict[str, Any]:
    # Pertama ambil daftar model asli dari provider
    fetch_error: Optional[str] = None
    if model:
        models_to_try = [model]
    else:
        available, fetch_error = await fetch_available_models(provider_name, base_url, compatible, api_key)
        # Filter model yang umum untuk chat (hindari embedding, etc.)
        chat_keywords = ["chat", "llama", "gemma", "gemini", "gpt", "mixtral", "nemotron", "claude", "deepseek", "qwen", "kimi"]
        filtered = [m for m in available if any(k in m.lower() for k in chat_keywords)]
        models_to_try = filtered if filtered else available[:5]

    last_result = None

    for test_model in models_to_try:
        started = time.perf_counter()

        if compatible == "google":
            model_for_url = test_model
            if "/" in model_for_url:
                model_for_url = model_for_url.split("/", 1)[1]
            url = f"{base_url}/models/{model_for_url}:generateContent?key={api_key}"
            headers = {"Content-Type": "application/json"}
            json_body = {"contents": [{"role": "user", "parts": [{"text": "Reply with OK"}]}]}
        else:
            url = f"{base_url}/chat/completions"
            headers = {
                "Authorization": f"Bearer {api_key}",
                "Content-Type": "application/json",
                "HTTP-Referer": "http://localhost:38123",
                "X-Title": "Local AI Gateway",
            }
            json_body = {
                "model": test_model,
                "messages": [{"role": "user", "content": "Reply with OK"}],
                "max_tokens": 16,
            }

        try:
            async with httpx.AsyncClient(timeout=httpx.Timeout(connect=30.0, read=None, write=60.0, pool=None)) as client:
                resp = await client.post(url, headers=headers, json=json_body)
            latency = int((time.perf_counter() - started) * 1000)

            if resp.is_success:
                if compatible == "google":
                    data = resp.json()
                    candidates = data.get("candidates", [])
                    text = ""
                    if candidates:
                        parts = candidates[0].get("content", {}).get("parts", [])
                        text = "".join(p.get("text", "") for p in parts)
                    ok = bool(text)
                else:
                    data = resp.json()
                    choices = data.get("choices") or []
                    msg = choices[0].get("message", {}) if choices else {}
                    ok = bool(msg.get("content") or msg.get("reasoning"))

                if ok:
                    return {
                        "key": api_key,
                        "provider": provider_name,
                        "masked": mask_key(api_key),
                        "ok": True,
                        "status": resp.status_code,
                        "latency_ms": latency,
                        "detail": f"Aktif (model: {test_model})",
                        "working_model": test_model,
                    }
                else:
                    last_result = {
                        "key": api_key,
                        "provider": provider_name,
                        "masked": mask_key(api_key),
                        "ok": False,
                        "status": resp.status_code,
                        "latency_ms": latency,
                        "detail": f"Kosong (model: {test_model})",
                        "working_model": None,
                    }
            else:
                err_msg = ""
                try:
                    err_msg = resp.json().get("error", {}).get("message", "") or resp.text[:120]
                except Exception:
                    err_msg = resp.text[:120]
                last_result = {
                    "key": api_key,
                    "provider": provider_name,
                    "masked": mask_key(api_key),
                    "ok": False,
                    "status": resp.status_code,
                    "latency_ms": latency,
                    "detail": f"{err_msg[:120]} (model: {test_model})",
                    "working_model": None,
                }

        except httpx.HTTPError as exc:
            latency = int((time.perf_counter() - started) * 1000)
            last_result = {
                "key": api_key,
                "provider": provider_name,
                "masked": mask_key(api_key),
                "ok": False,
                "status": 0,
                "latency_ms": latency,
                "detail": f"{str(exc)[:120]} (model: {test_model})",
                "working_model": None,
            }

    if last_result is None:
        if not models_to_try and fetch_error:
            # Tidak ada model yang bisa diuji karena permintaan /models gagal;
            # laporkan error HTTP asli alih-alih pesan samar dengan status 0.
            last_result = {
                "key": api_key,
                "provider": provider_name,
                "masked": mask_key(api_key),
                "ok": False,
                "status": 0,
                "latency_ms": 0,
                "detail": f"{fetch_error} - tidak ada model yang dapat diuji",
                "working_model": None,
            }
        else:
            last_result = {
                "key": api_key,
                "provider": provider_name,
                "masked": mask_key(api_key),
                "ok": False,
                "status": 0,
                "latency_ms": 0,
                "detail": "Tidak ada model yang dapat diuji",
                "working_model": None,
            }

    return last_result


@app.get("/health")
async def health():
    cfg = load_config()
    active = sum(1 for k in cfg.get("openrouter_keys", []) if k.get("enabled", True) and k.get("key"))
    providers_active = sum(1 for p in cfg.get("providers", []) if p.get("enabled", False) and p.get("api_keys"))
    return {
        "status": "ok",
        "active_keys": active,
        "multi_provider": bool(cfg.get("multi_provider_enabled", False)),
        "active_providers": providers_active,
    }


@app.get("/models")
@app.get("/v1/models")
async def list_models():
    cfg = load_config()
    seen: set[str] = set()
    items: List[Dict[str, Any]] = []

    def add_item(mid: str, owner: str = "ai-gateway") -> None:
        if mid and mid not in seen:
            seen.add(mid)
            items.append({"id": mid, "object": "model", "created": 0, "owned_by": owner})

    # 1. Cascade presets first (auto-coding, auto-hemat, coding-berat, hemat)
    for m in cfg.get("cascade_routes", {}).keys():
        add_item(m, "cascade-preset")

    # 2. Aliases
    for m in cfg.get("model_aliases", {}).keys():
        add_item(m, "alias")

    # 3. Verified models from enabled providers
    for p in cfg.get("providers", []):
        if not p.get("enabled", False):
            continue
        pname = p.get("name", "provider")
        for m in p.get("models", []):
            add_item(m, pname)

    # 4. Global models list
    for m in cfg.get("models", []):
        add_item(m, "ai-gateway")

    return {"object": "list", "data": items}


@app.post("/chat/completions")
@app.post("/v1/chat/completions")
async def chat_completions(request: Request):
    cfg = load_config()
    if cfg.get("multi_provider_enabled", False):
        return await chat_completions_multi(request)
    return await chat_completions_legacy(request)


async def chat_completions_legacy(request: Request):
    cfg = load_config()
    verify_gateway_auth(request, cfg)
    body = await request.json()
    req_model = body.get("model", "openrouter/free")
    target_model = resolve_model(req_model, cfg)
    body["model"] = target_model
    is_stream = bool(body.get("stream", False))

    keys = await ordered_keys(cfg)
    if not keys:
        raise HTTPException(status_code=503, detail="No active OpenRouter API keys configured in config.json")

    last_status = 502
    last_error = "All OpenRouter keys failed"

    for idx, entry in enumerate(keys):
        key_name = entry.get("name", f"key-{idx + 1}")
        headers = {
            "Authorization": f"Bearer {entry['key']}",
            "Content-Type": "application/json",
            "HTTP-Referer": "http://localhost:38123",
            "X-Title": "Local AI Gateway",
        }
        started = time.perf_counter()

        if is_stream:
            client = httpx.AsyncClient(timeout=httpx.Timeout(connect=30.0, read=None, write=60.0, pool=None))
            req = client.build_request("POST", f"https://openrouter.ai/api/v1/chat/completions", headers=headers, json=body)
            try:
                resp = await client.send(req, stream=True)
            except httpx.HTTPError as exc:
                await client.aclose()
                latency = int((time.perf_counter() - started) * 1000)
                add_log(req_model, target_model, key_name, 502, latency, str(exc))
                last_error = str(exc)
                continue

            if resp.status_code in RETRYABLE_STATUSES and idx < len(keys) - 1:
                err_bytes = await resp.aread()
                await resp.aclose()
                await client.aclose()
                latency = int((time.perf_counter() - started) * 1000)
                last_status = resp.status_code
                last_error = err_bytes.decode("utf-8", errors="replace")[:300]
                add_log(req_model, target_model, key_name, resp.status_code, latency, "failover -> next key")
                continue

            latency = int((time.perf_counter() - started) * 1000)
            add_log(req_model, target_model, key_name, resp.status_code, latency, "stream")

            async def stream_gen(r=resp, c=client):
                queue = asyncio.Queue()
                stop_event = asyncio.Event()

                async def heartbeat():
                    while not stop_event.is_set():
                        try:
                            await asyncio.wait_for(stop_event.wait(), timeout=15.0)
                        except asyncio.TimeoutError:
                            if not stop_event.is_set():
                                await queue.put(b": keep-alive\n\n")

                async def upstream_reader():
                    try:
                        async for chunk in r.aiter_bytes():
                            process_chunk_tokens(chunk)
                            await queue.put(chunk)
                    except (httpx.TimeoutException, httpx.RemoteProtocolError, httpx.ReadTimeout, httpx.HTTPError) as exc:
                        error_payload = json.dumps(
                            {"error": {"message": f"Upstream error: {type(exc).__name__}: {str(exc)[:200]}", "type": "upstream_error"}}
                        )
                        await queue.put(f"data: {error_payload}\n\n".encode("utf-8"))
                        await queue.put(b"data: [DONE]\n\n")
                    except Exception as exc:
                        error_payload = json.dumps(
                            {"error": {"message": f"Upstream error: {str(exc)[:200]}", "type": "upstream_error"}}
                        )
                        await queue.put(f"data: {error_payload}\n\n".encode("utf-8"))
                        await queue.put(b"data: [DONE]\n\n")
                    finally:
                        await queue.put(None)

                reader_task = asyncio.create_task(upstream_reader())
                heartbeat_task = asyncio.create_task(heartbeat())

                try:
                    while True:
                        item = await queue.get()
                        if item is None:
                            break
                        yield item
                except asyncio.CancelledError:
                    stop_event.set()
                    reader_task.cancel()
                    heartbeat_task.cancel()
                    try:
                        await reader_task
                    except asyncio.CancelledError:
                        pass
                    try:
                        await heartbeat_task
                    except asyncio.CancelledError:
                        pass
                    raise
                finally:
                    stop_event.set()
                    if not reader_task.done():
                        reader_task.cancel()
                    if not heartbeat_task.done():
                        heartbeat_task.cancel()
                    try:
                        await r.aclose()
                    except Exception:
                        pass
                    try:
                        await c.aclose()
                    except Exception:
                        pass

            return StreamingResponse(
                stream_gen(),
                status_code=resp.status_code,
                media_type=resp.headers.get("content-type", "text/event-stream"),
            )

        try:
            async with httpx.AsyncClient(timeout=httpx.Timeout(connect=30.0, read=None, write=60.0, pool=None)) as client:
                resp = await client.post(f"https://openrouter.ai/api/v1/chat/completions", headers=headers, json=body)
        except httpx.HTTPError as exc:
            latency = int((time.perf_counter() - started) * 1000)
            add_log(req_model, target_model, key_name, 502, latency, str(exc))
            last_error = str(exc)
            continue

        latency = int((time.perf_counter() - started) * 1000)
        if resp.status_code in RETRYABLE_STATUSES and idx < len(keys) - 1:
            last_status = resp.status_code
            last_error = resp.text[:300]
            add_log(req_model, target_model, key_name, resp.status_code, latency, "failover -> next key")
            continue

        add_log(req_model, target_model, key_name, resp.status_code, latency, "ok" if resp.is_success else "error")
        try:
            _resp_data = resp.json()
            global _total_tokens_used
            _total_tokens_used += extract_usage_tokens(_resp_data)
        except Exception:
            _resp_data = {}
        return JSONResponse(content=_resp_data, status_code=resp.status_code)

    raise HTTPException(status_code=last_status, detail=last_error)


async def chat_completions_multi(request: Request):
    cfg = load_config()
    verify_gateway_auth(request, cfg)
    body = await request.json()
    req_model = body.get("model", "openrouter/free")
    cascade_routes = cfg.get("cascade_routes", {})

    # Check if req_model or its alias points to a cascade preset
    target_model = resolve_model(req_model, cfg)
    cascade_key = req_model if req_model in cascade_routes else (target_model if target_model in cascade_routes else None)
    is_stream = bool(body.get("stream", False))

    messages = body.get("messages") or []
    if isinstance(messages, list) and messages:
        trimmed_msgs, trim_stats = trim_messages(messages, cfg.get("history_trimmer"))
        body["messages"] = trimmed_msgs
        if trim_stats.get("saved_chars", 0) > 0:
            add_log(
                req_model,
                target_model,
                "trimmer",
                200,
                0,
                f"saved {trim_stats['saved_chars']} chars (~{trim_stats['est_tokens_saved']} tok)",
            )

    providers_map: Dict[str, BaseProvider] = {}
    healthy_providers: List[BaseProvider] = []
    for p in cfg.get("providers", []):
        prov = create_provider(p.get("name", "unknown"), p)
        if prov.healthy:
            providers_map[prov.name] = prov
            healthy_providers.append(prov)
    healthy_providers.sort(key=lambda x: (x.priority, x.name))

    route_steps: List[Tuple[BaseProvider, str]] = []
    is_cascade = bool(cascade_key)

    if cascade_key:
        for step in cascade_routes.get(cascade_key, []):
            pname = step.get("provider", "")
            smodel = step.get("model", "")
            prov = providers_map.get(pname)
            if prov and smodel:
                route_steps.append((prov, smodel))
    else:
        model_registry = cfg.get("model_registry", {})
        preferred = model_registry.get(target_model, {}).get("provider")
        matched: List[BaseProvider] = []

        if preferred and preferred in providers_map:
            matched.append(providers_map[preferred])

        for prov in healthy_providers:
            if prov in matched:
                continue
            if prov.models and prov.supports_model(target_model):
                matched.append(prov)

        if not matched:
            for prov in healthy_providers:
                if target_model.endswith(":free") and prov.name != "openrouter":
                    continue
                if target_model.startswith("gemini-") and prov.compatible != "google":
                    continue
                matched.append(prov)

        route_steps = [(prov, target_model) for prov in matched]

    if not route_steps:
        raise HTTPException(status_code=503, detail=f"No healthy provider available for model '{req_model}'")

    failover_on = set(cfg.get("failover_on", [401, 402, 403, 408, 429, 500, 502, 503, 504]))
    key_cooldown_mins = int(cfg.get("key_cooldown_minutes", 5))
    max_retries = int(cfg.get("max_retries_per_provider", 0))

    last_status = 502
    last_error = "All providers and keys failed"

    for provider, step_model in route_steps:
        keys_to_try = provider.healthy_keys()
        if max_retries > 0:
            keys_to_try = keys_to_try[:max_retries]

        for key in keys_to_try:
            step_body = dict(body)
            step_body["model"] = step_model
            try:
                url, headers, json_body = await provider.build_request(step_body, key)
            except Exception as exc:
                last_error = str(exc)
                last_status = 500
                continue

            started = time.perf_counter()

            if is_stream:
                client = httpx.AsyncClient(timeout=httpx.Timeout(connect=30.0, read=None, write=60.0, pool=None))
                req = client.build_request("POST", url, headers=headers, json=json_body)
                try:
                    resp = await client.send(req, stream=True)
                except httpx.HTTPError as exc:
                    await client.aclose()
                    latency = int((time.perf_counter() - started) * 1000)
                    add_log(req_model, step_model, provider.name, 502, latency, str(exc)[:100])
                    last_error = str(exc)
                    last_status = 502
                    continue

                if resp.status_code in failover_on:
                    err_bytes = await resp.aread()
                    await resp.aclose()
                    await client.aclose()
                    latency = int((time.perf_counter() - started) * 1000)
                    last_status = resp.status_code
                    last_error = err_bytes.decode("utf-8", errors="replace")[:300]
                    cd_mins = 30 if resp.status_code in (401, 403) else key_cooldown_mins
                    provider.set_key_cooldown(key, cd_mins)
                    add_log(req_model, step_model, provider.name, resp.status_code, latency, "failover -> next key")
                    continue

                if is_cascade and resp.status_code in MODEL_STEP_SKIP_STATUSES:
                    err_bytes = await resp.aread()
                    await resp.aclose()
                    await client.aclose()
                    latency = int((time.perf_counter() - started) * 1000)
                    last_status = resp.status_code
                    last_error = err_bytes.decode("utf-8", errors="replace")[:300]
                    add_log(req_model, step_model, provider.name, resp.status_code, latency, "skip model -> next step")
                    break

                if not resp.is_success:
                    err_bytes = await resp.aread()
                    await resp.aclose()
                    await client.aclose()
                    latency = int((time.perf_counter() - started) * 1000)
                    add_log(req_model, step_model, provider.name, resp.status_code, latency, "error")
                    try:
                        err_json = json.loads(err_bytes.decode("utf-8", errors="replace"))
                    except Exception:
                        err_json = {"error": {"message": err_bytes.decode("utf-8", errors="replace")[:300]}}
                    return JSONResponse(content=err_json, status_code=resp.status_code)

                latency = int((time.perf_counter() - started) * 1000)
                provider.clear_key_cooldown(key)
                add_log(req_model, step_model, provider.name, resp.status_code, latency, "ok (stream)")

                async def stream_gen(p=provider, r=resp, c=client, m=step_model):
                    queue = asyncio.Queue()
                    stop_event = asyncio.Event()

                    async def heartbeat():
                        while not stop_event.is_set():
                            try:
                                await asyncio.wait_for(stop_event.wait(), timeout=15.0)
                            except asyncio.TimeoutError:
                                if not stop_event.is_set():
                                    await queue.put(b": keep-alive\n\n")

                    async def upstream_reader():
                        try:
                            async for chunk in p.stream_openai_chunks(r, m):
                                process_chunk_tokens(chunk)
                                await queue.put(chunk)
                        except (httpx.TimeoutException, httpx.RemoteProtocolError, httpx.ReadTimeout, httpx.HTTPError) as exc:
                            error_payload = json.dumps(
                                {"error": {"message": f"Upstream error: {type(exc).__name__}: {str(exc)[:200]}", "type": "upstream_error"}}
                            )
                            await queue.put(f"data: {error_payload}\n\n".encode("utf-8"))
                            await queue.put(b"data: [DONE]\n\n")
                        except Exception as exc:
                            error_payload = json.dumps(
                                {"error": {"message": f"Upstream error: {str(exc)[:200]}", "type": "upstream_error"}}
                            )
                            await queue.put(f"data: {error_payload}\n\n".encode("utf-8"))
                            await queue.put(b"data: [DONE]\n\n")
                        finally:
                            await queue.put(None)

                    reader_task = asyncio.create_task(upstream_reader())
                    heartbeat_task = asyncio.create_task(heartbeat())

                    try:
                        while True:
                            item = await queue.get()
                            if item is None:
                                break
                            yield item
                    except asyncio.CancelledError:
                        stop_event.set()
                        reader_task.cancel()
                        heartbeat_task.cancel()
                        try:
                            await reader_task
                        except asyncio.CancelledError:
                            pass
                        try:
                            await heartbeat_task
                        except asyncio.CancelledError:
                            pass
                        raise
                    finally:
                        stop_event.set()
                        if not reader_task.done():
                            reader_task.cancel()
                        if not heartbeat_task.done():
                            heartbeat_task.cancel()
                        try:
                            await r.aclose()
                        except Exception:
                            pass
                        try:
                            await c.aclose()
                        except Exception:
                            pass

                return StreamingResponse(
                    stream_gen(),
                    status_code=resp.status_code,
                    media_type="text/event-stream",
                )

            # Non-streaming path
            try:
                async with httpx.AsyncClient(timeout=httpx.Timeout(connect=30.0, read=None, write=60.0, pool=None)) as client:
                    resp = await client.post(url, headers=headers, json=json_body)
            except httpx.HTTPError as exc:
                latency = int((time.perf_counter() - started) * 1000)
                add_log(req_model, step_model, provider.name, 502, latency, str(exc)[:100])
                last_error = str(exc)
                last_status = 502
                continue

            if resp.status_code in failover_on or provider.is_quota_exhausted(resp):
                latency = int((time.perf_counter() - started) * 1000)
                last_status = resp.status_code
                last_error = resp.text[:300] or f"HTTP {resp.status_code}"
                cd_mins = 30 if resp.status_code in (401, 403) else key_cooldown_mins
                provider.set_key_cooldown(key, cd_mins)
                add_log(req_model, step_model, provider.name, resp.status_code, latency, "failover -> next key")
                continue

            if is_cascade and resp.status_code in MODEL_STEP_SKIP_STATUSES:
                latency = int((time.perf_counter() - started) * 1000)
                last_status = resp.status_code
                last_error = resp.text[:300] or f"HTTP {resp.status_code}"
                add_log(req_model, step_model, provider.name, resp.status_code, latency, "skip model -> next step")
                break

            latency = int((time.perf_counter() - started) * 1000)
            if not resp.is_success:
                add_log(req_model, step_model, provider.name, resp.status_code, latency, "error")
                try:
                    return JSONResponse(content=resp.json(), status_code=resp.status_code)
                except Exception:
                    return JSONResponse(content={"error": {"message": resp.text[:300]}}, status_code=resp.status_code)

            provider.clear_key_cooldown(key)
            add_log(req_model, step_model, provider.name, resp.status_code, latency, "ok")
            try:
                normalized = await provider.parse_response(resp, step_model)
            except Exception:
                normalized = {"error": {"message": "Failed to parse provider response", "type": "provider_error"}}
            try:
                global _total_tokens_used
                _total_tokens_used += extract_usage_tokens(normalized)
            except Exception:
                pass
            return JSONResponse(content=normalized, status_code=resp.status_code)

    raise HTTPException(status_code=last_status, detail=last_error)


@app.get("/api/admin/state")
async def admin_state():
    cfg = load_config()
    gw_keys = []
    if cfg.get("gateway_api_key"):
        gw_keys.append({
            "name": "default (cline)",
            "key": cfg["gateway_api_key"],
            "masked": mask_key(cfg["gateway_api_key"]),
            "enabled": True,
            "legacy": True,
        })
    for k in cfg.get("gateway_keys", []):
        gw_keys.append({
            "name": k.get("name", "token"),
            "key": k.get("key", ""),
            "masked": mask_key(k.get("key", "")),
            "enabled": k.get("enabled", True),
            "legacy": False,
        })

    providers_state = []
    for p in cfg.get("providers", []):
        prov = create_provider(p.get("name", "unknown"), p)
        providers_state.append({
            "name": prov.name,
            "enabled": prov.enabled,
            "priority": prov.priority,
            "compatible": prov.compatible,
            "healthy": prov.healthy,
            "in_cooldown": prov.is_cooldown(),
            "key_count": len(prov.api_keys),
            "healthy_key_count": len(prov.healthy_keys()),
            "models": prov.models,
        })

    return {
        "base_url": f"http://localhost:{cfg.get('port', 38123)}/v1",
        "multi_provider_enabled": bool(cfg.get("multi_provider_enabled", False)),
        "gateway_keys": gw_keys,
        "providers": providers_state,
        "cascade_routes": cfg.get("cascade_routes", {}),
        "model_aliases": cfg.get("model_aliases", {}),
        "model_registry": cfg.get("model_registry", {}),
        "models": cfg.get("models", []),
        "logs": list(_recent_logs),
        "total_tokens_used": _total_tokens_used,
    }


@app.post("/api/admin/gateway-keys")
async def admin_generate_gateway_key(request: Request):
    try:
        data = await request.json()
    except Exception:
        data = {}
    name = (data.get("name") or "").strip() or f"app-{int(time.time()) % 10000}"
    new_key = f"sk-local-{secrets.token_hex(24)}"
    cfg = load_config()
    cfg.setdefault("gateway_keys", []).append({"name": name, "key": new_key, "enabled": True})
    save_config(cfg)
    return {"name": name, "key": new_key}


@app.delete("/api/admin/gateway-keys/{index}")
async def admin_delete_gateway_key(index: int):
    cfg = load_config()
    gw = cfg.get("gateway_keys", [])
    if 0 <= index < len(gw):
        gw.pop(index)
        save_config(cfg)
    return {"ok": True}


@app.post("/api/admin/providers")
async def admin_add_provider(request: Request):
    data = await request.json()
    name = data.get("name", "").strip()
    if not name:
        raise HTTPException(status_code=400, detail="Provider name required")
    cfg = load_config()
    cfg.setdefault("providers", [])
    for i, p in enumerate(cfg["providers"]):
        if p.get("name") == name:
            cfg["providers"][i] = data
            save_config(cfg)
            return {"ok": True, "updated": True}
    cfg["providers"].append(data)
    save_config(cfg)
    return {"ok": True, "updated": False}


@app.delete("/api/admin/providers/{name}")
async def admin_delete_provider(name: str):
    cfg = load_config()
    providers = cfg.get("providers", [])
    cfg["providers"] = [p for p in providers if p.get("name") != name]
    save_config(cfg)
    return {"ok": True}


@app.post("/api/admin/providers/{name}/toggle")
async def admin_toggle_provider(name: str):
    cfg = load_config()
    for p in cfg.get("providers", []):
        if p.get("name") == name:
            p["enabled"] = not p.get("enabled", False)
            save_config(cfg)
            return {"ok": True, "enabled": p["enabled"]}
    raise HTTPException(status_code=404, detail="Provider not found")


@app.post("/api/admin/model-registry")
async def admin_save_model_registry(request: Request):
    data = await request.json()
    cfg = load_config()
    registry = data.get("registry", {})
    cfg["model_registry"] = {k.strip(): v for k, v in registry.items() if k.strip()}
    save_config(cfg)
    return {"ok": True}


@app.post("/api/admin/multi-provider/toggle")
async def admin_toggle_multi_provider(request: Request):
    try:
        data = await request.json()
    except Exception:
        data = {}
    enabled = bool(data.get("enabled", True))
    cfg = load_config()
    cfg["multi_provider_enabled"] = enabled
    save_config(cfg)
    return {"ok": True, "multi_provider_enabled": enabled}


@app.post("/api/admin/sync-free-models")
async def admin_sync_free_models():
    async with httpx.AsyncClient(timeout=httpx.Timeout(connect=30.0, read=None, write=60.0, pool=None)) as client:
        resp = await client.get("https://openrouter.ai/api/v1/models")
    if not resp.is_success:
        raise HTTPException(status_code=resp.status_code, detail="Failed to fetch OpenRouter model catalog")
    data = resp.json().get("data", [])
    free_models = sorted({item["id"] for item in data if item.get("id") and is_free_model(item)})
    cfg = load_config()
    cfg["models"] = free_models
    save_config(cfg)
    return {"count": len(free_models), "models": free_models}


@app.post("/api/admin/clear-cooldowns")
async def admin_clear_cooldowns():
    _provider_cooldowns.clear()
    _key_cooldowns.clear()
    return {"ok": True}


@app.get("/api/admin/token-stats")
async def admin_token_stats():
    return {"total_tokens_used": _total_tokens_used}


@app.post("/api/admin/reset-tokens")
async def admin_reset_tokens():
    global _total_tokens_used
    _total_tokens_used = 0
    return {"ok": True, "message": "Token counter direset"}


@app.post("/api/admin/sync-all-models")
async def admin_sync_all_models():
    cfg = load_config()
    sem = asyncio.Semaphore(4)
    all_working: List[str] = []
    report: Dict[str, Any] = {}

    async with httpx.AsyncClient(timeout=httpx.Timeout(connect=30.0, read=None, write=60.0, pool=None)) as client:
        for p in cfg.get("providers", []):
            if not p.get("enabled") or not p.get("api_keys"):
                continue
            pname = p["name"]
            base = p["base_url"]
            comp = p.get("compatible", "openai")
            keys = p["api_keys"]

            candidates: List[str] = []
            try:
                if comp == "google":
                    r = await client.get(f"{base}/models?key={keys[0]}")
                    if r.is_success:
                        for item in r.json().get("models", []):
                            if "generateContent" in item.get("supportedGenerationMethods", []):
                                mid = item.get("name", "").replace("models/", "", 1)
                                if ("gemini" in mid.lower() or "gemma" in mid.lower()) and "tts" not in mid.lower() and "image" not in mid.lower() and "transcribe" not in mid.lower():
                                    candidates.append(mid)
                else:
                    r = await client.get(f"{base}/models", headers={"Authorization": f"Bearer {keys[0]}"})
                    if r.is_success:
                        for item in r.json().get("data", []):
                            mid = item.get("id", "")
                            if not mid:
                                continue
                            if pname == "openrouter":
                                if is_free_model(item):
                                    candidates.append(mid)
                            else:
                                low = mid.lower()
                                if not any(b in low for b in ("whisper", "tts", "safeguard", "guard", "embed", "orpheus")):
                                    candidates.append(mid)
            except Exception:
                pass

            candidates = sorted(set(candidates))

            async def _probe(idx: int, mid: str) -> Optional[str]:
                async with sem:
                    res = await test_single_key(pname, base, comp, keys[idx % len(keys)], model=mid)
                    return mid if res.get("ok") else None

            results = await asyncio.gather(*(_probe(i, m) for i, m in enumerate(candidates)))
            working = [m for m in results if m]
            p["models"] = working
            all_working.extend(working)
            for m in working:
                cfg.setdefault("model_registry", {}).setdefault(m, {
                    "provider": pname,
                    "class": "medium",
                    "use_cases": ["auto-discovered"],
                })
            report[pname] = {"discovered": len(candidates), "working": len(working), "models": working}

    cfg["models"] = sorted(set(all_working))
    save_config(cfg)
    return {"total_working": len(cfg["models"]), "providers": report}


@app.post("/api/admin/test-models")
async def admin_test_models(request: Request):
    try:
        body = await request.json()
    except Exception:
        body = {}
    cfg = load_config()
    models = body.get("models") or cfg.get("models", [])
    keys = [k for k in cfg.get("openrouter_keys", []) if k.get("enabled", True) and k.get("key")]
    if not keys:
        raise HTTPException(status_code=400, detail="No active OpenRouter API keys to test")

    sem = asyncio.Semaphore(6)

    async def probe(client, entry, model_id):
        async with sem:
            started = time.perf_counter()
            headers = {
                "Authorization": f"Bearer {entry['key']}",
                "Content-Type": "application/json",
                "HTTP-Referer": "http://localhost:38123",
                "X-Title": "Local AI Gateway Test",
            }
            payload = {"model": model_id, "messages": [{"role": "user", "content": "Reply with OK"}], "max_tokens": 16}
            try:
                resp = await client.post("https://openrouter.ai/api/v1/chat/completions", headers=headers, json=payload)
                latency = int((time.perf_counter() - started) * 1000)
                if resp.is_success:
                    j = resp.json()
                    choices = j.get("choices") or []
                    msg = choices[0].get("message", {}) if choices else {}
                    replied = bool(msg.get("content") or msg.get("reasoning"))
                    return {"key": entry.get("name", "key"), "model": model_id, "ok": replied, "status": resp.status_code,
                            "latency_ms": latency, "detail": "Bisa balas" if replied else "Empty reply"}
                err_msg = ""
                try:
                    err_msg = resp.json().get("error", {}).get("message", "") or resp.text[:120]
                except Exception:
                    err_msg = resp.text[:120]
                return {"key": entry.get("name", "key"), "model": model_id, "ok": False, "status": resp.status_code,
                        "latency_ms": latency, "detail": err_msg[:120]}
            except httpx.HTTPError as exc:
                latency = int((time.perf_counter() - started) * 1000)
                return {"key": entry.get("name", "key"), "model": model_id, "ok": False, "status": 0,
                        "latency_ms": latency, "detail": str(exc)[:120]}

    async with httpx.AsyncClient(timeout=httpx.Timeout(connect=30.0, read=None, write=60.0, pool=None)) as client:
        tasks = [probe(client, entry, m) for m in models for entry in keys]
        results = await asyncio.gather(*tasks)

    return {"keys": [k.get("name", "key") for k in keys], "models": models, "results": results}


@app.post("/api/admin/keys")
async def admin_add_keys(request: Request):
    data = await request.json()
    raw_keys = [line.strip() for line in data.get("keys_text", "").splitlines() if line.strip()]
    cfg = load_config()
    existing = {k["key"] for k in cfg.get("openrouter_keys", [])}
    added = 0
    for k in raw_keys:
        if k not in existing:
            idx = len(cfg["openrouter_keys"]) + 1
            cfg["openrouter_keys"].append({"name": f"openrouter-{idx}", "key": k, "enabled": True})
            existing.add(k)
            added += 1
    save_config(cfg)
    return {"added": added, "total": len(cfg["openrouter_keys"])}


@app.post("/api/admin/keys/{index}/toggle")
async def admin_toggle_key(index: int):
    cfg = load_config()
    keys = cfg.get("openrouter_keys", [])
    if 0 <= index < len(keys):
        keys[index]["enabled"] = not keys[index].get("enabled", True)
        save_config(cfg)
    return {"ok": True}


@app.delete("/api/admin/keys/{index}")
async def admin_delete_key(index: int):
    cfg = load_config()
    keys = cfg.get("openrouter_keys", [])
    if 0 <= index < len(keys):
        keys.pop(index)
        save_config(cfg)
    return {"ok": True}


@app.post("/api/admin/aliases")
async def admin_save_aliases(request: Request):
    data = await request.json()
    cfg = load_config()
    cfg["model_aliases"] = {k.strip(): v.strip() for k, v in data.get("aliases", {}).items() if k.strip() and v.strip()}
    save_config(cfg)
    return {"ok": True}


@app.post("/api/admin/keys/bulk-add")
async def admin_bulk_add_keys(request: Request):
    data = await request.json()
    raw_input = data.get("keys_text", "")
    if not raw_input.strip():
        raise HTTPException(status_code=400, detail="Masukkan minimal 1 API key")

    raw_lines = [line.strip() for line in raw_input.splitlines() if line.strip()]

    cfg = load_config()
    existing_keys: set[str] = set()
    for p in cfg.get("providers", []):
        for k in p.get("api_keys", []):
            existing_keys.add(k)
    for k in cfg.get("openrouter_keys", []):
        existing_keys.add(k["key"])

    results: List[Dict[str, Any]] = []
    added_count = 0
    skipped_count = 0

    for line in raw_lines:
        cleaned = line
        if cleaned.upper().startswith("API "):
            cleaned = cleaned[4:].strip()

        if not cleaned:
            continue

        provider_name, base_url, compatible = detect_provider_from_key(cleaned)

        if not provider_name:
            results.append({
                "key": line,
                "masked": mask_key(line),
                "provider": "unknown",
                "ok": False,
                "status": 0,
                "latency_ms": 0,
                "detail": "Format tidak dikenal",
            })
            skipped_count += 1
            continue

        if cleaned in existing_keys:
            results.append({
                "key": cleaned,
                "masked": mask_key(cleaned),
                "provider": provider_name,
                "ok": False,
                "status": 0,
                "latency_ms": 0,
                "detail": "Duplikat - sudah ada di database",
            })
            skipped_count += 1
            continue

        test_result = await test_single_key(provider_name, base_url, compatible, cleaned)

        if test_result["ok"]:
            provider_found = False
            for p in cfg["providers"]:
                if p["name"] == provider_name:
                    p["api_keys"].append(cleaned)
                    p["enabled"] = True
                    provider_found = True
                    break
            if not provider_found:
                cfg.setdefault("providers", []).append({
                    "name": provider_name,
                    "enabled": True,
                    "priority": len(cfg["providers"]) + 1,
                    "base_url": base_url,
                    "compatible": compatible,
                    "api_keys": [cleaned],
                    "models": [],
                    "key_index": 0,
                })

            existing_keys.add(cleaned)
            added_count += 1
            results.append({
                "key": cleaned,
                "masked": test_result["masked"],
                "provider": provider_name,
                "ok": True,
                "status": test_result["status"],
                "latency_ms": test_result["latency_ms"],
                "detail": test_result["detail"],
            })
        else:
            results.append({
                "key": cleaned,
                "masked": test_result["masked"],
                "provider": provider_name,
                "ok": False,
                "status": test_result["status"],
                "latency_ms": test_result["latency_ms"],
                "detail": test_result["detail"],
            })

    save_config(cfg)
    return {
        "added": added_count,
        "skipped": skipped_count,
        "total_processed": len(raw_lines),
        "results": results,
    }


@app.post("/api/admin/import-openrouter-keys")
async def admin_import_openrouter_keys(request: Request):
    cfg = load_config()
    or_keys = cfg.get("openrouter_keys", [])
    if not or_keys:
        return {"added": 0, "message": "Tidak ada kunci OpenRouter lama untuk diimport"}

    existing_keys: set[str] = set()
    for p in cfg.get("providers", []):
        for k in p.get("api_keys", []):
            existing_keys.add(k)

    added = 0
    for entry in or_keys:
        key = entry.get("key", "").strip()
        if not key or key in existing_keys:
            continue
        provider_found = False
        for p in cfg["providers"]:
            if p["name"] == "openrouter" and p.get("compatible") == "openai":
                p["api_keys"].append(key)
                p["enabled"] = True
                provider_found = True
                break
        if not provider_found:
            cfg.setdefault("providers", []).append({
                "name": "openrouter",
                "enabled": True,
                "priority": 1,
                "base_url": "https://openrouter.ai/api/v1",
                "compatible": "openai",
                "api_keys": [key],
                "models": [],
                "key_index": 0,
            })
        existing_keys.add(key)
        added += 1

    save_config(cfg)
    return {"added": added, "message": f"Berhasil import {added} kunci dari OpenRouter lama"}


DASHBOARD_HTML = """<!doctype html>
<html lang="id">
<head>
<meta charset="utf-8">
<title>Multi-Provider AI Gateway</title>
<style>
  body { font-family: system-ui, sans-serif; background: #0f1117; color: #e5e7eb; max-width: 1100px; margin: 28px auto; padding: 0 16px; }
  h1 { font-size: 20px; margin-bottom: 4px; }
  .sub { color: #9ca3af; font-size: 13px; margin-bottom: 20px; }
  .card { background: #181b24; border: 1px solid #2a2f3d; border-radius: 10px; padding: 16px; margin-bottom: 16px; }
  .card h2 { font-size: 15px; margin: 0 0 12px; color: #93c5fd; }
  textarea, input, select { width: 100%; box-sizing: border-box; background: #0f1117; color: #e5e7eb; border: 1px solid #374151; border-radius: 6px; padding: 8px 10px; font-family: monospace; font-size: 13px; }
  button { background: #2563eb; color: #fff; border: 0; border-radius: 6px; padding: 7px 14px; cursor: pointer; font-size: 13px; }
  button:disabled { opacity: 0.5; cursor: wait; }
  button.sec { background: #374151; }
  button.green { background: #15803d; }
  button.red { background: #991b1b; }
  table { width: 100%; border-collapse: collapse; font-size: 13px; }
  th, td { text-align: left; padding: 7px 8px; border-bottom: 1px solid #262b38; vertical-align: top; }
  .row { display: flex; gap: 8px; margin-bottom: 8px; align-items: center; flex-wrap: wrap; }
  .ok { color: #4ade80; } .bad { color: #f87171; } .muted { color: #9ca3af; font-size: 12px; }
  .label { font-weight: 600; font-size: 12px; text-transform: uppercase; letter-spacing: 0.05em; color: #6b7280; margin-bottom: 6px; }
  .badge { display: inline-block; padding: 2px 8px; border-radius: 4px; font-size: 11px; font-weight: 700; }
  .badge-green { background: #166534; color: #bbf7d0; }
  .badge-red { background: #7f1d1d; color: #fecaca; }
  .badge-yellow { background: #713f12; color: #fef3c7; }
  .switch { display: inline-flex; align-items: center; gap: 6px; margin-top: 6px; }
  .switch input { width: 44px; height: 24px; background: #374151; border-radius: 12px; border: none; cursor: pointer; appearance: none; position: relative; }
  .switch input:checked { background: #15803d; }
  .switch input:checked::after { content: ''; position: absolute; left: 20px; top: 2px; width: 20px; height: 20px; background: white; border-radius: 50%; }
  .switch input::after { content: ''; position: absolute; left: 2px; top: 2px; width: 20px; height: 20px; background: white; border-radius: 50%; transition: 0.2s; }
  .switch input:checked::after { left: 22px; }
</style>
</head>
<body>
  <h1>Multi-Provider AI Gateway</h1>
  <div class="sub">Failover otomatis • OpenRouter, Groq, Google, NVIDIA, GitHub • Endpoint OpenAI Compatible</div>

  <div class="card">
    <h2>0. Mode Gateway</h2>
    <div class="row">
      <span class="label">Multi-Provider Failover</span>
      <label class="switch">
        <input type="checkbox" id="mpToggle">
      </label>
      <span id="mpStatus" class="muted"></span>
    </div>
    <div class="row" style="margin-top:8px;">
      <span>Base URL: <code id="baseUrl"></code></span>
      <button class="sec" onclick="copyText(document.getElementById('baseUrl').textContent, 'Base URL')">Copy Base URL</button>
    </div>
    <div class="row" style="margin-top:8px;">
      <input id="gwName" placeholder="Nama aplikasi (misal: cline, cursor)" style="flex:1">
      <button class="green" onclick="genGatewayKey()">+ Generate API Key Baru</button>
    </div>
    <div id="newGwBox" class="muted" style="margin-bottom:8px;"></div>
    <table id="gwTable"><thead><tr><th>Nama</th><th>API Key Gabungan</th><th>Aksi</th></tr></thead><tbody></tbody></table>
  </div>

  <div class="card">
    <h2>🪙 Total Token Terpakai</h2>
    <div class="row">
      <span class="label">Total Token (seluruh request)</span>
      <span id="totalTokens" class="badge badge-yellow">-</span>
      <button class="sec" onclick="resetTokens()">Reset Counter</button>
    </div>
    <div class="muted" style="margin-top:6px;">Token dihitung dari field <code>usage.total_tokens</code> atau <code>prompt_tokens + completion_tokens</code> dalam response provider.</div>
  </div>

  <div class="card">
    <h2>1. Pool Provider API</h2>
    <table id="providersTable"><thead><tr><th>Nama</th><th>Tipe</th><th>Prioritas</th><th>Status</th><th>Kunci</th><th>Aksi</th></tr></thead><tbody></tbody></table>
    <div class="row" style="margin-top:12px;">
      <input id="pName" placeholder="Nama provider (misal: groq)" style="flex:1">
      <input id="pBaseUrl" placeholder="Base URL" style="flex:1.5">
      <select id="pCompatible" style="flex:1">
        <option value="openai">OpenAI Compatible</option>
        <option value="google">Google Gemini</option>
      </select>
      <button class="sec" onclick="addProvider()">Simpan Provider</button>
    </div>
    <div class="row" style="margin-top:8px;">
      <textarea id="pKeys" rows="2" placeholder="API Key (satu per baris)..."></textarea>
      <input id="pModels" placeholder="Model (pisahkan koma)" style="flex:1; margin-left:8px;">
      <button class="sec" onclick="addProviderKeys()">Tambahkan Kunci & Model</button>
    </div>
    <div class="row" style="margin-top:12px;">
      <button class="sec" onclick="importOpenRouterKeys()">Import dari OpenRouter Keys Lama</button>
    </div>
    <div class="row" style="margin-top:8px;">
      <label class="label">Bulk Add & Test Semua Key (auto-clean)</label>
      <textarea id="bulkKeys" rows="4" placeholder="Masukkan banyak API key (satu per baris). Boleh ada teks seperti "API " atau baris acak, akan otomatis dibersihkan..."></textarea>
      <button class="green" onclick="bulkAddKeys()">Bulk Add & Test Semua Key</button>
    </div>
    <div id="bulkResult" style="margin-top:8px;"></div>
  </div>

  <div class="card">
    <h2>2. Model Registry & Alias</h2>
    <div class="row" style="margin-bottom:8px;">
      <input id="regModel" placeholder="Model ID (misal: gemini-1.5-flash)" style="flex:1">
      <input id="regProvider" placeholder="Provider (misal: google)" style="flex:1">
      <select id="regClass" style="flex:1">
        <option value="low">Low</option>
        <option value="medium">Medium</option>
        <option value="high">High</option>
      </select>
      <input id="regUse" placeholder="Use case (misal: cerita ringan)" style="flex:1.5">
      <button class="sec" onclick="addRegistryRow()">Simpan</button>
    </div>
    <table id="registryTable"><thead><tr><th>Model</th><th>Provider</th><th>Kelas</th><th>Use Case</th><th>Aksi</th></tr></thead><tbody></tbody></table>

    <div class="label" style="margin-top:16px;">Cascade Routes (Auto-Waterfall)</div>
    <table id="cascadeTable"><thead><tr><th>Preset</th><th>Urutan Fallback (Provider → Model)</th></tr></thead><tbody></tbody></table>

    <div class="label" style="margin-top:16px;">Alias Model (client pakai di Cline/Cursor)</div>
    <div id="aliasesBox"></div>
    <div class="row" style="margin-top:8px;">
      <button class="sec" onclick="addAliasRow('', '')">+ Tambah Alias</button>
      <button onclick="saveAliases()">Simpan Alias</button>
    </div>
    <div class="muted" style="margin-top:8px;">Catatan: Client masih bisa memilih semua model dari /models, tidak terbatas hanya pada alias.</div>
  </div>

  <div class="card">
    <h2>3. Test & Monitoring</h2>
    <div class="row">
      <button id="btnSyncAll" class="green" onclick="syncAllModels()">Sync & Filter Semua Provider</button>
      <button id="btnTest" class="sec" onclick="testAllModels()">Tes Model (OpenRouter Keys)</button>
      <button class="sec" onclick="syncFreeModels()">Deteksi Model Gratis OpenRouter</button>
      <button class="sec" onclick="clearCooldowns()">Reset Cooldown</button>
      <span id="testStatus" class="muted"></span>
    </div>
    <div style="overflow-x:auto; margin-top:8px;">
      <table id="modelsMatrix"><thead></thead><tbody></tbody></table>
    </div>
  </div>

  <div class="card">
    <h2>4. Log Request Terbaru</h2>
    <table id="logsTable"><thead><tr><th>Waktu</th><th>Model Request</th><th>Target</th><th>Provider</th><th>Status</th><th>Latency</th></tr></thead><tbody></tbody></table>
  </div>

<script>
let currentState = null;
let lastTestResults = [];

async function copyText(txt, label) {
  await navigator.clipboard.writeText(txt);
  document.getElementById('newGwBox').textContent = label + ' berhasil disalin!';
}

async function refresh() {
  const res = await fetch('/api/admin/state');
  const d = await res.json();
  currentState = d;
  document.getElementById('baseUrl').textContent = d.base_url;
  document.getElementById('mpToggle').checked = d.multi_provider_enabled;
  document.getElementById('mpStatus').textContent = d.multi_provider_enabled ? 'AKTIF (failover ON)' : 'NONAKTIF (mode legacy OpenRouter)';
  document.getElementById('totalTokens').textContent = d.total_tokens_used ?? '-';

  const gwt = document.querySelector('#gwTable tbody');
  let customIdx = 0;
  gwt.innerHTML = d.gateway_keys.map(g => {
    const idx = g.legacy ? -1 : customIdx++;
    return `<tr>
      <td>${g.name}</td>
      <td><code>${g.masked}</code></td>
      <td>
        <button class="sec" onclick="copyText('${g.key}', 'API Key ${g.name}')">Copy Key</button>
        ${g.legacy ? '' : `<button class="red" onclick="delGwKey(${idx})\">Hapus</button>`}
      </td>
    </tr>`;
  }).join('');

  const pt = document.querySelector('#providersTable tbody');
  pt.innerHTML = d.providers.map((p, i) => {
    const cls = p.healthy ? 'badge-green' : (p.in_cooldown ? 'badge-yellow' : 'badge-red');
    const txt = p.healthy ? 'Sehat' : (p.in_cooldown ? 'Cooldown' : 'Mati');
    return `<tr>
      <td>${p.name}</td>
      <td>${p.compatible}</td>
      <td>${p.priority}</td>
      <td><span class="badge ${cls}">${txt}</span></td>
      <td>${p.healthy_key_count ?? p.key_count}/${p.key_count} kunci (${(p.models || []).length} model)</td>
      <td>
        <button class="sec" onclick="toggleProvider('${p.name}')">${p.enabled ? 'Matikan' : 'Nyalakan'}</button>
        <button class="red" onclick="delProvider('${p.name}')">Hapus</button>
      </td>
    </tr>`;
  }).join('');

  const ct = document.querySelector('#cascadeTable tbody');
  ct.innerHTML = Object.entries(d.cascade_routes || {}).map(([preset, steps]) => {
    const chain = (steps || []).map(s => `<code>${s.provider}:${s.model}</code>`).join(' → ');
    return `<tr><td><code>${preset}</code></td><td>${chain}</td></tr>`;
  }).join('');

  const rt = document.querySelector('#registryTable tbody');
  rt.innerHTML = Object.entries(d.model_registry || {}).map(([m, v]) => {
    const cls = v.class === 'high' ? 'badge-red' : (v.class === 'medium' ? 'badge-yellow' : 'badge-green');
    return `<tr>
      <td><code>${m}</code></td>
      <td>${v.provider}</td>
      <td><span class="badge ${cls}">${v.class}</span></td>
      <td>${v.use_cases || '-'}</td>
      <td><button class="red" onclick="delRegistry('${m}')">Hapus</button></td>
    </tr>`;
  }).join('');

  const ab = document.getElementById('aliasesBox');
  if (!ab.dataset.dirty) {
    ab.innerHTML = '';
    Object.entries(d.model_aliases || {}).forEach(([k, v]) => addAliasRow(k, v));
  }

  const lt = document.querySelector('#logsTable tbody');
  lt.innerHTML = d.logs.map(l => `
    <tr>
      <td>${l.time}</td>
      <td><code>${l.requested_model}</code></td>
      <td><code>${l.target_model}</code></td>
      <td>${l.key}</td>
      <td class="${l.status < 400 ? 'ok' : 'bad'}">${l.status} ${l.note}</td>
      <td>${l.latency_ms} ms</td>
    </tr>`).join('');
}

async function resetTokens() {
  await fetch('/api/admin/reset-tokens', { method: 'POST' });
  refresh();
}

async function toggleMultiProvider() {
  const checked = document.getElementById('mpToggle').checked;
  await fetch('/api/admin/multi-provider/toggle', {
    method: 'POST',
    headers: {'Content-Type': 'application/json'},
    body: JSON.stringify({enabled: checked})
  });
  refresh();
}

async function genGatewayKey() {
  const name = document.getElementById('gwName').value;
  const res = await fetch('/api/admin/gateway-keys', { method: 'POST', headers: {'Content-Type':'application/json'}, body: JSON.stringify({name}) });
  const d = await res.json();
  document.getElementById('gwName').value = '';
  document.getElementById('newGwBox').innerHTML = 'Key baru dibuat (<span class="ok">' + d.name + '</span>): <code>' + d.key + '</code>';
  refresh();
}
async function delGwKey(i) { await fetch(`/api/admin/gateway-keys/${i}`, { method: 'DELETE' }); refresh(); }

async function addProvider() {
  const name = document.getElementById('pName').value;
  const baseUrl = document.getElementById('pBaseUrl').value;
  const compatible = document.getElementById('pCompatible').value;
  const res = await fetch('/api/admin/providers', {
    method: 'POST',
    headers: {'Content-Type':'application/json'},
    body: JSON.stringify({name, base_url: baseUrl, compatible, enabled: true, priority: 999, api_keys: [], models: []})
  });
  document.getElementById('pName').value = '';
  document.getElementById('pBaseUrl').value = '';
  refresh();
}

async function addProviderKeys() {
  const name = document.getElementById('pName').value;
  const keysText = document.getElementById('pKeys').value;
  const modelsText = document.getElementById('pModels').value;
  const keys = keysText.split('\\n').map(k => k.trim()).filter(Boolean);
  const models = modelsText.split(',').map(m => m.trim()).filter(Boolean);
  if (!name) return alert('Masukkan nama provider');
  await fetch('/api/admin/providers', {
    method: 'POST',
    headers: {'Content-Type':'application/json'},
    body: JSON.stringify({name, base_url: document.getElementById('pBaseUrl').value, compatible: document.getElementById('pCompatible').value, enabled: true, priority: 999, api_keys: keys, models: models})
  });
  document.getElementById('pKeys').value = '';
  document.getElementById('pModels').value = '';
  refresh();
}

async function delProvider(name) {
  await fetch(`/api/admin/providers/${encodeURIComponent(name)}`, { method: 'DELETE' });
  refresh();
}

async function toggleProvider(name) {
  await fetch(`/api/admin/providers/${encodeURIComponent(name)}/toggle`, { method: 'POST' });
  refresh();
}

async function importOpenRouterKeys() {
  const res = await fetch('/api/admin/import-openrouter-keys', { method: 'POST' });
  const d = await res.json();
  alert(d.message || 'Import selesai');
  refresh();
}

async function addRegistryRow() {
  const model = document.getElementById('regModel').value;
  const provider = document.getElementById('regProvider').value;
  const cls = document.getElementById('regClass').value;
  const use = document.getElementById('regUse').value;
  if (!model || !provider) return alert('Model dan provider wajib diisi');
  const res = await fetch('/api/admin/state');
  const d = await res.json();
  const reg = d.model_registry || {};
  reg[model] = {provider, class: cls, use_cases: use};
  await fetch('/api/admin/model-registry', {
    method: 'POST',
    headers: {'Content-Type':'application/json'},
    body: JSON.stringify({registry: reg})
  });
  document.getElementById('regModel').value = '';
  document.getElementById('regProvider').value = '';
  document.getElementById('regUse').value = '';
  refresh();
}

async function delRegistry(model) {
  const res = await fetch('/api/admin/state');
  const d = await res.json();
  const reg = d.model_registry || {};
  delete reg[model];
  await fetch('/api/admin/model-registry', {
    method: 'POST',
    headers: {'Content-Type':'application/json'},
    body: JSON.stringify({registry: reg})
  });
  refresh();
}

function addAliasRow(k, v) {
  const div = document.createElement('div');
  div.className = 'row alias-row';
  div.innerHTML = `<input oninput="document.getElementById('aliasesBox').dataset.dirty='1'" placeholder="Alias (misal gpt-4o)" value="${k}" style="flex:1"> <span>→</span> <input oninput="document.getElementById('aliasesBox').dataset.dirty='1'" placeholder="Model Tujuan" value="${v}" style="flex:2"> <button class="red" onclick="document.getElementById('aliasesBox').dataset.dirty='1';this.parentElement.remove()">x</button>`;
  document.getElementById('aliasesBox').appendChild(div);
}

async function saveAliases() {
  const aliases = {};
  document.querySelectorAll('.alias-row').forEach(r => {
    const [a, b] = r.querySelectorAll('input');
    if (a.value.trim() && b.value.trim()) aliases[a.value.trim()] = b.value.trim();
  });
  await fetch('/api/admin/aliases', { method: 'POST', headers: {'Content-Type':'application/json'}, body: JSON.stringify({aliases}) });
  document.getElementById('aliasesBox').dataset.dirty = '';
  refresh();
}

async function syncAllModels() {
  const btn = document.getElementById('btnSyncAll');
  const st = document.getElementById('testStatus');
  btn.disabled = true;
  st.textContent = 'Mendeteksi & menguji model aktif di semua provider...';
  try {
    const res = await fetch('/api/admin/sync-all-models', { method: 'POST' });
    const d = await res.json();
    const parts = Object.entries(d.providers || {}).map(([k, v]) => `${k}: ${v.working}/${v.discovered}`);
    st.textContent = `Selesai (${d.total_working} aktif) — ` + parts.join(', ');
    await refresh();
  } catch (e) {
    st.textContent = 'Error: ' + e.message;
  } finally {
    btn.disabled = false;
  }
}

async function clearCooldowns() {
  await fetch('/api/admin/clear-cooldowns', { method: 'POST' });
  document.getElementById('testStatus').textContent = 'Cooldown semua key & provider direset.';
  refresh();
}

async function syncFreeModels() {
  const btn = document.getElementById('btnTest');
  const st = document.getElementById('testStatus');
  btn.disabled = true;
  st.textContent = 'Mengambil daftar model gratis dari OpenRouter...';
  try {
    const res = await fetch('/api/admin/sync-free-models', { method: 'POST' });
    const d = await res.json();
    st.textContent = 'Terdeteksi ' + d.count + ' model gratis.';
    await refresh();
  } finally {
    btn.disabled = false;
  }
}

async function testAllModels() {
  const btn = document.getElementById('btnTest');
  const st = document.getElementById('testStatus');
  btn.disabled = true;
  st.textContent = 'Mengetes semua model...';
  try {
    const res = await fetch('/api/admin/test-models', { method: 'POST', headers: {'Content-Type':'application/json'}, body: '{}' });
    const d = await res.json();
    lastTestResults = d.results || [];
    const okCount = lastTestResults.filter(x => x.ok).length;
    st.textContent = 'Selesai: ' + okCount + '/' + lastTestResults.length + ' berhasil.';
    renderMatrix();
  } finally {
    btn.disabled = false;
  }
}

function renderMatrix() {
  if (!currentState) return;
  const thead = document.querySelector('#modelsMatrix thead');
  const tbody = document.querySelector('#modelsMatrix tbody');
  const providers = currentState.providers.filter(p => p.healthy).map(p => p.name);
  thead.innerHTML = `<tr><th>Model (${currentState.models.length})</th>${providers.map(k => `<th>${k}</th>`).join('')}<th>Aksi</th></tr>`;
  tbody.innerHTML = currentState.models.map(m => {
    const cells = providers.map(k => {
      const r = lastTestResults.find(x => x.model === m && x.key === k);
      if (!r) return '<td class="muted">Belum dites</td>';
      return r.ok ? `<td class="ok">OK (${r.latency_ms} ms)</td>` : `<td class="bad">${r.status || 'ERR'} Gagal</td>`;
    }).join('');
    return `<tr><td><code>${m}</code></td>${cells}<td><button class="sec" onclick="setAlias('${m}')">Set Alias</button></td></tr>`;
  }).join('');
}

async function setAlias(modelId) {
  const aliases = Object.assign({}, currentState.model_aliases, { 'gpt-4o': modelId });
  await fetch('/api/admin/aliases', { method: 'POST', headers: {'Content-Type':'application/json'}, body: JSON.stringify({aliases}) });
  document.getElementById('aliasesBox').dataset.dirty = '';
  refresh();
}

async function bulkAddKeys() {
  const textarea = document.getElementById('bulkKeys');
  const keysText = textarea.value;
  if (!keysText.trim()) return alert('Masukkan minimal 1 API key');

  const btn = document.querySelector('button[onclick="bulkAddKeys()"]');
  const resultDiv = document.getElementById('bulkResult');
  const origText = btn.textContent;
  btn.disabled = true;
  btn.textContent = 'Memproses...';

  try {
    const res = await fetch('/api/admin/keys/bulk-add', {
      method: 'POST',
      headers: {'Content-Type': 'application/json'},
      body: JSON.stringify({keys_text: keysText})
    });
    const d = await res.json();

    let html = `<div class="muted">Proses selesai: <span class="ok">${d.added} berhasil</span>, <span class="bad">${d.skipped} dilewati</span> dari ${d.total_processed} baris.</div>`;
    html += `<table><thead><tr><th>Key (disamarkan)</th><th>Provider</th><th>Status</th><th>Latency</th><th>Detail</th></tr></thead><tbody>`;
    d.results.forEach(r => {
      const cls = r.ok ? 'ok' : 'bad';
      const txt = r.ok ? 'AKTIF' : 'CACAT';
      html += `<tr>
        <td><code>${r.masked}</code></td>
        <td>${r.provider}</td>
        <td class="${cls}">${txt}</td>
        <td>${r.latency_ms} ms</td>
        <td>${r.detail}</td>
      </tr>`;
    });
    html += `</tbody></table>`;
    resultDiv.innerHTML = html;
    textarea.value = '';
    refresh();
  } catch (e) {
    resultDiv.innerHTML = `<div class="bad">Error: ${e.message}</div>`;
  } finally {
    btn.disabled = false;
    btn.textContent = origText;
  }
}

document.getElementById('mpToggle').addEventListener('change', toggleMultiProvider);
refresh();
setInterval(refresh, 5000);
</script>
</body>
</html>"""

@app.get("/", response_class=HTMLResponse)
async def dashboard():
    return DASHBOARD_HTML

if __name__ == "__main__":
    cfg = load_config()
    uvicorn.run(app, host=cfg.get("host", "127.0.0.1"), port=int(cfg.get("port", 38123)), log_level="warning", timeout_keep_alive=3600, timeout_graceful_shutdown=30)