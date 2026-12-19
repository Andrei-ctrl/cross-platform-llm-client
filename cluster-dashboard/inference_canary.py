"""Small stdlib-only inference canary probe for loaded llama-server models.

The probe sends a single deterministic OpenAI-compatible chat completion
request and converts every failure mode (HTTP errors, network failures,
timeouts, malformed JSON and empty completions) into a JSON-serializable
result dictionary instead of raising.  The opener is injectable so tests never
need to touch the network.
"""

from __future__ import annotations

import json
import time
import urllib.error
import urllib.request
from typing import Any, Mapping


def _result(
    *,
    ok: bool,
    model: str,
    latency_ms: float | None,
    completion_tokens: int | None = None,
    detail: str | None = None,
    error: str | None = None,
    http_status: int | None = None,
) -> dict[str, Any]:
    return {
        "ok": bool(ok),
        "model": model,
        "latency_ms": latency_ms,
        "completion_tokens": completion_tokens,
        "detail": detail,
        "error": error,
        "http_status": http_status,
    }


def _coerce_status(value: Any) -> int | None:
    if isinstance(value, bool) or value is None:
        return None
    if isinstance(value, int):
        return value
    try:
        return int(str(value).strip())
    except (TypeError, ValueError):
        return None


def _response_status(response: Any, fallback: Any = None) -> int | None:
    status = None
    try:
        status = getattr(response, "status", None)
    except Exception:  # noqa: BLE001 - defensive against exotic response objects
        status = None
    if status is None and fallback is not None:
        status = fallback
    if status is None:
        getcode = getattr(response, "getcode", None)
        if callable(getcode):
            try:
                status = getcode()
            except Exception:  # noqa: BLE001
                status = None
    return _coerce_status(status)


def _read_text(response: Any) -> str:
    raw = response.read()
    if raw is None:
        return ""
    if isinstance(raw, (bytes, bytearray)):
        return bytes(raw).decode("utf-8", errors="replace")
    if isinstance(raw, str):
        return raw
    return str(raw)


def _extract_error_message(text: str) -> str | None:
    if not text:
        return None
    clean = text.strip()
    if not clean:
        return None
    try:
        payload = json.loads(clean)
    except (ValueError, TypeError):
        return clean[:500]
    if isinstance(payload, Mapping):
        error = payload.get("error")
        if isinstance(error, Mapping):
            message = error.get("message") or error.get("detail")
            if message is not None:
                return str(message)
        if error is not None:
            return str(error)
        message = payload.get("message") or payload.get("detail")
        if message is not None:
            return str(message)
    return clean[:500]


def _http_error_detail(exc: urllib.error.HTTPError) -> str | None:
    try:
        raw = exc.read()
        if isinstance(raw, (bytes, bytearray)):
            text = bytes(raw).decode("utf-8", errors="replace")
        elif raw is None:
            text = ""
        else:
            text = str(raw)
    except Exception:  # noqa: BLE001 - reading an error body is best-effort
        text = ""
    message = _extract_error_message(text)
    if message:
        return message
    reason = getattr(exc, "reason", None)
    if reason:
        return str(reason)
    return None


def run_inference_canary(
    base_url: str,
    model: str,
    *,
    opener: Any = None,
    timeout: float = 30.0,
    max_tokens: int = 2,
) -> dict[str, Any]:
    """POST a tiny chat completion to ``base_url`` and report the outcome.

    Success requires HTTP 200 plus either a non-empty
    ``choices[0].message.content`` string or a positive
    ``usage.completion_tokens`` reported by the server.  Token counts are never
    fabricated; when the server does not report them the result contains
    ``completion_tokens=None``.
    """
    model_text = "" if model is None else str(model)
    started = time.monotonic()

    def elapsed_ms() -> float:
        return round(max(0.0, (time.monotonic() - started) * 1000.0), 3)

    try:
        max_tokens_value = int(max_tokens)
    except (TypeError, ValueError):
        return _result(
            ok=False,
            model=model_text,
            latency_ms=None,
            error="invalid max_tokens value",
        )

    url = f"{str(base_url or '').rstrip('/')}/v1/chat/completions"
    body = {
        "model": model_text,
        "messages": [{"role": "user", "content": "Reply with OK."}],
        "max_tokens": max_tokens_value,
        "temperature": 0,
        "stream": False,
    }
    try:
        encoded = json.dumps(body).encode("utf-8")
        request = urllib.request.Request(
            url,
            data=encoded,
            headers={
                "Content-Type": "application/json",
                "Accept": "application/json",
            },
            method="POST",
        )
    except Exception as exc:  # noqa: BLE001 - malformed URL/request must not raise
        return _result(
            ok=False,
            model=model_text,
            latency_ms=None,
            error=f"invalid canary request: {exc}",
        )

    open_fn = opener or urllib.request.urlopen
    try:
        response_handle = open_fn(request, timeout=timeout)
        if hasattr(response_handle, "__enter__"):
            with response_handle as response:
                status = _response_status(response)
                raw_text = _read_text(response)
        else:  # pragma: no cover - compatibility for minimal fake responses
            response = response_handle
            try:
                status = _response_status(response)
                raw_text = _read_text(response)
            finally:
                close = getattr(response, "close", None)
                if callable(close):
                    try:
                        close()
                    except Exception:  # noqa: BLE001
                        pass
    except urllib.error.HTTPError as exc:
        status = _coerce_status(getattr(exc, "code", None))
        if status is None:
            status = _coerce_status(getattr(exc, "status", None))
        detail = _http_error_detail(exc)
        error = f"HTTP {status}" if status is not None else "HTTP error"
        if detail:
            error = f"{error}: {detail}"
        return _result(
            ok=False,
            model=model_text,
            latency_ms=elapsed_ms(),
            completion_tokens=None,
            detail=detail,
            error=error,
            http_status=status,
        )
    except urllib.error.URLError as exc:
        reason = getattr(exc, "reason", exc)
        if isinstance(reason, TimeoutError) or "timed out" in str(reason).lower():
            error = f"timeout: {reason}"
        else:
            error = f"network error: {reason}"
        return _result(
            ok=False,
            model=model_text,
            latency_ms=elapsed_ms(),
            error=error,
            http_status=None,
        )
    except TimeoutError as exc:
        return _result(
            ok=False,
            model=model_text,
            latency_ms=elapsed_ms(),
            error=f"timeout: {exc}" if str(exc) else "timeout",
            http_status=None,
        )
    except OSError as exc:
        return _result(
            ok=False,
            model=model_text,
            latency_ms=elapsed_ms(),
            error=f"network error: {exc}",
            http_status=None,
        )
    except Exception as exc:  # noqa: BLE001 - never raise from the canary helper
        return _result(
            ok=False,
            model=model_text,
            latency_ms=elapsed_ms(),
            error=f"canary request failed: {exc}",
            http_status=None,
        )

    latency = elapsed_ms()
    if not isinstance(status, int):
        return _result(
            ok=False,
            model=model_text,
            latency_ms=latency,
            error="response missing HTTP status",
            http_status=None,
        )

    try:
        payload = json.loads(raw_text)
    except (json.JSONDecodeError, ValueError, TypeError) as exc:
        if status != 200:
            return _result(
                ok=False,
                model=model_text,
                latency_ms=latency,
                error=f"HTTP {status}",
                http_status=status,
            )
        return _result(
            ok=False,
            model=model_text,
            latency_ms=latency,
            error=f"invalid JSON response: {exc}",
            http_status=status,
        )

    if not isinstance(payload, Mapping):
        if status != 200:
            return _result(
                ok=False,
                model=model_text,
                latency_ms=latency,
                error=f"HTTP {status}",
                http_status=status,
            )
        return _result(
            ok=False,
            model=model_text,
            latency_ms=latency,
            error="malformed canary payload: expected JSON object",
            http_status=status,
        )

    if status != 200:
        detail = _extract_error_message(raw_text)
        error = f"HTTP {status}"
        if detail:
            error = f"{error}: {detail}"
        return _result(
            ok=False,
            model=model_text,
            latency_ms=latency,
            completion_tokens=None,
            detail=detail,
            error=error,
            http_status=status,
        )

    content_valid = False
    choices = payload.get("choices")
    if isinstance(choices, list) and choices:
        first = choices[0]
        if isinstance(first, Mapping):
            message = first.get("message")
            if isinstance(message, Mapping):
                content = message.get("content")
                if isinstance(content, str) and content.strip():
                    content_valid = True

    completion_tokens: int | None = None
    usage = payload.get("usage")
    if isinstance(usage, Mapping):
        raw_tokens = usage.get("completion_tokens")
        if (
            isinstance(raw_tokens, int)
            and not isinstance(raw_tokens, bool)
            and raw_tokens >= 0
        ):
            completion_tokens = raw_tokens

    if content_valid or (completion_tokens is not None and completion_tokens > 0):
        detail = (
            "canary completion received"
            if content_valid
            else "canary usage reported completion tokens"
        )
        return _result(
            ok=True,
            model=model_text,
            latency_ms=latency,
            completion_tokens=completion_tokens,
            detail=detail,
            error=None,
            http_status=status,
        )

    detail = "empty canary completion"
    return _result(
        ok=False,
        model=model_text,
        latency_ms=latency,
        completion_tokens=completion_tokens,
        detail=detail,
        error=detail,
        http_status=status,
    )


def canary_exception_message(exc: BaseException) -> str:
    """Return a short human-readable message for a canary exception."""
    if isinstance(exc, urllib.error.HTTPError):
        code = getattr(exc, "code", None)
        detail = _http_error_detail(exc)
        return f"HTTP {code}: {detail}" if detail else f"HTTP {code}"
    if isinstance(exc, urllib.error.URLError):
        return f"network error: {getattr(exc, 'reason', exc)}"
    if isinstance(exc, TimeoutError):
        return f"timeout: {exc}" if str(exc) else "timeout"
    return str(exc) or exc.__class__.__name__


__all__ = ["canary_exception_message", "run_inference_canary"]
