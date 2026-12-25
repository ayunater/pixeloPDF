"""One OpenAI-compatible client for local model servers.

LM Studio is the default route, with optional Ollama, OpenVINO Model Server and
generic OpenAI-compatible routes (see ``src/providers.py``). Each exposes the
same shape: ``GET <base>/models``, ``POST <base>/embeddings`` and
``POST <base>/chat/completions``. Embedding and answering both need the base URL
from settings, a timeout, and an error a human can act on. Keeping that in one
module stops the routes from drifting and gives the UI one thing to check.

The server runs on this machine. "Unavailable" therefore usually means the
server is closed, its local API is stopped, or the selected model is not loaded
yet, not a network outage. The error text names the configured route and what
to check.

A reasoning model can keep thinking before it writes a single answer token. On
routes that support it (LM Studio and Ollama) we ask for
``reasoning_effort: "none"`` by default because a grounded answer needs the
sources, not the trace, and thinking costs seconds on every question.
``think=True`` leaves the provider's default in place. Generic/OVMS routes omit
the field so a strict server does not reject an unknown option.
"""

from __future__ import annotations

import json
import urllib.error
import urllib.request

from src import providers


class LLMError(Exception):
    """Anything that stops a model call, with a message meant for a human."""


class LLMUnavailable(LLMError):
    """The server dropped the request or is not listening; retrying may work."""


def looks_transient(detail: str) -> bool:
    text = detail.lower()
    return any(
        marker in text
        for marker in ("connection", "reset", "closed", "eof", "device lost", "broken pipe")
    )


def _unreachable(
    base_url: str, reason: object, provider: str = providers.DEFAULT_PROVIDER
) -> LLMUnavailable:
    if isinstance(reason, TimeoutError):
        return _timed_out(base_url, 0, provider)
    return LLMUnavailable(
        f"cannot reach {providers.label(provider)} at {base_url} ({reason})."
    )


def _timed_out(
    url: str, timeout: float, provider: str = providers.DEFAULT_PROVIDER
) -> LLMUnavailable:
    """A read that ran past the setting, said in the words of the setting.

    socket timeouts surface either raw or wrapped in ``URLError``; the UI shows
    this text in the error box, so it names the knob instead of a traceback.
    """
    seconds = f" within {timeout:g} s" if timeout else ""
    return LLMUnavailable(
        f"{providers.label(provider)} did not finish{seconds} ({url}). "
        "The model may still be loading, or the machine is busy; "
        "raise Request timeout on the Settings page and try again."
    )


def _headers(api_key: str | None = None, extra: dict | None = None) -> dict:
    """JSON headers plus a Bearer token when a hosted route uses one."""
    headers = dict(extra or {})
    key = str(api_key or "").strip()
    if key:
        headers["Authorization"] = f"Bearer {key}"
    return headers


def get_json(
    url: str,
    timeout: float = 3.0,
    provider: str = providers.DEFAULT_PROVIDER,
    api_key: str = "",
) -> dict:
    """GET one JSON object, with the same error shape as the POST path."""
    target = url
    if str(api_key or "").strip():
        target = urllib.request.Request(url, headers=_headers(api_key), method="GET")
    try:
        with urllib.request.urlopen(target, timeout=timeout) as response:
            body = response.read()
    except urllib.error.HTTPError as exc:
        detail = exc.read().decode("utf-8", "replace").strip()
        raise LLMError(f"{url} returned HTTP {exc.code}: {detail[:300]}") from exc
    except urllib.error.URLError as exc:
        raise _unreachable(url, exc.reason, provider) from exc
    except TimeoutError as exc:
        raise _timed_out(url, timeout, provider) from exc
    try:
        return json.loads(body or b"{}")
    except json.JSONDecodeError as exc:
        raise LLMError(f"{url} returned something that is not JSON: {exc}") from exc


def post_json(
    url: str,
    payload: dict,
    timeout: float,
    provider: str = providers.DEFAULT_PROVIDER,
    api_key: str = "",
) -> dict:
    body = json.dumps(payload).encode("utf-8")
    request = urllib.request.Request(
        url,
        data=body,
        headers=_headers(api_key, {"Content-Type": "application/json"}),
        method="POST",
    )
    try:
        with urllib.request.urlopen(request, timeout=timeout) as response:
            return json.loads(response.read().decode("utf-8"))
    except urllib.error.HTTPError as exc:
        detail = exc.read().decode("utf-8", "replace").strip()
        message = f"{url} returned HTTP {exc.code}: {detail[:300]}"
        if exc.code >= 500 or looks_transient(detail):
            raise LLMUnavailable(message) from exc
        raise LLMError(message) from exc
    except urllib.error.URLError as exc:
        raise _unreachable(url, exc.reason, provider) from exc
    except TimeoutError as exc:
        raise _timed_out(url, timeout, provider) from exc
    except json.JSONDecodeError as exc:
        raise LLMError(f"{url} returned something that is not JSON: {exc}") from exc


def list_models(
    base_url: str,
    timeout: float = 3.0,
    provider: str = providers.DEFAULT_PROVIDER,
    api_key: str = "",
) -> list[str]:
    """The model ids the server exposes, for the Test and setup checks.

    OpenAI-compatible routes answer ``GET <base>/models`` with ``data`` entries
    carrying an ``id`` (or occasionally ``model``). Both LM Studio, Ollama's
    ``/v1`` API and OVMS' ``/v3`` API use that envelope.

    A missing server or a non-JSON reply becomes an ``LLMError`` with the same
    human-readable style as the chat path, so the UI has one error shape.
    """
    url = f"{base_url.rstrip('/')}/models"
    payload = get_json(url, timeout=timeout, provider=provider, api_key=api_key)
    items = payload.get("data", []) if isinstance(payload, dict) else payload
    names = []
    for item in items if isinstance(items, list) else []:
        if isinstance(item, dict):
            name = item.get("id") or item.get("model")
            if isinstance(name, str) and name:
                names.append(name)
    return sorted(set(names))


def _payload(
    messages: list[dict],
    *,
    model: str,
    stream: bool,
    options: dict | None,
    think: bool,
    provider: str = providers.DEFAULT_PROVIDER,
) -> dict:
    # OpenAI-compatible chat accepts temperature and output length at the top
    # level, not in an Ollama-style ``options`` bag. ``num_ctx`` is a model-load
    # setting there, so it is deliberately not forwarded per request.
    payload: dict = {
        "model": model,
        "messages": messages,
        "stream": stream,
    }
    if not think and providers.supports_reasoning_effort(provider):
        payload["reasoning_effort"] = "none"
    if options:
        if "temperature" in options:
            payload["temperature"] = options["temperature"]
        if "num_predict" in options:
            payload["max_tokens"] = options["num_predict"]
    return payload


def chat(
    messages: list[dict],
    *,
    model: str,
    base_url: str,
    timeout: float,
    options: dict | None = None,
    think: bool = False,
    provider: str = providers.DEFAULT_PROVIDER,
    api_key: str = "",
) -> str:
    """One non-streaming chat completion; returns the reply text only."""
    reply = post_json(
        f"{base_url.rstrip('/')}/chat/completions",
        _payload(
            messages,
            model=model,
            stream=False,
            options=options,
            think=think,
            provider=provider,
        ),
        timeout,
        provider=provider,
        api_key=api_key,
    )
    choices = reply.get("choices")
    message = choices[0].get("message") if isinstance(choices, list) and choices else None
    content = message.get("content") if isinstance(message, dict) else None
    if not isinstance(content, str) or not content.strip():
        raise LLMError(f"{model!r} returned an empty reply")
    return content.strip()


def chat_stream(
    messages: list[dict],
    *,
    model: str,
    base_url: str,
    timeout: float,
    options: dict | None = None,
    think: bool = False,
    provider: str = providers.DEFAULT_PROVIDER,
    api_key: str = "",
):
    """Yield reply text as it arrives, one piece at a time.

    OpenAI-compatible streaming is Server-Sent Events: each event is a line
    starting ``data:`` and holding one JSON object, and the stream ends with
    ``data: [DONE]``. Reasoning text, when enabled, arrives in
    ``delta.reasoning_content`` and is not part of the answer.

    Errors use the same mapping as :func:`post_json`: a dropped runner is
    retryable, a bad request is not.
    """
    url = f"{base_url.rstrip('/')}/chat/completions"
    request = urllib.request.Request(
        url,
        data=json.dumps(
            _payload(
                messages,
                model=model,
                stream=True,
                options=options,
                think=think,
                provider=provider,
            )
        ).encode("utf-8"),
        headers=_headers(
            api_key, {"Content-Type": "application/json", "Accept": "text/event-stream"}
        ),
        method="POST",
    )
    try:
        with urllib.request.urlopen(request, timeout=timeout) as response:
            for raw in response:
                line = raw.decode("utf-8", "replace").strip()
                if not line.startswith("data:"):
                    continue
                data = line[5:].strip()
                if data == "[DONE]":
                    break
                try:
                    event = json.loads(data)
                except json.JSONDecodeError as exc:
                    raise LLMError(
                        f"{url} streamed a data line that is not JSON: {exc}"
                    ) from exc

                detail = event.get("error")
                if detail:
                    message = f"{url} returned an error: {str(detail)[:300]}"
                    if looks_transient(str(detail)):
                        raise LLMUnavailable(message)
                    raise LLMError(message)

                choices = event.get("choices")
                delta = choices[0].get("delta") if isinstance(choices, list) and choices else None
                piece = delta.get("content") if isinstance(delta, dict) else None
                if isinstance(piece, str) and piece:
                    yield piece
    except urllib.error.HTTPError as exc:
        detail = exc.read().decode("utf-8", "replace").strip()
        message = f"{url} returned HTTP {exc.code}: {detail[:300]}"
        if exc.code >= 500 or looks_transient(detail):
            raise LLMUnavailable(message) from exc
        raise LLMError(message) from exc
    except urllib.error.URLError as exc:
        raise _unreachable(url, exc.reason, provider) from exc
    except TimeoutError as exc:
        raise _timed_out(url, timeout, provider) from exc
