"""Local model routes pixeloPDF can talk to over an OpenAI-compatible API.

LM Studio stays the default and the measured route. Ollama, OpenVINO Model
Server and a generic OpenAI-compatible server are optional: each keeps the same
base-URL + model-id shape, so the transport, retrieval cache and UI validation
stay one path. Provider metadata lives here so error text, Setup/Settings hints
and the API expose the same labels instead of scattering "LM Studio" strings.
"""

from __future__ import annotations

DEFAULT_PROVIDER = "lmstudio"
DEFAULT_HOSTED_PROVIDER = "ollama_cloud"

PROVIDERS: dict[str, dict[str, object]] = {
    "lmstudio": {
        "id": "lmstudio",
        "label": "LM Studio",
        "short_label": "LM Studio",
        "base_url": "http://127.0.0.1:1234/v1",
        "embed_model": "text-embedding-nomic-embed-text-v1.5",
        "answer_model": "qwen3.5-4b",
        "section_hint": "the local server both models use",
        "test_title": "Ask LM Studio which models are available",
        "test_label": "Test LM Studio",
        "answer_hint": (
            "The installed default is qwen3.5-4b. The id must match the model "
            "list in LM Studio, and a different model must be downloaded first."
        ),
        "embed_hint": (
            "Default text-embedding-nomic-embed-text-v1.5 (768 dimensions). "
            "The saved vectors record this model name; rebuild the text index "
            "after changing it."
        ),
        "base_url_hint": (
            "Default http://127.0.0.1:1234/v1. Start the server from "
            "Developer -> Local Server. Changing this does not copy any model."
        ),
        "start_hint": (
            "Start the LM Studio local server (Developer -> Local Server), "
            "then check again."
        ),
        "missing_hint": (
            "Download the missing model in LM Studio (My Models), then "
            "check again."
        ),
        "note": "LM Studio serves both models from one local OpenAI-compatible endpoint.",
        # LM Studio and Ollama both understand this flag to disable reasoning.
        "reasoning_effort": True,
    },
    "ollama": {
        "id": "ollama",
        "label": "Ollama",
        "short_label": "Ollama",
        "base_url": "http://127.0.0.1:11434/v1",
        "embed_model": "nomic-embed-text",
        "answer_model": "qwen3.5:4b",
        "section_hint": "Ollama's OpenAI-compatible endpoint",
        "test_title": "Ask Ollama which models are available",
        "test_label": "Test Ollama",
        "answer_hint": (
            "Use the Ollama tag, e.g. qwen3.5:4b. Run `ollama list` in a "
            "terminal to see downloaded tags."
        ),
        "embed_hint": (
            "Use the Ollama tag, e.g. nomic-embed-text. The saved vectors "
            "record this model name; rebuild the text index after changing it."
        ),
        "base_url_hint": (
            "Default http://127.0.0.1:11434/v1. Start Ollama with `ollama serve` "
            "or the tray app. Context length is an Ollama model setting, not a "
            "per-request option."
        ),
        "start_hint": "Start Ollama (`ollama serve` or the Ollama app), then check again.",
        "missing_hint": (
            "Pull the missing model in a terminal (`ollama pull <model>`), "
            "then check again."
        ),
        "note": (
            "Ollama's /v1 compatibility API serves models, embeddings and chat. "
            "Model names must be exact Ollama tags."
        ),
        "reasoning_effort": True,
    },
    "openvino": {
        "id": "openvino",
        "label": "OpenVINO Model Server",
        "short_label": "OpenVINO",
        "base_url": "http://127.0.0.1:8000/v3",
        "embed_model": None,
        "answer_model": None,
        "section_hint": "OpenVINO Model Server's OpenAI-compatible endpoint",
        "test_title": "Ask OpenVINO Model Server which models are available",
        "test_label": "Test OpenVINO",
        "answer_hint": (
            "Use the model name from your OVMS config.json; the Test button "
            "lists the exact ids the server exposes."
        ),
        "embed_hint": (
            "Use the embedding model name from OVMS. The saved vectors record "
            "this model name; rebuild the text index after changing it."
        ),
        "base_url_hint": (
            "Default http://127.0.0.1:8000/v3 (OVMS OpenAI-compatible API). "
            "Model names come from OVMS config.json."
        ),
        "start_hint": (
            "Start OpenVINO Model Server with your models/config.json, "
            "then check again."
        ),
        "missing_hint": (
            "Load the missing model in the OVMS config.json, then check again."
        ),
        "note": (
            "OpenVINO Model Server exposes OpenAI-compatible endpoints under "
            "/v3. Model ids are whatever names your OVMS config.json defines."
        ),
        # OVMS accepts standard OpenAI payloads, but reasoning_effort is not
        # documented for every served model, so leave it out for compatibility.
        "reasoning_effort": False,
    },
    "openai": {
        "id": "openai",
        "label": "OpenAI-compatible server",
        "short_label": "OpenAI API",
        "base_url": "http://127.0.0.1:8000/v1",
        "embed_model": None,
        "answer_model": None,
        "section_hint": "a custom OpenAI-compatible endpoint",
        "test_title": "Ask this OpenAI-compatible server which models are available",
        "test_label": "Test server",
        "answer_hint": (
            "Use the exact model id reported by your server's /models endpoint."
        ),
        "embed_hint": (
            "Use the embedding model id reported by your server. The saved "
            "vectors record this model name; rebuild the text index after "
            "changing it."
        ),
        "base_url_hint": (
            "Base URL of a local OpenAI-compatible server exposing /models, "
            "/embeddings and /chat/completions under this prefix."
        ),
        "start_hint": "Start your OpenAI-compatible server, then check again.",
        "missing_hint": "Load the missing model on the server, then check again.",
        "note": (
            "Any local OpenAI-compatible server works. Model ids and context "
            "limits are defined by that server."
        ),
        # Generic servers may reject an optional reasoning_effort field.
        "reasoning_effort": False,
    },
}


# Hosted answer-only routes. Text embeddings and page-image embeddings stay
# on this machine: these endpoints receive the answer prompt (retrieved pages
# plus the question) and nothing else. Each route is OpenAI-compatible with a
# Bearer API key; Ollama Cloud is chat-only, so its embedding calls are never
# routed here.
HOSTED_PROVIDERS: dict[str, dict[str, object]] = {
    "ollama_cloud": {
        "id": "ollama_cloud",
        "label": "Ollama Cloud",
        "short_label": "Ollama Cloud",
        "base_url": "https://ollama.com/v1",
        "requires_api_key": True,
        "section_hint": "hosted answer-only API",
        "test_title": "Ask Ollama Cloud which models are available",
        "test_label": "Test Ollama Cloud",
        "answer_hint": (
            "An Ollama Cloud model id from https://ollama.com/api/tags "
            "(for example gemma4:cloud). Ollama Cloud is chat-only, so the "
            "embedding model above stays local."
        ),
        "base_url_hint": (
            "Default https://ollama.com/v1. Create an API key at "
            "https://ollama.com/settings/keys and paste it here; it is stored "
            "only in this machine's settings.json or the environment."
        ),
        "key_hint": (
            "Ollama Cloud needs an API key. Create one at "
            "https://ollama.com/settings/keys, then paste it into the API key "
            "field and save."
        ),
        "missing_hint": (
            "Copy a chat model id from https://ollama.com/api/tags into the "
            "hosted model field, save, then check again."
        ),
        "note": (
            "Only the answer request goes to Ollama Cloud. Retrieved pages "
            "and the question are sent in that prompt; text and page-image "
            "embeddings stay on this machine."
        ),
        # Cloud models vary; leave reasoning_effort out so a strict deployment
        # does not reject an unknown option.
        "reasoning_effort": False,
    },
    "openai_compatible": {
        "id": "openai_compatible",
        "label": "OpenAI-compatible hosted API",
        "short_label": "Hosted API",
        "base_url": "",
        "requires_api_key": False,
        "section_hint": "any hosted OpenAI-compatible endpoint",
        "test_title": "Ask the hosted endpoint which models are available",
        "test_label": "Test hosted API",
        "answer_hint": (
            "The exact chat model id reported by the hosted endpoint's "
            "/models list. The embedding model above stays local."
        ),
        "base_url_hint": (
            "Base URL of the hosted OpenAI-compatible API, ending at /v1 or "
            "the provider's prefix. Only answer calls use it."
        ),
        "key_hint": (
            "Paste the API key if the endpoint requires Bearer "
            "authentication, save, then check again."
        ),
        "missing_hint": (
            "Use a model id the hosted endpoint lists, or load it in the "
            "provider's dashboard, save, then check again."
        ),
        "note": (
            "Only the answer request goes to this endpoint. Retrieved pages "
            "and the question are sent in that prompt; text and page-image "
            "embeddings stay on this machine."
        ),
        "reasoning_effort": False,
    },
}


def ids() -> tuple[str, ...]:
    return tuple(PROVIDERS)


def hosted_ids() -> tuple[str, ...]:
    return tuple(HOSTED_PROVIDERS)


def get(provider: str | None) -> dict[str, object]:
    """Metadata for ``provider``, falling back to the default for old files.

    Understands both local routes and hosted answer routes, so error text and
    labels use the same lookup for either.
    """
    key = str(provider or "").strip().lower()
    return PROVIDERS.get(key) or HOSTED_PROVIDERS.get(key) or PROVIDERS[DEFAULT_PROVIDER]


def hosted_get(provider: str | None) -> dict[str, object]:
    """Metadata for a hosted answer route, falling back to the default hosted one."""
    key = str(provider or "").strip().lower()
    return HOSTED_PROVIDERS.get(key) or HOSTED_PROVIDERS[DEFAULT_HOSTED_PROVIDER]


def label(provider: str | None) -> str:
    return str(get(provider)["label"])


def short_label(provider: str | None) -> str:
    return str(get(provider)["short_label"])


def supports_reasoning_effort(provider: str | None) -> bool:
    return bool(get(provider)["reasoning_effort"])


def choices() -> list[dict[str, object]]:
    """Provider metadata for the Settings page."""
    return [dict(PROVIDERS[key]) for key in ids()]


def hosted_choices() -> list[dict[str, object]]:
    """Hosted answer-route metadata for the Settings page."""
    return [dict(HOSTED_PROVIDERS[key]) for key in hosted_ids()]


def answer_target(config: dict) -> dict[str, object]:
    """Where the answer call goes, from saved settings.

    ``local`` uses the configured local provider and ``answer_model``.
    ``hosted`` uses only the hosted fields: its own provider, base URL, model
    and API key. Embedding endpoints are deliberately absent from this target;
    they are always read from the local fields.
    """
    route = str(config.get("answer_route") or "local").strip().lower()
    if route == "hosted":
        provider_id = str(
            config.get("hosted_provider") or DEFAULT_HOSTED_PROVIDER
        ).strip().lower()
        info = hosted_get(provider_id)
        return {
            "route": "hosted",
            "provider": str(info["id"]),
            "label": str(info["label"]),
            "base_url": str(config.get("hosted_base_url") or "").strip().rstrip("/"),
            "model": str(config.get("hosted_model") or "").strip(),
            "api_key": str(config.get("hosted_api_key") or "").strip(),
            "requires_api_key": bool(info.get("requires_api_key", False)),
        }
    provider_id = str(
        config.get("provider") or DEFAULT_PROVIDER
    ).strip().lower()
    return {
        "route": "local",
        "provider": provider_id,
        "label": label(provider_id),
        "base_url": str(config.get("base_url") or "").strip().rstrip("/"),
        "model": str(config.get("answer_model") or "").strip(),
        "api_key": "",
        "requires_api_key": False,
    }
