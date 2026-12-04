import json
import os
from types import SimpleNamespace

import ollama
from openai import OpenAI

PROVIDERS = ("ollama", "azure")


def get_provider() -> str:
    """Which model host to use, from the LLM_PROVIDER environment variable."""
    provider = os.environ.get("LLM_PROVIDER", "ollama").lower()
    if provider not in PROVIDERS:
        raise ValueError(f"LLM_PROVIDER must be one of {PROVIDERS}, got {provider!r}")
    return provider


def _azure_client() -> OpenAI:
    needed = ("AZURE_OPENAI_ENDPOINT", "AZURE_OPENAI_API_KEY", "AZURE_OPENAI_DEPLOYMENT")
    missing = [v for v in needed if not os.environ.get(v)]
    if missing:
        raise RuntimeError(f"LLM_PROVIDER=azure needs these environment variables: {missing}")
    return OpenAI(base_url=os.environ["AZURE_OPENAI_ENDPOINT"],
                  api_key=os.environ["AZURE_OPENAI_API_KEY"])


def _to_openai(messages: list) -> list[dict]:
    """Ollama-shaped history -> OpenAI-shaped. Our own reply objects become dicts,
    and a tool result gets the id of the call it answers."""
    out, last_id = [], None
    for m in messages:
        if isinstance(m, dict):
            if m["role"] == "tool":
                out.append({"role": "tool", "tool_call_id": last_id, "content": m["content"]})
            else:
                out.append(m)
            continue
        calls = [{"id": c.id, "type": "function",
                  "function": {"name": c.function.name,
                               "arguments": json.dumps(c.function.arguments)}}
                 for c in (m.tool_calls or [])]
        entry = {"role": "assistant", "content": m.content}
        if calls:
            entry["tool_calls"] = calls
            last_id = calls[0]["id"]
        out.append(entry)
    return out


def _azure_chat(messages, tools, format):
    kwargs = {}
    if tools:
        kwargs["tools"] = tools
    if format:
        kwargs["response_format"] = {"type": "json_schema",
                                     "json_schema": {"name": "extraction", "schema": format}}
    r = _azure_client().chat.completions.create(
        model=os.environ["AZURE_OPENAI_DEPLOYMENT"],
        messages=_to_openai(messages), temperature=0, **kwargs)
    m = r.choices[0].message
    calls = [SimpleNamespace(id=c.id,
                             function=SimpleNamespace(name=c.function.name,
                                                      arguments=json.loads(c.function.arguments)))
             for c in (m.tool_calls or [])]
    return SimpleNamespace(message=SimpleNamespace(content=m.content, tool_calls=calls))


def chat(model, messages, tools=None, format=None):
    """One door for every model call. Same shape back as ollama.chat."""
    if get_provider() == "ollama":
        return ollama.chat(model=model, messages=messages, tools=tools,
                           format=format, options={"temperature": 0})
    return _azure_chat(messages, tools, format)

EMBED_DEPLOYMENT_ENV = "AZURE_OPENAI_EMBED_DEPLOYMENT"


def embed_model_name() -> str:
    """The embedding model in use. It also names the index file, because
    vectors from two different models cannot be compared."""
    if get_provider() == "ollama":
        return "nomic-embed-text"
    name = os.environ.get(EMBED_DEPLOYMENT_ENV)
    if not name:
        raise RuntimeError(f"LLM_PROVIDER=azure needs {EMBED_DEPLOYMENT_ENV}")
    return name


def azure_embed(text: str) -> list[float]:
    r = _azure_client().embeddings.create(model=embed_model_name(), input=text)
    return r.data[0].embedding