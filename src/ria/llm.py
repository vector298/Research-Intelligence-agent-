"""One door to any LLM that speaks the OpenAI format: Ollama, Groq and others."""
from functools import lru_cache
from openai import OpenAI
from pydantic import BaseModel
from ria.config import LLM_API_KEY, LLM_BASE_URL, LLM_MODEL, LLM_REASONING

@lru_cache(maxsize=1)
def client() -> OpenAI:
    return OpenAI(base_url=LLM_BASE_URL, api_key=LLM_API_KEY, timeout=300, max_retries=3)

def chat(system: str, user: str, schema: type[BaseModel] | None = None, max_tokens: int = 700):
    """Return text, or a filled-in schema object if you pass a Pydantic class."""
    extra = {}
    if schema:
        extra["response_format"] = {"type": "json_schema", "json_schema": {
            "name": schema.__name__, "schema": schema.model_json_schema()}}
    r = client().chat.completions.create(
        model=LLM_MODEL, temperature=0, max_tokens=max_tokens, reasoning_effort=LLM_REASONING,
        messages=[{"role": "system", "content": system}, {"role": "user", "content": user}], **extra)
    text = r.choices[0].message.content or ""
    return schema.model_validate_json(text) if schema else text.strip()