"""LLM instance management with multi-provider caching."""

from langchain_groq import ChatGroq
from langchain_openrouter import ChatOpenRouter

from sharek_agents.config import settings

_cache: dict[tuple[str, str], object] = {}


def get_llm(model: str | None = None):
    """Get a cached LLM instance for the configured provider and model."""
    provider = settings.ai_provider.lower().strip()
    model = model or settings.default_model
    cache_key = (provider, model)

    if cache_key in _cache:
        return _cache[cache_key]

    if provider == "groq":
        _cache[cache_key] = ChatGroq(
            model=model,
            api_key=settings.groq_api_key,
        )
        return _cache[cache_key]

    _cache[cache_key] = ChatOpenRouter(
        model=model,
        api_key=settings.openrouter_api_key,
        base_url="https://openrouter.ai/api/v1",
    )
    return _cache[cache_key]


def clear_cache() -> None:
    """Clear the LLM instance cache. Useful for testing."""
    _cache.clear()
