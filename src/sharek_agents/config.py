import os
from dataclasses import dataclass, field
from pathlib import Path

from dotenv import load_dotenv

load_dotenv(Path(__file__).resolve().parents[2] / ".env")


@dataclass
class Settings:
    github_token: str = field(default_factory=lambda: os.environ.get("GITHUB_TOKEN", ""))
    openrouter_api_key: str = field(
        default_factory=lambda: os.environ.get("OPENROUTER_API_KEY", "")
    )
    groq_api_key: str = field(
        default_factory=lambda: os.environ.get("GROQ_API_KEY", "")
    )
    openrouter_model: str = field(
        default_factory=lambda: os.environ.get(
            "OPENROUTER_MODEL", "nvidia/nemotron-3-ultra-550b-a55b:free"
        )
    )
    default_model: str = field(
        default_factory=lambda: os.environ.get(
            "DEFAULT_MODEL", "nvidia/nemotron-3-ultra-550b-a55b:free"
        )
    )
    ai_provider: str = field(
        default_factory=lambda: os.environ.get("AI_PROVIDER", "openrouter")
    )
    ai_service_auth_token: str = field(
        default_factory=lambda: os.environ.get("AI_SERVICE_AUTH_TOKEN", "")
    )
    ai_skill_profile_timeout_seconds: float = field(
        default_factory=lambda: float(
            os.environ.get("AI_SKILL_PROFILE_TIMEOUT_SECONDS", "60")
        )
    )
    service_version: str = field(
        default_factory=lambda: os.environ.get("AI_SERVICE_VERSION", "0.1.0")
    )


settings = Settings()
