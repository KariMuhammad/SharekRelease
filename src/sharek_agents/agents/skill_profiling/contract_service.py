from __future__ import annotations

import asyncio
import json

from langchain_core.prompts import ChatPromptTemplate
from pydantic import ValidationError

from sharek_agents.agents.skill_profiling.contract_schemas import (
    FraudSignal,
    ModelSkillProfileAnalysis,
    RepositoryEvidenceCapsule,
    SkillProfileInput,
    SkillProfileResult,
)
from sharek_agents.common.llm import get_llm
from sharek_agents.config import settings


PROMPT_VERSION = "skill-profile-v1"
SCHEMA_VERSION = "skill-profile-result-v1"

SYSTEM_PROMPT = """You analyze only the repository evidence capsules supplied by Share-k.
Return structured skill candidates and fraud signals. Never crawl repositories,
invent evidence, or cite an evidenceId absent from the input.

For each skill:
- Use only languages, technologies, statistics, README excerpts, contribution
  activity, commit signals, and contributor authorship in the capsules.
- Cite at least one exact evidenceId from a capsule.
- Use proficiency beginner, intermediate, or advanced.
- Explain the concrete evidence and list material limitations.
- Do not treat repository-wide activity as contributor authorship.

Flag contradictions or suspicious authorship as fraud signals. Do not include
provider/model/version metadata; the service adds trusted audit metadata.
"""


class SkillProfileProviderError(Exception):
    pass


class SkillProfileProviderTimeout(SkillProfileProviderError):
    pass


def assess_evidence_quality(
    repositories: list[RepositoryEvidenceCapsule],
) -> str:
    authored = [
        repository
        for repository in repositories
        if repository.authorship.contribution_detected
        and (
            repository.authorship.total_commits > 0
            or repository.authorship.recent_commit_count > 0
            or bool(repository.authorship.matched_recent_commit_shas)
            or (
                repository.authorship.additions
                + repository.authorship.deletions
                > 0
            )
        )
    ]
    if not authored:
        return "weak"

    total_commits = sum(
        repository.authorship.total_commits for repository in authored
    )
    total_changes = sum(
        repository.authorship.additions + repository.authorship.deletions
        for repository in authored
    )
    evidenced_repositories = sum(
        bool(
            repository.languages
            or repository.technologies
            or repository.commit_signals
        )
        for repository in authored
    )

    if (
        len(authored) >= 2
        and total_commits >= 10
        and total_changes >= 500
        and evidenced_repositories >= 2
    ):
        return "strong"
    return "medium"


def _deterministic_fraud_signals(request: SkillProfileInput) -> list[FraudSignal]:
    signals: list[FraudSignal] = []
    for repository in request.selected_repositories:
        authorship = repository.authorship
        if authorship.github_login.casefold() != request.github_login.casefold():
            signals.append(
                FraudSignal(
                    code="github_login_mismatch",
                    severity="high",
                    message="Capsule authorship login does not match the requested contributor.",
                    repository_full_name=repository.full_name,
                )
            )
        if (
            authorship.contribution_detected
            and authorship.total_commits == 0
            and authorship.recent_commit_count == 0
            and not authorship.matched_recent_commit_shas
            and authorship.additions + authorship.deletions == 0
        ):
            signals.append(
                FraudSignal(
                    code="unsupported_contribution_claim",
                    severity="medium",
                    message=(
                        "Contribution was marked detected without authored commit "
                        "or change evidence."
                    ),
                    repository_full_name=repository.full_name,
                )
            )
    return signals


async def _invoke_model(request: SkillProfileInput) -> ModelSkillProfileAnalysis:
    prompt = ChatPromptTemplate.from_messages(
        [
            ("system", SYSTEM_PROMPT),
            ("human", "Analyze these evidence capsules:\n\n{evidence}"),
        ]
    )
    structured = get_llm().with_structured_output(ModelSkillProfileAnalysis)
    evidence = json.dumps(
        request.model_dump(mode="json", by_alias=True),
        ensure_ascii=False,
        indent=2,
    )
    result = await (prompt | structured).ainvoke({"evidence": evidence})
    return ModelSkillProfileAnalysis.model_validate(result)


def _validate_model_citations(
    analysis: ModelSkillProfileAnalysis, request: SkillProfileInput
) -> None:
    allowed_evidence_ids = {
        repository.evidence_id for repository in request.selected_repositories
    }
    allowed_repository_names = {
        repository.full_name for repository in request.selected_repositories
    }
    for skill in analysis.skills:
        if any(
            evidence_id not in allowed_evidence_ids
            for evidence_id in skill.evidence_ids
        ):
            raise SkillProfileProviderError("model cited an unknown evidence ID")
    for signal in analysis.fraud_signals:
        if (
            signal.repository_full_name is not None
            and signal.repository_full_name not in allowed_repository_names
        ):
            raise SkillProfileProviderError("model cited an unknown repository")


def _merge_fraud_signals(
    deterministic: list[FraudSignal], model_signals: list[FraudSignal]
) -> list[FraudSignal]:
    merged: list[FraudSignal] = []
    seen: set[tuple[str, str | None]] = set()
    for signal in [*deterministic, *model_signals]:
        key = (signal.code, signal.repository_full_name)
        if key not in seen:
            seen.add(key)
            merged.append(signal)
    return merged


async def generate_skill_profile(request: SkillProfileInput) -> SkillProfileResult:
    evidence_quality = assess_evidence_quality(request.selected_repositories)
    deterministic_signals = _deterministic_fraud_signals(request)

    if evidence_quality == "weak":
        return SkillProfileResult(
            skills=[],
            fraud_signals=deterministic_signals,
            evidence_quality="weak",
            recommendation="needs_more_evidence",
            provider=settings.ai_provider,
            model=settings.default_model,
            prompt_version=PROMPT_VERSION,
            schema_version=SCHEMA_VERSION,
            service_version=settings.service_version,
        )

    try:
        analysis = await asyncio.wait_for(
            _invoke_model(request),
            timeout=settings.ai_skill_profile_timeout_seconds,
        )
        analysis = ModelSkillProfileAnalysis.model_validate(analysis)
    except TimeoutError as exc:
        raise SkillProfileProviderTimeout("skill-profile provider timed out") from exc
    except (ValidationError, ValueError, TypeError) as exc:
        raise SkillProfileProviderError(
            "skill-profile provider returned malformed output"
        ) from exc
    except SkillProfileProviderError:
        raise
    except Exception as exc:
        raise SkillProfileProviderError("skill-profile provider failed") from exc

    _validate_model_citations(analysis, request)
    return SkillProfileResult(
        skills=analysis.skills,
        fraud_signals=_merge_fraud_signals(
            deterministic_signals, analysis.fraud_signals
        ),
        evidence_quality=evidence_quality,
        recommendation="pending_review",
        provider=settings.ai_provider,
        model=settings.default_model,
        prompt_version=PROMPT_VERSION,
        schema_version=SCHEMA_VERSION,
        service_version=settings.service_version,
    )
