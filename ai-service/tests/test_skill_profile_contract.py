import asyncio
import unittest
from copy import deepcopy
from unittest.mock import AsyncMock, patch

import httpx
from pydantic import ValidationError

from sharek_agents.agents.skill_profiling.contract_schemas import (
    ModelSkillProfileAnalysis,
    SkillProfileResult,
)
from sharek_agents.config import settings
from sharek_agents.main import app


AUTH_TOKEN = "contract-test-token-that-is-at-least-32-characters"

VALID_INPUT = {
    "contributorId": "user-1",
    "githubLogin": "sharek-dev",
    "generationId": "generation-1",
    "requestedAt": "2026-07-19T00:00:00.000Z",
    "selectedRepositories": [
        {
            "evidenceId": "github:sharek-dev/repository",
            "fullName": "sharek-dev/repository",
            "htmlUrl": "https://github.com/sharek-dev/repository",
            "private": False,
            "fork": False,
            "archived": False,
            "defaultBranch": "main",
            "owner": "sharek-dev",
            "description": None,
            "topics": [],
            "primaryLanguage": "TypeScript",
            "languages": {"TypeScript": 1000},
            "technologies": ["TypeScript"],
            "statistics": {},
            "readmeExcerpt": None,
            "contributionActivity": {},
            "commitSignals": {"recent": True},
            "authorship": {
                "githubLogin": "sharek-dev",
                "repositoryOwned": True,
                "recentCommitCount": 2,
                "totalCommits": 5,
                "additions": 200,
                "deletions": 20,
                "contributionDetected": True,
                "matchedRecentCommitShas": ["abc"],
            },
            "evidenceFailures": [],
        }
    ],
}

VALID_ANALYSIS = ModelSkillProfileAnalysis.model_validate(
    {
        "skills": [
            {
                "name": "TypeScript",
                "proficiency": "intermediate",
                "confidence": 0.8,
                "evidenceIds": ["github:sharek-dev/repository"],
                "evidenceSummary": "Authored TypeScript changes are present.",
                "limitations": [],
            }
        ],
        "fraudSignals": [],
    }
)


class SkillProfileContractTests(unittest.TestCase):
    def setUp(self) -> None:
        self.original_token = settings.ai_service_auth_token
        settings.ai_service_auth_token = AUTH_TOKEN

    def tearDown(self) -> None:
        settings.ai_service_auth_token = self.original_token

    @staticmethod
    def request(method: str, path: str, **kwargs) -> httpx.Response:
        async def send() -> httpx.Response:
            async with httpx.AsyncClient(
                transport=httpx.ASGITransport(app=app),
                base_url="http://test",
            ) as client:
                return await client.request(method, path, **kwargs)

        return asyncio.run(send())

    @staticmethod
    def auth_headers(token: str = AUTH_TOKEN) -> dict[str, str]:
        return {"Authorization": f"Bearer {token}"}

    def test_health_is_public(self) -> None:
        response = self.request("GET", "/health")
        self.assertEqual(response.status_code, 200)
        self.assertEqual(response.json(), {"status": "ok"})

    def test_generation_rejects_missing_and_incorrect_tokens(self) -> None:
        missing = self.request("POST", "/skill-profiles/generate", json=VALID_INPUT)
        incorrect = self.request(
            "POST",
            "/skill-profiles/generate",
            json=VALID_INPUT,
            headers=self.auth_headers("wrong-token"),
        )

        self.assertEqual(missing.status_code, 401)
        self.assertEqual(incorrect.status_code, 401)
        self.assertEqual(missing.headers["www-authenticate"], "Bearer")

    @patch(
        "sharek_agents.agents.skill_profiling.contract_service._invoke_model",
        new_callable=AsyncMock,
    )
    def test_valid_backend_dto_returns_compatible_response(
        self, invoke_model: AsyncMock
    ) -> None:
        invoke_model.return_value = VALID_ANALYSIS

        response = self.request(
            "POST",
            "/skill-profiles/generate",
            json=VALID_INPUT,
            headers=self.auth_headers(),
        )

        self.assertEqual(response.status_code, 200, response.text)
        payload = response.json()
        self.assertEqual(payload["evidenceQuality"], "medium")
        self.assertEqual(payload["recommendation"], "pending_review")
        self.assertEqual(
            payload["skills"][0]["evidenceIds"],
            ["github:sharek-dev/repository"],
        )
        for field in (
            "provider",
            "model",
            "promptVersion",
            "schemaVersion",
            "serviceVersion",
        ):
            self.assertTrue(payload[field])

    @patch(
        "sharek_agents.agents.skill_profiling.contract_service._invoke_model",
        new_callable=AsyncMock,
    )
    def test_weak_evidence_deterministically_needs_more_evidence(
        self, invoke_model: AsyncMock
    ) -> None:
        weak_input = deepcopy(VALID_INPUT)
        weak_input["selectedRepositories"][0]["authorship"].update(
            {
                "recentCommitCount": 0,
                "totalCommits": 0,
                "additions": 0,
                "deletions": 0,
                "contributionDetected": False,
                "matchedRecentCommitShas": [],
            }
        )

        response = self.request(
            "POST",
            "/skill-profiles/generate",
            json=weak_input,
            headers=self.auth_headers(),
        )

        self.assertEqual(response.status_code, 200, response.text)
        self.assertEqual(response.json()["skills"], [])
        self.assertEqual(response.json()["evidenceQuality"], "weak")
        self.assertEqual(response.json()["recommendation"], "needs_more_evidence")
        invoke_model.assert_not_awaited()

    @patch(
        "sharek_agents.agents.skill_profiling.contract_service._invoke_model",
        new_callable=AsyncMock,
    )
    def test_unknown_model_evidence_id_returns_service_error(
        self, invoke_model: AsyncMock
    ) -> None:
        invoke_model.return_value = ModelSkillProfileAnalysis.model_validate(
            {
                "skills": [
                    {
                        "name": "TypeScript",
                        "proficiency": "intermediate",
                        "confidence": 0.8,
                        "evidenceIds": ["github:someone-else/repository"],
                    }
                ],
                "fraudSignals": [],
            }
        )

        response = self.request(
            "POST",
            "/skill-profiles/generate",
            json=VALID_INPUT,
            headers=self.auth_headers(),
        )

        self.assertEqual(response.status_code, 502)

    @patch(
        "sharek_agents.agents.skill_profiling.contract_service._invoke_model",
        new_callable=AsyncMock,
    )
    def test_malformed_model_output_returns_service_error(
        self, invoke_model: AsyncMock
    ) -> None:
        invoke_model.return_value = {"fraudSignals": []}

        response = self.request(
            "POST",
            "/skill-profiles/generate",
            json=VALID_INPUT,
            headers=self.auth_headers(),
        )

        self.assertEqual(response.status_code, 502)

    @patch(
        "sharek_agents.agents.skill_profiling.contract_service._invoke_model",
        new_callable=AsyncMock,
    )
    def test_provider_timeout_returns_service_error(
        self, invoke_model: AsyncMock
    ) -> None:
        invoke_model.side_effect = TimeoutError

        response = self.request(
            "POST",
            "/skill-profiles/generate",
            json=VALID_INPUT,
            headers=self.auth_headers(),
        )

        self.assertEqual(response.status_code, 504)

    def test_result_schema_rejects_missing_audit_metadata(self) -> None:
        with self.assertRaises(ValidationError):
            SkillProfileResult.model_validate(
                {
                    "skills": [],
                    "fraudSignals": [],
                    "evidenceQuality": "weak",
                    "recommendation": "needs_more_evidence",
                }
            )

    def test_openapi_documents_contract_and_bearer_security(self) -> None:
        schema = app.openapi()
        operation = schema["paths"]["/skill-profiles/generate"]["post"]

        self.assertIn("requestBody", operation)
        self.assertIn("200", operation["responses"])
        self.assertEqual(operation["security"], [{"AIServiceBearer": []}])
        self.assertEqual(
            schema["components"]["securitySchemes"]["AIServiceBearer"]["scheme"],
            "bearer",
        )


if __name__ == "__main__":
    unittest.main()
