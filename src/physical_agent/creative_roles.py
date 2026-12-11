"""Structured role adapters for the creative connection loop.

LLMs may propose text and JSON through this boundary, but they cannot mutate
the graph or promote evidence. The default adapter is deterministic and
offline. Set ``FRANKLIN_LLM_URL`` to an OpenAI-compatible chat endpoint to use
real model-backed roles; the response remains provisional until Franklin's
typed validators and experiments accept it.
"""

from __future__ import annotations

import hashlib
import json
import os
import urllib.request
from collections.abc import Mapping, Sequence
from typing import Any, Literal, Protocol

from pydantic import BaseModel, ConfigDict, Field

RoleName = Literal[
    "Explorer",
    "MechanismTranslator",
    "Skeptic",
    "FELFormalizer",
    "ExperimentDesigner",
    "Archivist",
    "SystemsArchitect",
]


def _hash(payload: Any) -> str:
    return hashlib.sha256(
        json.dumps(payload, sort_keys=True, separators=(",", ":"), default=str).encode()
    ).hexdigest()


class RoleResult(BaseModel):
    model_config = ConfigDict(extra="forbid")

    role: RoleName
    status: Literal["model", "fallback", "not_configured", "error"]
    provider: str
    output: dict[str, Any] = Field(default_factory=dict)
    validation_errors: list[str] = Field(default_factory=list)
    prompt_sha256: str
    response_sha256: str = ""
    physical_validation: bool = False


class RoleAdapter(Protocol):
    name: str

    def complete(self, role: RoleName, prompt: str) -> dict[str, Any]: ...

    def status(self) -> dict[str, Any]: ...


class DeterministicRoleAdapter:
    """Safe local role implementation used when no model endpoint is set."""

    name = "deterministic_role_fallback"

    def complete(self, role: RoleName, prompt: str) -> dict[str, Any]:
        payload = json.loads(prompt)
        problem = payload.get("problem") or {}
        hypothesis = payload.get("hypothesis") or {}
        transfer = str(hypothesis.get("proposed_transfer", "the transferred structure"))
        test = str(hypothesis.get("minimum_test", "a minimal falsification test"))
        if role == "Explorer":
            return {
                "search_strategy": "hybrid_graph_embedding",
                "remote_domains": ["biology", "materials", "mathematics", "manufacturing"],
                "query": str(problem.get("goal", "")),
                "candidate_count": 20,
            }
        if role == "MechanismTranslator":
            return {
                "shared_structure": transfer,
                "transfer_mechanism": transfer,
                "required_assumptions": hypothesis.get("required_assumptions", []),
                "interface_to_preserve": problem.get("requirements", []),
            }
        if role == "Skeptic":
            return {
                "issues": [
                    "the transfer mechanism is still a declared hypothesis",
                    "scale, manufacturing variation, and interface effects need testing",
                ],
                "category_error_check": "not_run_without a domain expert or evidence",
                "acceptance": "provisional_only",
            }
        if role == "FELFormalizer":
            requirements = problem.get("requirements", [])
            return {
                "requirements": requirements,
                "assumptions": hypothesis.get("required_assumptions", []),
                "unresolved_predicates": [
                    "link each requirement to a deterministic check or evidence record"
                ],
            }
        if role == "ExperimentDesigner":
            return {
                "minimum_test": test,
                "method": "simulation",
                "measurements": ["target interface metric", "failure boundary", "uncertainty"],
                "pass_criteria": ["all stated requirements are evaluated"],
                "failure_criteria": ["any required metric is missing or outside its bound"],
            }
        if role == "SystemsArchitect":
            return {
                "candidates": [],
                "status": "not_configured",
                "note": "A model-backed systems architect must author typed co-design candidates.",
            }
        return {
            "archive_key": "novelty|utility|manufacturability",
            "duplicate_check": "content hash and source_problem/remote_concept pair",
            "retain_if": "occupies an empty quality-diversity cell or improves its score",
        }

    def status(self) -> dict[str, Any]:
        return {"provider": self.name, "configured": False, "status": "fallback"}


class OpenAICompatibleRoleAdapter:
    """OpenAI-compatible chat adapter with JSON-only output enforcement."""

    name = "openai_compatible"

    def __init__(
        self,
        endpoint: str,
        *,
        api_key: str = "",
        model: str = "gpt-4.1-mini",
        timeout_s: float = 45.0,
    ) -> None:
        if not endpoint.strip():
            raise ValueError("LLM endpoint must be non-empty")
        self.endpoint = endpoint.rstrip("/")
        self.api_key = api_key
        self.model = model
        self.timeout_s = timeout_s

    def complete(self, role: RoleName, prompt: str) -> dict[str, Any]:
        system = (
            f"You are Franklin's {role} role. Return one JSON object only. "
            "You propose; deterministic Franklin validators decide. Never claim "
            "physical validation, evidence, novelty, or release assurance."
        )
        try:
            temperature = 0.95 if json.loads(prompt).get("temperature_mode") == "high" else 0.2
        except (TypeError, ValueError):
            temperature = 0.2
        request = urllib.request.Request(
            f"{self.endpoint}/chat/completions",
            data=json.dumps(
                {
                    "model": self.model,
                    "temperature": temperature,
                    "response_format": {"type": "json_object"},
                    "messages": [
                        {"role": "system", "content": system},
                        {"role": "user", "content": prompt},
                    ],
                }
            ).encode("utf-8"),
            headers={
                "Content-Type": "application/json",
                **({"Authorization": f"Bearer {self.api_key}"} if self.api_key else {}),
            },
            method="POST",
        )
        with urllib.request.urlopen(request, timeout=self.timeout_s) as response:
            body = json.loads(response.read().decode("utf-8"))
        content = body["choices"][0]["message"]["content"]
        if isinstance(content, list):
            content = "".join(str(item.get("text", "")) for item in content)
        if not isinstance(content, str):
            raise ValueError("LLM role response content was not text")
        content = content.strip()
        if content.startswith("```"):
            content = content.split("\n", 1)[1].rsplit("```", 1)[0].strip()
        parsed = json.loads(content)
        if not isinstance(parsed, dict):
            raise ValueError("LLM role response must be a JSON object")
        return parsed

    def status(self) -> dict[str, Any]:
        return {
            "provider": self.name,
            "configured": True,
            "model": self.model,
            "endpoint": self.endpoint,
            "status": "configured",
        }


def role_adapter_from_environment() -> RoleAdapter:
    endpoint = os.environ.get("FRANKLIN_LLM_URL", "").strip()
    if not endpoint:
        return DeterministicRoleAdapter()
    return OpenAICompatibleRoleAdapter(
        endpoint,
        api_key=os.environ.get("FRANKLIN_LLM_API_KEY", ""),
        model=os.environ.get("FRANKLIN_LLM_MODEL", "gpt-4.1-mini"),
    )


def _prompt(role: RoleName, problem: Mapping[str, Any], hypothesis: Mapping[str, Any]) -> str:
    return json.dumps(
        {
            "role": role,
            "problem": dict(problem),
            "hypothesis": dict(hypothesis),
            "constraints": [
                "use only supplied facts as evidence",
                "identify missing assumptions",
                "return structured JSON, not prose",
            ],
        },
        sort_keys=True,
    )


def run_role(
    role: RoleName,
    problem: Mapping[str, Any],
    hypothesis: Mapping[str, Any] | None = None,
    *,
    adapter: RoleAdapter | None = None,
) -> RoleResult:
    """Run one role and preserve provider/prompt/response hashes."""

    resolved = adapter or role_adapter_from_environment()
    prompt = _prompt(role, problem, hypothesis or {})
    prompt_hash = _hash(prompt)
    try:
        output = resolved.complete(role, prompt)
        adapter_status = resolved.status()
        status: Literal["model", "fallback", "not_configured", "error"] = (
            "model" if adapter_status.get("configured") else "fallback"
        )
        errors: list[str] = []
        response_hash = _hash(output)
    except (OSError, ValueError, TypeError, KeyError, TimeoutError, json.JSONDecodeError) as exc:
        output = {}
        status = "error"
        errors = [str(exc)]
        response_hash = ""
    return RoleResult(
        role=role,
        status=status,
        provider=resolved.name,
        output=output,
        validation_errors=errors,
        prompt_sha256=prompt_hash,
        response_sha256=response_hash,
    )


def run_role_pipeline(
    problem: Mapping[str, Any],
    hypothesis: Mapping[str, Any],
    *,
    roles: Sequence[RoleName] | None = None,
    adapter: RoleAdapter | None = None,
) -> dict[str, Any]:
    selected = list(
        roles
        or [
            "Explorer",
            "MechanismTranslator",
            "Skeptic",
            "FELFormalizer",
            "ExperimentDesigner",
            "Archivist",
        ]
    )
    results = [run_role(role, problem, hypothesis, adapter=adapter) for role in selected]
    return {
        "schema": "franklin.creative_role_pipeline.v1",
        "roles": [item.model_dump(mode="json") for item in results],
        "all_structured": all(not item.validation_errors for item in results),
        "model_backed": any(item.status == "model" for item in results),
        "physical_validation": False,
        "note": "Role outputs are proposals; they never mutate graph evidence or release state.",
    }


def role_schema() -> dict[str, Any]:
    return {
        "roles": [
            "Explorer",
            "MechanismTranslator",
            "Skeptic",
            "FELFormalizer",
            "ExperimentDesigner",
            "Archivist",
            "SystemsArchitect",
        ],
        "result": RoleResult.model_json_schema(),
        "providers": {
            "deterministic_role_fallback": "offline, declared fallback",
            "openai_compatible": "configured with FRANKLIN_LLM_URL",
        },
    }


__all__ = [
    "DeterministicRoleAdapter",
    "OpenAICompatibleRoleAdapter",
    "RoleAdapter",
    "RoleResult",
    "role_adapter_from_environment",
    "role_schema",
    "run_role",
    "run_role_pipeline",
]
