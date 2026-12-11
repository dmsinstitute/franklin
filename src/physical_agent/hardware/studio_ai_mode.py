"""Design Studio AI mode — opt-in chat left / viewer right.

Chat proposes a three-layer design tree (kinds of parts → specific catalogue
builders → placement) plus MorphologyBrief / CapabilityBrief. The live
EditSession is never mutated by chat itself: Apply/Reject reuse the existing
digest-gated proposal transaction (one undoable ``replace_assembly``).

``FRANKLIN_LLM_URL`` enables OpenAI-compatible ``propose_design_tree``. When
unset the UI reports unavailable — no fake completions — while deterministic
``morphology_brief`` still authors the previewable proposal. One-shot
``batch_design_tools`` mate dumps are rejected.
"""

from __future__ import annotations

from ..harness_gate import gated

import hashlib
import json
import os
import shutil
import subprocess
import tempfile
from pathlib import Path
from urllib.parse import urlsplit
import threading
import time
import urllib.error
import urllib.request
from typing import Any

from .autonomous_designer import (
    AutonomousDesignBrief,
    _arm_with_hand_codesign_source,
    _mechanism_codesign_source,
)
from .design_session import DesignToolCall, DesignTranscript
from .design_tree import (
    check_design_tree,
    design_tree_retry_nudge,
    design_tree_system_prompt,
    openai_design_tree_tool_spec,
    parse_design_tree_from_llm_message,
)
from .editor import EditSession
from .morphology_brief import (
    parse_capability_brief,
    parse_morphology_brief,
    stamp_capability_requirements,
    wants_arm_with_hand,
    wants_brain_interface,
    wants_serial_arm,
)
from .proposal_apply import (
    PendingProposal,
    live_digests,
    preview_assembly_replace,
    preview_transcript_apply,
)
from .requirements import check_requirements
from .revise_loop import apply_revise
from .studio_ai_harness import (
    build_ai_context_pack,
    context_pack_summary,
    dry_run_fault_retry_nudge,
    dry_run_fault_text,
    pick_example_builder,
)
from .studio_decompose import (
    Decomposition,
    PieceBuild,
    SubcomponentSpec,
    assembly_roots,
    combine_pieces,
    decompose_goal,
    has_carrier,
    openai_subcomponents_tool_spec,
    parse_decomposition,
    prefix_assembly,
    should_decompose,
)
from .studio_progress import ProgressTrail
# Process-local LLM call timestamps (one process).
_LLM_CALL_LOCK = threading.Lock()
_LLM_CALL_TIMES: list[float] = []


def _hash(payload: Any) -> str:
    return hashlib.sha256(
        json.dumps(payload, sort_keys=True, separators=(",", ":"), default=str).encode()
    ).hexdigest()


def _llm_api_key() -> str:
    key = os.environ.get("FRANKLIN_LLM_API_KEY", "").strip()
    if not key or key.lower() in {"unset", "none", "placeholder"}:
        return ""
    return key


def _llm_rate_limits() -> tuple[int, int]:
    """Return (max_per_hour, max_per_day) from env with safe defaults for free-tier testing."""

    try:
        per_hour = int(os.environ.get("FRANKLIN_LLM_MAX_PER_HOUR", "20"))
    except ValueError:
        per_hour = 20
    try:
        per_day = int(os.environ.get("FRANKLIN_LLM_MAX_PER_DAY", "100"))
    except ValueError:
        per_day = 100
    return max(0, per_hour), max(0, per_day)


def _llm_rate_limit_check() -> str | None:
    """Return an error string if the process-local LLM budget is exhausted."""

    per_hour, per_day = _llm_rate_limits()
    if per_hour == 0 or per_day == 0:
        return "LLM rate limit is zero (FRANKLIN_LLM_MAX_PER_HOUR/DAY); commentary disabled"
    now = time.time()
    with _LLM_CALL_LOCK:
        # Drop entries older than 24h.
        cutoff_day = now - 86400.0
        alive = [t for t in _LLM_CALL_TIMES if t >= cutoff_day]
        _LLM_CALL_TIMES[:] = alive
        hour_count = sum(1 for t in alive if t >= now - 3600.0)
        day_count = len(alive)
        if hour_count >= per_hour:
            return (
                f"LLM hour limit reached ({per_hour}/hour on this host). "
                "Propose / Build from goal still work offline."
            )
        if day_count >= per_day:
            return (
                f"LLM day limit reached ({per_day}/day on this host). "
                "Propose / Build from goal still work offline."
            )
    return None


def _llm_rate_limit_record() -> None:
    with _LLM_CALL_LOCK:
        _LLM_CALL_TIMES.append(time.time())


def _completion(request, timeout):
    provider = os.environ.get("FRANKLIN_CHAT_PROVIDER")
    if provider not in {"codex", "claude-code"}:
        with urllib.request.urlopen(request, timeout=timeout) as response:
            return json.load(response)

    payload = json.loads(request.data)
    spec = (payload.get("tools") or [{}])[0].get("function")
    instruction = ("Return only the JSON arguments for this function: " + json.dumps(spec)
                   if spec else "Return the requested plain-text reply.")
    prompt = ("Answer the supplied design request using only the provided context. "
              "Do not use tools. " + instruction + "\n" + json.dumps(payload["messages"]))
    with tempfile.TemporaryDirectory(prefix="franklin-chat-") as directory:
        if provider == "claude-code":
            args = [
                "claude", "--print", "--output-format", "json", "--safe-mode",
                "--tools", "", "--strict-mcp-config", "--disable-slash-commands",
                "--no-session-persistence",
            ]
            try:
                result = subprocess.run(
                    args, cwd=directory, input=prompt, text=True,
                    capture_output=True, timeout=90,
                )
            except subprocess.TimeoutExpired as exc:
                raise TimeoutError("Claude Code timed out.") from exc
            if result.returncode:
                raise ValueError("Claude Code could not reply. Check its sign-in in the AI panel and your plan allowance.")
            reply = json.loads(result.stdout)
            answer = reply.get("result")
            if reply.get("is_error") or not isinstance(answer, str) or not answer.strip():
                raise ValueError("Claude Code did not return a reply.")
            answer = answer.strip()
        else:
            output = Path(directory) / "reply.txt"
            args = ["codex", "exec", "--ignore-user-config", "--ephemeral",
                    "--skip-git-repo-check", "--sandbox", "read-only", "--color", "never",
                    "-c", 'model_reasoning_effort="low"', "-o", str(output), "-"]
            try:
                result = subprocess.run(args, cwd=directory, input=prompt, text=True,
                                        capture_output=True, timeout=180)
            except subprocess.TimeoutExpired as exc:
                raise TimeoutError("Codex timed out") from exc
            if result.returncode or not output.is_file():
                raise ValueError("Codex request failed. Check codex login status and your plan allowance.")
            answer = output.read_text().strip()
    if spec:
        if answer.startswith("```") and answer.endswith("```"):
            answer = answer.split("\n", 1)[-1][:-3].strip()
        arguments = json.loads(answer)
        if not isinstance(arguments, dict):
            raise ValueError(f"Expected a JSON object from {provider}.")
        message = {"tool_calls": [{"type": "function", "function": {
            "name": spec["name"], "arguments": json.dumps(arguments)}}]}
    else:
        message = {"content": answer}
    return {"choices": [{"message": message}]}


@gated("physical_agent.hardware.studio_ai_mode.llm_status")
def llm_status() -> dict[str, Any]:
    """Report which Studio model provider is configured."""

    endpoint = os.environ.get("FRANKLIN_LLM_URL", "").strip()
    model = os.environ.get("FRANKLIN_LLM_MODEL", "gpt-4.1-mini").strip() or "gpt-4.1-mini"
    api_key = _llm_api_key()
    per_hour, per_day = _llm_rate_limits()
    requested = os.environ.get("FRANKLIN_CHAT_PROVIDER")
    cli = {"codex": ("codex", "Codex (ChatGPT login)"),
           "claude-code": ("claude", "Claude Code")}.get(requested)
    if cli:
        endpoint, model = "http://localhost", cli[1]
    local = urlsplit(endpoint).hostname in {"localhost", "127.0.0.1", "::1"}
    if not endpoint or (not api_key and not local) or (cli and not shutil.which(cli[0])):
        return {
            "ok": True,
            "configured": False,
            "provider": "none",
            "status": "unavailable",
            "model": None,
            "endpoint": None,
            "max_per_hour": per_hour,
            "max_per_day": per_day,
            "note": (
                "Local Studio: launch with --claude, --chatgpt, --ollama MODEL or --lm-studio MODEL for model "
                "commentary. Morphology proposals still run offline via "
                "morphology_brief."
            ),
            "physical_validation": False,
        }
    return {
        "ok": True,
        "configured": True,
        "provider": requested if cli else "openai_compatible",
        "status": "configured",
        "model": model,
        "endpoint": endpoint.rstrip("/"),
        "max_per_hour": per_hour,
        "max_per_day": per_day,
        "note": (
            "LLM commentary is provisional and rate-limited on this host. "
            "Deterministic Franklin verifiers decide; chat never claims "
            "physical_validation. Google free-tier keys are not a blank check — "
            "set a budget alert in AI Studio / Cloud if billing is linked."
        ),
        "physical_validation": False,
    }


def _llm_comment(goal: str, proposal_summary: dict[str, Any]) -> dict[str, Any]:
    """Optional model commentary. Never invents evidence or validation."""

    status = llm_status()
    if not status["configured"]:
        return {
            "status": "unavailable",
            "provider": "none",
            "text": (
                "LLM chat is unavailable (FRANKLIN_LLM_URL unset). "
                "Showing the deterministic MorphologyBrief / CapabilityBrief "
                "proposal below — Apply still requires an explicit digest match."
            ),
            "prompt_sha256": "",
            "response_sha256": "",
        }

    limited = _llm_rate_limit_check()
    if limited:
        return {
            "status": "rate_limited",
            "provider": status["provider"],
            "text": limited,
            "prompt_sha256": "",
            "response_sha256": "",
        }

    endpoint = str(status["endpoint"])
    model = str(status["model"])
    api_key = _llm_api_key()
    system = (
        "You are Franklin Design Studio AI mode. Summarize the proposed "
        "morphology and capability requirements in plain language. You propose; "
        "Franklin's digests and verifiers decide. Never claim physical_validation, "
        "measured evidence, fab_ready, or release assurance. Never invent numbers "
        "that are not in the proposal JSON. Keep the reply under 120 words."
    )
    user = json.dumps(
        {"goal": goal, "proposal": proposal_summary, "physical_validation": False},
        sort_keys=True,
        default=str,
    )
    prompt_sha = _hash({"system": system, "user": user})
    request = urllib.request.Request(
        f"{endpoint}/chat/completions",
        data=json.dumps(
            {
                "model": model,
                "temperature": 0.2,
                "messages": [
                    {"role": "system", "content": system},
                    {"role": "user", "content": user},
                ],
            }
        ).encode("utf-8"),
        headers={
            "Content-Type": "application/json",
            **({"Authorization": f"Bearer {api_key}"} if api_key else {}),
        },
        method="POST",
    )
    try:
        body = _completion(request, 45)
        content = body["choices"][0]["message"]["content"]
        if isinstance(content, list):
            content = "".join(str(item.get("text", "")) for item in content)
        if not isinstance(content, str) or not content.strip():
            raise ValueError("empty LLM commentary")
        text = content.strip()
        _llm_rate_limit_record()
        return {
            "status": "model",
            "provider": status["provider"],
            "model": model,
            "text": text,
            "prompt_sha256": prompt_sha,
            "response_sha256": _hash(text),
        }
    except (
        OSError,
        ValueError,
        TypeError,
        KeyError,
        TimeoutError,
        json.JSONDecodeError,
        urllib.error.URLError,
        urllib.error.HTTPError,
    ) as exc:
        return {
            "status": "error",
            "provider": status["provider"],
            "model": model,
            "text": (
                f"LLM commentary failed ({type(exc).__name__}: {exc}). "
                "The deterministic morphology proposal below is still available."
            ),
            "prompt_sha256": prompt_sha,
            "response_sha256": "",
            "error": f"{type(exc).__name__}: {exc}",
        }


def _llm_tool_batch(
    goal: str,
    *,
    digests: dict[str, str],
    instance_ids: list[str],
    editor: EditSession | None = None,
    context_pack: dict[str, Any] | None = None,
    allow_retry: bool = True,
    revise_nudge: str | None = None,
) -> dict[str, Any]:
    """Ask the model for a design tree; compile grounded nodes to mutators.

    One-shot ``batch_design_tools`` is rejected — the model must fill kinds →
    selections → placements. Hollow / illegal trees are cleared (never presented
    as a successful batch). Optionally retries once with typed tree faults.
    """

    status = llm_status()
    pack = context_pack or build_ai_context_pack(
        editor,
        goal,
        digests=digests,
        instance_ids=instance_ids,
    )
    pack_meta = context_pack_summary(pack)
    if not status["configured"]:
        return {
            "status": "unavailable",
            "provider": "none",
            "text": (
                "LLM tool harness unavailable (URL/key unset). "
                "Falling back to deterministic morphology_brief when possible."
            ),
            "calls": [],
            "prompt_sha256": "",
            "response_sha256": "",
            "context_pack": pack_meta,
        }

    limited = _llm_rate_limit_check()
    if limited:
        return {
            "status": "rate_limited",
            "provider": status["provider"],
            "text": limited,
            "calls": [],
            "prompt_sha256": "",
            "response_sha256": "",
            "context_pack": pack_meta,
        }

    endpoint = str(status["endpoint"])
    model = str(status["model"])
    api_key = _llm_api_key()
    example_builder = pick_example_builder(pack)
    system = design_tree_system_prompt(example_builder=example_builder)
    tree_spec = openai_design_tree_tool_spec()

    def _post(
        messages: list[dict[str, Any]],
        *,
        tool_spec: dict[str, Any] | None = None,
        allow_flat_fallback: bool = True,
    ) -> dict[str, Any]:
        spec = tool_spec or tree_spec
        request = urllib.request.Request(
            f"{endpoint}/chat/completions",
            data=json.dumps(
                {
                    "model": model,
                    "temperature": 0.2,
                    "messages": messages,
                    "tools": [spec],
                    "tool_choice": {
                        "type": "function",
                        "function": {"name": "propose_design_tree"},
                    },
                }
            ).encode("utf-8"),
            headers={
                "Content-Type": "application/json",
                **({"Authorization": f"Bearer {api_key}"} if api_key else {}),
            },
            method="POST",
        )
        try:
            return _completion(request, 60)
        except urllib.error.HTTPError as exc:
            if exc.code == 400 and allow_flat_fallback and tool_spec is None:
                # Same tree tool; Gemini sometimes 400s on nested required.
                return _post(
                    messages,
                    tool_spec=tree_spec,
                    allow_flat_fallback=False,
                )
            raise

    user_content = json.dumps(pack, sort_keys=True, default=str)
    if revise_nudge:
        user_content = (
            user_content
            + "\n\n---\nPREVIOUS ATTEMPT WAS REJECTED:\n"
            + revise_nudge
        )
        allow_retry = False
    messages: list[dict[str, Any]] = [
        {"role": "system", "content": system},
        {"role": "user", "content": user_content},
    ]
    prompt_sha = _hash(
        {
            "system": system,
            "user": pack,
            "tool": tree_spec,
            "revise_nudge": revise_nudge or "",
        }
    )

    def _evaluate(message: dict[str, Any]) -> tuple[dict[str, Any], str]:
        tree, summary = parse_design_tree_from_llm_message(message)
        if (
            not tree.kinds
            and not tree.selections
            and (tree.summary or "").startswith("skipped_tree")
        ):
            return {
                "ok": False,
                "status": "skipped_tree",
                "reason": "skipped_tree:batch_design_tools",
                "tree": tree.as_dict(),
                "faults": [
                    {
                        "layer": "kinds",
                        "code": "skipped_tree",
                        "detail": (
                            "Model emitted batch_design_tools instead of "
                            "propose_design_tree"
                        ),
                        "recovery": "Call propose_design_tree with kinds, selections, placements.",
                    }
                ],
                "calls": [],
                "summary": summary,
            }, summary
        checked = check_design_tree(tree, context_pack=pack)
        reason = "ok" if checked.ok else (
            checked.faults[0].code if checked.faults else "invalid_tree"
        )
        return {
            "ok": checked.ok,
            "status": "model" if checked.ok else "invalid_tree",
            "reason": reason,
            "tree": checked.tree.as_dict(),
            "faults": [item.as_dict() for item in checked.faults],
            "calls": list(checked.calls),
            "summary": summary or checked.tree.summary,
        }, summary

    try:
        body = _post(messages)
        message = body["choices"][0]["message"]
        if not isinstance(message, dict):
            raise ValueError("missing assistant message")
        evaluated, summary = _evaluate(message)
        _llm_rate_limit_record()
        retried = False
        if not evaluated["ok"] and allow_retry:
            retried = True
            nudge = design_tree_retry_nudge(evaluated.get("faults") or [])
            retry_messages = [
                {"role": "system", "content": system},
                {
                    "role": "user",
                    "content": user_content
                    + "\n\n---\nPREVIOUS ATTEMPT WAS REJECTED:\n"
                    + nudge,
                },
            ]
            try:
                body2 = _post(retry_messages)
                message2 = body2["choices"][0]["message"]
                if isinstance(message2, dict):
                    evaluated, summary = _evaluate(message2)
                    _llm_rate_limit_record()
            except (
                OSError,
                ValueError,
                TypeError,
                KeyError,
                TimeoutError,
                json.JSONDecodeError,
                urllib.error.URLError,
                urllib.error.HTTPError,
            ):
                pass

        if not evaluated["ok"]:
            reason = str(evaluated.get("reason") or "invalid_tree")
            text = summary or (
                "LLM design tree was empty or illegal "
                f"({reason}); falling back to morphology_brief."
            )
            if retried and "morphology_brief" not in text:
                text = (
                    f"{text} Retry with typed tree faults also failed "
                    f"({reason}). Falling back to morphology_brief."
                )
            status_name = "hollow_batch" if reason in {
                "missing_kinds",
                "missing_selections",
                "skipped_tree:batch_design_tools",
                "empty_compile",
            } or str(evaluated.get("status")) == "skipped_tree" else "invalid_tree"
            if not evaluated.get("tree", {}).get("kinds") and not evaluated.get("tree", {}).get(
                "selections"
            ):
                status_name = "hollow_batch" if evaluated.get("calls") == [] else status_name
            return {
                "status": status_name,
                "provider": status["provider"],
                "model": model,
                "text": text,
                "calls": [],
                "prompt_sha256": prompt_sha,
                "response_sha256": _hash({"summary": text, "reason": reason}),
                "harness": "propose_design_tree",
                "context_pack": pack_meta,
                "validation_reason": reason,
                "retried": retried,
                "port_revise": bool(revise_nudge),
                "fault_revise": bool(revise_nudge),
                "design_tree": evaluated.get("tree"),
                "tree_faults": evaluated.get("faults") or [],
            }

        calls = list(evaluated.get("calls") or [])
        text = (
            evaluated.get("summary")
            or summary
            or f"LLM proposed a {len(calls)}-step tree for dry-run Apply."
        )
        return {
            "status": "model",
            "provider": status["provider"],
            "model": model,
            "text": text,
            "calls": calls,
            "prompt_sha256": prompt_sha,
            "response_sha256": _hash(
                {"summary": text, "tools": [c.tool for c in calls]}
            ),
            "harness": "propose_design_tree",
            "context_pack": pack_meta,
            "validation_reason": "ok",
            "retried": retried,
            "port_revise": bool(revise_nudge),
            "fault_revise": bool(revise_nudge),
            "design_tree": evaluated.get("tree"),
            "tree_faults": [],
        }
    except (
        OSError,
        ValueError,
        TypeError,
        KeyError,
        TimeoutError,
        json.JSONDecodeError,
        urllib.error.URLError,
        urllib.error.HTTPError,
    ) as exc:
        return {
            "status": "error",
            "provider": status["provider"],
            "model": model,
            "text": (
                f"LLM tool harness failed ({type(exc).__name__}: {exc}). "
                "Falling back to deterministic morphology_brief when possible."
            ),
            "calls": [],
            "prompt_sha256": prompt_sha,
            "response_sha256": "",
            "error": f"{type(exc).__name__}: {exc}",
            "harness": "propose_design_tree",
            "context_pack": pack_meta,
            "port_revise": bool(revise_nudge),
            "fault_revise": bool(revise_nudge),
        }


def _codesign_source(goal: str, *, seed: int = 0) -> dict[str, Any]:
    brief = AutonomousDesignBrief(
        goal=goal.strip(),
        require_grounded_components=False,
        maximum_iterations=1,
        seed=int(seed),
    )
    return _arm_with_hand_codesign_source(brief, reach_m=0.50, section=(0.04, 0.04))


def _codesign_owns_goal(goal: str) -> bool:
    """True when Franklin, not the LLM tree, must author the mechanism.

    Flash-Lite keeps emitting N copies of ``add_revolute_joint`` at world
    poses for an N-DoF arm. Those can pass the tree checker when each
    compound carries a dummy parent in parameters. A serial arm or a
    hand+arm is one ``compile_codesign`` chain.
    """

    return (
        wants_arm_with_hand(goal)
        or wants_serial_arm(goal)
        or wants_brain_interface(goal)
    )


def _serial_arm_codesign_source(goal: str, *, seed: int = 0) -> dict[str, Any]:
    """Connected N-DoF serial chain. Not N copies of a 1-DoF module."""

    morph = parse_morphology_brief(goal)
    dof = max(1, int(morph.arm_link_count))
    reach = float(morph.reach_m or max(0.30, 0.12 * dof))
    brief = AutonomousDesignBrief(
        goal=goal.strip(),
        require_grounded_components=False,
        maximum_iterations=1,
        seed=int(seed),
        dof_min=dof,
        reach_m=reach,
    )
    source = _mechanism_codesign_source(
        brief,
        dof=dof,
        reach_m=reach,
        section=(0.04, 0.04),
    )
    # Interposed NEMA/strain-wave stacks stand each child off along the joint
    # axis. Dress already puts housings on the chain; Studio Propose is a
    # morphology preview, not a fab-ready drive package.
    policy = dict(source.get("drive_policy") or {})
    policy["require_grounded_components"] = False
    policy["install_modules"] = False
    source["drive_policy"] = policy
    return source


def _build_transcript(
    *,
    goal: str,
    digests: dict[str, str],
    seed: int = 0,
    llm_calls: list[DesignToolCall] | None = None,
    design_tree: dict[str, Any] | None = None,
) -> tuple[DesignTranscript, dict[str, Any], list[dict[str, Any]]]:
    """Author a replayable proposal transcript from goal prose and/or LLM tree."""

    morph = parse_morphology_brief(goal)
    capability = parse_capability_brief(goal, morph)
    capability_rows = [item.as_dict() for item in capability.to_requirements()]
    tool_calls: list[DesignToolCall] = []
    kind = "informational"
    source_tag = "morphology_brief"

    if llm_calls:
        kind = "design_tree" if design_tree else "llm_tool_batch"
        source_tag = "studio_ai_harness"
        tool_calls = [
            DesignToolCall(
                index=i,
                tool=call.tool,
                arguments=dict(call.arguments),
                ok=True,
            )
            for i, call in enumerate(llm_calls)
        ]
        if capability_rows and not any(c.tool == "set_requirements" for c in tool_calls):
            tool_calls.append(
                DesignToolCall(
                    index=len(tool_calls),
                    tool="set_requirements",
                    arguments={"requirements": capability_rows},
                    ok=True,
                )
            )
    elif wants_arm_with_hand(goal):
        kind = "arm_with_hand_codesign"
        source = _codesign_source(goal, seed=seed)
        tool_calls.append(
            DesignToolCall(
                index=0,
                tool="compile_codesign",
                arguments={"specification": source},
                ok=True,
            )
        )
    elif wants_serial_arm(goal):
        kind = "serial_arm_codesign"
        source = _serial_arm_codesign_source(goal, seed=seed)
        tool_calls.append(
            DesignToolCall(
                index=0,
                tool="compile_codesign",
                arguments={"specification": source},
                ok=True,
            )
        )
    elif wants_brain_interface(goal):
        kind = "brain_interface"
        source_tag = "brain_interface_author"
        tool_calls.append(
            DesignToolCall(
                index=0,
                tool="design_brain_interface",
                arguments={
                    "seed": int(seed),
                    "wearable_required": True,
                    "allow_hybrids": True,
                },
                ok=True,
            )
        )
    elif capability_rows:
        kind = "capability_requirements"
        tool_calls.append(
            DesignToolCall(
                index=0,
                tool="set_requirements",
                arguments={"requirements": capability_rows},
                ok=True,
            )
        )

    transcript = DesignTranscript(
        session_id=f"studio-ai-{_hash(goal)[:10]}",
        recorded_by="studio_ai_mode",
        initial_scene_sha256=digests["scene_sha256"],
        initial_design_sha256=digests["design_sha256"],
        calls=tool_calls,
    )
    brief_payload = {
        "schema": "franklin.studio_ai_mode.proposal.v1",
        "kind": kind,
        "source": source_tag,
        "goal": goal.strip(),
        "morphology": morph.model_dump(mode="json"),
        "capability": capability.model_dump(mode="json"),
        "capability_requirements": capability_rows,
        "design_tree": design_tree,
        "assumptions": list(morph.assumptions) + list(capability.assumptions),
        "tool_calls": [
            {"index": call.index, "tool": call.tool, "ok": call.ok} for call in tool_calls
        ],
        "physical_validation": False,
        "note": (
            "Design tree is a proposal only — Franklin compiled catalogue-"
            "grounded nodes to mutators; Apply is digest-gated; verifiers "
            "decide; physical_validation stays false."
            if design_tree
            else (
                "LLM/tool batch is a proposal only — Apply is digest-gated; "
                "verifiers decide; physical_validation stays false."
                if llm_calls
                else (
                    "Authored wearable brain interface. Apply commits the headset "
                    "via digest-gated replace_assembly; coupling floors stay "
                    "declared; physical_validation stays false."
                    if kind == "brain_interface"
                    else (
                        "Preview only. Apply commits via digest-gated replace_assembly; "
                        "missing fingertip-force evidence stays missing."
                    )
                )
            )
        ),
    }
    return transcript, brief_payload, capability_rows


def _augment_pending_with_capability(
    pending: PendingProposal,
    capability_rows: list[dict[str, Any]],
    capability: dict[str, Any],
    *,
    workspace: str | Any = ".",
) -> PendingProposal:
    """Stamp CapabilityBrief onto the dry-run after-assembly (merge, not invent)."""

    if not capability_rows:
        return pending
    after = pending.after_assembly.model_copy(deep=True)
    stamp_capability_requirements(after, capability)
    digests = live_digests(EditSession(after.model_copy(deep=True)), workspace)
    pending.after_assembly = after
    pending.after_scene_sha256 = digests["scene_sha256"]
    pending.after_design_sha256 = digests["design_sha256"]
    return pending


def _apply_safe_revise_to_pending(
    pending: PendingProposal,
    *,
    workspace: str | Any = ".",
) -> tuple[PendingProposal, dict[str, Any]]:
    """Run deterministic apply_revise on the preview assembly (no extra LLM)."""

    after = pending.after_assembly.model_copy(deep=True)
    scratch = EditSession(after)
    result = apply_revise(
        scratch.assembly,
        fast=True,
        record_cycle=True,
        editor=scratch,
    )
    actions = [item for item in (result.get("actions") or []) if item.get("ok")]
    if not actions:
        return pending, result
    digests = live_digests(scratch, workspace)
    pending.after_assembly = scratch.assembly
    pending.after_scene_sha256 = digests["scene_sha256"]
    pending.after_design_sha256 = digests["design_sha256"]
    pending.applied_calls.append(
        {
            "index": len(pending.applied_calls),
            "tool": "apply_revise",
            "ok": True,
            "source": "deterministic_safe_revise",
            "closed": result.get("closed"),
            "action_count": len(actions),
        }
    )
    pending.note = (
        (pending.note or "")
        + " Deterministic apply_revise ran on the preview (no extra LLM)."
    ).strip()
    return pending, result


def _stamp_geometry_judgement(
    pending: PendingProposal,
    preview: dict[str, Any],
    brief_payload: dict[str, Any],
):
    """Measure the staged assembly. Mate-graph pass is not success."""

    from .geometry_judge import judge_assembly_geometry

    judgement = judge_assembly_geometry(pending.after_assembly)
    payload = judgement.as_dict()
    brief_payload["geometry_judgement"] = payload
    preview["geometry_judgement"] = payload
    return judgement


def _reject_pending_geometry(
    preview: dict[str, Any],
    judgement: Any,
) -> None:
    fault = judgement.fault_text()
    preview["ok"] = False
    preview["error"] = fault
    preview["recovery_options"] = [
        "emit one world-pose root and mate every other body",
        "close AABB gaps on tree mates (≤ 50 mm box clearance)",
        "do not drop N copies at the origin",
    ]
    preview["geometry_judgement"] = judgement.as_dict()


def _attempt_dry_run_fault_revise(
    *,
    goal: str,
    digests: dict[str, str],
    instance_ids: list[str],
    editor: EditSession,
    context_pack: dict[str, Any],
    seed: int,
    workspace: str | Any,
    force: bool,
    fault: str,
    trail: ProgressTrail | None = None,
) -> tuple[
    dict[str, Any] | None,
    list[DesignToolCall],
    DesignTranscript | None,
    dict[str, Any] | None,
    list[dict[str, Any]],
    dict[str, Any] | None,
    Any,
]:
    """One LLM revise turn after a non-hollow dry-run fault.

    Returns
    ``(revise_batch_or_none, calls, transcript, brief, capability_rows,
    preview, pending)``. When revise produces no usable batch, ``transcript`` /
    ``brief`` / ``preview`` are ``None`` and callers keep the prior dry-run.
    """

    stage = "fault_revise"
    if trail is not None:
        trail.begin(stage, "Revising tool batch after dry-run fault…")
    revise_batch = _llm_tool_batch(
        goal,
        digests=digests,
        instance_ids=instance_ids,
        editor=editor,
        context_pack=context_pack,
        revise_nudge=dry_run_fault_retry_nudge(fault, context_pack),
    )
    revise_calls = list(revise_batch.get("calls") or [])
    revise_status = str(revise_batch.get("status") or "unknown")
    if revise_status == "model" and revise_calls:
        transcript, brief_payload, capability_rows = _build_transcript(
            goal=goal,
            digests=digests,
            seed=seed,
            llm_calls=revise_calls,
            design_tree=revise_batch.get("design_tree"),
        )
        if trail is not None:
            trail.complete(
                stage,
                detail=f"status={revise_status}; calls={len(revise_calls)}",
            )
        preview = preview_transcript_apply(
            editor,
            transcript,
            workspace=workspace,
            transcript_name=f"ai-mode:{brief_payload['kind']}",
            force=force,
        )
        pending = preview.pop("_pending", None)
        return (
            revise_batch,
            revise_calls,
            transcript,
            brief_payload,
            capability_rows,
            preview,
            pending,
        )
    if trail is not None:
        trail.fail(
            stage,
            detail=f"revise status={revise_status}; calls={len(revise_calls)}",
        )
    return revise_batch, [], None, None, [], None, None


def _llm_decompose(goal: str, *, fallback: Decomposition) -> Decomposition:
    """Ask the model to refine the heuristic split. On failure keep ``fallback``."""

    status = llm_status()
    if not status.get("configured"):
        return fallback
    limited = _llm_rate_limit_check()
    if limited:
        return fallback
    spec = openai_subcomponents_tool_spec()
    endpoint = str(status["endpoint"])
    model = str(status["model"])
    api_key = _llm_api_key()
    payload = {
        "model": model,
        "temperature": 0.1,
        "max_tokens": 800,
        "messages": [
            {
                "role": "system",
                "content": (
                    "Decompose a physical-system request into independently "
                    "constructible subcomponents. Do not split a serial arm, "
                    "dextrous hand+arm, or brain-interface mechanism into joints. "
                    "A carrier plus an arm is two subcomponents. Return 1–4 "
                    "subcomponents via propose_subcomponents."
                ),
            },
            {"role": "user", "content": goal},
        ],
        "tools": [spec],
        "tool_choice": {
            "type": "function",
            "function": {"name": "propose_subcomponents"},
        },
    }
    request = urllib.request.Request(
        f"{endpoint}/chat/completions",
        data=json.dumps(payload).encode("utf-8"),
        headers={
            "Content-Type": "application/json",
            **({"Authorization": f"Bearer {api_key}"} if api_key else {}),
        },
        method="POST",
    )
    try:
        raw = _completion(request, 60)
        _llm_rate_limit_record()
    except (
        OSError,
        ValueError,
        TypeError,
        KeyError,
        TimeoutError,
        json.JSONDecodeError,
        urllib.error.URLError,
        urllib.error.HTTPError,
    ):
        return fallback
    message = (raw.get("choices") or [{}])[0].get("message") or {}
    if not isinstance(message, dict):
        return fallback
    for call in message.get("tool_calls") or []:
        fn = call.get("function") or {}
        if str(fn.get("name") or "") != "propose_subcomponents":
            continue
        try:
            args = json.loads(str(fn.get("arguments") or "{}"))
        except json.JSONDecodeError:
            continue
        parsed = parse_decomposition(args if isinstance(args, dict) else {})
        arm_bits = sum(
            1
            for item in parsed.subcomponents
            if wants_serial_arm(item.goal) and not has_carrier(item.goal)
        )
        if len(parsed.subcomponents) >= 2 and arm_bits <= 1:
            return parsed
    return fallback


def _build_subcomponent_piece(
    spec: SubcomponentSpec,
    *,
    workspace: str | Any,
    seed: int,
    prefer_llm_tools: bool,
    include_llm_comment: bool,
    trail: ProgressTrail,
) -> PieceBuild:
    """Build one subcomponent in a scratch session. Failures stay unmet."""

    stage = f"build_{spec.id}"
    trail.begin(stage, f"Building {spec.title or spec.id}…")
    scratch = EditSession()
    digests = live_digests(scratch, workspace)
    text = spec.goal
    llm_calls: list[DesignToolCall] = []
    design_tree = None
    if (
        not (
            _codesign_owns_goal(text)
            or wants_arm_with_hand(text)
            or wants_brain_interface(text)
        )
        and prefer_llm_tools
        and include_llm_comment
        and llm_status().get("configured")
    ):
        batch = _llm_tool_batch(
            text,
            digests=digests,
            instance_ids=[],
            editor=scratch,
        )
        llm_calls = list(batch.get("calls") or [])
        if str(batch.get("status") or "") != "model":
            llm_calls = []
        design_tree = batch.get("design_tree") if llm_calls else None
    transcript, brief, _caps = _build_transcript(
        goal=text,
        digests=digests,
        seed=seed,
        llm_calls=llm_calls or None,
        design_tree=design_tree,
    )
    kind = str(brief.get("kind") or "")
    if not transcript.calls:
        trail.complete(stage, detail="unmet: no mutators for subcomponent")
        return PieceBuild(
            spec=spec, ok=False, error="no mutators for subcomponent", kind=kind
        )
    preview = preview_transcript_apply(
        scratch,
        transcript,
        workspace=workspace,
        transcript_name=f"ai-mode:subcomponent:{spec.id}",
        force=True,
    )
    after = None
    pending = preview.get("_pending")
    if pending is not None:
        after = pending.after_assembly
    if not preview.get("ok") or after is None:
        error = str(preview.get("error") or "preview failed")
        trail.complete(stage, detail=f"unmet: {error}")
        return PieceBuild(spec=spec, ok=False, error=error, kind=kind)
    prefixed = prefix_assembly(after, spec.id)
    roots = assembly_roots(prefixed)
    trail.complete(
        stage,
        detail=f"kind={kind}; instances={len(prefixed.instances)}",
    )
    return PieceBuild(
        spec=spec,
        ok=True,
        assembly=prefixed,
        root_id=roots[0] if roots else "",
        kind=kind,
        calls=len(transcript.calls),
        physical_validation=False,
    )


def _run_decomposed_proposal(
    editor: EditSession,
    text: str,
    *,
    workspace: str | Any,
    seed: int,
    prefer_llm_tools: bool,
    include_llm_comment: bool,
    trail: ProgressTrail,
) -> dict[str, Any] | None:
    """Split → build each → combine. Returns None to fall through to one tree."""

    trail.begin("decompose", "Splitting into independently constructible pieces…")
    heuristic = decompose_goal(text)
    decomposition = heuristic
    if prefer_llm_tools and include_llm_comment:
        decomposition = _llm_decompose(text, fallback=heuristic)
    if len(decomposition.subcomponents) < 2:
        trail.complete(
            "decompose",
            detail="fewer than two subcomponents; using one tree",
        )
        return None
    trail.complete(
        "decompose",
        detail=(
            f"{len(decomposition.subcomponents)} subcomponents "
            f"({decomposition.source})"
        ),
    )
    pieces: list[PieceBuild] = []
    for spec in decomposition.subcomponents:
        pieces.append(
            _build_subcomponent_piece(
                spec,
                workspace=workspace,
                seed=seed,
                prefer_llm_tools=prefer_llm_tools,
                include_llm_comment=include_llm_comment,
                trail=trail,
            )
        )
    trail.begin("combine", "Mating independently built subcomponents…")
    combined, report = combine_pieces(pieces, decomposition)
    built = [piece for piece in pieces if piece.ok and piece.assembly is not None]
    unmet = [row.get("id") for row in report.get("unmet") or []]
    if combined is None or not built:
        trail.complete(
            "combine",
            detail="no subcomponent produced geometry; one-tree fallback",
        )
        return None
    preview = preview_assembly_replace(
        editor,
        combined,
        workspace=workspace,
        transcript_name="ai-mode:decomposed_combine",
        recorded_by="studio_ai_mode",
        applied_calls=[
            {
                "index": index,
                "tool": f"subcomponent:{piece.spec.id}",
                "ok": True,
                "kind": piece.kind,
                "calls": piece.calls,
            }
            for index, piece in enumerate(built)
        ],
        note=(
            "Dry-run only. Combined from independently built subcomponents. "
            "Apply commits via one replace_assembly. Unmet fragments stay unmet. "
            "physical_validation stays false."
        ),
    )
    pending = preview.pop("_pending", None)
    if not preview.get("ok") or pending is None:
        trail.complete(
            "combine",
            detail=str(preview.get("error") or "combine preview failed")
            + "; one-tree fallback",
        )
        return None
    trail.complete(
        "combine",
        detail=(
            f"built={len(built)}; unmet={unmet or 'none'}; "
            f"mates={len(report.get('mates') or [])}; "
            f"offsets={len(report.get('offsets') or [])}"
        ),
    )
    morph = parse_morphology_brief(text)
    capability = parse_capability_brief(text, morph)
    capability_rows = [item.as_dict() for item in capability.to_requirements()]
    brief_payload: dict[str, Any] = {
        "schema": "franklin.studio_ai_mode.proposal.v1",
        "kind": "decomposed_combine",
        "source": "studio_decompose",
        "goal": text,
        "morphology": morph.model_dump(mode="json"),
        "capability": capability.model_dump(mode="json"),
        "capability_requirements": capability_rows,
        "decomposition": {
            "summary": decomposition.summary,
            "source": decomposition.source,
            "subcomponents": [
                item.model_dump(mode="json") for item in decomposition.subcomponents
            ],
            "unmet": unmet,
            "mates": report.get("mates") or [],
            "offsets": report.get("offsets") or [],
            "combine": report,
        },
        "assumptions": list(morph.assumptions) + list(capability.assumptions),
        "tool_calls": [
            {"index": call["index"], "tool": call["tool"], "ok": True}
            for call in preview.get("applied_calls") or []
        ],
        "physical_validation": False,
        "note": (
            f"Decomposed into {len(decomposition.subcomponents)} subcomponents; "
            f"built {len(built)}; unmet {unmet or 'none'}. "
            "Apply is digest-gated; verifiers decide; physical_validation stays false."
        ),
    }
    message = brief_payload["note"]
    live = live_digests(editor, workspace)
    transcript = DesignTranscript(
        session_id=f"studio-ai-decomp-{_hash(text)[:10]}",
        recorded_by="studio_ai_mode",
        initial_scene_sha256=live["scene_sha256"],
        initial_design_sha256=live["design_sha256"],
        calls=[],
    )
    return {
        "transcript": transcript,
        "brief_payload": brief_payload,
        "capability_rows": capability_rows,
        "preview": preview,
        "pending": pending,
        "message": message,
        "llm_batch": {
            "status": "decomposed",
            "provider": "offline" if decomposition.source == "offline" else llm_status()["provider"],
            "text": message,
            "calls": [],
            "prompt_sha256": "",
            "response_sha256": "",
            "harness": "propose_subcomponents",
            "kind": "decomposed_combine",
            "subcomponents": [item.id for item in decomposition.subcomponents],
            "unmet": unmet,
        },
    }


@gated("physical_agent.hardware.studio_ai_mode.propose_from_goal")
def propose_from_goal(
    editor: EditSession,
    goal: str,
    *,
    workspace: str | Any = ".",
    seed: int = 0,
    force: bool = False,
    include_llm_comment: bool = True,
    prefer_llm_tools: bool = True,
    progress: ProgressTrail | None = None,
) -> dict[str, Any]:
    """Parse goal → optional LLM tool batch → digest-gated proposal preview.

    Does not mutate ``editor``. On success the returned ``_pending`` must be
    stored by the Studio handler for Apply/Reject.
    """

    trail = progress or ProgressTrail("propose")
    text = (goal or "").strip()
    if not text:
        trail.fail("parse_goal", detail="goal must be non-empty", label="Parse goal")
        trail.finish(ok=False, detail="goal must be non-empty")
        return {
            "ok": False,
            "error": "goal must be non-empty",
            "progress": trail.as_dict(),
            "physical_validation": False,
            "recovery_options": ["enter a prose design goal in the AI chat"],
        }

    trail.begin("parse_goal", "Parsing goal…")
    digests = live_digests(editor, workspace)
    instance_ids = [item.instance_id for item in editor.assembly.instances]
    trail.complete("parse_goal", detail="goal accepted")

    trail.begin("context_pack", "Assembling inventory context pack…")
    context_pack = build_ai_context_pack(
        editor,
        text,
        digests=digests,
        instance_ids=instance_ids,
    )
    pack_meta = context_pack_summary(context_pack)
    trail.complete(
        "context_pack",
        detail=(
            f"builders={pack_meta.get('catalogue_builders_included')}; "
            f"tools={pack_meta.get('batchable_tool_count')}; "
            f"truncated={pack_meta.get('truncated')}"
        ),
    )

    llm_batch: dict[str, Any] = {
        "status": "skipped",
        "provider": "none",
        "text": "",
        "calls": [],
        "prompt_sha256": "",
        "response_sha256": "",
        "context_pack": pack_meta,
    }
    llm_calls: list[DesignToolCall] = []
    used_decompose = False
    transcript: DesignTranscript | None = None
    brief_payload: dict[str, Any] = {}
    capability_rows: list[dict[str, Any]] = []
    preview: dict[str, Any] = {"ok": False}
    pending = None
    llm: dict[str, Any] = {}
    messages: list[dict[str, Any]] = []

    if should_decompose(text):
        decomposed = _run_decomposed_proposal(
            editor,
            text,
            workspace=workspace,
            seed=seed,
            prefer_llm_tools=prefer_llm_tools,
            include_llm_comment=include_llm_comment,
            trail=trail,
        )
        if decomposed is not None:
            used_decompose = True
            llm_batch = {**llm_batch, **decomposed["llm_batch"]}
            transcript = decomposed["transcript"]
            brief_payload = decomposed["brief_payload"]
            capability_rows = decomposed["capability_rows"]
            preview = decomposed["preview"]
            pending = decomposed["pending"]
            llm = {
                "status": llm_batch.get("status"),
                "provider": llm_batch.get("provider"),
                "model": llm_batch.get("model"),
                "text": llm_batch.get("text") or "",
                "prompt_sha256": llm_batch.get("prompt_sha256") or "",
                "response_sha256": llm_batch.get("response_sha256") or "",
                "harness": llm_batch.get("harness"),
                "error": llm_batch.get("error"),
                "context_pack": pack_meta,
                "validation_reason": llm_batch.get("validation_reason"),
                "retried": bool(llm_batch.get("retried")),
                "port_revise": bool(llm_batch.get("port_revise")),
                "fault_revise": bool(llm_batch.get("fault_revise")),
                "design_tree": llm_batch.get("design_tree"),
                "tree_faults": llm_batch.get("tree_faults") or [],
                "kind": "decomposed_combine",
                "subcomponents": llm_batch.get("subcomponents") or [],
                "unmet": llm_batch.get("unmet") or [],
            }
            messages = [
                {"role": "user", "content": text},
                {
                    "role": "assistant",
                    "content": decomposed["message"],
                    "provider": llm.get("provider"),
                    "status": llm.get("status"),
                    "harness": llm.get("harness"),
                    "physical_validation": False,
                },
            ]
    else:
        trail.skip("decompose", "Single-mechanism goal; not split")

    if not used_decompose:
        codesign_goal = _codesign_owns_goal(text)
        if prefer_llm_tools and include_llm_comment and not codesign_goal:
            trail.begin("calling_llm", "Calling LLM tool harness…")
            llm_batch = _llm_tool_batch(
                text,
                digests=digests,
                instance_ids=instance_ids,
                editor=editor,
                context_pack=context_pack,
            )
            llm_calls = list(llm_batch.get("calls") or [])
            pack_meta = llm_batch.get("context_pack") or pack_meta
            status = str(llm_batch.get("status") or "unknown")
            # Hollow batches are cleared inside _llm_tool_batch — never treat as
            # successful llm_tool_batch.
            if status in {"hollow_batch", "empty_batch"} and llm_calls:
                llm_calls = []
            trail.complete(
                "calling_llm",
                detail=(
                    f"harness status={status}; calls={len(llm_calls)}"
                    + (
                        f"; reason={llm_batch.get('validation_reason')}"
                        if llm_batch.get("validation_reason")
                        else ""
                    )
                    + ("; retried" if llm_batch.get("retried") else "")
                ),
                label=(
                    "LLM tool harness"
                    if status == "model"
                    else f"LLM harness ({status})"
                ),
            )
        elif codesign_goal:
            trail.skip(
                "calling_llm",
                "LLM design tree skipped",
                detail=(
                    "serial arm / hand+arm uses compile_codesign; a brain "
                    "interface uses design_brain_interface — not N catalogue parts"
                ),
            )
        else:
            trail.skip(
                "calling_llm",
                "LLM tool harness skipped",
                detail="prefer_llm_tools/include_llm_comment disabled",
            )

        llm = {
            "status": llm_batch.get("status"),
            "provider": llm_batch.get("provider"),
            "model": llm_batch.get("model"),
            "text": llm_batch.get("text") or "",
            "prompt_sha256": llm_batch.get("prompt_sha256") or "",
            "response_sha256": llm_batch.get("response_sha256") or "",
            "harness": llm_batch.get("harness"),
            "error": llm_batch.get("error"),
            "context_pack": pack_meta,
            "validation_reason": llm_batch.get("validation_reason"),
            "retried": bool(llm_batch.get("retried")),
            "port_revise": bool(llm_batch.get("port_revise")),
            "fault_revise": bool(llm_batch.get("fault_revise")),
            "design_tree": llm_batch.get("design_tree"),
            "tree_faults": llm_batch.get("tree_faults") or [],
        }

        trail.begin("build_transcript", "Building proposal transcript…")
        transcript, brief_payload, capability_rows = _build_transcript(
            goal=text,
            digests=digests,
            seed=seed,
            llm_calls=llm_calls or None,
            design_tree=llm_batch.get("design_tree") if llm_calls else None,
        )
        trail.complete(
            "build_transcript",
            detail=f"kind={brief_payload.get('kind')}; tools={len(transcript.calls)}",
        )

        if include_llm_comment and not llm_calls and str(llm.get("status") or "") == "skipped":
            trail.begin("llm_commentary", "Requesting LLM commentary…")
            commentary = _llm_comment(text, brief_payload)
            llm = {
                **llm,
                **commentary,
                "harness": llm.get("harness") or "commentary",
            }
            trail.complete(
                "llm_commentary",
                detail=f"status={commentary.get('status')}",
            )
        elif not llm_calls:
            trail.skip(
                "llm_commentary",
                "LLM commentary skipped",
                detail=f"harness status={llm.get('status')}",
            )

        messages = [
            {"role": "user", "content": text},
            {
                "role": "assistant",
                "content": llm.get("text") or "",
                "provider": llm.get("provider"),
                "status": llm.get("status"),
                "harness": llm.get("harness"),
                "physical_validation": False,
            },
        ]

        if not transcript.calls:
            trail.skip("dry_run", "Dry-run skipped (no mutating tools)")
            trail.skip("staging", "Nothing to stage")
            progress_payload = trail.finish(ok=True)
            return {
                "ok": True,
                "pending": False,
                "llm": llm_status() | {"commentary": llm},
                "messages": messages,
                "proposal": brief_payload,
                "preview": None,
                "requirements": capability_rows,
                "digests": digests,
                "context_pack": pack_meta,
                "progress": progress_payload,
                "physical_validation": False,
                "note": (
                    "No mutating tool calls for this goal yet. MorphologyBrief was "
                    "parsed for display. With an LLM key, Propose asks for a "
                    "kinds → parts → placement tree (not one-shot mates). Offline, "
                    "author a 3 DoF arm, a dextrous hand+arm, or a non-invasive "
                    "brain interface to stage a compiler."
                ),
            }

        trail.begin("dry_run", "Dry-running tool batch…")
        preview = preview_transcript_apply(
            editor,
            transcript,
            workspace=workspace,
            transcript_name=f"ai-mode:{brief_payload['kind']}",
            force=force,
        )
        pending = preview.pop("_pending", None)
        fault = dry_run_fault_text(preview) if not preview.get("ok") else None
        fault_revise_attempted = False
        if (
            fault
            and brief_payload.get("kind") in {"llm_tool_batch", "design_tree"}
            and prefer_llm_tools
            and include_llm_comment
        ):
            fault_revise_attempted = True
            (
                revise_batch,
                revise_calls,
                revise_transcript,
                revise_brief,
                revise_caps,
                revise_preview,
                revise_pending,
            ) = _attempt_dry_run_fault_revise(
                goal=text,
                digests=digests,
                instance_ids=instance_ids,
                editor=editor,
                context_pack=context_pack,
                seed=seed,
                workspace=workspace,
                force=force,
                fault=fault,
                trail=trail,
            )
            llm["fault_revise"] = True
            llm["port_revise"] = "has no port" in fault.lower() or "no port" in fault.lower()
            llm["fault_text"] = fault
            if revise_batch is not None:
                llm = {
                    **llm,
                    "status": revise_batch.get("status") or llm.get("status"),
                    "text": revise_batch.get("text") or llm.get("text") or "",
                    "prompt_sha256": revise_batch.get("prompt_sha256")
                    or llm.get("prompt_sha256")
                    or "",
                    "response_sha256": revise_batch.get("response_sha256")
                    or llm.get("response_sha256")
                    or "",
                    "validation_reason": revise_batch.get("validation_reason"),
                    "retried": bool(revise_batch.get("retried")),
                    "context_pack": revise_batch.get("context_pack") or pack_meta,
                    "fault_revise": True,
                }
                pack_meta = llm.get("context_pack") or pack_meta
            if revise_transcript is not None and revise_preview is not None:
                llm_calls = revise_calls
                transcript = revise_transcript
                brief_payload = revise_brief or brief_payload
                capability_rows = revise_caps
                preview = revise_preview
                pending = revise_pending

        # After fault revise still fails (or revise empty): honest morphology fallback.
        if (
            not preview.get("ok")
            and brief_payload.get("kind") in {"llm_tool_batch", "design_tree"}
            and fault_revise_attempted
        ):
            trail.begin(
                "morphology_fallback",
                "Falling back to morphology_brief after dry-run fault…",
            )
            prior_fault = fault or dry_run_fault_text(preview) or str(
                preview.get("error") or "dry-run failed"
            )
            transcript, brief_payload, capability_rows = _build_transcript(
                goal=text,
                digests=digests,
                seed=seed,
                llm_calls=None,
            )
            llm["fault_revise"] = True
            llm["fault_text"] = prior_fault
            llm["morphology_fallback"] = True
            llm["text"] = (
                (llm.get("text") or "")
                + f" Dry-run failed after fault revise ({prior_fault}); "
                "falling back to deterministic morphology_brief."
            ).strip()
            if transcript.calls:
                preview = preview_transcript_apply(
                    editor,
                    transcript,
                    workspace=workspace,
                    transcript_name=f"ai-mode:{brief_payload['kind']}",
                    force=force,
                )
                pending = preview.pop("_pending", None)
                trail.complete(
                    "morphology_fallback",
                    detail=(
                        f"kind={brief_payload.get('kind')}; "
                        f"dry_run={'ok' if preview.get('ok') else 'fail'}"
                    ),
                )
            else:
                pending = None
                preview = {"ok": True, "skipped": True, "reason": "morphology_informational"}
                trail.complete(
                    "morphology_fallback",
                    detail=f"kind={brief_payload.get('kind')}; no mutating tools",
                )
                brief_payload = {
                    **brief_payload,
                    "note": (
                        "LLM dry-run failed after one fault-aware revise "
                        f"({prior_fault}); morphology_brief has no Apply-able "
                        "mutators for this goal. physical_validation stays false."
                    ),
                }

    if not used_decompose:
        if preview.get("ok") and not preview.get("skipped"):
            trail.complete("dry_run", detail="digest-gated dry-run ok")
        elif preview.get("skipped"):
            trail.complete(
                "dry_run",
                detail="superseded by morphology_brief (informational; no mutators)",
            )
        else:
            trail.fail(
                "dry_run",
                detail=str(preview.get("error") or "dry-run failed"),
                label="Dry-run tool batch",
            )

    if preview.get("ok") and pending is not None and capability_rows:
        trail.begin("capability_stamp", "Stamping capability requirements…")
        pending = _augment_pending_with_capability(
            pending,
            capability_rows,
            brief_payload["capability"],
            workspace=workspace,
        )
        preview["after_scene_sha256"] = pending.after_scene_sha256
        preview["after_design_sha256"] = pending.after_design_sha256
        req_report = check_requirements(pending.after_assembly, fast=True).as_dict()
        req_report["physical_validation"] = False
        brief_payload["requirement_check"] = req_report
        trail.complete("capability_stamp", detail=f"rows={len(capability_rows)}")
    elif capability_rows:
        trail.skip("capability_stamp", "Capability stamp skipped")

    if preview.get("ok") and pending is not None and not preview.get("skipped"):
        trail.begin("safe_revise", "Applying unambiguous revise on preview…")
        pending, revise_report = _apply_safe_revise_to_pending(
            pending, workspace=workspace
        )
        preview["after_scene_sha256"] = pending.after_scene_sha256
        preview["after_design_sha256"] = pending.after_design_sha256
        preview["safe_revise"] = {
            "closed": revise_report.get("closed"),
            "ok": revise_report.get("ok"),
            "action_count": len(revise_report.get("actions") or []),
            "skipped_count": len(revise_report.get("skipped") or []),
            "physical_validation": False,
        }
        brief_payload["safe_revise"] = preview["safe_revise"]
        trail.complete(
            "safe_revise",
            detail=(
                f"actions={preview['safe_revise']['action_count']}; "
                f"closed={preview['safe_revise']['closed']}"
            ),
        )
    else:
        trail.skip("safe_revise", "Safe revise skipped")

    if preview.get("ok") and pending is not None and not preview.get("skipped"):
        trail.begin("geometry_judge", "Judging spatial layout…")
        judgement = _stamp_geometry_judgement(pending, preview, brief_payload)
        if (
            not judgement.ok
            and brief_payload.get("kind") in {"llm_tool_batch", "design_tree"}
            and prefer_llm_tools
            and include_llm_comment
        ):
            fault = judgement.fault_text()
            llm["geometry_revise"] = True
            llm["fault_text"] = fault
            (
                revise_batch,
                revise_calls,
                revise_transcript,
                revise_brief,
                revise_caps,
                revise_preview,
                revise_pending,
            ) = _attempt_dry_run_fault_revise(
                goal=text,
                digests=digests,
                instance_ids=instance_ids,
                editor=editor,
                context_pack=context_pack,
                seed=seed,
                workspace=workspace,
                force=force,
                fault=fault,
                trail=trail,
            )
            if revise_transcript is not None and revise_preview is not None and revise_pending is not None:
                llm_calls = revise_calls
                transcript = revise_transcript
                brief_payload = revise_brief or brief_payload
                capability_rows = revise_caps
                preview = revise_preview
                pending = revise_pending
                if capability_rows:
                    pending = _augment_pending_with_capability(
                        pending,
                        capability_rows,
                        brief_payload["capability"],
                        workspace=workspace,
                    )
                pending, revise_report = _apply_safe_revise_to_pending(
                    pending, workspace=workspace
                )
                preview["after_scene_sha256"] = pending.after_scene_sha256
                preview["after_design_sha256"] = pending.after_design_sha256
                if revise_batch is not None:
                    llm["status"] = revise_batch.get("status") or llm.get("status")
                judgement = _stamp_geometry_judgement(pending, preview, brief_payload)
        if not judgement.ok:
            _reject_pending_geometry(preview, judgement)
            pending = None
            trail.fail("geometry_judge", detail=preview.get("error") or "layout invalid")
        else:
            trail.complete(
                "geometry_judge",
                detail=f"status={judgement.status}; findings={len(judgement.findings)}",
            )
    else:
        trail.skip("geometry_judge", "Geometry judge skipped")

    tool_stream = [
        {
            "index": call.index,
            "tool": call.tool,
            "status": "proposed",
            "arguments_keys": sorted(call.arguments.keys()),
            "source": brief_payload.get("source"),
        }
        for call in (transcript.calls if transcript is not None else [])
    ]
    if used_decompose and not tool_stream:
        tool_stream = [
            {
                "index": int(row.get("index") or i),
                "tool": str(row.get("tool") or "subcomponent"),
                "status": "dry_run_ok",
                "arguments_keys": [],
                "source": "studio_decompose",
            }
            for i, row in enumerate(preview.get("applied_calls") or [])
        ]
    if preview.get("ok"):
        for row in tool_stream:
            row["status"] = "dry_run_ok"

    if preview.get("ok") and pending is not None:
        trail.begin("staging", "Staging digest-gated proposal…")
        trail.complete(
            "staging",
            detail=f"proposal_id={pending.proposal_id[:10]}…",
        )
    else:
        trail.skip("staging", "Staging skipped")

    progress_payload = trail.finish(ok=bool(preview.get("ok")))
    preview_out = None if preview.get("skipped") else {
        k: v for k, v in preview.items() if k != "_pending"
    }
    result = {
        "ok": bool(preview.get("ok")),
        "pending": bool(preview.get("ok") and pending is not None and not preview.get("skipped")),
        "llm": llm_status() | {"commentary": llm},
        "messages": messages,
        "proposal": brief_payload,
        "preview": preview_out,
        "tool_stream": tool_stream,
        "requirements": capability_rows,
        "digests": digests,
        "context_pack": pack_meta,
        "progress": progress_payload,
        "physical_validation": False,
        "note": brief_payload["note"],
    }
    if pending is not None:
        result["_pending"] = pending
        result["proposal_id"] = pending.proposal_id
    if not preview.get("ok"):
        result["error"] = preview.get("error")
        result["recovery_options"] = preview.get("recovery_options") or [
            "ensure the open design digests match",
            "retry with force only when intentionally applying onto a divergent document",
            "simplify the LLM tool batch if dry-run rejected a call",
        ]
    return result


def try_llm_harness_proposal(
    editor: EditSession,
    goal: str,
    *,
    workspace: str | Any = ".",
    seed: int = 0,
    force: bool = False,
    progress: ProgressTrail | None = None,
) -> dict[str, Any]:
    """Attempt inventory + LLM batch → dry-run proposal without morphology fallback.

    Used by Build-from-goal before Part-0. Returns ``ok=True`` with ``_pending``
    only when the harness produced a valid non-hollow batch that dry-ran cleanly.
    Never sets ``physical_validation``.
    """

    trail = progress
    text = (goal or "").strip()
    if should_decompose(text):
        if trail is not None:
            trail.begin("harness_attempt", "Decomposing goal into subcomponents…")
        result = propose_from_goal(
            editor,
            text,
            workspace=workspace,
            seed=seed,
            force=force,
            include_llm_comment=True,
            prefer_llm_tools=True,
            progress=None,
        )
        pending = result.get("_pending")
        kind = str((result.get("proposal") or {}).get("kind") or "decomposed")
        if trail is not None:
            trail.complete(
                "harness_attempt",
                detail=f"kind={kind}; pending={bool(pending)}",
            )
        if result.get("ok") and pending is not None:
            return {
                "ok": True,
                "path": "harness",
                "reason": kind,
                "pending": True,
                "llm": result.get("llm") or {},
                "proposal": result.get("proposal"),
                "preview": result.get("preview"),
                "requirements": result.get("requirements") or [],
                "digests": result.get("digests") or live_digests(editor, workspace),
                "context_pack": result.get("context_pack"),
                "physical_validation": False,
                "_pending": pending,
                "proposal_id": result.get("proposal_id") or pending.proposal_id,
                "note": (
                    result.get("note")
                    or "Staged from independently built subcomponents. "
                    "Apply is digest-gated; physical_validation stays false."
                ),
            }
        return {
            "ok": False,
            "path": "harness",
            "reason": str(result.get("error") or "decompose_failed"),
            "llm": result.get("llm") or {},
            "error": result.get("error") or "decompose did not stage a proposal",
            "physical_validation": False,
        }
    if _codesign_owns_goal(text):
        # Do not stage an LLM tree of N 1-DoF modules. Compile the chain.
        if trail is not None:
            trail.skip(
                "context_pack",
                "Inventory pack skipped",
                detail="serial arm / hand+arm uses compile_codesign; brain interface uses design_brain_interface",
            )
            trail.begin("harness_attempt", "Compiling authored design…")
        result = propose_from_goal(
            editor,
            text,
            workspace=workspace,
            seed=seed,
            force=force,
            include_llm_comment=False,
            prefer_llm_tools=False,
            progress=None,
        )
        pending = result.get("_pending")
        kind = str((result.get("proposal") or {}).get("kind") or "codesign")
        if trail is not None:
            trail.complete(
                "harness_attempt",
                detail=f"kind={kind}; pending={bool(pending)}",
            )
        if result.get("ok") and pending is not None:
            return {
                "ok": True,
                "path": "harness",
                "reason": kind,
                "pending": True,
                "llm": result.get("llm") or {},
                "proposal": result.get("proposal"),
                "preview": result.get("preview"),
                "requirements": result.get("requirements") or [],
                "digests": result.get("digests") or live_digests(editor, workspace),
                "context_pack": result.get("context_pack"),
                "physical_validation": False,
                "_pending": pending,
                "proposal_id": result.get("proposal_id") or pending.proposal_id,
                "note": (
                    "Staged from design_brain_interface (authored headset)."
                    if kind == "brain_interface"
                    else "Staged from compile_codesign (connected chain). Apply is "
                    "digest-gated; physical_validation stays false."
                    if "codesign" in kind
                    else (
                        "Staged compiler proposal. Apply is digest-gated; "
                        "physical_validation stays false."
                    )
                ),
            }
        return {
            "ok": False,
            "path": "harness",
            "reason": "codesign_failed",
            "llm": result.get("llm") or {},
            "error": result.get("error") or "codesign dry-run failed",
            "physical_validation": False,
        }
    digests = live_digests(editor, workspace)
    instance_ids = [item.instance_id for item in editor.assembly.instances]
    if trail is not None:
        trail.begin("context_pack", "Assembling inventory context pack…")
    context_pack = build_ai_context_pack(
        editor,
        text,
        digests=digests,
        instance_ids=instance_ids,
    )
    pack_meta = context_pack_summary(context_pack)
    if trail is not None:
        trail.complete(
            "context_pack",
            detail=(
                f"builders={pack_meta.get('catalogue_builders_included')}; "
                f"tools={pack_meta.get('batchable_tool_count')}"
            ),
        )
        trail.begin("harness_attempt", "Trying LLM tool harness…")

    llm_batch = _llm_tool_batch(
        text,
        digests=digests,
        instance_ids=instance_ids,
        editor=editor,
        context_pack=context_pack,
    )
    llm_calls = list(llm_batch.get("calls") or [])
    status = str(llm_batch.get("status") or "unknown")
    if trail is not None:
        trail.complete(
            "harness_attempt",
            detail=f"status={status}; calls={len(llm_calls)}",
            label=(
                "LLM harness ok"
                if status == "model" and llm_calls
                else f"LLM harness ({status})"
            ),
        )

    if not llm_calls or status != "model":
        return {
            "ok": False,
            "path": "harness",
            "reason": status if status != "model" else "empty_batch",
            "llm": llm_batch,
            "context_pack": pack_meta,
            "physical_validation": False,
        }

    if trail is not None:
        trail.begin("harness_dry_run", "Dry-running harness tool batch…")
    transcript, brief_payload, capability_rows = _build_transcript(
        goal=text,
        digests=digests,
        seed=seed,
        llm_calls=llm_calls,
        design_tree=llm_batch.get("design_tree"),
    )
    # Guard: never present a hollow batch; a compiled design_tree is the success path.
    if brief_payload.get("kind") not in {"llm_tool_batch", "design_tree"} or not transcript.calls:
        if trail is not None:
            trail.fail("harness_dry_run", detail="no valid harness transcript")
        return {
            "ok": False,
            "path": "harness",
            "reason": "no_transcript",
            "llm": llm_batch,
            "context_pack": pack_meta,
            "physical_validation": False,
        }

    preview = preview_transcript_apply(
        editor,
        transcript,
        workspace=workspace,
        transcript_name=f"ai-mode:{brief_payload['kind']}",
        force=force,
    )
    pending = preview.pop("_pending", None)
    fault = dry_run_fault_text(preview) if not preview.get("ok") else None
    if fault:
        (
            revise_batch,
            revise_calls,
            revise_transcript,
            revise_brief,
            revise_caps,
            revise_preview,
            revise_pending,
        ) = _attempt_dry_run_fault_revise(
            goal=text,
            digests=digests,
            instance_ids=instance_ids,
            editor=editor,
            context_pack=context_pack,
            seed=seed,
            workspace=workspace,
            force=force,
            fault=fault,
            trail=trail,
        )
        if revise_batch is not None:
            llm_batch = {
                **revise_batch,
                "fault_revise": True,
                "fault_text": fault,
                "port_revise": (
                    "has no port" in fault.lower() or "no port" in fault.lower()
                ),
            }
            pack_meta = llm_batch.get("context_pack") or pack_meta
        if revise_transcript is not None and revise_preview is not None:
            llm_calls = revise_calls
            transcript = revise_transcript
            brief_payload = revise_brief or brief_payload
            capability_rows = revise_caps
            preview = revise_preview
            pending = revise_pending
        elif revise_batch is not None:
            llm_batch = {
                **(revise_batch if isinstance(revise_batch, dict) else llm_batch),
                "fault_revise": True,
                "fault_text": fault,
            }

    if not preview.get("ok") or pending is None:
        if trail is not None:
            trail.fail(
                "harness_dry_run",
                detail=str(preview.get("error") or "dry-run failed"),
            )
        return {
            "ok": False,
            "path": "harness",
            "reason": "dry_run_failed",
            "llm": {
                **llm_batch,
                "fault_revise": bool(fault),
                "fault_text": fault,
            },
            "preview": {k: v for k, v in preview.items() if k != "_pending"},
            "proposal": brief_payload,
            "context_pack": pack_meta,
            "physical_validation": False,
            "error": preview.get("error"),
        }

    if capability_rows:
        pending = _augment_pending_with_capability(
            pending,
            capability_rows,
            brief_payload["capability"],
            workspace=workspace,
        )
        preview["after_scene_sha256"] = pending.after_scene_sha256
        preview["after_design_sha256"] = pending.after_design_sha256

    pending, revise_report = _apply_safe_revise_to_pending(
        pending, workspace=workspace
    )
    preview["after_scene_sha256"] = pending.after_scene_sha256
    preview["after_design_sha256"] = pending.after_design_sha256
    preview["safe_revise"] = {
        "closed": revise_report.get("closed"),
        "ok": revise_report.get("ok"),
        "action_count": len(revise_report.get("actions") or []),
        "skipped_count": len(revise_report.get("skipped") or []),
        "physical_validation": False,
    }
    brief_payload["safe_revise"] = preview["safe_revise"]

    judgement = _stamp_geometry_judgement(pending, preview, brief_payload)
    if not judgement.ok:
        fault = judgement.fault_text()
        (
            revise_batch,
            revise_calls,
            revise_transcript,
            revise_brief,
            revise_caps,
            revise_preview,
            revise_pending,
        ) = _attempt_dry_run_fault_revise(
            goal=text,
            digests=digests,
            instance_ids=instance_ids,
            editor=editor,
            context_pack=context_pack,
            seed=seed,
            workspace=workspace,
            force=force,
            fault=fault,
            trail=trail,
        )
        if revise_transcript is not None and revise_preview is not None and revise_pending is not None:
            llm_batch = {**(revise_batch or llm_batch), "geometry_revise": True, "fault_text": fault}
            llm_calls = revise_calls
            transcript = revise_transcript
            brief_payload = revise_brief or brief_payload
            capability_rows = revise_caps
            preview = revise_preview
            pending = revise_pending
            if capability_rows:
                pending = _augment_pending_with_capability(
                    pending,
                    capability_rows,
                    brief_payload["capability"],
                    workspace=workspace,
                )
            pending, revise_report = _apply_safe_revise_to_pending(
                pending, workspace=workspace
            )
            preview["after_scene_sha256"] = pending.after_scene_sha256
            preview["after_design_sha256"] = pending.after_design_sha256
            judgement = _stamp_geometry_judgement(pending, preview, brief_payload)
        if not judgement.ok:
            if trail is not None:
                trail.fail("geometry_judge", detail=judgement.fault_text())
            return {
                "ok": False,
                "path": "harness",
                "reason": "geometry_judge_failed",
                "llm": {
                    **llm_batch,
                    "geometry_revise": True,
                    "fault_text": judgement.fault_text(),
                },
                "preview": {k: v for k, v in preview.items() if k != "_pending"},
                "proposal": brief_payload,
                "context_pack": pack_meta,
                "physical_validation": False,
                "error": judgement.fault_text(),
            }

    if trail is not None:
        trail.complete(
            "harness_dry_run",
            detail=f"proposal_id={pending.proposal_id[:10]}…",
        )

    return {
        "ok": True,
        "path": "harness",
        "pending": True,
        "llm": llm_batch,
        "proposal": brief_payload,
        "preview": {k: v for k, v in preview.items() if k != "_pending"},
        "requirements": capability_rows,
        "digests": digests,
        "context_pack": pack_meta,
        "physical_validation": False,
        "_pending": pending,
        "proposal_id": pending.proposal_id,
        "note": (
            "Staged from LLM batch_design_tools dry-run. Apply is digest-gated; "
            "physical_validation stays false; fab_ready is not claimed from the "
            "harness alone."
        ),
    }


__all__ = [
    "llm_status",
    "propose_from_goal",
    "try_llm_harness_proposal",
]
