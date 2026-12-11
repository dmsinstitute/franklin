"""Engineering-source citations for placed parts.

Agents may propose parts; this module decides whether each instance carries a
**real** published locator (standard designation, manufacturer datasheet URL,
or journal article with a retrieved content hash). Empty LLM prose and
invented DOIs without a hashed snapshot do not pass.

Honesty rules:
* Never mint a DOI, URL, or content hash.
* ``standard`` cites may use the part's published ``standard`` / designation.
* ``datasheet`` / ``manufacturer_page`` / ``journal_article`` require a
  non-empty locator; ``manufacturer`` status also requires ``content_sha256``
  of a retrieved artifact (agent-supplied, not fabricated here).
* ``physical_validation`` stays false.
"""

from __future__ import annotations

from ..harness_gate import gated

import hashlib
import json
import re
from typing import Any, Literal

from pydantic import BaseModel, ConfigDict, Field, model_validator

from .assembly import Assembly
from .grounded_catalogue import load_grounded_components

CitationKind = Literal[
    "standard",
    "datasheet",
    "manufacturer_page",
    "journal_article",
    "handbook",
]

CitationStatus = Literal["manufacturer", "declared", "missing"]

HASH_REQUIRED_KINDS = frozenset(
    {"datasheet", "manufacturer_page", "journal_article", "handbook"}
)

_DOI_RE = re.compile(r"^10\.\d{4,9}/\S+$", re.IGNORECASE)
_URL_RE = re.compile(r"^https?://\S+$", re.IGNORECASE)

#: Instances that are mass/geometry placeholders, not procured articles.
_SKIP_PROCUREMENT = frozenset({"unresolved", "fabricate", "operator", "allowance"})


def _sha256(payload: Any) -> str:
    return hashlib.sha256(
        json.dumps(
            payload,
            sort_keys=True,
            separators=(",", ":"),
            ensure_ascii=True,
            default=str,
        ).encode("utf-8")
    ).hexdigest()


class EngineeringCitation(BaseModel):
    """One cited source attached to a placed instance."""

    model_config = ConfigDict(extra="forbid")

    schema_id: str = "franklin.engineering_citation.v1"
    kind: CitationKind
    #: URL, DOI (``10.xxxx/...``), or standard text (``ISO 3408``, ``MGN15``…).
    locator: str
    title: str = ""
    #: Who asserted this cite (agent id, tool, or ``grounded_catalogue``).
    asserted_by: str = "unspecified"
    status: CitationStatus = "declared"
    content_sha256: str = ""
    note: str = ""
    physical_validation: bool = False

    @model_validator(mode="after")
    def _check_honesty(self) -> EngineeringCitation:
        if self.physical_validation:
            raise ValueError("citations cannot claim physical_validation=True")
        locator = self.locator.strip()
        if not locator:
            raise ValueError("citation locator must be non-empty")
        if self.status == "missing":
            raise ValueError("do not attach a missing citation; omit it instead")
        if self.kind == "journal_article":
            if not (_DOI_RE.match(locator) or _URL_RE.match(locator)):
                raise ValueError(
                    "journal_article locator must be a DOI (10.xxxx/…) or http(s) URL"
                )
            if self.status == "manufacturer" and not self.content_sha256:
                raise ValueError(
                    "journal_article with status=manufacturer requires "
                    "content_sha256 of a retrieved snapshot; do not invent a DOI"
                )
            if self.status == "declared" and not self.content_sha256:
                raise ValueError(
                    "journal_article requires content_sha256 of a retrieved "
                    "PDF/HTML snapshot under the workspace allowlist — "
                    "declared-without-hash is how invented DOIs sneak in"
                )
        if self.kind in HASH_REQUIRED_KINDS and self.status == "manufacturer":
            if not self.content_sha256:
                raise ValueError(
                    f"{self.kind} with status=manufacturer requires content_sha256"
                )
        if self.kind in {"datasheet", "manufacturer_page"} and not _URL_RE.match(
            locator
        ):
            raise ValueError(f"{self.kind} locator must be an http(s) URL")
        return self

    def as_dict(self) -> dict[str, Any]:
        payload = self.model_dump(mode="json")
        payload["schema"] = payload.pop("schema_id")
        return payload


class EngineeringGuideline(BaseModel):
    """A named engineering rule the campaign harness can enforce."""

    model_config = ConfigDict(extra="forbid")

    id: str
    title: str
    #: Published locus: standard, handbook section, or journal cite text.
    source_locator: str
    source_kind: CitationKind = "handbook"
    summary: str
    #: How Franklin checks it (verifier id or predicate path).
    check: str
    note: str = ""

    def as_dict(self) -> dict[str, Any]:
        return self.model_dump(mode="json")


def builtin_engineering_guidelines() -> list[EngineeringGuideline]:
    """Guidelines every cited-design campaign must acknowledge."""

    return [
        EngineeringGuideline(
            id="part_source_citation",
            title="Every procured part cites a published source",
            source_locator="Franklin AGENTS.md §evidence honesty; ISO GPS practice",
            source_kind="handbook",
            summary=(
                "No catalogue or custom procured instance may pass without a "
                "standard designation, manufacturer datasheet URL, or journal "
                "article locator plus retrieved content hash."
            ),
            check="check_part_citations",
        ),
        EngineeringGuideline(
            id="no_invented_doi",
            title="Do not invent DOIs or datasheet URLs",
            source_locator="Franklin AGENTS.md §missing stays missing",
            source_kind="handbook",
            summary=(
                "Agents propose locators only when a real artifact was retrieved "
                "and hashed, or when the part already carries a published "
                "standard string / grounded source_urls entry."
            ),
            check="check_part_citations.policy",
        ),
        EngineeringGuideline(
            id="grounded_or_standard_preferred",
            title="Prefer grounded manufacturer records or standards parts",
            source_locator="Franklin grounded_catalogue + PartSpec packs",
            source_kind="handbook",
            summary=(
                "Seed citations from grounded source_urls and PartSpec.standard "
                "before accepting free-form journal cites."
            ),
            check="seed_citations_from_catalogue",
        ),
    ]


def list_engineering_guidelines() -> list[dict[str, Any]]:
    return [item.as_dict() for item in builtin_engineering_guidelines()]


def _citation_ledger(assembly: Assembly) -> dict[str, list[dict[str, Any]]]:
    raw = assembly.parameter_records.get("part_citations")
    if not isinstance(raw, dict):
        return {}
    out: dict[str, list[dict[str, Any]]] = {}
    for key, value in raw.items():
        if isinstance(value, list):
            out[str(key)] = [item for item in value if isinstance(item, dict)]
    return out


@gated("engineering_citations.set_citation_ledger")
def set_citation_ledger(
    assembly: Assembly, ledger: dict[str, list[dict[str, Any]]]
) -> None:
    assembly.parameter_records["part_citations"] = ledger


def instance_needs_citation(instance: Any) -> bool:
    """Return whether this placed instance is a procured/engineering article."""

    params = instance.part.parameters or {}
    if params.get("geometry_status") == "missing":
        return False
    procurement = str(params.get("procurement") or "").lower()
    if procurement in _SKIP_PROCUREMENT:
        return False
    if params.get("mass_status") == "estimated" and not instance.part.solids:
        return False
    # Standards parts, grounded SKUs, and anything with a manufacturer claim.
    if instance.part.standard:
        return True
    if params.get("manufacturer") or params.get("part_number"):
        return True
    if params.get("order_as") or params.get("designation"):
        return True
    if instance.part.category in {
        "actuation",
        "transmission",
        "linear_motion",
        "hardware",
        "structure",
        "electronics",
    }:
        return True
    return bool(instance.part.solids)


@gated("physical_agent.hardware.engineering_citations.attach_part_citation")
def attach_part_citation(
    assembly: Assembly,
    instance_id: str,
    citation: EngineeringCitation | dict[str, Any],
) -> dict[str, Any]:
    """Attach one citation to a placed instance."""

    ids = {item.instance_id for item in assembly.instances}
    if instance_id not in ids:
        raise KeyError(f"no instance {instance_id!r}; available={sorted(ids)}")
    record = (
        citation
        if isinstance(citation, EngineeringCitation)
        else EngineeringCitation.model_validate(citation)
    )
    ledger = _citation_ledger(assembly)
    bucket = list(ledger.get(instance_id) or [])
    payload = record.as_dict()
    # Replace same kind+locator if re-asserted.
    bucket = [
        item
        for item in bucket
        if not (
            item.get("kind") == payload["kind"]
            and item.get("locator") == payload["locator"]
        )
    ]
    bucket.append(payload)
    ledger[instance_id] = bucket
    set_citation_ledger(assembly, ledger)
    return {
        "ok": True,
        "instance_id": instance_id,
        "citation": payload,
        "count": len(bucket),
        "physical_validation": False,
    }


def _grounded_index() -> dict[tuple[str, str], dict[str, Any]]:
    index: dict[tuple[str, str], dict[str, Any]] = {}
    for item in load_grounded_components():
        mfr = str(item.get("manufacturer") or "").strip().lower()
        pn = str(item.get("part_number") or "").strip().lower()
        if mfr and pn:
            index[(mfr, pn)] = item
    return index


@gated("physical_agent.hardware.engineering_citations.seed_citations_from_catalogue")
def seed_citations_from_catalogue(
    assembly: Assembly,
    *,
    asserted_by: str = "grounded_catalogue",
) -> dict[str, Any]:
    """Auto-stamp cites from grounded ``source_urls`` or part ``standard`` strings.

    Does not invent URLs or DOIs. Skips instances that already have cites.
    """

    grounded = _grounded_index()
    seeded: list[str] = []
    skipped: list[str] = []
    ledger = _citation_ledger(assembly)

    for instance in assembly.instances:
        if not instance_needs_citation(instance):
            skipped.append(instance.instance_id)
            continue
        if ledger.get(instance.instance_id):
            skipped.append(instance.instance_id)
            continue
        params = instance.part.parameters or {}
        mfr = str(params.get("manufacturer") or "").strip().lower()
        pn = str(params.get("part_number") or "").strip().lower()
        record = grounded.get((mfr, pn)) if mfr and pn else None
        urls = list((record or {}).get("source_urls") or [])
        provenance = (record or {}).get("provenance") or {}
        content_hash = str(provenance.get("content_hash") or "")

        attached = False
        for url in urls:
            if not _URL_RE.match(str(url)):
                continue
            status: CitationStatus = (
                "manufacturer" if content_hash else "declared"
            )
            # Declared manufacturer pages without page hash are allowed as
            # grounded seeds (URL came from inventory, not the LLM) but stay
            # labeled declared until a snapshot hash exists.
            if status == "manufacturer" and not content_hash:
                status = "declared"
            try:
                attach_part_citation(
                    assembly,
                    instance.instance_id,
                    EngineeringCitation(
                        kind="manufacturer_page",
                        locator=str(url),
                        title=f"{params.get('manufacturer', '')} {params.get('part_number', '')}".strip(),
                        asserted_by=asserted_by,
                        status=status,
                        content_sha256=content_hash,
                        note="seeded from grounded_catalogue source_urls",
                    ),
                )
                attached = True
            except ValueError:
                continue

        standard = (instance.part.standard or "").strip()
        if not attached and standard:
            attach_part_citation(
                assembly,
                instance.instance_id,
                EngineeringCitation(
                    kind="standard",
                    locator=standard,
                    title=instance.part.name,
                    asserted_by=asserted_by,
                    status="declared",
                    note="seeded from CatalogPart.standard / PartSpec designation",
                ),
            )
            attached = True

        if attached:
            seeded.append(instance.instance_id)
        else:
            skipped.append(instance.instance_id)

    return {
        "ok": True,
        "seeded": seeded,
        "skipped": skipped,
        "guidelines": [g.id for g in builtin_engineering_guidelines()],
        "physical_validation": False,
        "note": (
            "Seeded only from grounded source_urls or published standard "
            "strings. No DOIs or URLs were invented."
        ),
    }


def _citation_acceptable(item: dict[str, Any]) -> tuple[bool, str]:
    try:
        raw = dict(item)
        if "schema" in raw and "schema_id" not in raw:
            raw["schema_id"] = raw.pop("schema")
        else:
            raw.pop("schema", None)
        raw.setdefault("schema_id", "franklin.engineering_citation.v1")
        cite = EngineeringCitation.model_validate(raw)
    except Exception as exc:  # noqa: BLE001 — surface validation to report
        return False, str(exc)
    if cite.kind == "journal_article" and not cite.content_sha256:
        return False, "journal_article missing content_sha256"
    if cite.kind in HASH_REQUIRED_KINDS and cite.status == "manufacturer":
        if not cite.content_sha256:
            return False, "manufacturer status missing content_sha256"
    return True, "ok"


@gated("engineering_citations.check_part_citations")
def check_part_citations(assembly: Assembly) -> dict[str, Any]:
    """Fail if any citation-required instance lacks an acceptable source."""

    ledger = _citation_ledger(assembly)
    missing: list[dict[str, Any]] = []
    weak: list[dict[str, Any]] = []
    covered: list[str] = []

    for instance in assembly.instances:
        if not instance_needs_citation(instance):
            continue
        cites = ledger.get(instance.instance_id) or []
        if not cites:
            missing.append(
                {
                    "instance_id": instance.instance_id,
                    "part_id": instance.part.id,
                    "part_name": instance.part.name,
                    "standard": instance.part.standard,
                    "recovery": [
                        "attach_part_citation with kind=standard and the "
                        "published designation, or",
                        "attach a manufacturer datasheet/page URL from the "
                        "real vendor site, or",
                        "attach journal_article with DOI/URL and content_sha256 "
                        "of a retrieved snapshot — do not invent a DOI",
                    ],
                }
            )
            continue
        ok_any = False
        for item in cites:
            good, detail = _citation_acceptable(item)
            if good:
                ok_any = True
            else:
                weak.append(
                    {
                        "instance_id": instance.instance_id,
                        "detail": detail,
                        "citation": item,
                    }
                )
        if ok_any:
            covered.append(instance.instance_id)
        else:
            missing.append(
                {
                    "instance_id": instance.instance_id,
                    "part_id": instance.part.id,
                    "part_name": instance.part.name,
                    "reason": "citations present but none acceptable",
                    "recovery": [
                        "replace weak cites with standard designation or "
                        "URL+content_sha256; never invent DOIs"
                    ],
                }
            )

    ok = not missing
    report = {
        "schema": "franklin.part_citation_report.v1",
        "ok": ok,
        "passed": ok,
        "required_count": len(covered) + len(missing),
        "covered_count": len(covered),
        "missing_count": len(missing),
        "covered": covered,
        "missing": missing,
        "weak": weak,
        "guidelines": list_engineering_guidelines(),
        "fidelity": "declared",
        "physical_validation": False,
        "note": (
            "Citation gate for the engineering-guidelines campaign. "
            "Verifiers decide; agents must not invent DOIs or datasheet URLs."
        ),
        "recovery_options": (
            [
                "seed_citations_from_catalogue",
                "attach_part_citation per missing instance",
            ]
            if missing
            else []
        ),
    }
    report["artifact_sha256"] = _sha256(
        {k: v for k, v in report.items() if k != "artifact_sha256"}
    )
    return report


__all__ = [
    "CitationKind",
    "CitationStatus",
    "EngineeringCitation",
    "EngineeringGuideline",
    "HASH_REQUIRED_KINDS",
    "attach_part_citation",
    "builtin_engineering_guidelines",
    "check_part_citations",
    "instance_needs_citation",
    "list_engineering_guidelines",
    "seed_citations_from_catalogue",
]
