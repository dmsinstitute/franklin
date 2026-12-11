"""Rendering the graph as a view a person can read.

``trace`` returns the whole chain behind a requirement and nothing displays it.
That gap matters more than it sounds: a traceability matrix is the artefact a
reviewer, an auditor and a customer all actually ask for, and "the data is in
the API" is not an answer to any of them.

The view is built around one decision — showing the *weakest link* rather than a
tick. A conventional traceability matrix has a green cell where evidence exists,
which conflates "measured on the article" with "somebody assumed a datasheet
typical". Those differ by five rungs of the assurance ladder and the whole
discipline of this codebase rests on not conflating them, so the ladder is what
the colour encodes.

Self-contained HTML with no external assets, because a compliance artefact that
needs a CDN to render is not an artefact.
"""

from __future__ import annotations

import html
from typing import Any

from ..fel.model import ASSURANCE_RANK
from .fidelity import assess
from .model import Graph
from .queries import trace

#: Assurance rung -> colour. Deliberately a ramp rather than a pass/fail pair:
#: the point of the ladder is that support is not binary.
RUNG_COLOUR = {
    "unresolved": "#9b1c1c", "assumed": "#b45309", "calibrated": "#a16207",
    "simulated": "#4d7c0f", "tested": "#15803d", "bounded": "#0f766e",
    "certified": "#0e7490", "proved": "#1d4ed8",
}


def _escape(value: Any) -> str:
    return html.escape(str(value), quote=True)


def traceability(graph: Graph, *, title: str = "Requirement traceability"
                 ) -> str:
    """One page: every requirement, its chain, and where the chain is weakest."""

    fidelity = assess(graph)
    undecided = {row["requirement"] for row in fidelity["inadequate"]}
    rows: list[str] = []
    counts: dict[str, int] = {}
    blocked = 0

    for requirement in sorted(graph.nodes(kind="requirement"),
                              key=lambda n: n.name):
        result = trace(graph, requirement.id)
        rung = result["weakest_link"]["assurance"]
        counts[rung] = counts.get(rung, 0) + 1
        if not result["ok"]:
            blocked += 1

        layers = ", ".join(result["layers_touched"]) or "—"
        state = ("stale" if result["invalidated"] else
                 "undecided" if requirement.id in undecided else
                 "supported" if result["ok"] else "unsupported")
        badge = {"supported": "#15803d", "stale": "#b45309",
                 "undecided": "#a16207", "unsupported": "#9b1c1c"}[state]

        chain = "".join(
            f'<li><span class="k">{_escape(item["kind"])}</span> '
            f'{_escape(item["name"] or item["id"])} '
            f'<span class="rung" style="background:{RUNG_COLOUR.get(item["assurance"], "#666")}">'
            f'{_escape(item["assurance"])}</span> '
            f'<span class="dim">{_escape(item["origin"])} · depth {item["depth"]}</span></li>'
            for item in result["chain"][:14])

        rows.append(f"""
<tr>
  <td class="req">
    <strong>{_escape(requirement.name)}</strong>
    <div class="dim">{_escape(requirement.attributes.get("statement", ""))[:140]}</div>
  </td>
  <td><span class="badge" style="background:{badge}">{state}</span>
      {'<span class="crit">critical</span>' if result["critical"] else ''}</td>
  <td class="num">{result["supporting_nodes"]}</td>
  <td class="dim">{_escape(layers)}</td>
  <td><span class="rung" style="background:{RUNG_COLOUR.get(rung, '#666')}">{_escape(rung)}</span>
      <div class="dim">{_escape(result["weakest_link"]["name"])}</div></td>
  <td class="why">{_escape(result["detail"])[:220]}</td>
</tr>
<tr class="chain"><td colspan="6"><details><summary>chain</summary><ul>{chain}</ul></details></td></tr>""")

    legend = "".join(
        f'<span class="rung" style="background:{colour}">{rung}'
        f'{f" ×{counts[rung]}" if rung in counts else ""}</span>'
        for rung, colour in RUNG_COLOUR.items())

    summary = graph.summary()
    return f"""<h1>{_escape(title)}</h1>
<p class="lead">{summary['nodes']} nodes · {summary['edges']} edges ·
{', '.join(f'{k} {v}' for k, v in sorted(summary['by_origin'].items()))} ·
graph <code>{summary['digest'][:12]}</code></p>
<p class="lead"><strong>{blocked}</strong> of {len(graph.nodes(kind='requirement'))}
requirement(s) do not currently stand up.</p>
<div class="legend">weakest supporting rung: {legend}</div>
<table>
<thead><tr><th>Requirement</th><th>State</th><th>Support</th><th>Layers</th>
<th>Weakest link</th><th>Why</th></tr></thead>
<tbody>{''.join(rows)}</tbody></table>
<style>
:root {{ --fg:#16181d; --bg:#fff; --dim:#5c6370; --line:#e3e6ea; }}
@media (prefers-color-scheme: dark) {{
  :root {{ --fg:#e6e8ec; --bg:#0f1115; --dim:#98a0ad; --line:#252a33; }} }}
:root[data-theme="dark"] {{ --fg:#e6e8ec; --bg:#0f1115; --dim:#98a0ad; --line:#252a33; }}
:root[data-theme="light"] {{ --fg:#16181d; --bg:#fff; --dim:#5c6370; --line:#e3e6ea; }}
body {{ font:15px/1.55 ui-sans-serif,system-ui,-apple-system,sans-serif;
  color:var(--fg); background:var(--bg); margin:0; padding:2rem 1.25rem; }}
h1 {{ font-size:1.5rem; margin:0 0 .5rem; }}
.lead {{ color:var(--dim); margin:.25rem 0; font-size:.9rem; }}
.legend {{ margin:1rem 0; display:flex; gap:.4rem; flex-wrap:wrap; }}
table {{ border-collapse:collapse; width:100%; font-size:.88rem; }}
th {{ text-align:left; border-bottom:2px solid var(--line); padding:.5rem .6rem;
  font-weight:600; }}
td {{ border-bottom:1px solid var(--line); padding:.55rem .6rem;
  vertical-align:top; }}
.req {{ min-width:11rem; }} .num {{ text-align:right; font-variant-numeric:tabular-nums; }}
.dim {{ color:var(--dim); font-size:.82rem; }}
.why {{ max-width:26rem; }}
.rung, .badge {{ display:inline-block; color:#fff; border-radius:3px;
  padding:.05rem .4rem; font-size:.74rem; white-space:nowrap; }}
.crit {{ color:#9b1c1c; font-size:.74rem; margin-left:.3rem; }}
.k {{ color:var(--dim); font-size:.78rem; }}
tr.chain td {{ padding-top:0; border-bottom:1px solid var(--line); }}
details ul {{ margin:.4rem 0 .2rem; padding-left:1.1rem; }}
details li {{ margin:.15rem 0; }}
summary {{ cursor:pointer; color:var(--dim); font-size:.8rem; }}
@media (max-width:720px) {{ table,thead,tbody,tr,td,th {{ display:block; }}
  thead {{ display:none; }} td {{ border:0; }} tr {{ border-bottom:1px solid var(--line);
  padding:.5rem 0; }} }}
</style>"""


def write(graph: Graph, path: str, *, title: str = "Requirement traceability"
          ) -> dict[str, Any]:
    """Render to a file and report what it contains."""

    from pathlib import Path

    body = traceability(graph, title=title)
    target = Path(path)
    target.parent.mkdir(parents=True, exist_ok=True)
    target.write_text(
        f"<!doctype html><html><head><meta charset='utf-8'>"
        f"<meta name='viewport' content='width=device-width,initial-scale=1'>"
        f"<title>{html.escape(title)}</title></head><body>{body}</body></html>")
    requirements = graph.nodes(kind="requirement")
    return {"schema": "franklin.graph.render.v1", "ok": True,
            "path": str(target), "requirements": len(requirements),
            "bytes": target.stat().st_size,
            "detail": (f"rendered {len(requirements)} requirement(s) with their "
                       "full evidence chains to a self-contained page")}
