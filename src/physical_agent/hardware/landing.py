"""The front door: what Franklin is, and which part of it you want.

``/`` is a chooser; the assembly editor lives at ``/studio``.

The product is local: a browser UI talking to a kernel on the same machine
(``make design-studio``). ``https://physide.org`` uses the same pages with
``FRANKLIN_STUDIO_PROFILE=demo`` so visitors are told to install rather than
treat the small shared VM as the place to do real work. A paid cloud kernel
is not offered yet.

Optional science modules are rendered from ``/api/modules`` at load — a card
promising a page that would 500 is worse than no card.
"""

from __future__ import annotations

from .science_pages import SHARED_STYLE
from .studio_profile import StudioProfile, studio_profile

_LANDING_STYLE = """
main.landing { max-width:1140px; padding:3.2rem 1.5rem 4rem; }
.hero {
  display:grid; grid-template-columns:minmax(0,1.15fr) minmax(14rem,0.85fr);
  gap:1.6rem; align-items:center;
  margin-bottom:2.6rem; padding:2rem 1.8rem 2rem 1.9rem;
  border:1px solid var(--line); border-radius:16px;
  background:
    radial-gradient(ellipse 80% 90% at 0% 0%, rgba(59,130,246,.18), transparent 55%),
    radial-gradient(ellipse 70% 80% at 100% 20%, rgba(42,157,143,.14), transparent 50%),
    var(--bg1);
  box-shadow:var(--shadow);
  overflow:hidden;
}
.hero .mark {
  font:0.66rem var(--mono); letter-spacing:.22em; text-transform:uppercase;
  color:var(--mute); margin-bottom:.7rem;
}
.hero h1 {
  font-family:var(--font-brand); font-size:clamp(1.85rem, 4vw, 2.55rem);
  line-height:1.08; margin:0 0 .85rem; font-weight:700;
  letter-spacing:-0.04em;
}
.hero p { color:var(--dim); max-width:66ch; margin:0 0 .55rem; font-size:.98rem; line-height:1.55; }
.hero p.small { color:var(--mute); font-size:.8rem; max-width:74ch; }
.hero-visual {
  position:relative; min-height:11.5rem; pointer-events:none;
}
.hero-visual .arm {
  position:absolute; left:50%; top:54%; width:11.5rem; height:3.2rem;
  transform:translate(-42%, -50%) rotate(-18deg);
}
.hero-visual .arm span {
  position:absolute; display:block; border-radius:999px;
  box-shadow:0 8px 18px rgba(0,0,0,.35);
}
.hero-visual .base {
  left:0; top:50%; width:1.7rem; height:1.7rem; margin-top:-.85rem;
  background:#d0d5da; border:1px solid rgba(255,255,255,.25);
}
.hero-visual .j0 {
  left:1.15rem; top:50%; width:1.35rem; height:1.35rem; margin-top:-.675rem;
  background:#1c2128; box-shadow:0 0 0 3px #2a9d8f, 0 8px 18px rgba(0,0,0,.35);
}
.hero-visual .link {
  left:2.1rem; top:50%; width:5.4rem; height:.95rem; margin-top:-.48rem;
  background:linear-gradient(90deg, #4a5864, #3d4a55 70%, #2f3942);
  clip-path:polygon(0 8%, 100% 22%, 100% 78%, 0 92%);
  border-radius:0;
}
.hero-visual .j1 {
  left:6.9rem; top:50%; width:1.15rem; height:1.15rem; margin-top:-.575rem;
  background:#d0d5da; box-shadow:0 0 0 2px #2a9d8f, 0 8px 18px rgba(0,0,0,.35);
}
.hero-visual .wrist {
  left:7.8rem; top:50%; width:3.2rem; height:.62rem; margin-top:-.31rem;
  background:linear-gradient(90deg, #3d4a55, #2a333c);
  clip-path:polygon(0 0, 100% 28%, 100% 72%, 0 100%);
  border-radius:0;
}
.hero-visual .glow {
  position:absolute; inset:18% 8% 22% 18%;
  background:radial-gradient(circle at 40% 50%, rgba(59,130,246,.22), transparent 62%);
  filter:blur(8px);
}
@media (max-width:820px) {
  .hero { grid-template-columns:1fr; padding:1.5rem 1.25rem 1.6rem; }
  .hero-visual { min-height:7.5rem; }
}
pre.install {
  background:var(--bg0); border:1px solid var(--line); border-radius:10px;
  padding:.9rem 1.05rem; font:0.78rem var(--mono); overflow-x:auto;
  max-width:74ch; color:var(--text); margin:1.1rem 0 0;
}
h2.group {
  font-size:.68rem; text-transform:uppercase; letter-spacing:.14em;
  color:var(--mute); margin:2.2rem 0 .85rem; font-weight:600;
}
.cards { display:grid; grid-template-columns:repeat(auto-fit,minmax(19rem,1fr)); gap:1rem; }
a.card, div.card {
  display:block; text-decoration:none; color:inherit; background:var(--panel);
  border:1px solid var(--line); border-radius:12px;
  padding:1.15rem 1.2rem 1.2rem; transition:border-color .14s, transform .14s, box-shadow .14s;
}
a.card:hover { border-color:var(--select); transform:translateY(-3px);
  box-shadow:0 16px 32px rgba(0,0,0,.32); }
div.card.off { opacity:.62; }
.card .row1 { display:flex; align-items:baseline; gap:.55rem; margin-bottom:.45rem; }
.card h3 { margin:0; font-size:1.02rem; font-weight:600; letter-spacing:-.015em; }
.card .tag {
  font:0.64rem var(--mono); color:var(--mute); border:1px solid var(--line);
  border-radius:999px; padding:0 .45rem;
}
.card .tag.on { color:var(--ok); border-color:currentColor; }
.card .tag.no { color:var(--warn); border-color:currentColor; }
.card p { margin:0; color:var(--dim); font-size:.81rem; line-height:1.5; }
.card p.why { color:var(--mute); font-size:.75rem; margin-top:.5rem; }
.card.primary { border-color:var(--line-strong); background:var(--bg1); }
.card.primary h3 { font-size:1.18rem; font-family:var(--font-brand); letter-spacing:-.03em; }
.links { display:flex; flex-wrap:wrap; gap:.45rem 1.4rem; margin-top:2.3rem; }
.links a { color:var(--dim); font-size:.79rem; text-decoration:none; }
.links a:hover { color:var(--text); text-decoration:underline; }
footer.note {
  margin-top:2.5rem; padding-top:1.1rem; border-top:1px solid var(--line);
  color:var(--mute); font-size:.76rem; max-width:80ch;
}
"""

_INSTALL = """python3 -m venv .venv
source .venv/bin/activate
pip install -e '.[dev]'
make design-studio
# → http://127.0.0.1:8788/"""

_BODY_WORKSTATION = """
<main class="landing">
  <div class="hero">
    <div>
      <div class="mark">Franklin &middot; Physical IDE</div>
      <h1>Engineering where the physical world is the final judge.</h1>
      <p>You propose a design. Deterministic verifiers decide whether it passes.
        Nothing in the tool surface accepts an opinion about the outcome, and
        nothing upgrades its own evidence.</p>
      <p class="small">This process is the product: the browser talks to a kernel
        on this machine. The public site is a limited demo. A paid cloud option
        is not offered yet. Missing data stays missing.
        <code>physical_validation</code> means hardware actually ran.</p>
    </div>
    <div class="hero-visual" aria-hidden="true">
      <div class="glow"></div>
      <div class="arm">
        <span class="base"></span><span class="j0"></span>
        <span class="link"></span><span class="j1"></span>
        <span class="wrist"></span>
      </div>
    </div>
  </div>

  <h2 class="group">Build hardware</h2>
  <div class="cards">
    <a class="card" href="/static/quadcopter-concept/index.html">
      <div class="row1"><h3>Explore the quadcopter concept</h3></div>
      <p>Studio render and interactive 3D exterior</p>
    </a>
    <a class="card" href="/studio?sample=indoor-hover-quadcopter">
      <div class="row1"><h3>Open the quadcopter demo</h3></div>
      <p>Explore the simulated indoor hover reference in 3D</p>
    </a>
    <a class="card" href="https://physide.org/static/studio-install.zip">
      <div class="row1"><h3>Download Franklin Studio</h3></div>
      <p>Local editor with CAD and MuJoCo setup</p>
    </a>
    <a class="card" href="https://physide.org/setup">
      <div class="row1"><h3>Local setup guide</h3></div>
      <p>Copy a setup README for your coding agent or install Studio manually</p>
    </a>
    <a class="card" href="https://physide.org/static/DESIGN-PROMPT.txt">
      <div class="row1"><h3>Design with an LLM</h3></div>
      <p>Copy the Franklin design prompt</p>
    </a>
    <a class="card primary" href="/studio">
      <div class="row1"><h3>Design Studio</h3><span class="tag on">core</span></div>
      <p>The assembly editor: catalogue parts, mates, drives, nets and
        geometry, checked by the same validated editor the tests exercise. Goes
        from a prose goal to an orderable kit — bill of materials, fastener
        schedule with computed torques, cut lists, build guide, STLs.</p>
      <p class="why">Shop-buildable today. Fabrication readiness is a separate
        gate and reports which of its checks still block.</p>
    </a>
<!-- neural-field-card -->
  </div>

  <h2 class="group">Science modules</h2>
  <p class="mutetext" style="font-size:.78rem;margin:-.35rem 0 .8rem;max-width:74ch">
    Optional, and installed separately. Franklin Core runs whether or not any of
    them are present, so a module that is missing says so here rather than
    offering a link that fails.</p>
  <div class="cards" id="moduleCards">
    <div class="card off"><p class="mutetext">Checking what is installed…</p></div>
  </div>

  <div class="links">
    <a href="/reference">Documentation</a>
    <a href="https://dmsinstitute.org/fel/">FEL (DMS Institute)</a>
    <a href="/evidence">Evidence</a>
    <a href="/fabrication">Fabrication</a>
    <a href="/buildability">Buildability</a>
    <a href="/physics">Physics</a>
    <a href="/discover">Discover</a>
    <a href="/connections">Connections</a>
  </div>

  <footer class="note">
    Franklin does not purchase parts, actuate hardware, or claim physical
    validation it has not been given. A passing gate is a statement about
    software checks, not about a machine that exists.
  </footer>
</main>
"""

_BODY_DEMO = f"""
<main class="landing">
  <div class="hero">
    <div>
      <div class="mark">PhysIDE &middot; limited public demo</div>
      <h1>Run Franklin on your machine.</h1>
      <p>Design Studio is a browser UI over a local kernel — the same pattern as
        Jupyter, ComfyUI, or a self-hosted n8n. This public site is a small
        shared box so the bill stays bounded. Real simulation, a useful AI loop,
        and MCP need a checkout. A paid cloud kernel is not offered yet.</p>
      <p class="small">Missing data stays missing. <code>estimated</code> never
        becomes <code>measured</code> without new evidence, and
        <code>physical_validation</code> means hardware actually ran.</p>
      <pre class="install">{_INSTALL}</pre>
    </div>
    <div class="hero-visual" aria-hidden="true">
      <div class="glow"></div>
      <div class="arm">
        <span class="base"></span><span class="j0"></span>
        <span class="link"></span><span class="j1"></span>
        <span class="wrist"></span>
      </div>
    </div>
  </div>

  <h2 class="group">On this demo box</h2>
  <div class="cards">
    <a class="card" href="/studio">
      <div class="row1"><h3>Limited Design Studio demo</h3>
        <span class="tag no">capacity-capped</span></div>
      <p>Click around the workbench on this shared VM. Expect timeouts or
        refusal when the box is full. Do not treat a pass here as a machine
        that exists.</p>
      <p class="why">The product is the local install above, not this VM.</p>
    </a>
    <a class="card primary" href="/reference">
      <div class="row1"><h3>Documentation</h3><span class="tag on">read</span></div>
      <p>How the loops, evidence classes, and verifiers work. Install notes
        live under Getting started.</p>
    </a>
<!-- neural-field-card -->
  </div>

  <h2 class="group">Science modules</h2>
  <p class="mutetext" style="font-size:.78rem;margin:-.35rem 0 .8rem;max-width:74ch">
    Optional, and installed separately. Franklin Core runs whether or not any of
    them are present, so a module that is missing says so here rather than
    offering a link that fails.</p>
  <div class="cards" id="moduleCards">
    <div class="card off"><p class="mutetext">Checking what is installed…</p></div>
  </div>

  <div class="links">
    <a href="/studio">Limited demo</a> · <a href="https://physide.org/static/studio-install.zip">Download local Studio</a> · <a href="https://physide.org/setup">Setup guide</a> · <a href="https://physide.org/static/DESIGN-PROMPT.txt">LLM design prompt</a>
    <a href="/reference">Documentation</a>
<!-- neural-field-link -->
    <a href="https://dmsinstitute.org/fel/">FEL (DMS Institute)</a>
    <a href="/evidence">Evidence</a>
    <a href="/fabrication">Fabrication</a>
    <a href="/buildability">Buildability</a>
    <a href="/physics">Physics</a>
    <a href="/discover">Discover</a>
    <a href="/connections">Connections</a>
  </div>

  <footer class="note">
    Franklin does not purchase parts, actuate hardware, or claim physical
    validation it has not been given. A passing gate is a statement about
    software checks, not about a machine that exists. Hosted compute for
    everyone would be a billed product; it is not this box.
  </footer>
</main>
"""

_SCRIPT = """
const esc = (s) => String(s === null || s === undefined ? "" : s)
  .replace(/&/g, "&amp;").replace(/</g, "&lt;").replace(/>/g, "&gt;");

// Rendered from the server's answer, never from a hard-coded list: a card that
// links to a page which would 500 is worse than no card at all.
function render(modules) {
  const host = document.getElementById("moduleCards");
  if (!modules.length) {
    host.innerHTML = '<div class="card off"><p class="mutetext">'
      + "No optional modules registered.</p></div>";
    return;
  }
  host.innerHTML = modules.map((m) => {
    const head = '<div class="row1"><h3>' + esc(m.title) + "</h3>"
      + '<span class="tag ' + (m.available ? "on" : "no") + '">'
      + (m.available ? "v" + esc(m.version) : "not installed") + "</span></div>";
    const blurb = "<p>" + esc(m.blurb) + "</p>";
    if (!m.available) {
      return '<div class="card off">' + head + blurb
        + '<p class="why">' + esc(m.reason) + "</p></div>";
    }
    return '<a class="card" href="/modules/' + esc(m.id) + '">' + head + blurb + "</a>";
  }).join("");
}

fetch("/api/modules", { headers: { Accept: "application/json" } })
  .then((res) => res.json())
  .then((data) => render((data && data.modules) || []))
  .catch(() => {
    document.getElementById("moduleCards").innerHTML =
      '<div class="card off"><p class="mutetext">Could not reach the server.</p></div>';
  });
"""


_NEURAL_FIELD_WORKSTATION = """
    <a class="card" href="/neural-field">
      <div class="row1"><h3>Neural field</h3><span class="tag on">lab</span></div>
      <p>Continuous cognition as a field <code>u(x,t)</code>: FEL modes,
        interchangeable dynamics, causal toy worlds, one-shot relations,
        learning-efficiency <code>I</code> and estimated cognition/Joule.
        Public on physide.org.</p>
      <p class="why">Not Neuro's cortical sheet and not
        <code>physical_validation</code>.</p>
    </a>
"""

_NEURAL_FIELD_DEMO = """
    <a class="card" href="/neural-field">
      <div class="row1"><h3>Neural field</h3><span class="tag on">public</span></div>
      <p>Live AI research lab: cognition as a field <code>u(x,t)</code>,
        FEL modes, causal toys, ARC-AGI-3-format probes. Capacity-capped
        on this box. Not Neuro's cortical sheet and not
        <code>physical_validation</code>.</p>
    </a>
"""


def landing_page(
    profile: StudioProfile | None = None, *, include_neural_field: bool = True
) -> bytes:
    """The chooser served at ``/``. Demo profile tells visitors to install."""

    resolved = profile if profile in {"workstation", "demo"} else studio_profile()
    body = _BODY_DEMO if resolved == "demo" else _BODY_WORKSTATION
    neural_field_card = _NEURAL_FIELD_DEMO if resolved == "demo" else _NEURAL_FIELD_WORKSTATION
    body = body.replace("<!-- neural-field-card -->", neural_field_card if include_neural_field else "")
    body = body.replace(
        "<!-- neural-field-link -->",
        '<a href="/neural-field">Neural field</a>' if include_neural_field else "",
    )
    title = "PhysIDE — run Franklin locally" if resolved == "demo" else "Franklin"
    return (
        "<!doctype html><html lang=\"en\"><head><meta charset=\"utf-8\">"
        "<meta name=\"viewport\" content=\"width=device-width,initial-scale=1\">"
        f"<title>{title}</title>"
        f"<style>{SHARED_STYLE}{_LANDING_STYLE}</style></head><body>"
        f"{body}<script>{_SCRIPT}</script></body></html>"
    ).encode()
