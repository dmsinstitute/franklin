"""Full-width studio pages for Franklin Bio, Nano, Neuro, and Interface.

The project rail is 300 pixels wide, which is the right size for a control and
the wrong size for a sectioned cell or a thirteen-rung ladder. So the rail holds
the switch and these hold the result, following the pattern ``/evidence`` and
``/buildability`` already set: a button in the rail opens a full page in a new
tab.

Both pages fetch from ``/api/modules/...`` and render in the browser. Neither
computes anything: a number on screen came from the module, and the tier beside
it is the module's own. That pairing is the point. Franklin Bio exists to show
where a growth prediction rests on measurement and where it rests on
assumption, and a page that printed the growth rate without the tier would undo
the module it is displaying.

Self-contained by construction — no CDN, no chart library, no framework. The
studio is offline for its shell and these pages keep that promise.
"""

from __future__ import annotations

SHARED_STYLE = """
@font-face {
  font-family: "Syne"; font-style: normal; font-weight: 400;
  font-display: swap; src: url("/static/fonts/Syne-Regular.ttf") format("truetype");
}
@font-face {
  font-family: "Syne"; font-style: normal; font-weight: 700;
  font-display: swap; src: url("/static/fonts/Syne-Bold.ttf") format("truetype");
}
@font-face {
  font-family: "IBM Plex Sans"; font-style: normal; font-weight: 400;
  font-display: swap;
  src: url("/static/fonts/IBMPlexSans-Regular.ttf") format("truetype");
}
@font-face {
  font-family: "IBM Plex Sans"; font-style: normal; font-weight: 500;
  font-display: swap;
  src: url("/static/fonts/IBMPlexSans-Medium.ttf") format("truetype");
}
@font-face {
  font-family: "IBM Plex Sans"; font-style: normal; font-weight: 600;
  font-display: swap;
  src: url("/static/fonts/IBMPlexSans-SemiBold.ttf") format("truetype");
}
@font-face {
  font-family: "IBM Plex Mono"; font-style: normal; font-weight: 400;
  font-display: swap;
  src: url("/static/fonts/IBMPlexMono-Regular.ttf") format("truetype");
}
:root {
  color-scheme: dark;
  --bg0:#0c0f14; --bg1:#141920; --panel:#1a2028; --line:#2c343f;
  --line-strong:#424c5c; --text:#eef0f5; --dim:#9aa4b4; --mute:#6e7788;
  --select:#3b82f6; --ok:#4ade80; --bad:#f87171; --warn:#fbbf24;
  --teal:#2a9d8f; --glass:rgba(14,18,24,.78);
  --font:"IBM Plex Sans","Segoe UI",sans-serif;
  --font-brand:"Syne","IBM Plex Sans","Segoe UI",sans-serif;
  --mono:"IBM Plex Mono",ui-monospace,monospace;
  --radius:8px;
  --shadow:0 1px 0 rgba(255,255,255,.05), 0 18px 44px rgba(0,0,0,.45);
}
* { box-sizing:border-box; }
body {
  margin:0; background:var(--bg0); color:var(--text); font-family:var(--font);
  font-size:13.5px; line-height:1.5;
  background-image:
    radial-gradient(ellipse 80% 50% at 0% -10%, rgba(59,130,246,.08), transparent 55%),
    radial-gradient(ellipse 60% 40% at 100% 0%, rgba(42,157,143,.06), transparent 50%);
}
header.top {
  position:sticky; top:0; z-index:5;
  background:linear-gradient(180deg, rgba(255,255,255,.03), transparent 50%), var(--bg1);
  border-bottom:1px solid var(--line); padding:.75rem 1.25rem;
  display:flex; align-items:center; gap:.8rem; flex-wrap:wrap;
  backdrop-filter:blur(12px); -webkit-backdrop-filter:blur(12px);
}
header.top h1 {
  font-family:var(--font-brand); font-size:1.12rem; margin:0; font-weight:700;
  letter-spacing:-.03em;
}
header.top .ver {
  font:0.68rem var(--mono); color:var(--mute); border:1px solid var(--line);
  border-radius:999px; padding:.08rem .45rem;
}
header.top a { color:var(--dim); text-decoration:none; font-size:.75rem; }
header.top a:hover { color:var(--text); }
header.top .spacer { flex:1; }
main { padding:1.1rem; max-width:1500px; margin:0 auto; }
p.lede { color:var(--dim); margin:.2rem 0 1.1rem; max-width:80ch; }
section {
  background:var(--panel); border:1px solid var(--line);
  border-radius:12px; padding:.85rem 1rem 1rem; margin-bottom:1rem;
}
section > h2 {
  font-size:.82rem; text-transform:uppercase; letter-spacing:.07em;
  color:var(--dim); margin:0 0 .2rem; font-weight:600;
}
section > p.note { color:var(--mute); margin:.1rem 0 .8rem; max-width:88ch; font-size:.78rem; }
.stats { display:flex; flex-wrap:wrap; gap:1.4rem; margin:.55rem 0 .2rem; }
.stat .k { font-size:.68rem; color:var(--mute); text-transform:uppercase; letter-spacing:.06em; }
.stat .v { font:1.05rem var(--mono); color:var(--text); }
.stat .v.small { font-size:.85rem; }
.controls {
  display:flex; flex-wrap:wrap; gap:.55rem 1rem; align-items:flex-end;
  margin:.2rem 0 .9rem; padding-bottom:.7rem; border-bottom:1px solid var(--line);
}
label.field { display:flex; flex-direction:column; gap:.15rem; font-size:.7rem; color:var(--mute); }
label.field input, label.field select, label.field textarea {
  background:var(--bg0); color:var(--text); border:1px solid var(--line-strong);
  border-radius:var(--radius); padding:.24rem .4rem; font:0.78rem var(--mono);
  min-width:8.5rem;
}
textarea.eq {
  width:100%; min-height:6.5rem; resize:vertical; line-height:1.45;
  font:0.82rem var(--mono); background:var(--bg0); color:var(--text);
  border:1px solid var(--line-strong); border-radius:var(--radius);
  padding:.5rem .6rem;
}
canvas.fieldmap {
  width:min(28rem, 100%); height:auto; image-rendering:auto;
  border:1px solid var(--line); border-radius:var(--radius); background:#07090c;
}
button {
  background:linear-gradient(180deg,#2a313c,#232a33); color:var(--text);
  border:1px solid var(--line-strong);
  border-radius:var(--radius); padding:.3rem .75rem; font-size:.76rem; cursor:pointer;
}
button:hover { border-color:var(--select); }
button.primary {
  background:linear-gradient(180deg,#4a90f6,var(--select));
  border-color:#2563eb; color:#fff; font-weight:600;
}
table { border-collapse:collapse; width:100%; font-size:.76rem; }
.scroll { overflow-x:auto; max-height:26rem; overflow-y:auto; }
th, td { text-align:left; padding:.22rem .5rem; border-bottom:1px solid var(--line); }
th {
  position:sticky; top:0; background:var(--panel); color:var(--mute);
  font-weight:600; font-size:.68rem; text-transform:uppercase; letter-spacing:.05em;
}
td.num { text-align:right; font-family:var(--mono); }
td.mono, .mono { font-family:var(--mono); }
.pill {
  display:inline-block; border-radius:999px; padding:0 .45rem; font-size:.66rem;
  border:1px solid currentColor; white-space:nowrap;
}
.pass { color:var(--ok); }
.fail { color:var(--bad); }
.warnc { color:var(--warn); }
.dimtext { color:var(--dim); }
.mutetext { color:var(--mute); }
.tier {
  display:inline-block; width:.6rem; height:.6rem; border-radius:2px;
  margin-right:.35rem; vertical-align:-1px;
}
.legend {
  display:flex; flex-wrap:wrap; gap:.5rem 1rem; font-size:.7rem;
  color:var(--dim); margin:.4rem 0 .6rem;
}
.bars { display:flex; flex-direction:column; gap:.2rem; margin:.4rem 0; }
.bar-row {
  display:grid; grid-template-columns:13rem 1fr 3.5rem; gap:.5rem;
  align-items:center; font-size:.72rem;
}
.bar { height:.7rem; border-radius:2px; background:var(--select); min-width:1px; }
.cutaway {
  background:var(--bg0); border:1px solid var(--line);
  border-radius:var(--radius); padding:.5rem; overflow:auto;
}
.cutaway svg { display:block; max-width:100%; height:auto; }
.finding {
  border-left:2px solid var(--line-strong); padding:.35rem 0 .35rem .7rem;
  margin-bottom:.5rem;
}
.finding.ok { border-left-color:var(--ok); }
.finding.no { border-left-color:var(--bad); }
.finding .head { display:flex; gap:.6rem; align-items:baseline; flex-wrap:wrap; }
.finding .name { font-family:var(--mono); font-size:.78rem; }
.finding .detail { color:var(--dim); font-size:.75rem; margin-top:.1rem; max-width:100ch; }
.err {
  border-left:2px solid var(--bad); padding:.4rem .7rem; color:var(--bad);
  font-family:var(--mono); font-size:.75rem; white-space:pre-wrap;
}
.spark { display:flex; align-items:flex-end; gap:2px; height:2.6rem; margin:.4rem 0; }
.spark i { display:block; width:8px; background:var(--select); border-radius:1px 1px 0 0; }
.empty { color:var(--mute); font-style:italic; }
.grid2 { display:grid; grid-template-columns:repeat(auto-fit,minmax(23rem,1fr)); gap:1rem; }
.scale-rail {
  display:flex; flex-wrap:wrap; gap:.4rem; margin:0 0 1rem;
  position:sticky; top:3.15rem; z-index:4;
  background:var(--glass); border:1px solid var(--line);
  border-radius:12px; padding:.4rem .5rem;
  backdrop-filter:blur(12px); -webkit-backdrop-filter:blur(12px);
}
.scale-rail a {
  display:flex; flex-direction:column; gap:.05rem;
  text-decoration:none; color:var(--dim);
  border:1px solid var(--line); border-radius:8px;
  padding:.28rem .55rem .32rem; min-width:7.4rem;
  background:rgba(12,15,20,.55);
}
.scale-rail a:hover { color:var(--text); border-color:var(--select); }
.scale-rail .k {
  font-size:.62rem; text-transform:uppercase; letter-spacing:.06em; color:var(--mute);
}
.scale-rail .v { font-size:.78rem; color:var(--text); font-weight:600; }
.viz-frame {
  background:#07090c; border:1px solid var(--line);
  border-radius:var(--radius); padding:.45rem .5rem .4rem; min-height:12rem;
}
.viz-frame svg { display:block; width:100%; height:auto; }
.viz-caption { font-size:.7rem; color:var(--mute); margin:.35rem 0 0; }
canvas.view3d {
  width:100%; height:28rem; display:block;
  border:1px solid var(--line); border-radius:var(--radius);
  background:#07090c; cursor:grab; touch-action:none;
}
canvas.view3d.dragging { cursor:grabbing; }
canvas.head3d { height:22rem; }
.workbench-stage {
  display:grid; grid-template-columns:minmax(22rem,1.45fr) minmax(16rem,.9fr);
  gap:1rem; align-items:start;
}
@media (max-width: 980px) {
  .workbench-stage { grid-template-columns:1fr; }
}
.viewer-toolbar {
  display:flex; flex-wrap:wrap; gap:.45rem .7rem; align-items:center;
  margin:.4rem 0 .25rem;
}
.seg {
  display:inline-flex; border:1px solid var(--line-strong); border-radius:8px;
  overflow:hidden;
}
.seg button { border:0; border-radius:0; background:transparent; padding:.28rem .55rem; }
.seg button.on { background:var(--select); color:#fff; }
.param-grid {
  display:grid; grid-template-columns:repeat(auto-fill,minmax(7.4rem,1fr));
  gap:.45rem .6rem; margin:.15rem 0 .55rem;
}
input.timeline { width:100%; accent-color:var(--select); }
"""

_SHELL_JS = """
const $ = (id) => document.getElementById(id);
const num = (v, d = 3) =>
  (v === null || v === undefined || Number.isNaN(v)) ? "\\u2014" : Number(v).toFixed(d);
const sci = (v) => {
  if (v === null || v === undefined) return "\\u2014";
  const n = Number(v);
  if (!Number.isFinite(n)) return "\\u2014";
  if (n !== 0 && (Math.abs(n) >= 1e5 || Math.abs(n) < 1e-3)) return n.toExponential(2);
  return n.toFixed(3);
};
const esc = (s) => String(s === null || s === undefined ? "" : s)
  .replace(/&/g, "&amp;").replace(/</g, "&lt;").replace(/>/g, "&gt;");
async function get(path) {
  const res = await fetch(path, { headers: { Accept: "application/json" } });
  return res.json();
}
async function post(path, body) {
  const res = await fetch(path, {
    method: "POST",
    headers: { Accept: "application/json", "Content-Type": "application/json" },
    body: JSON.stringify(body || {}),
  });
  return res.json();
}
// A failed module call is a result, so it renders where the result would have
// been rather than vanishing into the console.
function fail(el, payload) {
  if (!el) return true;
  if (payload && payload.ok) return false;
  const why = payload && payload.unavailable
    ? "module unavailable \\u2014 " + esc(payload.error)
    : esc((payload && payload.error) || "no response");
  el.innerHTML = '<div class="err">' + why + "</div>";
  return true;
}
function pill(passed, yes, no) {
  return '<span class="pill ' + (passed ? "pass" : "fail") + '">'
    + esc(passed ? (yes || "pass") : (no || "fail")) + "</span>";
}
"""


def _page(
    title: str,
    subtitle: str,
    body: str,
    script: str,
    *,
    home_href: str = "/",
    home_label: str = "← Franklin",
) -> str:
    return (
        "<!doctype html><html lang=\"en\"><head><meta charset=\"utf-8\">"
        "<meta name=\"viewport\" content=\"width=device-width,initial-scale=1\">"
        f"<title>{title} · Franklin</title><style>{SHARED_STYLE}</style></head><body>"
        "<header class=\"top\">"
        f"<h1>{title}</h1><span class=\"ver\" id=\"version\">…</span>"
        "<span class=\"spacer\"></span>"
        f"<a href=\"{home_href}\">{home_label}</a><a href=\"/studio\">Design Studio</a>"
        "<a href=\"/reference\">Documentation</a>"
        "</header><main>"
        f"<p class=\"lede\">{subtitle}</p>{body}</main>"
        f"<script>{_SHELL_JS}{script}</script></body></html>"
    )


# -- Franklin Bio ------------------------------------------------------- #

#: Strongest tier first, so the ramp reads as confidence rather than category.
_BIO_TIER_COLOURS = {
    "MEASURED_IN_ORGANISM": "#4ade80",
    "MEASURED_IN_VITRO": "#a3e635",
    "MEASURED_IN_RELATED": "#facc15",
    "INFERRED_FROM_HOMOLOGY": "#fb923c",
    "FITTED": "#f472b6",
    "ESTIMATED": "#a78bfa",
    "ASSUMED": "#6b7382",
}

_BIO_BODY = """
<section>
  <h2>Constructible design</h2>
  <p class="note">CAD for this module is the loop, not a viewport: named parts,
    explicit couplings, a checker that returns typed faults, an assumption bill
    of materials, and an experiment sheet of tests that would kill the claim.
    Mating metabolism to the tissue sheet is refused. Passing every in-silico
    control does not close physical validation.</p>
  <div class="controls">
    <label class="field">preset
      <select id="designPreset">
        <option value="cell">cell (coupled FBA + expression)</option>
        <option value="tissue">tissue (bioelectric sheet)</option>
        <option value="brain">brain (organ BOM, atlas slots)</option>
        <option value="illegal_metabolism_tissue">known failure: FBA &#x2194; tissue</option>
        <option value="illegal_cell_organ">known failure: FBA &#x2194; brain</option>
        <option value="illegal_tissue_em">known failure: pattern-suit drive</option>
        <option value="illegal_unknown_gene">known failure: unknown knockout</option>
        <option value="illegal_physical_validation">known failure: physical_validation</option>
      </select></label>
    <label class="field">knock out (comma-separated)
      <input id="designKo" type="text" placeholder="e.g. gltA"></label>
    <button class="primary" id="btnDesign">Check design</button>
    <button id="btnBom">Assumption BOM</button>
    <button id="btnExperiment">Experiment sheet</button>
    <button id="btnDelta">Compare knockout</button>
  </div>
  <div id="designStats" class="stats"><span class="empty">loading&#x2026;</span></div>
  <p class="mutetext" style="font-size:.74rem" id="designNotes"></p>
  <div class="grid2">
    <div class="scroll"><table id="designPartTable"></table></div>
    <div class="scroll"><table id="designMateTable"></table></div>
  </div>
  <div id="designFaults"></div>
</section>

<div class="grid2">
  <section>
    <h2>Assumption bill of materials</h2>
    <p class="note">Every parameter the design carries, cut by evidence tier.
      Fitted inputs cannot validate against the data they were fitted to.
      Estimated and assumed rows are the ones the experiment sheet ranks for
      measurement.</p>
    <div id="bomStats" class="stats"><span class="empty">not loaded</span></div>
    <div id="bomBars"></div>
    <div class="scroll" style="max-height:14rem"><table id="bomTable"></table></div>
  </section>
  <section>
    <h2>Experiment sheet</h2>
    <p class="note">Runnable negative controls and a measurement plan. A
      falsifier that fires is a problem with the claim. A sheet that holds is
      still not physical validation.</p>
    <div id="expStats" class="stats"><span class="empty">not run</span></div>
    <p class="dimtext" style="font-size:.76rem" id="expVerdict"></p>
    <ul id="expPlan" class="dimtext" style="font-size:.76rem"></ul>
    <div class="scroll"><table id="expTable"></table></div>
  </section>
</div>

<section>
  <h2>Bound model</h2>
  <p class="note">A template is organism-agnostic; a model is a template bound to
    one organism's data pack. Retrofitting a different organism swaps the pack,
    not the template.</p>
  <div id="modelStats" class="stats"><span class="empty">loading…</span></div>
  <div id="modelNotes" class="dimtext" style="margin-top:.5rem;font-size:.76rem"></div>
</section>

<section>
  <h2>Tissue bioelectric</h2>
  <p class="note">A Levin-shaped cartoon: frozen conductance <span class="mono">D</span>
    and setpoint <span class="mono">Vstar</span> restore a scrambled voltage sheet.
    This is not perfusion, not a multicell twin, and not a whole-cell model.
    Whole-cell FBA stays on the cell layer and is not coupled here.</p>
  <div class="controls">
    <label class="field">example
      <select id="tissueExample">
        <option value="restore">restore</option>
        <option value="isotropic_smear">isotropic_smear</option>
      </select></label>
    <button class="primary" id="btnTissue">Integrate sheet</button>
  </div>
  <div id="tissueStats" class="stats"><span class="empty">not run</span></div>
  <p class="mutetext" style="font-size:.74rem" id="tissueNotes"></p>
  <div class="grid2">
    <div>
      <canvas id="tissueV" class="fieldmap" width="16" height="16"></canvas>
      <p class="mutetext" style="font-size:.7rem;margin:.35rem 0 0">last voltage · estimated</p>
    </div>
    <div>
      <canvas id="tissueD" class="fieldmap" width="16" height="16"></canvas>
      <p class="mutetext" style="font-size:.7rem;margin:.35rem 0 0">frozen D · pattern memory</p>
    </div>
  </div>
</section>

<section>
  <h2>Pattern-suit adapter</h2>
  <p class="note">An EM garment that maintains a bioelectric pattern is a real
    research idea. Franklin will not invent coil geometries, stimulation
    parameters, or a clinical protocol. The tissue sheet accepts a declared
    stimulus <span class="mono">I</span>; this adapter stays missing until
    coupling, anatomy, and safety evidence exist.</p>
  <div id="suitStats" class="stats"><span class="empty">loading…</span></div>
  <p class="dimtext" style="font-size:.76rem" id="suitReason"></p>
  <p class="mutetext" style="font-size:.72rem" id="suitMissing"></p>
</section>

<section>
  <h2>Cell in section</h2>
  <p class="note">Sized from the growth rate the model predicts, so the picture
    is a check on the number rather than an illustration of it. A doubling time
    the model cannot support shows up here as a cell of the wrong size, which is
    the one form in which a wrong growth rate stops looking plausible.</p>
  <div class="controls">
    <label class="field">growth rate (1/h)
      <input id="cutGrowth" type="number" step="0.05" min="0.01"></label>
    <label class="field">respiratory flux (mmol/gDW/h)
      <input id="cutResp" type="number" step="1" value="0"></label>
    <button class="primary" id="btnCutaway">Redraw</button>
    <button id="btnCutReset">Use predicted growth</button>
  </div>
  <div id="cutawayHost" class="cutaway"><span class="empty">loading…</span></div>
  <div id="cutawayStats" class="stats"></div>
</section>

<div class="grid2">
  <section>
    <h2>Metabolism &amp; expression, coupled</h2>
    <p class="note">Growth solved as a fixed point against the ATP cost of
      maintaining the proteome. Reported with its iteration count and residual —
      a fixed point nobody checked converged is an assumption wearing a number.</p>
    <div class="controls">
      <label class="field">proteome genes
        <input id="proteomeGenes" type="number" step="100" value="4400"></label>
      <button class="primary" id="btnCoupled">Solve</button>
    </div>
    <div id="coupledStats" class="stats"><span class="empty">loading…</span></div>
    <div id="coupledSpark"></div>
  </section>

  <section>
    <h2>Evidence audit</h2>
    <p class="note">What the coupled growth rate rests on, by tier, plus every
      parameter borrowed from another organism. Borrowed evidence must name its
      source; anonymous borrowing is how a model launders confidence.</p>
    <div id="auditBars"><span class="empty">loading…</span></div>
    <div id="borrowed"></div>
  </section>
</div>

<section>
  <h2>Gene essentiality</h2>
  <p class="note">A prediction with a scoreboard. The diagnosis line matters more
    than the accuracy: a false positive means the network is missing a bypass the
    organism actually has, which is a statement about the data pack.</p>
  <div class="controls"><button class="primary" id="btnEssential">Run screen</button></div>
  <div id="essentialStats" class="stats"><span class="empty">not run</span></div>
  <ul id="essentialDiagnosis" class="dimtext" style="font-size:.76rem"></ul>
  <div class="scroll"><table id="essentialTable"></table></div>
</section>

<section>
  <h2>Reactions by evidence</h2>
  <p class="note">Coloured by the pedigree of the bound that is actually
    <em>binding</em>, not the weakest bound present. An open bound of 1000 that
    never binds is not what the answer rests on, however badly evidenced it is.</p>
  <div class="legend" id="tierLegend"></div>
  <div class="controls">
    <label class="field">knock out (comma-separated genes)
      <input id="koInput" type="text" placeholder="e.g. gltA, icd"></label>
    <button class="primary" id="btnReload">Re-solve</button>
  </div>
  <div class="scroll"><table id="rxnTable"></table></div>
</section>
"""

_BIO_JS = """
const TIERS = __TIERS__;
const TIER_ORDER = Object.keys(TIERS);
let lastGrowth = null;
const stat = (k, v) => '<div class="stat"><div class="k">' + esc(k)
  + '</div><div class="v">' + v + "</div></div>";

function tierSwatch(name) {
  return '<span class="tier" style="background:' + (TIERS[name] || "#6b7382") + '"></span>';
}

$("tierLegend").innerHTML = TIER_ORDER
  .map((t) => tierSwatch(t) + '<span>' + esc(t.toLowerCase().replace(/_/g, " ")) + "</span>")
  .join("");

async function loadModel() {
  const ko = $("koInput").value.split(",").map((s) => s.trim()).filter(Boolean);
  const q = ko.map((g) => "ko=" + encodeURIComponent(g)).join("&");
  const data = await get("/api/modules/bio/overview" + (q ? "?" + q : ""));
  if (fail($("modelStats"), data)) return;
  lastGrowth = data.growth_per_h;
  if (!$("cutGrowth").value) $("cutGrowth").value = num(data.growth_per_h, 3);
  const stat = (k, v) => '<div class="stat"><div class="k">' + esc(k)
    + '</div><div class="v">' + v + "</div></div>";
  $("modelStats").innerHTML = [
    stat("organism", '<span class="v small">' + esc(data.organism) + "</span>"),
    stat("model", '<span class="v small">' + esc(data.model_id) + "</span>"),
    stat("growth 1/h", num(data.growth_per_h, 4)),
    stat("wild type 1/h", num(data.wild_type_growth_per_h, 4)),
    stat("feasible", data.feasible
      ? '<span class="pass">yes</span>' : '<span class="fail">no</span>'),
    stat("reactions", data.reactions),
    stat("metabolites", data.metabolites),
    stat("genes", (data.genes || []).length),
    stat("knocked out", (data.knockouts || []).length
      ? '<span class="v small">' + esc(data.knockouts.join(", ")) + "</span>" : "\\u2014"),
  ].join("");
  $("modelNotes").textContent = data.notes || "";

  const submodels = (data.template || []).map((row) =>
    "<tr><td class='mono'>" + esc(row.submodel) + "</td><td>" + esc(row.formalism)
    + "</td><td>" + pill(row.status === "wired", "wired", "declared")
    + "</td><td class='mutetext'>" + esc(row.reason) + "</td></tr>").join("");
  $("modelNotes").innerHTML += submodels
    ? "<table style='margin-top:.6rem'><tr><th>submodel</th><th>formalism</th>"
      + "<th>status</th><th>reason</th></tr>" + submodels + "</table>"
    : "";

  // Reactions, heaviest flux first: the ones shaping the answer.
  const rxns = ((data.network || {}).nodes || [])
    .filter((n) => n.kind === "reaction")
    .sort((a, b) => Math.abs(b.flux) - Math.abs(a.flux));
  $("rxnTable").innerHTML =
    "<tr><th>reaction</th><th>subsystem</th><th>flux</th><th>binding evidence</th>"
    + "<th>binds</th><th>borrowed from</th><th>genes</th></tr>"
    + rxns.map((r) =>
      "<tr><td class='mono' title='" + esc(r.name) + "'>" + esc(r.id) + "</td>"
      + "<td class='mutetext'>" + esc(r.subsystem) + "</td>"
      + "<td class='num'>" + num(r.flux, 3) + "</td>"
      + "<td>" + tierSwatch(r.evidence) + esc(r.evidence.toLowerCase().replace(/_/g, " ")) + "</td>"
      + "<td>" + (r.binding
        ? "<span class='warnc'>yes</span>"
        : "<span class='mutetext'>no</span>") + "</td>"
      + "<td class='mutetext'>" + esc(r.borrowed_from || "") + "</td>"
      + "<td class='mono mutetext'>" + esc((r.genes || []).join(" ")) + "</td></tr>").join("");
}

async function loadCutaway(useModel) {
  const host = $("cutawayHost");
  host.innerHTML = '<span class="empty">drawing…</span>';
  const params = new URLSearchParams();
  if (!useModel && $("cutGrowth").value) params.set("growth", $("cutGrowth").value);
  if ($("cutResp").value) params.set("respiration", $("cutResp").value);
  const data = await get("/api/modules/bio/cutaway?" + params.toString());
  if (fail(host, data)) return;
  host.innerHTML = data.svg;
  $("cutGrowth").value = num(data.growth_per_h, 3);
  const g = data.geometry || {};
  $("cutawayStats").innerHTML = Object.entries(g)
    .filter(([, v]) => typeof v === "number" || typeof v === "string")
    .map(([k, v]) => '<div class="stat"><div class="k">' + esc(k.replace(/_/g, " "))
      + '</div><div class="v small">' + (typeof v === "number" ? sci(v) : esc(v))
      + "</div></div>").join("");
}

async function loadCoupled() {
  const host = $("coupledStats");
  host.innerHTML = '<span class="empty">solving…</span>';
  const data = await get("/api/modules/bio/coupled?genes="
    + encodeURIComponent($("proteomeGenes").value || 4400));
  if (fail(host, data)) return;
  const stat = (k, v) => '<div class="stat"><div class="k">' + esc(k)
    + '</div><div class="v">' + v + "</div></div>";
  host.innerHTML = [
    stat("growth 1/h", num(data.growth_rate_per_h, 4)),
    stat("unburdened 1/h", num(data.unburdened_growth_per_h, 4)),
    stat("burden", num(100 * data.burden_cost_fraction, 1) + "%"),
    stat("ATP demand", num(data.atp_demand_mmol_gdw_h, 2)),
    stat("iterations", data.iterations),
    stat("converged", data.converged
      ? '<span class="pass">yes</span>' : '<span class="fail">no</span>'),
    stat("residual", sci(data.residual)),
  ].join("");

  const hist = data.history || [];
  const lo = Math.min.apply(null, hist), hi = Math.max.apply(null, hist);
  $("coupledSpark").innerHTML = hist.length
    ? '<div class="spark">' + hist.map((v) => {
        const f = hi > lo ? (v - lo) / (hi - lo) : 1;
        return '<i style="height:' + (8 + 92 * f) + '%" title="' + num(v, 5) + '"></i>';
      }).join("") + "</div><div class='mutetext' style='font-size:.7rem'>"
      + "fixed-point iterates, " + num(hist[0], 4) + " \\u2192 "
      + num(hist[hist.length - 1], 4) + " (1/h)</div>"
    : "";

  const audit = data.audit || {};
  const tiers = audit.by_tier || {};
  const total = Object.values(tiers).reduce((a, b) => a + b, 0) || 1;
  $("auditBars").innerHTML = '<div class="bars">' + TIER_ORDER
    .filter((t) => tiers[t])
    .map((t) => '<div class="bar-row"><span>' + tierSwatch(t)
      + esc(t.toLowerCase().replace(/_/g, " ")) + '</span>'
      + '<span class="bar" style="width:' + (100 * tiers[t] / total)
      + '%;background:' + TIERS[t] + '"></span>'
      + '<span class="mono">' + tiers[t] + "</span></div>").join("")
    + "</div><div class='mutetext' style='font-size:.72rem'>weakest: "
    + esc((audit.weakest_evidence || "").toLowerCase().replace(/_/g, " "))
    + " \\u00b7 " + total + " parameters</div>";

  const borrowed = audit.borrowed || {};
  const rows = Object.entries(borrowed);
  $("borrowed").innerHTML = rows.length
    ? "<table style='margin-top:.7rem'><tr><th>borrowed from</th><th>parameters</th></tr>"
      + rows.map(([org, names]) => "<tr><td>" + esc(org) + "</td><td class='mono mutetext'>"
        + esc(names.join(", ")) + "</td></tr>").join("") + "</table>"
    : "<p class='mutetext' style='font-size:.74rem;margin-top:.6rem'>"
      + "Nothing borrowed from another organism.</p>";
}

async function loadEssentiality() {
  const host = $("essentialStats");
  host.innerHTML = '<span class="empty">screening…</span>';
  const data = await get("/api/modules/bio/essentiality");
  if (fail(host, data)) return;
  const c = data.confusion || {};
  const stat = (k, v) => '<div class="stat"><div class="k">' + esc(k)
    + '</div><div class="v">' + v + "</div></div>";
  host.innerHTML = [
    stat("genes scored", data.n_scored),
    stat("predicted essential", data.n_predicted_essential),
    stat("accuracy", num(100 * data.accuracy, 1) + "%"),
    stat("true pos", c.tp), stat("true neg", c.tn),
    stat("false pos", '<span class="fail">' + c.fp + "</span>"),
    stat("false neg", '<span class="fail">' + c.fn + "</span>"),
    stat("weakly supported", data.n_weakly_supported),
  ].join("");
  $("essentialDiagnosis").innerHTML = (data.diagnosis || [])
    .map((line) => "<li>" + esc(line) + "</li>").join("");
  $("essentialTable").innerHTML =
    "<tr><th>gene</th><th>KO growth</th><th>ratio</th><th>predicted</th>"
    + "<th>known</th><th>correct</th><th>evidence</th><th>borrowed from</th></tr>"
    + (data.calls || []).map((r) =>
      "<tr><td class='mono'>" + esc(r.gene) + "</td>"
      + "<td class='num'>" + num(r.knockout_growth, 4) + "</td>"
      + "<td class='num'>" + num(r.growth_ratio, 3) + "</td>"
      + "<td>" + (r.predicted_essential ? "essential" : "dispensable") + "</td>"
      + "<td>" + (r.known_essential === null || r.known_essential === undefined
        ? "<span class='mutetext'>unknown</span>"
        : (r.known_essential ? "essential" : "dispensable")) + "</td>"
      + "<td>" + (r.correct === null || r.correct === undefined
        ? "<span class='mutetext'>\\u2014</span>"
        : pill(r.correct, "yes", "no")) + "</td>"
      + "<td>" + tierSwatch(r.weakest_evidence)
      + esc((r.weakest_evidence || "").toLowerCase().replace(/_/g, " ")) + "</td>"
      + "<td class='mutetext'>" + esc((r.borrowed_from || []).join(", ")) + "</td></tr>")
      .join("");
}

function drawField(canvas, grid) {
  if (!canvas || !grid || !grid.length) return;
  const n = grid.length;
  const ctx = canvas.getContext("2d");
  canvas.width = n;
  canvas.height = n;
  const img = ctx.createImageData(n, n);
  let lo = Infinity, hi = -Infinity;
  for (const row of grid) {
    for (const v of row) {
      if (v < lo) lo = v;
      if (v > hi) hi = v;
    }
  }
  const span = (hi - lo) || 1;
  let k = 0;
  for (let y = 0; y < n; y++) {
    for (let x = 0; x < n; x++) {
      const t = (grid[y][x] - lo) / span;
      img.data[k++] = Math.round(18 + 220 * t);
      img.data[k++] = Math.round(28 + 170 * t);
      img.data[k++] = Math.round(90 + 40 * (1 - t));
      img.data[k++] = 255;
    }
  }
  ctx.putImageData(img, 0, 0);
}

async function loadTissue() {
  const host = $("tissueStats");
  host.innerHTML = '<span class="empty">integrating…</span>';
  const data = await post("/api/modules/bio/tissue", {
    example: $("tissueExample").value,
  });
  if (fail(host, data)) return;
  host.innerHTML = [
    stat("stable", data.stable
      ? '<span class="pass">yes</span>' : '<span class="fail">no</span>'),
    stat("restored", data.restored
      ? '<span class="pass">yes</span>' : '<span class="warnc">no</span>'),
    stat("corr before", num(data.correlation_before, 3)),
    stat("corr after", num(data.correlation_after, 3)),
    stat("sharpness", num(data.sharpness_ratio, 3)),
    stat("physical validation", data.physical_validation
      ? '<span class="fail">true</span>' : '<span class="pass">false</span>'),
  ].join("");
  $("tissueNotes").textContent = (data.notes || []).join(" · ");
  drawField($("tissueV"), data.last_voltage);
  drawField($("tissueD"), data.conductance);
}

async function loadSuit() {
  const host = $("suitStats");
  const data = await get("/api/modules/bio/pattern-suit");
  if (fail(host, data)) return;
  host.innerHTML = [
    stat("adapter", '<span class="v small mono">' + esc(data.adapter) + "</span>"),
    stat("wired", data.available
      ? '<span class="pass">yes</span>' : '<span class="warnc">no</span>'),
  ].join("");
  $("suitReason").textContent = data.reason || "";
  $("suitMissing").textContent = "missing: " + ((data.missing || []).join(", "));
}

$("btnReload").addEventListener("click", loadModel);
$("btnCutaway").addEventListener("click", () => loadCutaway(false));
$("btnCutReset").addEventListener("click", () => { $("cutGrowth").value = ""; loadCutaway(true); });
$("btnCoupled").addEventListener("click", loadCoupled);
$("btnEssential").addEventListener("click", loadEssentiality);
$("btnTissue").addEventListener("click", loadTissue);

function designBody() {
  const ko = $("designKo").value.split(",").map((s) => s.trim()).filter(Boolean);
  return {
    preset: $("designPreset").value,
    knockouts: ko,
    proteome_genes: Number($("proteomeGenes") && $("proteomeGenes").value || 4400),
  };
}

async function loadDesign() {
  const host = $("designStats");
  host.innerHTML = '<span class="empty">checking&#x2026;</span>';
  const data = await post("/api/modules/bio/design", designBody());
  if (fail(host, data)) return;
    host.innerHTML = [
    stat("passed", data.passed
      ? '<span class="pass">yes</span>' : '<span class="fail">no</span>'),
    stat("name", '<span class="v small mono">' + esc(data.name) + "</span>"),
    stat("digest", '<span class="v small mono">' + esc(data.digest) + "</span>"),
    stat("errors", data.n_errors),
    stat("parts", (data.parts || []).length),
    stat("couplings", (data.couplings || []).length),
    stat("physical validation", data.physical_validation
      ? '<span class="fail">true</span>' : '<span class="pass">false</span>'),
  ].join("");
  const pred = data.prediction || {};
  const growth = pred.growth_rate_per_h;
  $("designNotes").textContent = (growth || growth === 0)
    ? "prediction: " + num(growth, 4) + " /h"
      + (pred.kind ? " (" + pred.kind + ")" : "")
      + ((data.gaps || []).length ? " \\u00b7 " + data.gaps.length + " gaps on the BOM" : "")
    : ((data.gaps || [])[0] || "");

  $("designPartTable").innerHTML =
    "<tr><th>part</th><th>kind</th><th>scale</th><th>status</th></tr>"
    + (data.parts || []).map((p) =>
      "<tr><td class='mono'>" + esc(p.id) + "</td><td class='mono'>" + esc(p.kind)
      + "</td><td class='mutetext'>" + esc(p.scale) + "</td><td>"
      + (p.status === "wired" ? pill(true, "wired", "")
        : p.status === "bridge" ? '<span class="pill warnc">bridge</span>'
        : '<span class="pill fail">declared</span>')
      + "</td></tr>").join("");
  $("designMateTable").innerHTML =
    "<tr><th>coupling</th><th>kind</th><th>status</th><th>ends</th></tr>"
    + (data.couplings || []).map((c) =>
      "<tr><td class='mono'>" + esc(c.id) + "</td><td class='mono'>" + esc(c.kind)
      + "</td><td>" + (c.status === "wired"
        ? pill(true, "wired", "")
        : c.status === "rejected" ? '<span class="pill fail">rejected</span>'
        : c.status === "missing" ? '<span class="pill warnc">missing</span>'
        : esc(c.status))
      + "</td><td class='mono mutetext'>" + esc(c.a + " \\u2014 " + c.b)
      + "</td></tr>").join("");

  const faults = data.faults || [];
  $("designFaults").innerHTML = faults.length
    ? faults.map((f) =>
      '<div class="finding ' + (f.severity === "error" ? "no" : "ok") + '">'
      + '<div class="head"><span class="name">' + esc(f.code) + "</span>"
      + '<span class="pill ' + (f.severity === "error" ? "fail" : "warnc") + '">'
      + esc(f.severity) + "</span></div>"
      + '<div class="detail">' + esc(f.detail) + (f.recovery
        ? " \\u2014 " + esc(f.recovery) : "") + "</div></div>").join("")
    : "<p class='mutetext' style='font-size:.74rem'>No faults. Declared-missing "
      + "parts still sit on the BOM as notes.</p>";
}

async function loadBom() {
  const host = $("bomStats");
  host.innerHTML = '<span class="empty">listing&#x2026;</span>';
  const data = await post("/api/modules/bio/assumption-bom", designBody());
  if (fail(host, data)) return;
  const tiers = data.by_tier || {};
  host.innerHTML = [
    stat("parameters", data.n_parameters),
    stat("assumed or weaker", (data.assumed_or_weaker || []).length),
    stat("fitted", (data.fitted || []).length),
    stat("borrowed species", Object.keys(data.borrowed || {}).length),
  ].join("");
  const total = Object.values(tiers).reduce((a, b) => a + b, 0) || 1;
  $("bomBars").innerHTML = '<div class="bars">' + TIER_ORDER
    .filter((t) => tiers[t])
    .map((t) => '<div class="bar-row"><span>' + tierSwatch(t)
      + esc(t.toLowerCase().replace(/_/g, " ")) + '</span>'
      + '<span class="bar" style="width:' + (100 * tiers[t] / total)
      + '%;background:' + TIERS[t] + '"></span>'
      + '<span class="mono">' + tiers[t] + "</span></div>").join("")
    + "</div>";
  const weak = (data.assumed_or_weaker || []).slice(0, 24);
  $("bomTable").innerHTML =
    "<tr><th>parameter</th><th>value</th><th>unit</th><th>evidence</th><th>source</th></tr>"
    + weak.map((p) =>
      "<tr><td class='mono'>" + esc(p.name) + "</td>"
      + "<td class='num'>" + sci(p.value) + "</td>"
      + "<td class='mutetext'>" + esc(p.unit) + "</td>"
      + "<td>" + tierSwatch(p.evidence)
      + esc((p.evidence || "").toLowerCase().replace(/_/g, " ")) + "</td>"
      + "<td class='mutetext'>" + esc(p.source_organism || p.source || "")
      + "</td></tr>").join("");
}

async function loadExperiment() {
  const host = $("expStats");
  host.innerHTML = '<span class="empty">running falsifiers&#x2026;</span>';
  const data = await post("/api/modules/bio/experiment-sheet", designBody());
  if (fail(host, data)) return;
  host.innerHTML = [
    stat("held", data.n_held),
    stat("fired", data.n_fired
      ? '<span class="fail">' + data.n_fired + "</span>" : data.n_fired),
    stat("skipped", data.n_skipped),
    stat("independent", data.independent
      ? '<span class="pass">yes</span>' : '<span class="fail">no</span>'),
    stat("closes physical validation", data.closes_physical_validation
      ? '<span class="fail">true</span>' : '<span class="pass">false</span>'),
  ].join("");
  $("expVerdict").textContent = data.sensitivity_verdict
    || data.audit_qualification || "";
  $("expPlan").innerHTML = (data.measurement_plan || []).length
    ? (data.measurement_plan || []).map((name) => "<li>" + esc(name) + "</li>").join("")
    : "<li>measurement plan empty \\u2014 nothing weak is also influential</li>";
  $("expTable").innerHTML =
    "<tr><th>falsifier</th><th>held</th><th>measured</th><th>required</th><th>claim</th></tr>"
    + (data.falsifiers || []).map((f) =>
      "<tr><td class='mono'>" + esc(f.id) + "</td>"
      + "<td>" + (f.skipped
        ? "<span class='mutetext'>skipped</span>"
        : pill(f.held, "held", "fired")) + "</td>"
      + "<td class='num'>" + (f.measured === null || f.measured === undefined
        ? "\\u2014" : sci(f.measured)) + "</td>"
      + "<td class='num'>" + (f.required === null || f.required === undefined
        ? "\\u2014" : sci(f.required)) + "</td>"
      + "<td class='mutetext'>" + esc(f.claim) + "</td></tr>").join("");
}

async function loadDelta() {
  const host = $("designStats");
  const ko = $("designKo").value.split(",").map((s) => s.trim()).filter(Boolean);
  if (!ko.length) {
    host.innerHTML = '<div class="err">name a gene to knock out before comparing</div>';
    return;
  }
  host.innerHTML = '<span class="empty">comparing&#x2026;</span>';
  const q = ko.map((g) => "ko=" + encodeURIComponent(g)).join("&");
  const data = await get("/api/modules/bio/intervention-delta?" + q);
  if (fail(host, data)) return;
  host.innerHTML = [
    stat("knockouts", '<span class="v small">' + esc(ko.join(", ")) + "</span>"),
    stat("\\u0394 growth 1/h", num(data.delta_growth_per_h, 4)),
    stat("ratio", num(data.growth_ratio, 3)),
    stat("abolished", data.abolished
      ? '<span class="warnc">yes</span>' : "no"),
    stat("physical validation", data.physical_validation
      ? '<span class="fail">true</span>' : '<span class="pass">false</span>'),
  ].join("");
}

$("btnDesign").addEventListener("click", loadDesign);
$("btnBom").addEventListener("click", loadBom);
$("btnExperiment").addEventListener("click", loadExperiment);
$("btnDelta").addEventListener("click", loadDelta);

get("/api/modules").then((data) => {
  const row = ((data && data.modules) || []).find((m) => m.id === "bio");
  $("version").textContent = row && row.available ? "v" + row.version : "unavailable";
});
loadDesign();
loadBom();
loadModel().then(() => loadCutaway(true));
loadCoupled();
loadEssentiality();
loadSuit();
"""


def bio_page(*, home_href: str = "/", home_label: str = "← Franklin") -> bytes:
    import json

    script = _BIO_JS.replace("__TIERS__", json.dumps(_BIO_TIER_COLOURS))
    return _page(
        "Franklin Bio",
        "A constructible whole-cell / tissue design. Named parts, explicit "
        "couplings, typed faults, an assumption BOM, and an experiment sheet. "
        "Every number carries the evidence tier it rests on. Mating FBA to "
        "the tissue sheet is refused. An EM pattern-suit stays missing.",
        _BIO_BODY,
        script,
        home_href=home_href,
        home_label=home_label,
    ).encode()


# -- Franklin Nano ------------------------------------------------------ #

_NANO_BODY = """
<section>
  <h2>Simulation ladder</h2>
  <p class="note">Level index is depth of physics, not cost: Level 0 is the most
    expensive and Level 5 the cheapest, which is exactly why choosing between
    them is worth doing. A rung that fronts an absent engine reports
    <span class="fail">missing</span> — it never falls back to a cheaper
    approximation wearing its name.</p>
  <div class="scroll"><table id="ladderTable"><tr><td class="empty">loading…</td></tr></table></div>
</section>

<section>
  <h2>Plan a question</h2>
  <p class="note">Given an observable and a tolerance, the ladder picks the
    cheapest chain that can reach it, chains upward when a cheap level needs a
    parameter only an expensive one supplies, and charges the plan for fidelity
    nobody asked for. An unreachable tolerance comes back unsatisfiable rather
    than quietly downgraded.</p>
  <div class="controls">
    <label class="field">observable
      <select id="planObservable"></select></label>
    <label class="field">tolerance
      <input id="planTolerance" type="number" step="0.01" value="0.1"></label>
    <label class="field">budget (s)
      <input id="planBudget" type="number" step="5" value="60"></label>
    <label class="field">volume fraction
      <input id="planPhi" type="number" step="0.005" value="0.02"></label>
    <label class="field">particle radius (nm)
      <input id="planRadius" type="number" step="5" value="50"></label>
    <button class="primary" id="btnPlan">Plan</button>
  </div>
  <div id="planStats" class="stats"><span class="empty">not run</span></div>
  <div id="planSteps"></div>
  <div id="planRejected"></div>
</section>

<section>
  <h2>Optical swarm gate</h2>
  <p class="note">Whether a population of emitters can be individually addressed
    and read at depth. Six independent checks, reported separately: rolling them
    into one verdict would hide which constraint is the one actually binding.</p>
  <div class="controls">
    <label class="field">channels
      <select id="swarmChannels" multiple size="4"></select></label>
    <label class="field">separation (nm)
      <input id="swarmSep" type="number" step="0.5" value="5"></label>
    <label class="field">placement sigma (nm)
      <input id="swarmSigma" type="number" step="0.5" value="2"></label>
    <label class="field">required depth (mm)
      <input id="swarmDepth" type="number" step="0.5" value="2"></label>
    <label class="field">scaffold
      <select id="swarmScaffold">
        <option value="dna">dna</option>
        <option value="silica">silica</option>
        <option value="polymer">polymer</option>
      </select></label>
    <label class="field">readout
      <select id="swarmReadout">
        <option value="single_particle">single_particle</option>
        <option value="ensemble">ensemble</option>
      </select></label>
    <label class="field">ensemble size
      <input id="swarmEnsemble" type="number" step="10" value="1"></label>
    <button class="primary" id="btnSwarm">Check</button>
  </div>
  <div id="swarmVerdict" class="stats"><span class="empty">loading…</span></div>
  <div id="swarmFindings"></div>
</section>

<section>
  <h2>Turbidity ceiling</h2>
  <p class="note">Rayleigh turbidity goes as the cube of particle diameter and
    the inverse fourth power of wavelength, so the loading ceiling — how dense a
    swarm can be before the medium stops being transparent to it — swings by
    orders of magnitude across the choices below.</p>
  <div class="controls">
    <label class="field">diameter (nm)
      <input id="turbD" type="number" step="1" value="10"></label>
    <label class="field">wavelength (nm)
      <input id="turbW" type="number" step="10" value="640"></label>
    <label class="field">path (mm)
      <input id="turbP" type="number" step="1" value="10"></label>
    <label class="field">max loss
      <input id="turbL" type="number" step="0.01" value="0.1"></label>
    <button class="primary" id="btnTurb">Compute</button>
  </div>
  <div id="turbStats" class="stats"><span class="empty">loading…</span></div>
  <div class="scroll"><table id="turbTable"></table></div>
</section>
"""

_NANO_JS = """
const STATUS_CLASS = { wired: "pass", missing: "fail", declared: "warnc" };
const stat = (k, v) => '<div class="stat"><div class="k">' + esc(k)
  + '</div><div class="v">' + v + "</div></div>";

async function loadLadder() {
  const data = await get("/api/modules/nano/ladder");
  if (fail($("ladderTable"), data)) return;
  $("ladderTable").innerHTML =
    "<tr><th>level</th><th>physics</th><th>backend</th><th>status</th>"
    + "<th>produces</th><th>reason</th></tr>"
    + (data.rungs || []).map((r) =>
      "<tr><td class='num'>" + r.level + "</td>"
      + "<td>" + esc(r.level_label) + "</td>"
      + "<td class='mono'>" + esc(r.backend) + "</td>"
      + "<td><span class='" + (STATUS_CLASS[r.status] || "mutetext") + "'>"
      + esc(r.status) + "</span></td>"
      + "<td class='mono mutetext' style='font-size:.7rem'>"
      + esc((r.produces || []).join(", ")) + "</td>"
      + "<td class='mutetext' style='font-size:.7rem'>"
      + esc(r.unavailable_reason || "") + "</td></tr>").join("");

  const sel = $("planObservable");
  sel.innerHTML = (data.observables || [])
    .map((o) => '<option value="' + esc(o) + '">' + esc(o) + "</option>").join("");
  if ((data.observables || []).indexOf("memory_capacity") >= 0) sel.value = "memory_capacity";
}

async function loadPlan() {
  const host = $("planStats");
  host.innerHTML = '<span class="empty">planning…</span>';
  const params = new URLSearchParams({
    observable: $("planObservable").value,
    tolerance: $("planTolerance").value,
    budget: $("planBudget").value,
    volume_fraction: $("planPhi").value,
    radius_nm: $("planRadius").value,
  });
  const data = await get("/api/modules/nano/plan?" + params.toString());
  if (fail(host, data)) return;
  const p = data.plan || {};
  // An unsatisfiable plan has no steps, so `within_tolerance` and
  // `within_budget` come back true against an empty chain. Rendering those as
  // green ticks beside "satisfiable: no" is the vacuous-pass failure in
  // miniature — a check that had nothing to check has proven nothing — so they
  // are struck out rather than shown as met.
  const flag = (label, value) => stat(label, p.satisfiable
    ? (value ? '<span class="pass">yes</span>' : '<span class="fail">no</span>')
    : '<span class="mutetext">n/a \\u2014 no chain</span>');
  host.innerHTML = [
    stat("system", '<span class="v small">' + esc(data.system) + "</span>"),
    stat("satisfiable", p.satisfiable
      ? '<span class="pass">yes</span>' : '<span class="fail">no</span>'),
    flag("within tolerance", p.within_tolerance),
    flag("within budget", p.within_budget),
    stat("achieved sigma", p.satisfiable ? num(p.achieved_sigma, 4) : "\\u2014"),
    stat("cost (s)", num(p.total_cost_seconds, 3)),
    stat("charged (s)", num(p.charged_cost, 3)),
  ].join("");

  $("planSteps").innerHTML = (p.steps || []).length
    ? "<table><tr><th>#</th><th>level</th><th>backend</th><th>cost (s)</th>"
      + "<th>expected sigma</th><th>produces</th></tr>"
      + p.steps.map((s, i) =>
        "<tr><td class='num'>" + (i + 1) + "</td>"
        + "<td>" + s.level + " \\u00b7 " + esc(s.level_label) + "</td>"
        + "<td class='mono'>" + esc(s.backend) + "</td>"
        + "<td class='num'>" + num(s.cost_seconds, 4) + "</td>"
        + "<td class='num'>" + num(s.expected_sigma, 4) + "</td>"
        + "<td class='mono mutetext' style='font-size:.7rem'>"
        + esc((s.produces || []).join(", ")) + "</td></tr>").join("")
      + "</table>"
    : "<p class='err'>" + esc(p.reason || "no satisfiable chain") + "</p>";

  const rejected = p.rejected || [];
  $("planRejected").innerHTML = rejected.length
    ? "<p class='mutetext' style='font-size:.74rem;margin-top:.7rem'><strong>rejected:</strong> "
      + rejected.map((r) => esc(typeof r === "string" ? r : JSON.stringify(r))).join("; ")
      + "</p>"
    : "";
}

async function loadSwarm() {
  const host = $("swarmVerdict");
  host.innerHTML = '<span class="empty">checking…</span>';
  const params = new URLSearchParams({
    separation: $("swarmSep").value, sigma: $("swarmSigma").value,
    depth: $("swarmDepth").value, scaffold: $("swarmScaffold").value,
    readout: $("swarmReadout").value, ensemble: $("swarmEnsemble").value,
  });
  Array.from($("swarmChannels").selectedOptions)
    .forEach((o) => params.append("channel", o.value));
  const data = await get("/api/modules/nano/optical-swarm?" + params.toString());
  if (fail(host, data)) return;

  if (!$("swarmChannels").options.length) {
    $("swarmChannels").innerHTML = (data.catalogue || [])
      .map((c) => '<option value="' + esc(c) + '" selected>' + esc(c) + "</option>").join("");
  }
  const rep = data.report || {};
  host.innerHTML = [
    stat("verdict", rep.passed
      ? '<span class="pass">passes</span>' : '<span class="fail">blocked</span>'),
    stat("checks", rep.n_checks),
    stat("blocking", '<span class="' + (rep.n_blocking ? "fail" : "pass") + '">'
      + rep.n_blocking + "</span>"),
    stat("channels", '<span class="v small">' + esc((data.channels || []).join(", ")) + "</span>"),
  ].join("");
  $("swarmFindings").innerHTML = (rep.findings || []).map((f) =>
    '<div class="finding ' + (f.passed ? "ok" : "no") + '">'
    + '<div class="head"><span class="name">' + esc(f.check) + "</span>"
    + pill(f.passed)
    + '<span class="mutetext mono" style="font-size:.7rem">measured '
    + sci(f.measured) + " \\u00b7 required " + sci(f.required) + "</span></div>"
    + '<div class="detail">' + esc(f.detail) + "</div></div>").join("");
}

async function loadTurbidity() {
  const host = $("turbStats");
  host.innerHTML = '<span class="empty">computing…</span>';
  const params = new URLSearchParams({
    diameter: $("turbD").value, wavelength: $("turbW").value,
    path: $("turbP").value, max_loss: $("turbL").value,
  });
  const data = await get("/api/modules/nano/turbidity?" + params.toString());
  if (fail(host, data)) return;
  host.innerHTML = [
    stat("volume fraction ceiling", sci(data.volume_fraction_ceiling)),
    stat("particles / mL", sci(data.particles_per_ml)),
    stat("Rayleigh valid", data.rayleigh_valid
      ? '<span class="pass">yes</span>'
      : '<span class="fail">no \\u2014 use Mie</span>'),
  ].join("");
  $("turbTable").innerHTML =
    "<tr><th>diameter (nm)</th><th>wavelength (nm)</th><th>max volume fraction</th>"
    + "<th>particles / mL</th><th>Rayleigh valid</th></tr>"
    + (data.sweep || []).map((r) =>
      "<tr><td class='num'>" + r.diameter_nm + "</td>"
      + "<td class='num'>" + r.wavelength_nm + "</td>"
      + "<td class='num'>" + sci(r.max_volume_fraction) + "</td>"
      + "<td class='num'>" + sci(r.particles_per_ml) + "</td>"
      + "<td>" + (r.rayleigh_valid
        ? "<span class='pass'>yes</span>" : "<span class='fail'>no</span>")
      + "</td></tr>").join("");
}

$("btnPlan").addEventListener("click", loadPlan);
$("btnSwarm").addEventListener("click", loadSwarm);
$("btnTurb").addEventListener("click", loadTurbidity);

get("/api/modules").then((data) => {
  const row = ((data && data.modules) || []).find((m) => m.id === "nano");
  $("version").textContent = row && row.available ? "v" + row.version : "unavailable";
});
loadLadder().then(loadPlan);
loadSwarm();
loadTurbidity();
"""


_NEURO_BODY = """
<nav class="scale-rail" aria-label="Neuro scales">
  <a href="/discover"><span class="k">Discover</span><span class="v">Equations from data</span></a>
  <a href="#scale-ladder"><span class="k">Neuro ladder</span><span class="v">Predictive + cognition</span></a>
  <a href="#scale-fbfm"><span class="k">MBFM</span><span class="v">Multiscale BFM</span></a>
  <a href="#scale-whole"><span class="k">whole brain</span><span class="v">Atlas / connectome</span></a>
  <a href="#scale-field"><span class="k">cortical sheet</span><span class="v">Optional geometry</span></a>
  <a href="#scale-tubes"><span class="k">mesoscale cartoon</span><span class="v">High-D tubes</span></a>
  <a href="#scale-atlas"><span class="k">organ slots</span><span class="v">Atlas / world model</span></a>
  <a href="#scale-mass"><span class="k">neural mass</span><span class="v">Corticothalamic loop</span></a>
  <a href="#scale-scalp"><span class="k">scalp / inverse</span><span class="v">Three-sphere head</span></a>
</nav>

<section id="scale-ladder">
  <h2>3D brain-field ladder</h2>
  <p class="note">Stages 1–8 ask whether the brain behaves like this
    predictive field <span class="mono">∂t u = F_θ[u]</span>. Stages 9–16
    ask whether that field contains and updates a world model.
    <span class="mono">M1</span> identifiability sits after the observation
    operators; <span class="mono">M2</span> timescales sits before cognition.
    Stage 13 is relational/compositional generalization, not concept labels.
    Stage 14 requires predicted ΔW to explain new behavior, not only a
    bigger A-probe. Stage 16 maps desired ΔW to an experience trajectory —
    not encoding, not stimulation of a person. Human recordings stay missing.
    Estimated; <span class="mono">physical_validation</span> stays false.</p>
  <p class="mutetext" style="font-size:.78rem" id="ladderPaper"></p>
  <div class="controls">
    <label class="field">run
      <select id="ladderMode">
        <option value="through-3" selected>through stage 3 (first paper control)</option>
        <option value="through-8">through stage 8 (predictive field)</option>
        <option value="through-16">through stage 16 (cognition bridge)</option>
        <option value="1">stage 1 · synthetic PDEs</option>
        <option value="2">stage 2 · field architectures</option>
        <option value="3">stage 3 · fMRI vs parcels</option>
        <option value="4">stage 4 · EEG / ECoG</option>
        <option value="m1">M1 identifiability · point û is not a state</option>
        <option value="5">stage 5 · hidden state</option>
        <option value="6">stage 6 · geometry</option>
        <option value="7">stage 7 · multimodal observers</option>
        <option value="8">stage 8 · inference</option>
        <option value="m2">M2 timescales · not one τ</option>
        <option value="9">stage 9 · state estimation</option>
        <option value="10">stage 10 · generalization splits</option>
        <option value="11">stage 11 · stimulus-conditioned F(u,I)</option>
        <option value="12">stage 12 · slow W / plasticity</option>
        <option value="13">stage 13 · compositional relations</option>
        <option value="14">stage 14 · ΔW explains new behavior</option>
        <option value="15">stage 15 · perturbational Δu</option>
        <option value="16">stage 16 · desired ΔW → trajectory</option>
        <option value="complete">complete brain (refused)</option>
      </select></label>
    <label class="field">seed
      <input id="ladderSeed" type="number" step="1" value="0"></label>
    <button class="primary" id="btnLadder">Run</button>
  </div>
  <div id="ladderStats" class="stats"><span class="empty">not run</span></div>
  <p class="mutetext" style="font-size:.74rem" id="ladderNotes"></p>
  <div class="scroll"><table id="ladderTable"></table></div>
</section>

<section id="scale-fbfm">
  <h2>Multiscale brain foundation model</h2>
  <p class="note">Hierarchical operators from cell and circuit up to the
    whole-brain field, with coarse-graining <span class="mono">C</span>
    and coefficient map <span class="mono">G</span> so
    <span class="mono">a(x), D(x), b(x)</span> come from composition.
    Experiment 0 recovers a known coupled <span class="mono">(u, W)</span>
    field on a cube. Experiments 1–6 fit the delayed kernel, shared
    <span class="mono">θ(x)</span>, observers <span class="mono">H_q</span>,
    coefficient map <span class="mono">G</span>, coarse-graining
    <span class="mono">C</span>/<span class="mono">A</span>, and downward
    gain. Estimated; <span class="mono">physical_validation</span> stays false.</p>
  <p class="mutetext" style="font-size:.78rem" id="fbfmPaper"></p>
  <div class="controls">
    <label class="field">experiment
      <select id="fbfmExp">
        <option value="0">0 · field discovery</option>
        <option value="1">1 · delayed kernel</option>
        <option value="2">2 · shared θ(x)</option>
        <option value="3">3 · observers H_q</option>
        <option value="4">4 · coefficient map G</option>
        <option value="5">5 · coarse-grain C / A</option>
        <option value="6">6 · downward gain</option>
        <option value="all">all</option>
      </select></label>
    <label class="field">seed
      <input id="fbfmSeed" type="number" step="1" value="0"></label>
    <button class="primary" id="btnFbfm">Run</button>
  </div>
  <div id="fbfmStats" class="stats"><span class="empty">not run</span></div>
  <p class="mutetext" style="font-size:.74rem" id="fbfmNotes"></p>
  <div class="scroll"><table id="fbfmTable"></table></div>
</section>

<section id="scale-whole">
  <h2>Whole-brain neural field</h2>
  <p class="note">The plant is an atlas of cortical, thalamic, striatal,
    hippocampal, cerebellar, and brainstem masses coupled by a delayed
    declared connectome. A periodic cortical sheet is an <em>option</em>
    on selected cortical regions, not the default. EEG, ECoG, and BOLD are
    separate observation operators of that one hashed plant. They are not
    a fused inverse. ECoG here is observation-eval, not implant authoring.
    A brain foundation model encoder is a missing adapter on this kernel.
    Experiment 0 (above) is synthetic equation discovery, not those weights.
    Estimated; <span class="mono">physical_validation</span> stays false.</p>
  <div class="controls">
    <label class="field">geometry
      <select id="wbGeometry">
        <option value="network" selected>network (whole brain)</option>
        <option value="hybrid">hybrid (motor sheets)</option>
        <option value="cortical_sheet">cortical sheet only</option>
      </select></label>
    <label class="field">duration (s)
      <input id="wbDuration" type="number" step="1" value="6"></label>
    <label class="field">seed
      <input id="wbSeed" type="number" step="1" value="0"></label>
    <button class="primary" id="btnWholeBrain">Run episode</button>
  </div>
  <div id="wbStats" class="stats"><span class="empty">not run</span></div>
  <p class="mutetext" style="font-size:.74rem" id="wbNotes"></p>
  <div class="scroll"><table id="wbJudgeTable"></table></div>
</section>

<section id="scale-field">
  <h2>Neural field workbench</h2>
  <p class="note">Type the equation you mean. Franklin compiles a restricted
    language — time derivatives, a Laplacian, a spatial convolution, a sigmoid,
    a delay — onto a periodic square sheet and integrates it. The 3-D torus is
    that periodic topology. The flat sheet is the computational domain. A
    sphere wrap is a display cartoon, not a folded cortex and not an MRI. A
    bump, a wave, or a divergence is a result about <em>this</em> equation.
    No Python eval; unknown names are refused.</p>
  <div class="controls">
    <label class="field">example
      <select id="fieldExample"></select></label>
    <label class="field">grid
      <input id="fieldGrid" type="number" step="1" min="8" max="64" value="32"></label>
    <label class="field">extent (m)
      <input id="fieldExtent" type="number" step="0.01" value="0.06"></label>
    <label class="field">dt (s)
      <input id="fieldDt" type="number" step="0.0001" value="0.002"></label>
    <label class="field">duration (s)
      <input id="fieldDuration" type="number" step="0.1" value="0.6"></label>
    <label class="field">seed
      <input id="fieldSeed" type="number" step="1" value="0"></label>
    <label class="field">stimulus
      <select id="fieldStim">
        <option value="none">none</option>
        <option value="blob" selected>blob</option>
        <option value="uniform">uniform</option>
        <option value="white_noise">white_noise</option>
      </select></label>
    <label class="field">amplitude
      <input id="fieldStimAmp" type="number" step="0.1" value="1.2"></label>
    <label class="field">sigma (m)
      <input id="fieldStimSig" type="number" step="0.001" value="0.006"></label>
    <label class="field">t_off (s)
      <input id="fieldStimOff" type="number" step="0.01" value="0.12"></label>
    <button class="primary" id="btnField">Integrate</button>
  </div>
  <label class="field" style="display:block;margin:.2rem 0 .45rem">equations
    <textarea id="fieldEq" class="eq" spellcheck="false"></textarea></label>
  <div id="fieldParams" class="param-grid"></div>
  <div class="workbench-stage">
    <div>
      <div class="viewer-toolbar">
        <div class="seg" id="fieldModeSeg">
          <button type="button" data-mode="sheet">sheet</button>
          <button type="button" data-mode="torus" class="on">torus</button>
          <button type="button" data-mode="sphere">sphere</button>
        </div>
        <label class="field">field
          <select id="fieldName"></select></label>
        <button type="button" id="btnFieldPlay">Play</button>
        <label class="field">height
          <input id="fieldHeight" type="range" min="0" max="40" value="15"></label>
        <label class="field" style="flex-direction:row;align-items:center;gap:.35rem">
          <input id="fieldWire" type="checkbox"> wire</label>
      </div>
      <canvas id="fieldView" class="view3d" width="720" height="448"></canvas>
      <input id="fieldTime" class="timeline" type="range" min="0" max="0" value="0">
      <p class="viz-caption" id="fieldViewCaption">3-D viewer idle · drag to orbit ·
        scroll to zoom · torus is the periodic topology, not anatomy</p>
    </div>
    <div>
      <div id="fieldStats" class="stats"><span class="empty">loading examples…</span></div>
      <p class="mutetext" style="font-size:.74rem" id="fieldNotes"></p>
      <p class="mutetext" style="font-size:.72rem" id="fieldIndep"></p>
      <canvas id="fieldMap" class="fieldmap" width="280" height="280"></canvas>
      <p class="viz-caption">bilinear sheet the integrator ran · estimated,
        not physical validation</p>
      <div id="fieldTrace" class="viz-frame" style="min-height:7rem;margin-top:.6rem">
        <span class="empty">mean trace after a run</span></div>
      <canvas id="kernelMap" class="fieldmap" width="160" height="160" style="margin-top:.6rem;width:10rem"></canvas>
      <p class="viz-caption" id="kernelCaption">declared kernel, if the program has one</p>
    </div>
  </div>
</section>

<section id="scale-atlas">
  <h2>Brain model and semantic space</h2>
  <p class="note">This is the dedicated world-model layer: a typed concept graph
    mapped onto atlas regions by a <em>declared</em> region&#x2013;concept table,
    then activated from region timeseries by a linear readout. Mapping is never
    inferred from EEG. Channel recordings stay channel recordings. This is not
    rewrite space, not Poincar&#xE9; retrieval, not the agent cartoon, and not
    thought decoding. Every result is estimated; physical validation stays
    false.</p>
  <div class="controls">
    <button class="primary" id="btnBrain">Compile toy brain</button>
    <button id="btnProject">Project BOLD &#x2192; concepts</button>
    <button id="btnNoMap">Known failure: no map</button>
    <button id="btnIngestEeg">Ingest toy EEG</button>
  </div>
  <div id="brainStats" class="stats"><span class="empty">loading&#x2026;</span></div>
  <p class="mutetext" style="font-size:.74rem" id="brainNotes"></p>
  <div class="grid2">
    <div>
      <div id="atlasViz" class="viz-frame"><span class="empty">atlas slots load with the toy brain</span></div>
      <p class="viz-caption">axial projection of declared centroids &#x2014; four
        placeholder slots, not an MRI and not a folded cortex</p>
    </div>
    <div>
      <div id="conceptViz" class="viz-frame"><span class="empty">concepts appear after a projection</span></div>
      <p class="viz-caption">declared concept graph; node size is linear-readout
        activation, not decoded thought</p>
    </div>
  </div>
  <div id="eegViz" class="viz-frame" style="margin-top:.8rem;display:none"></div>
  <p class="viz-caption" id="eegCaption" style="display:none">channel timeseries
    from ingest &#x2014; not region activity</p>
  <div class="grid2" style="margin-top:.8rem">
    <div class="scroll"><table id="brainKindTable"></table></div>
    <div class="scroll"><table id="brainConceptTable"></table></div>
  </div>
</section>

<section id="scale-tubes">
  <h2>Agent cartoon (~10 equations)</h2>
  <p class="note">Voltage on High-D tubes, Hebbian <span class="mono">D</span>,
    decay, sigmoid, input, and a discrete merge/diverge log. This is not the
    semantic space of the brain and not a whole-cell model. Merge of disjoint
    islands is refused. Load the <span class="mono">agent</span> example above
    to edit the PDEs; this panel runs the constitutive set and the rewrite log.</p>
  <div class="controls">
    <button class="primary" id="btnAgent">Run agent cartoon</button>
  </div>
  <div id="agentEq" class="scroll" style="max-height:14rem;margin:.4rem 0"></div>
  <div id="agentStats" class="stats"><span class="empty">not run</span></div>
  <p class="mutetext" style="font-size:.74rem" id="agentNotes"></p>
  <div class="grid2">
    <div>
      <canvas id="agentV" class="fieldmap" width="280" height="280"></canvas>
      <p class="viz-caption">V · last frame, bilinear display of the sheet the
        integrator actually ran</p>
    </div>
    <div>
      <canvas id="agentD" class="fieldmap" width="280" height="280"></canvas>
      <p class="viz-caption">D · High-D tubes; outlines are connected components
        above the motif threshold</p>
    </div>
  </div>
  <canvas id="agentView" class="view3d" width="720" height="360" style="height:18rem;margin-top:.7rem"></canvas>
  <p class="viz-caption">V on the torus · High-D tubes are a conductance cartoon,
    not a whole-cell model</p>
  <div class="scroll"><table id="agentLog"></table></div>
</section>

<section id="scale-mass">
  <h2>Robinson corticothalamic / EEG tools</h2>
  <p class="note">The built-in loop, simulated and then scored against
    published adult resting EEG ranges. The drive is calibrated so cortex sits
    at a measured mean firing rate — fitted to a <em>rate</em>, not to a
    spectrum, which is exactly why the spectral result below still counts as
    evidence about spectra. Uncalibrated, every population saturates and the
    signal is flat. These tools are not a substitute for the equation editor
    above. This scale has no spatial field: alpha is a loop delay.</p>
  <div class="controls">
    <label class="field">duration (s)
      <input id="specDuration" type="number" step="4" value="20"></label>
    <label class="field">target firing rate (1/s)
      <input id="specRate" type="number" step="1" value="10"></label>
    <label class="field">seed
      <input id="specSeed" type="number" step="1" value="0"></label>
    <button class="primary" id="btnSpectrum">Simulate spectrum</button>
  </div>
  <div id="specStats" class="stats"><span class="empty">not run</span></div>
  <div class="grid2">
    <div>
      <div id="loopViz" class="viz-frame"><span class="empty">loop diagram after a spectrum run</span></div>
      <p class="viz-caption">e cortex, s relay, r reticular &#x2014; &#x3c6;<sub>i</sub>
        is identified with &#x3c6;<sub>e</sub> at this scale</p>
    </div>
    <div>
      <div id="specPlot" class="viz-frame"><span class="empty">power spectrum after a run</span></div>
      <p class="viz-caption">Welch PSD of &#x3c6;<sub>e</sub> with the fitted
        aperiodic line; not a clinical EEG</p>
    </div>
  </div>
  <div id="specBands"></div>
  <div id="specFeatures"></div>
  <p class="mutetext" style="font-size:.74rem" id="specIndep"></p>
</section>

<section>
  <h2>Does alpha track the loop delay?</h2>
  <p class="note">The mechanism claim, run against its own null. This test used
    to read as confirmed at slope &minus;1.024 and was mostly an artefact of
    counting 28.9 peaks per spectrum — with that many peaks, something always
    lands near the prediction. The null control is mandatory now, and both
    error rates are reported. Takes roughly 40 seconds.</p>
  <div class="controls">
    <label class="field">duration per delay (s)
      <input id="structDuration" type="number" step="4" value="20"></label>
    <button class="primary" id="btnStructural">Run test (~40 s)</button>
  </div>
  <div id="structStats" class="stats"><span class="empty">not run</span></div>
  <p id="structVerdict" class="dimtext" style="font-size:.8rem"></p>
  <div id="structPlot" class="viz-frame" style="margin:.6rem 0"><span class="empty">predicted vs found after the test</span></div>
  <div class="scroll"><table id="structTable"></table></div>
</section>

<div id="scale-scalp" class="grid2">
  <section>
    <h2>Source localisation</h2>
    <p class="note">LORETA against the field-informed inverse on the pinned
      synthetic fixtures, under a matched lambda-selection protocol. This is the
      entire v1.0 acceptance claim: better than LORETA here, never better than
      the oracle, and not a claim about a clinical recording or anyone's
      anatomy.</p>
    <div class="controls"><button class="primary" id="btnLocalize">Run suite</button></div>
    <div id="locStats" class="stats"><span class="empty">not run</span></div>
    <div class="scroll"><table id="locTable"></table></div>
  </section>

  <section>
    <h2>Forward model</h2>
    <p class="note">Everything a smoothing kernel cannot honestly do — individual
      head geometry, skull conductivity, absolute amplitude, source localisation
      from real scalp data — lives behind an adapter that refuses rather than
      approximating under the real thing's name. The picture is the declared
      analytic three-sphere, not SimNIBS.</p>
    <div id="fwdStats" class="stats"><span class="empty">loading…</span></div>
    <canvas id="headView" class="view3d head3d" width="520" height="360"></canvas>
    <p class="viz-caption">declared analytic three-sphere · drag to orbit ·
      not an individual MRI, not SimNIBS</p>
    <div id="headViz" class="viz-frame"><span class="empty">axial montage</span></div>
    <p class="viz-caption">axial (x, y) of declared 10–20 electrodes on concentric
      spheres · estimated, not an individual head</p>
    <div id="fwdBody"></div>
  </section>
</div>
"""

_NEURO_JS = """
const stat = (k, v) => '<div class="stat"><div class="k">' + esc(k)
  + '</div><div class="v">' + v + "</div></div>";
const BANDS = ["delta", "theta", "alpha", "beta", "gamma"];
let examples = {};
let current = null;
let lastField = null;

function applyExample(name) {
  const spec = examples[name];
  if (!spec) return;
  current = JSON.parse(JSON.stringify(spec));
  $("fieldEq").value = (spec.equations || []).join("\\n");
  $("fieldGrid").value = (spec.space || {}).grid || 32;
  $("fieldExtent").value = (spec.space || {}).extent_m || 0.06;
  $("fieldDt").value = (spec.time || {}).dt_s || 0.002;
  $("fieldDuration").value = (spec.time || {}).duration_s || 0.5;
  $("fieldSeed").value = spec.seed || 0;
  const stim = spec.stimulus || {};
  $("fieldStim").value = stim.kind || "none";
  $("fieldStimAmp").value = stim.amplitude != null ? stim.amplitude : 1;
  $("fieldStimSig").value = stim.sigma_m != null ? stim.sigma_m : 0.006;
  $("fieldStimOff").value = stim.t_off_s != null ? stim.t_off_s : 0.12;
  renderParams(spec);
}

function renderParams(spec) {
  const host = $("fieldParams");
  if (!host) return;
  const params = spec.parameters || {};
  const names = Object.keys(params);
  host.innerHTML = names.map((name) => {
    const p = params[name] || {};
    return '<label class="field">' + esc(name)
      + '<input data-param="' + esc(name) + '" type="number" step="any" value="'
      + esc(p.value) + '"></label>';
  }).join("");
}

function programFromForm() {
  const spec = JSON.parse(JSON.stringify(current || {}));
  spec.equations = $("fieldEq").value.split("\\n")
    .map((line) => line.trim()).filter(Boolean);
  spec.space = Object.assign({}, spec.space || {}, {
    grid: Number($("fieldGrid").value),
    extent_m: Number($("fieldExtent").value),
  });
  spec.time = Object.assign({}, spec.time || {}, {
    dt_s: Number($("fieldDt").value),
    duration_s: Number($("fieldDuration").value),
  });
  spec.seed = Number($("fieldSeed").value);
  spec.stimulus = Object.assign({}, spec.stimulus || {}, {
    kind: $("fieldStim").value,
    amplitude: Number($("fieldStimAmp").value),
    sigma_m: Number($("fieldStimSig").value),
    t_off_s: Number($("fieldStimOff").value),
  });
  spec.parameters = spec.parameters || {};
  document.querySelectorAll("[data-param]").forEach((el) => {
    const name = el.getAttribute("data-param");
    spec.parameters[name] = Object.assign({}, spec.parameters[name] || {}, {
      value: Number(el.value),
    });
  });
  return spec;
}

function lerp(a, b, t) { return a + (b - a) * t; }
function fieldColor(t) {
  const stops = [
    [12, 24, 48],
    [42, 157, 143],
    [232, 236, 244],
    [251, 191, 36],
    [248, 113, 113],
  ];
  const x = Math.max(0, Math.min(1, t)) * (stops.length - 1);
  const i = Math.min(stops.length - 2, Math.floor(x));
  const f = x - i;
  return [
    Math.round(lerp(stops[i][0], stops[i + 1][0], f)),
    Math.round(lerp(stops[i][1], stops[i + 1][1], f)),
    Math.round(lerp(stops[i][2], stops[i + 1][2], f)),
  ];
}
function sampleGrid(grid, u, v) {
  const n = grid.length;
  const x = u * (n - 1);
  const y = v * (n - 1);
  const x0 = Math.floor(x), y0 = Math.floor(y);
  const x1 = Math.min(n - 1, x0 + 1), y1 = Math.min(n - 1, y0 + 1);
  const tx = x - x0, ty = y - y0;
  return grid[y0][x0] * (1 - tx) * (1 - ty)
    + grid[y0][x1] * tx * (1 - ty)
    + grid[y1][x0] * (1 - tx) * ty
    + grid[y1][x1] * tx * ty;
}
function drawField(canvas, grid, labels) {
  if (!canvas || !grid || !grid.length) return;
  const n = grid.length;
  const bar = 18;
  const size = 280;
  canvas.width = size + bar;
  canvas.height = size;
  const ctx = canvas.getContext("2d");
  ctx.fillStyle = "#07090c";
  ctx.fillRect(0, 0, canvas.width, canvas.height);
  let lo = Infinity, hi = -Infinity;
  for (const row of grid) {
    for (const v of row) {
      if (v < lo) lo = v;
      if (v > hi) hi = v;
    }
  }
  const span = (hi - lo) || 1;
  const img = ctx.createImageData(size, size);
  let k = 0;
  for (let py = 0; py < size; py++) {
    for (let px = 0; px < size; px++) {
      const t = (sampleGrid(grid, px / (size - 1), py / (size - 1)) - lo) / span;
      const c = fieldColor(t);
      img.data[k++] = c[0]; img.data[k++] = c[1]; img.data[k++] = c[2]; img.data[k++] = 255;
    }
  }
  ctx.putImageData(img, 0, 0);
  if (labels && labels.length === n) {
    ctx.strokeStyle = "rgba(238,240,245,.85)";
    ctx.lineWidth = 1.4;
    const cell = size / n;
    ctx.beginPath();
    for (let y = 0; y < n; y++) {
      for (let x = 0; x < n; x++) {
        const id = labels[y][x];
        if (!id) continue;
        const x0 = x * cell, y0 = y * cell;
        if (x === n - 1 || labels[y][x + 1] !== id) {
          ctx.moveTo(x0 + cell, y0); ctx.lineTo(x0 + cell, y0 + cell);
        }
        if (y === n - 1 || labels[y + 1][x] !== id) {
          ctx.moveTo(x0, y0 + cell); ctx.lineTo(x0 + cell, y0 + cell);
        }
        if (x === 0 || labels[y][x - 1] !== id) {
          ctx.moveTo(x0, y0); ctx.lineTo(x0, y0 + cell);
        }
        if (y === 0 || labels[y - 1][x] !== id) {
          ctx.moveTo(x0, y0); ctx.lineTo(x0 + cell, y0);
        }
      }
    }
    ctx.stroke();
  }
  for (let py = 0; py < size; py++) {
    const c = fieldColor(1 - py / (size - 1));
    ctx.fillStyle = "rgb(" + c[0] + "," + c[1] + "," + c[2] + ")";
    ctx.fillRect(size + 4, py, 10, 1);
  }
  ctx.fillStyle = "#9aa4b4";
  ctx.font = "10px IBM Plex Mono, monospace";
  ctx.fillText(hi.toFixed(2), size + 16, 10);
  ctx.fillText(lo.toFixed(2), size + 16, size - 2);
}

const MODE_CAPTION = {
  sheet: "computational domain the integrator ran · periodic edges are not joined",
  torus: "periodic topology of the sheet · this is the manifold, not anatomy",
  sphere: "display cartoon wrapping the sheet · not a folded cortex · not MRI",
};

function flattenXYZ(triples) {
  const out = new Float32Array((triples || []).length * 3);
  for (let i = 0; i < triples.length; i++) {
    out[i * 3] = triples[i][0];
    out[i * 3 + 1] = triples[i][1];
    out[i * 3 + 2] = triples[i][2];
  }
  return out;
}
function flattenFrame(grid) {
  const n = grid.length, out = new Float32Array(n * n);
  let k = 0;
  for (let i = 0; i < n; i++) {
    for (let j = 0; j < n; j++) out[k++] = grid[i][j];
  }
  return out;
}
function frameRange(frames) {
  let lo = Infinity, hi = -Infinity;
  (frames || []).forEach((grid) => {
    grid.forEach((row) => row.forEach((v) => {
      if (v < lo) lo = v;
      if (v > hi) hi = v;
    }));
  });
  if (!(hi > lo)) { lo -= 1; hi += 1; }
  return [lo, hi];
}
function compileShader(gl, type, src) {
  const sh = gl.createShader(type);
  gl.shaderSource(sh, src);
  gl.compileShader(sh);
  if (!gl.getShaderParameter(sh, gl.COMPILE_STATUS)) {
    throw new Error(gl.getShaderInfoLog(sh) || "shader compile failed");
  }
  return sh;
}
function linkProgram(gl, vs, fs) {
  const p = gl.createProgram();
  gl.attachShader(p, compileShader(gl, gl.VERTEX_SHADER, vs));
  gl.attachShader(p, compileShader(gl, gl.FRAGMENT_SHADER, fs));
  gl.linkProgram(p);
  if (!gl.getProgramParameter(p, gl.LINK_STATUS)) {
    throw new Error(gl.getProgramInfoLog(p) || "program link failed");
  }
  return p;
}
function mat4Perspective(fovy, aspect, near, far) {
  const f = 1 / Math.tan(fovy / 2);
  const nf = 1 / (near - far);
  return new Float32Array([
    f / aspect, 0, 0, 0,
    0, f, 0, 0,
    0, 0, (far + near) * nf, -1,
    0, 0, (2 * far * near) * nf, 0,
  ]);
}
function mat4LookAt(eye, target, up) {
  let zx = eye[0] - target[0], zy = eye[1] - target[1], zz = eye[2] - target[2];
  let zl = Math.hypot(zx, zy, zz) || 1;
  const z0 = zx / zl, z1 = zy / zl, z2 = zz / zl;
  let x0 = up[1] * z2 - up[2] * z1;
  let x1 = up[2] * z0 - up[0] * z2;
  let x2 = up[0] * z1 - up[1] * z0;
  let xl = Math.hypot(x0, x1, x2) || 1;
  x0 /= xl; x1 /= xl; x2 /= xl;
  const y0 = z1 * x2 - z2 * x1, y1 = z2 * x0 - z0 * x2, y2 = z0 * x1 - z1 * x0;
  return new Float32Array([
    x0, y0, z0, 0,
    x1, y1, z1, 0,
    x2, y2, z2, 0,
    -(x0 * eye[0] + x1 * eye[1] + x2 * eye[2]),
    -(y0 * eye[0] + y1 * eye[1] + y2 * eye[2]),
    -(z0 * eye[0] + z1 * eye[1] + z2 * eye[2]),
    1,
  ]);
}
function mat4Mul(a, b) {
  const o = new Float32Array(16);
  for (let c = 0; c < 4; c++) {
    for (let r = 0; r < 4; r++) {
      o[c * 4 + r] = a[r] * b[c * 4] + a[4 + r] * b[c * 4 + 1]
        + a[8 + r] * b[c * 4 + 2] + a[12 + r] * b[c * 4 + 3];
    }
  }
  return o;
}

const FIELD_VS = [
  "attribute vec3 aPos;",
  "attribute vec3 aNrm;",
  "attribute float aVal;",
  "uniform mat4 uMVP;",
  "uniform float uScale;",
  "uniform vec2 uRange;",
  "varying float vT;",
  "varying vec3 vN;",
  "void main() {",
  "  float t = (aVal - uRange.x) / ((uRange.y - uRange.x) + 1e-8);",
  "  vT = clamp(t, 0.0, 1.0);",
  "  vN = aNrm;",
  "  vec3 p = aPos + aNrm * (uScale * aVal);",
  "  gl_Position = uMVP * vec4(p, 1.0);",
  "}",
].join("\\n");
const FIELD_FS = [
  "precision mediump float;",
  "varying float vT;",
  "varying vec3 vN;",
  "vec3 cmap(float t) {",
  "  vec3 c0; vec3 c1; float f;",
  "  if (t < 0.25) { c0 = vec3(0.047,0.094,0.188); c1 = vec3(0.165,0.616,0.561); f = t / 0.25; }",
  "  else if (t < 0.5) { c0 = vec3(0.165,0.616,0.561); c1 = vec3(0.910,0.925,0.957); f = (t-0.25)/0.25; }",
  "  else if (t < 0.75) { c0 = vec3(0.910,0.925,0.957); c1 = vec3(0.984,0.749,0.141); f = (t-0.5)/0.25; }",
  "  else { c0 = vec3(0.984,0.749,0.141); c1 = vec3(0.973,0.443,0.443); f = (t-0.75)/0.25; }",
  "  return mix(c0, c1, clamp(f, 0.0, 1.0));",
  "}",
  "void main() {",
  "  vec3 n = normalize(vN);",
  "  float ndl = 0.38 + 0.62 * max(0.0, dot(n, normalize(vec3(0.35, 0.72, 0.55))));",
  "  gl_FragColor = vec4(cmap(vT) * ndl, 1.0);",
  "}",
].join("\\n");
const HEAD_VS = [
  "attribute vec3 aPos;",
  "attribute vec3 aNrm;",
  "attribute vec3 aColor;",
  "uniform mat4 uMVP;",
  "uniform float uPoint;",
  "varying vec3 vN;",
  "varying vec3 vC;",
  "void main() {",
  "  vN = aNrm; vC = aColor;",
  "  gl_Position = uMVP * vec4(aPos, 1.0);",
  "  gl_PointSize = uPoint;",
  "}",
].join("\\n");
const HEAD_FS = [
  "precision mediump float;",
  "uniform float uAlpha;",
  "varying vec3 vN;",
  "varying vec3 vC;",
  "void main() {",
  "  vec3 n = normalize(vN);",
  "  float ndl = 0.42 + 0.58 * max(0.0, dot(n, normalize(vec3(0.3, 0.75, 0.5))));",
  "  gl_FragColor = vec4(vC * ndl, uAlpha);",
  "}",
].join("\\n");

function bindOrbit(canvas, camera, draw) {
  let dragging = false, lastX = 0, lastY = 0;
  canvas.addEventListener("pointerdown", (ev) => {
    dragging = true; lastX = ev.clientX; lastY = ev.clientY;
    canvas.classList.add("dragging");
    canvas.setPointerCapture(ev.pointerId);
  });
  canvas.addEventListener("pointermove", (ev) => {
    if (!dragging) return;
    camera.yaw += (ev.clientX - lastX) * 0.008;
    camera.pitch = Math.max(-1.2, Math.min(1.2, camera.pitch + (ev.clientY - lastY) * 0.008));
    lastX = ev.clientX; lastY = ev.clientY;
    draw();
  });
  canvas.addEventListener("pointerup", () => {
    dragging = false; canvas.classList.remove("dragging");
  });
  canvas.addEventListener("pointercancel", () => {
    dragging = false; canvas.classList.remove("dragging");
  });
  canvas.addEventListener("wheel", (ev) => {
    ev.preventDefault();
    camera.dist = Math.max(1.1, Math.min(8, camera.dist * (ev.deltaY > 0 ? 1.08 : 0.92)));
    draw();
  }, { passive: false });
}
function cameraMVP(gl, camera) {
  const w = gl.drawingBufferWidth || 1, h = gl.drawingBufferHeight || 1;
  const cp = Math.cos(camera.pitch), sp = Math.sin(camera.pitch);
  const cy = Math.cos(camera.yaw), sy = Math.sin(camera.yaw);
  const eye = [camera.dist * sy * cp, camera.dist * sp, camera.dist * cy * cp];
  return mat4Mul(
    mat4Perspective(0.7, w / h, 0.08, 20),
    mat4LookAt(eye, [0, 0, 0], [0, 1, 0])
  );
}
function resizeGL(canvas, gl) {
  const dpr = Math.min(2, window.devicePixelRatio || 1);
  const w = Math.max(1, Math.floor(canvas.clientWidth * dpr));
  const h = Math.max(1, Math.floor(canvas.clientHeight * dpr));
  if (canvas.width !== w || canvas.height !== h) {
    canvas.width = w; canvas.height = h;
  }
  gl.viewport(0, 0, gl.drawingBufferWidth, gl.drawingBufferHeight);
}

function createFieldViewer(canvas) {
  if (!canvas) return null;
  const gl = canvas.getContext("webgl", { antialias: true, alpha: false });
  if (!gl) return { missing: true, setData: function () {}, draw: function () {} };
  const program = linkProgram(gl, FIELD_VS, FIELD_FS);
  const loc = {
    pos: gl.getAttribLocation(program, "aPos"),
    nrm: gl.getAttribLocation(program, "aNrm"),
    val: gl.getAttribLocation(program, "aVal"),
    mvp: gl.getUniformLocation(program, "uMVP"),
    scale: gl.getUniformLocation(program, "uScale"),
    range: gl.getUniformLocation(program, "uRange"),
  };
  const buf = {
    pos: gl.createBuffer(), nrm: gl.createBuffer(), val: gl.createBuffer(),
    idx: gl.createBuffer(), lines: gl.createBuffer(),
  };
  const state = {
    camera: { yaw: 0.55, pitch: 0.42, dist: 2.55 },
    mode: "torus", scale: 0.15, wire: false, index: 0,
    nIndex: 0, nLines: 0, nVert: 0, range: [-1, 1],
    display: null, frames: [], times: [], playing: false, timer: 0,
  };
  function uploadMesh() {
    if (!state.display) return;
    const emb = (state.display.embeddings || {})[state.mode];
    if (!emb) return;
    const pos = flattenXYZ(emb.positions);
    const nrm = flattenXYZ(emb.normals);
    const idx = (state.display.indices || {})[state.mode] || [];
    const lines = (state.display.line_indices || {})[state.mode] || [];
    state.nVert = pos.length / 3;
    state.nIndex = idx.length;
    state.nLines = lines.length;
    gl.bindBuffer(gl.ARRAY_BUFFER, buf.pos);
    gl.bufferData(gl.ARRAY_BUFFER, pos, gl.STATIC_DRAW);
    gl.bindBuffer(gl.ARRAY_BUFFER, buf.nrm);
    gl.bufferData(gl.ARRAY_BUFFER, nrm, gl.STATIC_DRAW);
    gl.bindBuffer(gl.ELEMENT_ARRAY_BUFFER, buf.idx);
    gl.bufferData(gl.ELEMENT_ARRAY_BUFFER, new Uint16Array(idx), gl.STATIC_DRAW);
    gl.bindBuffer(gl.ELEMENT_ARRAY_BUFFER, buf.lines);
    gl.bufferData(gl.ELEMENT_ARRAY_BUFFER, new Uint16Array(lines), gl.STATIC_DRAW);
  }
  function uploadValues() {
    const frame = state.frames[state.index];
    gl.bindBuffer(gl.ARRAY_BUFFER, buf.val);
    if (!frame) {
      gl.bufferData(gl.ARRAY_BUFFER, new Float32Array(state.nVert), gl.DYNAMIC_DRAW);
      return;
    }
    gl.bufferData(gl.ARRAY_BUFFER, flattenFrame(frame), gl.DYNAMIC_DRAW);
  }
  function draw() {
    resizeGL(canvas, gl);
    gl.clearColor(0.027, 0.035, 0.047, 1);
    gl.clear(gl.COLOR_BUFFER_BIT | gl.DEPTH_BUFFER_BIT);
    if (!state.nVert) return;
    gl.enable(gl.DEPTH_TEST);
    gl.useProgram(program);
    gl.uniformMatrix4fv(loc.mvp, false, cameraMVP(gl, state.camera));
    gl.uniform1f(loc.scale, state.scale);
    gl.uniform2f(loc.range, state.range[0], state.range[1]);
    gl.bindBuffer(gl.ARRAY_BUFFER, buf.pos);
    gl.enableVertexAttribArray(loc.pos);
    gl.vertexAttribPointer(loc.pos, 3, gl.FLOAT, false, 0, 0);
    gl.bindBuffer(gl.ARRAY_BUFFER, buf.nrm);
    gl.enableVertexAttribArray(loc.nrm);
    gl.vertexAttribPointer(loc.nrm, 3, gl.FLOAT, false, 0, 0);
    gl.bindBuffer(gl.ARRAY_BUFFER, buf.val);
    gl.enableVertexAttribArray(loc.val);
    gl.vertexAttribPointer(loc.val, 1, gl.FLOAT, false, 0, 0);
    if (state.wire && state.nLines) {
      gl.bindBuffer(gl.ELEMENT_ARRAY_BUFFER, buf.lines);
      gl.drawElements(gl.LINES, state.nLines, gl.UNSIGNED_SHORT, 0);
    } else if (state.nIndex) {
      gl.bindBuffer(gl.ELEMENT_ARRAY_BUFFER, buf.idx);
      gl.drawElements(gl.TRIANGLES, state.nIndex, gl.UNSIGNED_SHORT, 0);
    }
  }
  function tick() {
    if (!state.playing || state.frames.length < 2) return;
    state.index = (state.index + 1) % state.frames.length;
    const slider = $("fieldTime");
    if (slider) slider.value = String(state.index);
    uploadValues();
    draw();
    if (state.onframe) state.onframe(state.index);
  }
  bindOrbit(canvas, state.camera, draw);
  return {
    setData: function (display, frames, times) {
      state.display = display;
      state.frames = frames || [];
      state.times = times || [];
      state.index = 0;
      state.range = frameRange(state.frames);
      uploadMesh();
      uploadValues();
      draw();
    },
    setMode: function (mode) {
      state.mode = mode;
      uploadMesh();
      uploadValues();
      draw();
    },
    setFrame: function (i) {
      if (!state.frames.length) return;
      state.index = Math.max(0, Math.min(state.frames.length - 1, i | 0));
      uploadValues();
      draw();
    },
    setScale: function (s) { state.scale = s; draw(); },
    setWire: function (on) { state.wire = !!on; draw(); },
    play: function () {
      if (state.playing) return;
      state.playing = true;
      state.timer = setInterval(tick, 80);
    },
    stop: function () {
      state.playing = false;
      if (state.timer) clearInterval(state.timer);
      state.timer = 0;
    },
    playing: function () { return state.playing; },
    nFrames: function () { return state.frames.length; },
    index: function () { return state.index; },
    times: function () { return state.times; },
    onframe: null,
    draw: draw,
  };
}

function createHeadViewer(canvas) {
  if (!canvas) return null;
  const gl = canvas.getContext("webgl", { antialias: true, alpha: false });
  if (!gl) return { missing: true, setData: function () {} };
  const program = linkProgram(gl, HEAD_VS, HEAD_FS);
  const loc = {
    pos: gl.getAttribLocation(program, "aPos"),
    nrm: gl.getAttribLocation(program, "aNrm"),
    color: gl.getAttribLocation(program, "aColor"),
    mvp: gl.getUniformLocation(program, "uMVP"),
    alpha: gl.getUniformLocation(program, "uAlpha"),
    point: gl.getUniformLocation(program, "uPoint"),
  };
  const camera = { yaw: 0.4, pitch: 0.25, dist: 3.1 };
  let meshes = [];
  function colorFill(n, rgb) {
    const out = new Float32Array(n * 3);
    for (let i = 0; i < n; i++) {
      out[i * 3] = rgb[0]; out[i * 3 + 1] = rgb[1]; out[i * 3 + 2] = rgb[2];
    }
    return out;
  }
  function draw() {
    resizeGL(canvas, gl);
    gl.clearColor(0.027, 0.035, 0.047, 1);
    gl.clear(gl.COLOR_BUFFER_BIT | gl.DEPTH_BUFFER_BIT);
    gl.enable(gl.DEPTH_TEST);
    gl.enable(gl.BLEND);
    gl.blendFunc(gl.SRC_ALPHA, gl.ONE_MINUS_SRC_ALPHA);
    gl.useProgram(program);
    gl.uniformMatrix4fv(loc.mvp, false, cameraMVP(gl, camera));
    meshes.forEach((m) => {
      gl.uniform1f(loc.alpha, m.alpha);
      gl.uniform1f(loc.point, m.point || 1);
      gl.bindBuffer(gl.ARRAY_BUFFER, m.pos);
      gl.enableVertexAttribArray(loc.pos);
      gl.vertexAttribPointer(loc.pos, 3, gl.FLOAT, false, 0, 0);
      gl.bindBuffer(gl.ARRAY_BUFFER, m.nrm);
      gl.enableVertexAttribArray(loc.nrm);
      gl.vertexAttribPointer(loc.nrm, 3, gl.FLOAT, false, 0, 0);
      gl.bindBuffer(gl.ARRAY_BUFFER, m.color);
      gl.enableVertexAttribArray(loc.color);
      gl.vertexAttribPointer(loc.color, 3, gl.FLOAT, false, 0, 0);
      if (m.points) {
        gl.drawArrays(gl.POINTS, 0, m.n);
      } else {
        gl.bindBuffer(gl.ELEMENT_ARRAY_BUFFER, m.idx);
        gl.drawElements(gl.TRIANGLES, m.nIndex, gl.UNSIGNED_SHORT, 0);
      }
    });
  }
  function addMesh(positions, normals, indices, rgb, alpha) {
    const pos = flattenXYZ(positions);
    const nrm = normals && normals.length ? flattenXYZ(normals) : pos;
    const pbuf = gl.createBuffer();
    gl.bindBuffer(gl.ARRAY_BUFFER, pbuf);
    gl.bufferData(gl.ARRAY_BUFFER, pos, gl.STATIC_DRAW);
    const nbuf = gl.createBuffer();
    gl.bindBuffer(gl.ARRAY_BUFFER, nbuf);
    gl.bufferData(gl.ARRAY_BUFFER, nrm, gl.STATIC_DRAW);
    const cbuf = gl.createBuffer();
    gl.bindBuffer(gl.ARRAY_BUFFER, cbuf);
    gl.bufferData(gl.ARRAY_BUFFER, colorFill(pos.length / 3, rgb), gl.STATIC_DRAW);
    const ibuf = gl.createBuffer();
    gl.bindBuffer(gl.ELEMENT_ARRAY_BUFFER, ibuf);
    gl.bufferData(gl.ELEMENT_ARRAY_BUFFER, new Uint16Array(indices), gl.STATIC_DRAW);
    meshes.push({
      pos: pbuf, nrm: nbuf, color: cbuf, idx: ibuf,
      nIndex: indices.length, alpha: alpha, points: false,
    });
  }
  function addPoints(positions, rgb, size) {
    const pos = flattenXYZ(positions);
    const pbuf = gl.createBuffer();
    gl.bindBuffer(gl.ARRAY_BUFFER, pbuf);
    gl.bufferData(gl.ARRAY_BUFFER, pos, gl.STATIC_DRAW);
    const nbuf = gl.createBuffer();
    gl.bindBuffer(gl.ARRAY_BUFFER, nbuf);
    gl.bufferData(gl.ARRAY_BUFFER, pos, gl.STATIC_DRAW);
    const cbuf = gl.createBuffer();
    gl.bindBuffer(gl.ARRAY_BUFFER, cbuf);
    gl.bufferData(gl.ARRAY_BUFFER, colorFill(pos.length / 3, rgb), gl.STATIC_DRAW);
    meshes.push({
      pos: pbuf, nrm: nbuf, color: cbuf, n: pos.length / 3,
      alpha: 1, points: true, point: size,
    });
  }
  bindOrbit(canvas, camera, draw);
  return {
    setData: function (display) {
      meshes = [];
      if (!display) { draw(); return; }
      const order = ["brain", "skull", "scalp"];
      order.forEach((name) => {
        const shell = (display.shells || {})[name];
        if (!shell) return;
        addMesh(shell.positions, shell.normals, shell.indices, shell.color, shell.opacity);
      });
      const src = (display.sources || []).map((p) => p);
      if (src.length) addPoints(src, [0.16, 0.62, 0.56], 3);
      const els = (display.electrodes || []).map((el) => el.position);
      if (els.length) addPoints(els, [0.23, 0.51, 0.96], 8);
      draw();
    },
    draw: draw,
  };
}

function drawMeanTrace(host, times, series, label) {
  if (!host) return;
  const ys = series || [];
  const xs = times && times.length === ys.length
    ? times : ys.map((_, i) => i);
  if (ys.length < 2) {
    host.innerHTML = '<span class="empty">no mean trace</span>';
    return;
  }
  const w = 420, h = 140, l = 36, r = 10, t = 12, b = 24;
  const xmin = xs[0], xmax = xs[xs.length - 1];
  let ymin = Math.min.apply(null, ys), ymax = Math.max.apply(null, ys);
  if (!(ymax > ymin)) { ymin -= 1; ymax += 1; }
  host.innerHTML = svgEl(w, h)
    + '<rect width="' + w + '" height="' + h + '" fill="#07090c"/>'
    + polyline(xs, ys, l, t, w - r, h - b, xmin, xmax, ymin, ymax, "#3b82f6")
    + '<text x="' + (w / 2) + '" y="' + (h - 6)
    + '" text-anchor="middle" fill="#6e7788" font-size="10">t (s) · '
    + esc(label || "mean") + "</text></svg>";
}

function sparkline(host, series) {
  if (!host) return;
  const vals = (series || []).slice(-80);
  if (!vals.length) { host.innerHTML = ""; return; }
  const lo = Math.min.apply(null, vals);
  const hi = Math.max.apply(null, vals);
  const span = (hi - lo) || 1;
  host.innerHTML = vals.map((v) => {
    const h = 8 + 28 * ((v - lo) / span);
    return "<i style='height:" + h + "px'></i>";
  }).join("");
}

function svgEl(w, h) {
  return '<svg viewBox="0 0 ' + w + " " + h + '" width="' + w + '" height="' + h
    + '" role="img">';
}
function polyline(xs, ys, x0, y0, x1, y1, xmin, xmax, ymin, ymax, cls) {
  const dx = (xmax - xmin) || 1, dy = (ymax - ymin) || 1;
  const pts = xs.map((x, i) => {
    const px = x0 + (x1 - x0) * ((x - xmin) / dx);
    const py = y1 - (y1 - y0) * ((ys[i] - ymin) / dy);
    return px.toFixed(1) + "," + py.toFixed(1);
  }).join(" ");
  return '<polyline fill="none" stroke="' + cls + '" stroke-width="1.6" points="'
    + pts + '"/>';
}

function drawAtlas(host, model, semantics) {
  if (!host) return;
  const regions = (((model.atlas || {}).payload || {}).regions) || [];
  const weights = (((model.connectome || {}).payload || {}).weights) || [];
  const means = {};
  (model.recordings || []).forEach((rec) => {
    const row = ((rec.payload || {}).region_means) || {};
    Object.keys(row).forEach((k) => { means[k] = row[k]; });
  });
  const act = (semantics || {}).activation || {};
  const map = (semantics || {}).mapping
    || model.region_concept_map || [];
  if (!regions.length) {
    host.innerHTML = '<span class="empty">no atlas slots</span>';
    return;
  }
  const w = 420, h = 280, pad = 36;
  const xs = regions.map((r) => (r.centroid_m || [0, 0, 0])[0]);
  const ys = regions.map((r) => (r.centroid_m || [0, 0, 0])[1]);
  const xmin = Math.min.apply(null, xs), xmax = Math.max.apply(null, xs);
  const ymin = Math.min.apply(null, ys), ymax = Math.max.apply(null, ys);
  const span = Math.max(xmax - xmin, ymax - ymin, 0.04);
  const cx = (xmin + xmax) / 2, cy = (ymin + ymax) / 2;
  const toX = (x) => pad + (w - 2 * pad) * (0.5 + (x - cx) / span);
  const toY = (y) => pad + (h - 2 * pad) * (0.5 - (y - cy) / span);
  const vals = regions.map((r) => Number(means[r.id] || 0));
  const vlo = Math.min.apply(null, vals.concat([0]));
  const vhi = Math.max.apply(null, vals.concat([1]));
  let parts = [svgEl(w, h)];
  parts.push('<ellipse cx="' + (w / 2) + '" cy="' + (h / 2)
    + '" rx="' + ((w / 2) - 18) + '" ry="' + ((h / 2) - 14)
    + '" fill="#10151c" stroke="#2c343f"/>');
  weights.forEach((row, i) => (row || []).forEach((wt, j) => {
    if (j <= i || !wt) return;
    const a = regions[i], b = regions[j];
    if (!a || !b || !a.centroid_m || !b.centroid_m) return;
    parts.push('<line x1="' + toX(a.centroid_m[0]).toFixed(1)
      + '" y1="' + toY(a.centroid_m[1]).toFixed(1)
      + '" x2="' + toX(b.centroid_m[0]).toFixed(1)
      + '" y2="' + toY(b.centroid_m[1]).toFixed(1)
      + '" stroke="rgba(59,130,246,' + Math.min(0.85, 0.25 + wt) + ')" stroke-width="'
      + (1 + 3 * wt).toFixed(1) + '"/>');
  }));
  regions.forEach((r, i) => {
    const t = ((vals[i] - vlo) / ((vhi - vlo) || 1));
    const c = fieldColor(t);
    const x = toX((r.centroid_m || [0, 0, 0])[0]);
    const y = toY((r.centroid_m || [0, 0, 0])[1]);
    parts.push('<circle cx="' + x.toFixed(1) + '" cy="' + y.toFixed(1)
      + '" r="18" fill="rgb(' + c.join(",") + ')" stroke="#eef0f5" stroke-width="1.2"/>');
    parts.push('<text x="' + x.toFixed(1) + '" y="' + (y + 32).toFixed(1)
      + '" text-anchor="middle" fill="#9aa4b4" font-size="10" font-family="IBM Plex Mono,monospace">'
      + esc(r.id) + "</text>");
  });
  map.forEach((row) => {
    const region = regions.find((r) => r.id === row.region_id);
    if (!region || !region.centroid_m) return;
    parts.push('<text x="' + toX(region.centroid_m[0]).toFixed(1)
      + '" y="' + (toY(region.centroid_m[1]) - 24).toFixed(1)
      + '" text-anchor="middle" fill="#6e7788" font-size="9">'
      + esc(row.concept_id) + "</text>");
  });
  parts.push("</svg>");
  host.innerHTML = parts.join("");
}

function drawConcepts(host, semantics) {
  if (!host) return;
  const nodes = (semantics || {}).nodes || [];
  const edges = (semantics || {}).edges || [];
  const act = (semantics || {}).activation || {};
  if (!nodes.length) {
    host.innerHTML = '<span class="empty">no concepts</span>';
    return;
  }
  const w = 420, h = 280, cx = w / 2, cy = h / 2, r = 88;
  const pos = {};
  nodes.forEach((n, i) => {
    const a = (Math.PI * 2 * i) / nodes.length - Math.PI / 2;
    pos[n.id] = [cx + r * Math.cos(a), cy + r * Math.sin(a)];
  });
  const vals = nodes.map((n) => Number(act[n.id] || 0));
  const vmax = Math.max.apply(null, vals.concat([0.2]));
  let parts = [svgEl(w, h)];
  parts.push('<rect width="' + w + '" height="' + h + '" fill="#07090c"/>');
  edges.forEach((e) => {
    const a = pos[e.source], b = pos[e.target];
    if (!a || !b) return;
    parts.push('<line x1="' + a[0].toFixed(1) + '" y1="' + a[1].toFixed(1)
      + '" x2="' + b[0].toFixed(1) + '" y2="' + b[1].toFixed(1)
      + '" stroke="#424c5c" stroke-width="1.4"/>');
  });
  nodes.forEach((n) => {
    const p = pos[n.id];
    const rad = 10 + 16 * (Number(act[n.id] || 0) / vmax);
    const hypo = n.truth === "hypothetical";
    parts.push('<circle cx="' + p[0].toFixed(1) + '" cy="' + p[1].toFixed(1)
      + '" r="' + rad.toFixed(1) + '" fill="' + (hypo ? "#1a2028" : "#1d4ed8")
      + '" stroke="' + (hypo ? "#fbbf24" : "#93c5fd") + '" stroke-width="1.6"/>');
    parts.push('<text x="' + p[0].toFixed(1) + '" y="' + (p[1] + rad + 14).toFixed(1)
      + '" text-anchor="middle" fill="#eef0f5" font-size="11">'
      + esc(n.label || n.id) + "</text>");
    parts.push('<text x="' + p[0].toFixed(1) + '" y="' + (p[1] + rad + 26).toFixed(1)
      + '" text-anchor="middle" fill="#6e7788" font-size="9">'
      + esc(n.kind) + " · " + esc(n.truth) + "</text>");
  });
  parts.push("</svg>");
  host.innerHTML = parts.join("");
}

function drawEeg(host, record) {
  if (!host) return;
  const samples = ((record || {}).payload || {}).samples || [];
  const channels = (record || {}).channels || [];
  if (!samples.length) {
    host.style.display = "none";
    const cap = $("eegCaption");
    if (cap) cap.style.display = "none";
    return;
  }
  host.style.display = "block";
  const cap = $("eegCaption");
  if (cap) cap.style.display = "block";
  const w = 860, rowH = 28, h = 24 + rowH * channels.length;
  let parts = [svgEl(w, h)];
  parts.push('<rect width="' + w + '" height="' + h + '" fill="#07090c"/>');
  samples.forEach((row, i) => {
    const y0 = 16 + i * rowH;
    const lo = Math.min.apply(null, row), hi = Math.max.apply(null, row);
    const span = (hi - lo) || 1;
    const pts = row.map((v, t) => {
      const x = 56 + (w - 70) * (t / Math.max(1, row.length - 1));
      const y = y0 - 8 * ((v - lo) / span - 0.5);
      return x.toFixed(1) + "," + y.toFixed(1);
    }).join(" ");
    parts.push('<text x="8" y="' + (y0 + 3) + '" fill="#9aa4b4" font-size="10" font-family="IBM Plex Mono,monospace">'
      + esc(channels[i] || ("ch" + i)) + "</text>");
    parts.push('<polyline fill="none" stroke="#3b82f6" stroke-width="1.2" points="' + pts + '"/>');
  });
  parts.push("</svg>");
  host.innerHTML = parts.join("");
}

function drawLoop(host, mass) {
  if (!host) return;
  const m = mass || {};
  const nodes = [
    { id: "e", label: "cortex e", x: 210, y: 58, v: m.phi_e_mean },
    { id: "s", label: "relay s", x: 70, y: 168, v: m.phi_s_mean },
    { id: "r", label: "reticular r", x: 350, y: 168, v: m.phi_r_mean },
  ];
  const vmax = Math.max.apply(null, nodes.map((n) => Math.abs(n.v || 0)).concat([1]));
  let parts = [svgEl(420, 240)];
  parts.push('<rect width="420" height="240" fill="#07090c"/>');
  parts.push('<path d="M210 86 C210 120 70 120 70 140" fill="none" stroke="#2a9d8f" stroke-width="1.6"/>');
  parts.push('<path d="M98 168 C140 168 170 90 192 70" fill="none" stroke="#3b82f6" stroke-width="1.6"/>');
  parts.push('<path d="M238 70 C270 90 300 168 322 168" fill="none" stroke="#fbbf24" stroke-width="1.6"/>');
  parts.push('<path d="M350 140 C350 120 210 120 210 86" fill="none" stroke="#f87171" stroke-width="1.6"/>');
  nodes.forEach((n) => {
    const t = Math.abs(n.v || 0) / vmax;
    const c = fieldColor(0.25 + 0.6 * t);
    parts.push('<circle cx="' + n.x + '" cy="' + n.y + '" r="28" fill="rgb(' + c.join(",")
      + ')" stroke="#eef0f5" stroke-width="1.2"/>');
    parts.push('<text x="' + n.x + '" y="' + (n.y - 4) + '" text-anchor="middle" fill="#0c0f14" font-size="12" font-weight="600">'
      + esc(n.id) + "</text>");
    parts.push('<text x="' + n.x + '" y="' + (n.y + 48) + '" text-anchor="middle" fill="#9aa4b4" font-size="10">'
      + esc(n.label) + "</text>");
    parts.push('<text x="' + n.x + '" y="' + (n.y + 62) + '" text-anchor="middle" fill="#eef0f5" font-size="10" font-family="IBM Plex Mono,monospace">'
      + num(n.v, 2) + " /s</text>");
  });
  parts.push('<text x="210" y="228" text-anchor="middle" fill="#6e7788" font-size="10">t0 = '
    + num(m.t0_s, 3) + " s · 1/t0 ≈ " + num(m.t0_s ? 1 / m.t0_s : 0, 1)
    + " Hz</text>");
  parts.push("</svg>");
  host.innerHTML = parts.join("");
}

function drawPsd(host, psd, spectrum) {
  if (!host) return;
  const f = (psd || {}).frequencies_hz || [];
  const p = (psd || {}).power_db || [];
  const ap = (psd || {}).aperiodic_db || [];
  if (f.length < 4) {
    host.innerHTML = '<span class="empty">no spectrum (flat or too short)</span>';
    return;
  }
  const w = 420, h = 240, l = 42, r = 12, t = 16, b = 32;
  const xmin = f[0], xmax = f[f.length - 1];
  const all = p.concat(ap);
  let ymin = Math.min.apply(null, all), ymax = Math.max.apply(null, all);
  if (!(ymax > ymin)) { ymin -= 1; ymax += 1; }
  const x = (v) => l + (w - l - r) * ((v - xmin) / ((xmax - xmin) || 1));
  const y = (v) => t + (h - t - b) * (1 - (v - ymin) / ((ymax - ymin) || 1));
  const bands = { delta: [0.5, 4], theta: [4, 8], alpha: [8, 13], beta: [13, 30], gamma: [30, 45] };
  const tint = { delta: "#1e3a5f", theta: "#134e4a", alpha: "#3b2f0b", beta: "#3b1d2a", gamma: "#2e1064" };
  let parts = [svgEl(w, h)];
  parts.push('<rect width="' + w + '" height="' + h + '" fill="#07090c"/>');
  Object.keys(bands).forEach((name) => {
    const a = Math.max(xmin, bands[name][0]), z = Math.min(xmax, bands[name][1]);
    if (z <= a) return;
    parts.push('<rect x="' + x(a).toFixed(1) + '" y="' + t + '" width="'
      + (x(z) - x(a)).toFixed(1) + '" height="' + (h - t - b)
      + '" fill="' + tint[name] + '" opacity="0.45"/>');
  });
  parts.push(polyline(f, ap, l, t, w - r, h - b, xmin, xmax, ymin, ymax, "#6e7788"));
  parts.push(polyline(f, p, l, t, w - r, h - b, xmin, xmax, ymin, ymax, "#3b82f6"));
  const alpha = (spectrum || {}).alpha_peak;
  if (alpha) {
    parts.push('<line x1="' + x(alpha.frequency_hz).toFixed(1) + '" y1="' + t
      + '" x2="' + x(alpha.frequency_hz).toFixed(1) + '" y2="' + (h - b)
      + '" stroke="#fbbf24" stroke-dasharray="3 3"/>');
    parts.push('<text x="' + (x(alpha.frequency_hz) + 4).toFixed(1) + '" y="' + (t + 12)
      + '" fill="#fbbf24" font-size="10">' + num(alpha.frequency_hz, 1) + " Hz</text>");
  }
  parts.push('<text x="' + (w / 2) + '" y="' + (h - 8)
    + '" text-anchor="middle" fill="#6e7788" font-size="10">Hz</text>');
  parts.push('<text x="8" y="14" fill="#6e7788" font-size="10">dB</text>');
  parts.push("</svg>");
  host.innerHTML = parts.join("");
}

function drawStruct(host, test) {
  if (!host) return;
  const h = (test || {}).hypothesis || {};
  const pred = h.targets_hz || [];
  const found = h.found_hz || [];
  if (!pred.length) {
    host.innerHTML = '<span class="empty">no delay sweep yet</span>';
    return;
  }
  const w = 520, ht = 220, l = 40, r = 16, t = 16, b = 32;
  const xs = pred.concat(found), lo = Math.min.apply(null, xs), hi = Math.max.apply(null, xs);
  const pad = (hi - lo) * 0.12 || 1;
  const xmin = lo - pad, xmax = hi + pad;
  const x = (v) => l + (w - l - r) * ((v - xmin) / ((xmax - xmin) || 1));
  const y = (v) => t + (ht - t - b) * (1 - (v - xmin) / ((xmax - xmin) || 1));
  let parts = [svgEl(w, ht)];
  parts.push('<rect width="' + w + '" height="' + ht + '" fill="#07090c"/>');
  parts.push('<line x1="' + x(xmin).toFixed(1) + '" y1="' + y(xmin).toFixed(1)
    + '" x2="' + x(xmax).toFixed(1) + '" y2="' + y(xmax).toFixed(1)
    + '" stroke="#424c5c" stroke-dasharray="4 3"/>');
  pred.forEach((p, i) => {
    const f = found[i];
    if (f === undefined || f === null) return;
    parts.push('<circle cx="' + x(p).toFixed(1) + '" cy="' + y(f).toFixed(1)
      + '" r="5" fill="#3b82f6" stroke="#eef0f5" stroke-width="0.8"/>');
  });
  parts.push('<text x="' + (w / 2) + '" y="' + (ht - 8)
    + '" text-anchor="middle" fill="#6e7788" font-size="10">predicted Hz</text>');
  parts.push('<text x="12" y="14" fill="#6e7788" font-size="10">found Hz</text>');
  parts.push("</svg>");
  host.innerHTML = parts.join("");
}

function drawHead(host, geometry) {
  if (!host) return;
  const g = geometry || {};
  const radii = g.radii_m || {};
  const electrodes = g.electrodes || [];
  const sources = g.sources || [];
  const rScalp = radii.scalp || 0.1;
  if (!electrodes.length) {
    host.innerHTML = '<span class="empty">no declared montage</span>';
    return;
  }
  const w = 360, h = 360, cx = 180, cy = 186, R = 132;
  const px = (m) => cx + R * (m / rScalp);
  const py = (m) => cy - R * (m / rScalp);
  const ring = (rm, stroke, fill, op) =>
    '<circle cx="' + cx + '" cy="' + cy + '" r="' + (R * rm / rScalp).toFixed(1)
    + '" fill="' + fill + '" fill-opacity="' + op + '" stroke="' + stroke + '"/>';
  let parts = [svgEl(w, h)];
  parts.push('<rect width="' + w + '" height="' + h + '" fill="#07090c"/>');
  parts.push(ring(rScalp, "#9aa4b4", "#1a2430", "0.9"));
  parts.push(ring(radii.skull || 0.092, "#6e7788", "#151b24", "0.9"));
  parts.push(ring(radii.brain || 0.087, "#2a9d8f", "#102018", "0.85"));
  sources.forEach((p) => {
    if (!p || p.length < 2) return;
    parts.push('<circle cx="' + px(p[0]).toFixed(1) + '" cy="' + py(p[1]).toFixed(1)
      + '" r="1.6" fill="#2a9d8f" opacity="0.55"/>');
  });
  electrodes.forEach((el) => {
    const p = el.position_m || [0, 0, 0];
    parts.push('<circle cx="' + px(p[0]).toFixed(1) + '" cy="' + py(p[1]).toFixed(1)
      + '" r="4.5" fill="#3b82f6" stroke="#eef0f5" stroke-width="0.8"/>');
    parts.push('<text x="' + px(p[0]).toFixed(1) + '" y="' + (py(p[1]) - 8).toFixed(1)
      + '" text-anchor="middle" fill="#eef0f5" font-size="9" font-family="IBM Plex Mono,monospace">'
      + esc(el.name) + "</text>");
  });
  parts.push('<text x="' + cx + '" y="22" text-anchor="middle" fill="#6e7788" font-size="10">'
    + "analytic 3-sphere · not MRI</text>");
  parts.push("</svg>");
  host.innerHTML = parts.join("");
}

async function loadExamples() {
  const host = $("fieldStats");
  const data = await get("/api/modules/neuro/field-examples");
  if (fail(host, data)) return;
  examples = data.examples || {};
  const sel = $("fieldExample");
  sel.innerHTML = Object.keys(examples).map((name) =>
    "<option value='" + esc(name) + "'>" + esc(name) + "</option>").join("");
  applyExample(sel.value || "amari");
  host.innerHTML = '<span class="empty">ready — integrate to run the sheet</span>';
  $("fieldNotes").textContent = data.language || "";
}

async function runField() {
  const host = $("fieldStats");
  host.innerHTML = '<span class="empty">integrating…</span>';
  const data = await post("/api/modules/neuro/field", programFromForm());
  if (fail(host, data)) return;
  lastField = data;
  const names = Object.keys(data.frames || data.last_frames || {});
  const sel = $("fieldName");
  const keep = sel.value;
  sel.innerHTML = names.map((name) =>
    "<option value='" + esc(name) + "'>" + esc(name) + "</option>").join("");
  if (keep && names.indexOf(keep) >= 0) sel.value = keep;
  paintField(data, sel.value || names[0]);
}

function paintField(data, name) {
  const host = $("fieldStats");
  const last = data.last_frames || {};
  const first = name || Object.keys(data.frames || last)[0];
  host.innerHTML = [
    stat("stable", data.stable
      ? '<span class="pass">yes</span>' : '<span class="fail">no</span>'),
    stat("dt (s)", num(data.dt, 5)),
    stat("recommended dt", num(data.recommended_dt_s, 5)),
    stat("grid", data.grid),
    stat("display grid", data.display_grid),
    stat("frames", (data.frame_times_s || []).length),
    stat("geometry", esc(data.geometry || "")),
    stat("physical validation", data.physical_validation
      ? '<span class="fail">true</span>' : '<span class="pass">false</span>'),
  ].join("");
  $("fieldNotes").textContent = (data.notes || []).join(" · ");
  const audit = data.audit || {};
  $("fieldIndep").innerHTML = audit.independent_of_spectra
    ? "Independent of spectra: no input was fitted to spectral data."
    : '<span class="fail">NOT independent of spectra — an input was fitted '
      + "to spectral data, so a spectrum from this run is a restatement.</span>";
  const stack = (data.frames || {})[first] || [];
  const shown = stack.length ? stack[stack.length - 1] : last[first];
  drawField($("fieldMap"), shown);
  drawMeanTrace($("fieldTrace"), data.frame_times_s, (data.frame_means || data.means || {})[first], first);
  const kernels = data.kernel_images || {};
  const kName = Object.keys(kernels)[0];
  if (kName) {
    drawField($("kernelMap"), kernels[kName]);
    $("kernelCaption").textContent = "kernel " + kName + " · declared, not inferred anatomy";
  } else {
    $("kernelCaption").textContent = "no spatial kernel in this program";
  }
  const slider = $("fieldTime");
  slider.max = Math.max(0, stack.length - 1);
  slider.value = String(Math.max(0, stack.length - 1));
  if (fieldViewer && !fieldViewer.missing) {
    fieldViewer.stop();
    fieldViewer.setData(data.display, stack, data.frame_times_s || []);
    fieldViewer.setFrame(stack.length ? stack.length - 1 : 0);
    fieldViewer.onframe = function (i) {
      const frame = stack[i];
      if (frame) drawField($("fieldMap"), frame);
      slider.value = String(i);
    };
    if (stack.length > 1) fieldViewer.play();
  }
  $("btnFieldPlay").textContent = (fieldViewer && fieldViewer.playing()) ? "Pause" : "Play";
  updateFieldCaption();
}

async function loadSpectrum() {
  const host = $("specStats");
  host.innerHTML = '<span class="empty">simulating…</span>';
  const params = new URLSearchParams({
    duration: $("specDuration").value,
    rate: $("specRate").value,
    seed: $("specSeed").value,
  });
  const data = await get("/api/modules/neuro/spectrum?" + params.toString());
  if (fail(host, data)) return;
  const s = data.spectrum || {};
  const alpha = s.alpha_peak;
  host.innerHTML = [
    stat("alpha peak", alpha ? num(alpha.frequency_hz, 2) + " Hz"
      : '<span class="fail">none</span>'),
    stat("prominence", alpha ? num(alpha.prominence_db, 1) + " dB" : "\\u2014"),
    stat("aperiodic exponent", num(s.aperiodic_exponent, 3)),
    stat("peaks", s.n_peaks),
    stat("stable", data.stable
      ? '<span class="pass">yes</span>' : '<span class="fail">no</span>'),
    stat("drive (1/s)", num((data.drive || {}).value, 3)),
  ].join("");

  const power = s.relative_band_power || {};
  $("specBands").innerHTML = '<div class="bars">' + BANDS
    .map((b) => '<div class="bar-row"><span>' + esc(b) + '</span>'
      + '<span class="bar" style="width:' + (100 * (power[b] || 0)) + '%"></span>'
      + '<span class="mono">' + num(power[b], 3) + "</span></div>").join("")
    + "</div>";

  const eeg = data.eeg || {};
  $("specFeatures").innerHTML =
    "<table style='margin-top:.6rem'><tr><th>feature</th><th>value</th>"
    + "<th>published range</th><th>unit</th><th>inside</th></tr>"
    + (eeg.comparisons || []).map((row) =>
      "<tr><td class='mono'>" + esc(row.feature) + "</td>"
      + "<td class='num'>" + num(row.value, 3) + "</td>"
      + "<td class='num'>" + num((row.range || [])[0], 2) + " \\u2013 "
      + num((row.range || [])[1], 2) + "</td>"
      + "<td class='mutetext'>" + esc(row.unit) + "</td>"
      + "<td>" + pill(row.inside, "inside", "outside") + "</td></tr>").join("")
    + "</table><p style='margin:.5rem 0 0'><strong>" + esc(eeg.verdict || "")
    + "</strong></p>";

  $("specIndep").innerHTML = eeg.independent_of_spectra
    ? "Independent of spectra: no input was fitted to spectral data, so this "
      + "counts as a prediction rather than a restatement."
    : '<span class="fail">NOT independent of spectra \\u2014 an input was '
      + "fitted to spectral data, so this cannot be evidence that the model "
      + "predicts spectra.</span>";
  drawLoop($("loopViz"), data.mass || {});
  drawPsd($("specPlot"), data.psd || {}, s);
}

async function loadStructural() {
  const host = $("structStats");
  host.innerHTML = '<span class="empty">running seven delays plus nulls…</span>';
  const data = await get("/api/modules/neuro/structural?duration="
    + encodeURIComponent($("structDuration").value));
  if (fail(host, data)) return;
  const t = data.test || {};
  const h = t.hypothesis || {}, n = t.null || {};
  host.innerHTML = [
    stat("supported", t.supported
      ? '<span class="pass">yes</span>' : '<span class="fail">no</span>'),
    stat("hypothesis error", num(100 * h.mean_relative_error, 1) + "%"),
    stat("null error", num(100 * n.mean_relative_error, 1) + "%"),
    stat("ratio", num(t.ratio, 2) + " / " + num(t.required_ratio, 2) + " required"),
    stat("peaks per spectrum", num(h.peaks_per_spectrum, 1)),
    stat("slope", num(h.slope, 3)),
  ].join("");
  $("structVerdict").textContent = t.verdict || "";
  drawStruct($("structPlot"), t);
  $("structTable").innerHTML =
    "<tr><th>loop delay (s)</th><th>predicted (Hz)</th><th>found (Hz)</th>"
    + "<th>null target (Hz)</th><th>null found (Hz)</th></tr>"
    + (h.targets_hz || []).map((target, i) =>
      "<tr><td class='num'>" + num(1 / target, 4) + "</td>"
      + "<td class='num'>" + num(target, 2) + "</td>"
      + "<td class='num'>" + num((h.found_hz || [])[i], 2) + "</td>"
      + "<td class='num mutetext'>" + num((n.targets_hz || [])[i], 2) + "</td>"
      + "<td class='num mutetext'>" + num((n.found_hz || [])[i], 2)
      + "</td></tr>").join("");
}

async function loadLocalization() {
  const host = $("locStats");
  host.innerHTML = '<span class="empty">running fixtures…</span>';
  const data = await get("/api/modules/neuro/localization");
  if (fail(host, data)) return;
  host.innerHTML = [
    stat("fixtures", data.n_fixtures),
    stat("field beats LORETA", data.field_beats_loreta
      ? '<span class="pass">yes</span>' : '<span class="fail">no</span>'),
    stat("LORETA error", num(1000 * data.mean_loreta_error_m, 1) + " mm"),
    stat("field error", num(1000 * data.mean_field_error_m, 1) + " mm"),
    stat("LORETA dispersion", num(1000 * data.mean_loreta_dispersion_m, 1) + " mm"),
    stat("field dispersion", num(1000 * data.mean_field_dispersion_m, 1) + " mm"),
  ].join("");
  $("locTable").innerHTML =
    "<tr><th>#</th><th>method</th><th>error (mm)</th><th>dispersion (mm)</th>"
    + "<th>oracle (mm)</th><th>independent</th></tr>"
    + (data.comparisons || []).map((c, i) => {
      const row = (label, m) =>
        "<tr><td class='num'>" + (i + 1) + "</td><td class='mono'>" + esc(label)
        + "</td><td class='num'>" + num(1000 * m.localization_error_m, 1) + "</td>"
        + "<td class='num'>" + num(1000 * m.spatial_dispersion_m, 1) + "</td>"
        + "<td class='num mutetext'>" + num(1000 * c.oracle_error_m, 1) + "</td>"
        + "<td>" + (c.independent_of_localization_target === false
          ? "<span class='fail'>circular</span>"
          : "<span class='pass'>yes</span>") + "</td></tr>";
      return row("loreta", c.loreta) + row("field_informed", c.field_informed);
    }).join("");
}

async function loadAgentEquations() {
  const host = $("agentEq");
  const data = await get("/api/modules/neuro/agent-equations");
  if (fail(host, data)) return;
  host.innerHTML = "<table><tr><th>#</th><th>name</th><th>equation</th><th>role</th></tr>"
    + (data.constitutive_equations || []).map((row) =>
      "<tr><td class='num'>" + esc(row.id) + "</td>"
      + "<td class='mono'>" + esc(row.name) + "</td>"
      + "<td class='mono'>" + esc(row.equation) + "</td>"
      + "<td class='mutetext'>" + esc(row.role) + "</td></tr>").join("")
    + "</table>";
}

async function runAgent() {
  const host = $("agentStats");
  host.innerHTML = '<span class="empty">integrating…</span>';
  const data = await post("/api/modules/neuro/agent", { example: "agent" });
  if (fail(host, data)) return;
  const frames = data.last_frames || {};
  host.innerHTML = [
    stat("stable", data.stable
      ? '<span class="pass">yes</span>' : '<span class="fail">no</span>'),
    stat("motifs before", (data.motifs_before || {}).n_motifs),
    stat("motifs after", (data.motifs_after || {}).n_motifs),
    stat("confinement", num(data.confinement_ratio, 2)),
    stat("illegal merge", (data.illegal_merge_fixture || {}).ok
      ? '<span class="fail">allowed</span>' : '<span class="pass">refused</span>'),
    stat("physical validation", data.physical_validation
      ? '<span class="fail">true</span>' : '<span class="pass">false</span>'),
  ].join("");
  $("agentNotes").textContent = (data.notes || []).join(" · ");
  drawField($("agentV"), frames.V);
  drawField($("agentD"), frames.D, data.motif_labels);
  if (agentViewer && !agentViewer.missing && data.display && (data.frames || {}).V) {
    agentViewer.setData(data.display, data.frames.V, data.frame_times_s || []);
    agentViewer.setFrame(((data.frames.V) || []).length - 1);
    agentViewer.play();
  }
  const log = data.rewrite_log || [];
  $("agentLog").innerHTML =
    "<tr><th>kind</th><th>from</th><th>to</th><th>note</th></tr>"
    + (log.length ? log.map((ev) =>
      "<tr><td class='mono'>" + esc(ev.kind) + "</td>"
      + "<td class='num'>" + esc(JSON.stringify(ev.from)) + "</td>"
      + "<td class='num'>" + esc(JSON.stringify(ev.to)) + "</td>"
      + "<td class='mutetext'>" + esc(ev.note || "") + "</td></tr>").join("")
      : "<tr><td class='mutetext' colspan='4'>no split/merge this run</td></tr>");
}

async function loadForward() {
  const host = $("fwdStats");
  const data = await get("/api/modules/neuro/forward");
  if (fail(host, data)) return;
  host.innerHTML = [
    stat("adapter", '<span class="v small mono">' + esc(data.adapter) + "</span>"),
    stat("wired", data.available
      ? '<span class="pass">yes</span>' : '<span class="warnc">no</span>'),
  ].join("");
  $("fwdBody").innerHTML =
    "<p class='dimtext' style='font-size:.76rem;margin:.5rem 0'>"
    + esc(data.reason) + "</p>"
    + "<p class='mutetext' style='font-size:.72rem'>refuses to supply: "
    + esc((data.provides || []).join(", ")) + "</p>"
    + "<table style='margin-top:.6rem'><tr><th>parameter</th><th>value</th>"
    + "<th>unit</th><th>evidence</th><th>species</th></tr>"
    + (data.parameters || []).map((p) =>
      "<tr><td class='mono'>" + esc(p.name) + "</td>"
      + "<td class='num'>" + num(p.value, 4) + "</td>"
      + "<td class='mutetext'>" + esc(p.unit) + "</td>"
      + "<td>" + esc((p.evidence || "").toLowerCase().replace(/_/g, " ")) + "</td>"
      + "<td class='mutetext'>" + esc(p.species || "") + "</td></tr>").join("")
    + "</table>";
  drawHead($("headViz"), data.analytic_geometry || {});
  if (headViewer && !headViewer.missing) headViewer.setData(data.display);
}

$("btnSpectrum").addEventListener("click", loadSpectrum);
$("btnStructural").addEventListener("click", loadStructural);
$("btnLocalize").addEventListener("click", loadLocalization);
$("btnField").addEventListener("click", runField);
$("fieldExample").addEventListener("change", () => applyExample($("fieldExample").value));
$("btnAgent").addEventListener("click", runAgent);
$("btnBrain").addEventListener("click", loadBrain);
$("btnProject").addEventListener("click", () => projectSemantics(false));
$("btnNoMap").addEventListener("click", () => projectSemantics(true));
$("btnIngestEeg").addEventListener("click", ingestToyEeg);
$("btnWholeBrain").addEventListener("click", runWholeBrain);
$("btnLadder").addEventListener("click", runLadder);
$("btnFbfm").addEventListener("click", runFbfm);

async function loadLadderSchema() {
  const data = await get("/api/modules/neuro/field-ladder");
  if (!data || !data.ok) return;
  $("ladderPaper").textContent = [
    data.paper_question ? "First paper: " + data.paper_question : "",
    data.program_arc ? "Arc: " + data.program_arc : "",
    data.dividing_line
      ? "1–8: " + data.dividing_line.predictive_1_8
        + "  9–16: " + data.dividing_line.cognition_9_16
      : "",
  ].filter(Boolean).join(" ");
  const rows = data.stages || [];
  $("ladderTable").innerHTML =
    "<tr><th>#</th><th>stage</th><th>question</th><th>missing</th></tr>"
    + rows.map((s) =>
      "<tr><td class='mono'>" + esc(s.id) + "</td>"
      + "<td class='mono'>" + esc(s.label || s.name) + "</td>"
      + "<td>" + esc(s.question) + "</td>"
      + "<td class='mutetext'>" + esc((s.missing || []).slice(0, 3).join(", ") || "—")
      + "</td></tr>").join("");
}

function renderLadderResult(host, data) {
  const stages = data.stages || (data.stage != null ? [data] : []);
  host.innerHTML = [
    stat("run", data.through != null
      ? "through " + esc(data.through)
      : (data.refused ? "refused" : "stage " + esc(data.stage))),
    stat("result", data.refused
      ? '<span class="fail">refused</span>'
      : (data.passed
        ? '<span class="pass">passed</span>' : '<span class="fail">blocked</span>')),
    stat("paper stage", esc(data.paper_stage || 3)),
    stat("physical validation", data.physical_validation
      ? '<span class="fail">true</span>' : '<span class="pass">false</span>'),
  ].join("");
  $("ladderNotes").textContent = (data.notes || []).join(" · ") || (data.detail || "");
  const rows = data.refused
    ? [{ stage: "—", name: data.code || "complete_brain_model", refused: true, detail: data.detail }]
    : stages;
  $("ladderTable").innerHTML =
    "<tr><th>#</th><th>stage</th><th>passed</th><th>detail</th></tr>"
    + rows.map((s) =>
      "<tr><td class='mono'>" + esc(s.stage) + "</td>"
      + "<td class='mono'>" + esc(s.name || "") + "</td>"
      + "<td>" + (s.refused ? pill(false, "", "refused") : pill(s.passed)) + "</td>"
      + "<td class='mutetext'>" + esc(s.detail || s.question || "") + "</td></tr>"
    ).join("");
}

async function runLadder() {
  const host = $("ladderStats");
  host.innerHTML = '<span class="empty">running ladder…</span>';
  const mode = $("ladderMode").value;
  const params = new URLSearchParams({ seed: $("ladderSeed").value, n: "8" });
  if (mode === "through-3") params.set("through", "3");
  else if (mode === "through-8") params.set("through", "8");
  else if (mode === "through-16") params.set("through", "16");
  else if (mode === "complete") { /* omit stage and through → refuse */ }
  else params.set("stage", mode);
  const data = await get("/api/modules/neuro/field-ladder-run?" + params.toString());
  if (fail(host, data)) return;
  renderLadderResult(host, data);
}

async function loadFbfmSchema() {
  const data = await get("/api/modules/neuro/fbfm");
  if (!data || !data.ok) return;
  $("fbfmPaper").textContent = [
    data.working_name ? data.working_name + " (" + (data.abbrev || "MBFM") + ")" : "",
    data.literature_term ? "BFM: " + data.literature_term : "",
    (data.experiments || []).length
      ? (data.experiments.length + " experiments implemented (0–6).")
      : "",
  ].filter(Boolean).join("  ");
}

function renderFbfm(host, data) {
  const eq = (data.equations && data.equations.u && data.equations.u.latex) || "";
  const eqw = (data.equations && data.equations.W && data.equations.W.latex) || "";
  host.innerHTML = [
    stat("run", esc(data.experiment || "experiment")),
    stat("result", data.passed
      ? '<span class="pass">passed</span>' : '<span class="fail">blocked</span>'),
    stat("status", esc((data.manifest && data.manifest.status
      && data.manifest.status.scientific_status) || "")),
    stat("physical validation", data.physical_validation
      ? '<span class="fail">true</span>' : '<span class="pass">false</span>'),
  ].join("");
  $("fbfmNotes").textContent = [eq, eqw].filter(Boolean).join("  ·  ");
  const rows = data.criteria || [];
  $("fbfmTable").innerHTML =
    "<tr><th>criterion</th><th>passed</th><th>detail</th></tr>"
    + rows.map((c) =>
      "<tr><td class='mono'>" + esc(c.name) + "</td>"
      + "<td>" + pill(c.passed) + "</td>"
      + "<td class='mutetext'>" + esc(c.detail || "") + "</td></tr>"
    ).join("");
}

async function runFbfm() {
  const host = $("fbfmStats");
  const exp = $("fbfmExp").value;
  host.innerHTML = '<span class="empty">running experiment ' + exp + '…</span>';
  const params = new URLSearchParams({
    seed: $("fbfmSeed").value,
    n: "8",
    experiment: exp,
  });
  const data = await get("/api/modules/neuro/fbfm-run?" + params.toString());
  if (fail(host, data)) return;
  renderFbfm(host, data);
}

async function runWholeBrain() {
  const host = $("wbStats");
  host.innerHTML = '<span class="empty">simulating whole-brain plant + EEG/ECoG/BOLD…</span>';
  const params = new URLSearchParams({
    geometry: $("wbGeometry").value,
    duration: $("wbDuration").value,
    seed: $("wbSeed").value,
  });
  const data = await get("/api/modules/neuro/multimodal-episode?" + params.toString());
  if (fail(host, data)) return;
  const plant = data.plant || {};
  const fm = data.foundation_model || {};
  host.innerHTML = [
    stat("geometry", esc(plant.geometry || "")),
    stat("regions", plant.n_regions),
    stat("episode", data.passed
      ? '<span class="pass">judges passed</span>' : '<span class="fail">blocked</span>'),
    stat("foundation model", fm.available
      ? '<span class="fail">claimed</span>' : '<span class="pass">missing</span>'),
    stat("physical validation", data.physical_validation
      ? '<span class="fail">true</span>' : '<span class="pass">false</span>'),
  ].join("");
  $("wbNotes").textContent = (data.notes || []).join(" · ");
  $("wbJudgeTable").innerHTML =
    "<tr><th>judge</th><th>passed</th><th>detail</th></tr>"
    + (data.judges || []).map((j) =>
      "<tr><td class='mono'>" + esc(j.name) + "</td>"
      + "<td>" + pill(j.passed) + "</td>"
      + "<td class='mutetext'>" + esc(j.detail || "") + "</td></tr>").join("");
}


async function loadDataKinds() {
  const data = await get("/api/modules/neuro/data-kinds");
  if (fail($("brainStats"), data)) return;
  $("brainKindTable").innerHTML =
    "<tr><th>kind</th><th>shape</th><th>wired</th><th>missing native</th></tr>"
    + Object.keys(data.kinds || {}).map((name) => {
      const row = data.kinds[name];
      return "<tr><td class='mono'>" + esc(name) + "</td>"
        + "<td class='mutetext'>" + esc(row.shape || "") + "</td>"
        + "<td class='mutetext'>" + esc((row.native_formats_wired || []).join(", ")) + "</td>"
        + "<td class='mutetext'>" + esc((row.native_formats_missing || []).join(", ") || "\\u2014")
        + "</td></tr>";
    }).join("");
}

async function loadBrain() {
  const host = $("brainStats");
  host.innerHTML = '<span class="empty">compiling&#x2026;</span>';
  const data = await get("/api/modules/neuro/example-brain");
  if (fail(host, data)) return;
  const model = data.model || {};
  const proj = data.projection || {};
  const semantics = (proj.semantics || model.semantics || {});
  host.innerHTML = [
    stat("regions", model.n_regions),
    stat("recordings", model.n_recordings),
    stat("plant", esc((model.plant || {}).kind || "none")),
    stat("projection", proj.ok
      ? '<span class="pass">ok</span>' : '<span class="fail">blocked</span>'),
    stat("thought decoding", data.not_thought_decoding
      ? '<span class="pass">refused</span>' : '<span class="fail">claimed</span>'),
    stat("physical validation", data.physical_validation
      ? '<span class="fail">true</span>' : '<span class="pass">false</span>'),
  ].join("");
  $("brainNotes").textContent = (model.notes || []).join(" \\u00b7 ");
  renderConcepts(semantics);
  drawAtlas($("atlasViz"), model, semantics);
  drawConcepts($("conceptViz"), semantics);
}

function renderConcepts(semantics) {
  const nodes = semantics.nodes || [];
  const act = semantics.activation || {};
  $("brainConceptTable").innerHTML =
    "<tr><th>concept</th><th>kind</th><th>truth</th><th>activation</th></tr>"
    + (nodes.length ? nodes.map((n) =>
      "<tr><td class='mono'>" + esc(n.label || n.id) + "</td>"
      + "<td class='mutetext'>" + esc(n.kind) + "</td>"
      + "<td class='mutetext'>" + esc(n.truth) + "</td>"
      + "<td class='num'>" + num(act[n.id], 3) + "</td></tr>").join("")
      : "<tr><td class='mutetext' colspan='4'>no concepts</td></tr>");
}

async function projectSemantics(noMap) {
  const host = $("brainStats");
  host.innerHTML = '<span class="empty">projecting&#x2026;</span>';
  const data = await post("/api/modules/neuro/project-semantics", {
    example: true,
    no_map: !!noMap,
  });
  if (!data || data.ok === false) {
    host.innerHTML = '<div class="err">' + esc(data && (data.detail || data.error) || "blocked")
      + (data && data.code ? " <span class='mono'>(" + esc(data.code) + ")</span>" : "")
      + "</div>";
    $("brainNotes").textContent = (data && data.recovery)
      || "region-concept map is declared, never inferred";
    $("brainConceptTable").innerHTML = "";
    drawConcepts($("conceptViz"), {});
    return;
  }
  host.innerHTML = [
    stat("projection", '<span class="pass">ok</span>'),
    stat("mean |residual|", num((data.comparison || {}).mean_abs_residual, 3)),
    stat("thought decoding", data.not_thought_decoding
      ? '<span class="pass">refused</span>' : '<span class="fail">claimed</span>'),
  ].join("");
  $("brainNotes").textContent = "linear readout through a declared map \\u2014 not decoded thought";
  renderConcepts(data.semantics || {});
  drawConcepts($("conceptViz"), data.semantics || {});
}

async function ingestToyEeg() {
  const host = $("brainStats");
  host.innerHTML = '<span class="empty">ingesting&#x2026;</span>';
  const data = await post("/api/modules/neuro/ingest", { fixture: "eeg" });
  if (fail(host, data)) return;
  host.innerHTML = [
    stat("kind", esc(data.kind)),
    stat("channels", (data.channels || []).length),
    stat("samples", data.n_samples),
    stat("digest", '<span class="v small mono">'
      + esc((data.digest || "").slice(0, 16)) + "</span>"),
    stat("thought decoding", data.not_thought_decoding
      ? '<span class="pass">refused</span>' : '<span class="fail">claimed</span>'),
  ].join("");
  $("brainNotes").textContent = (data.notes || []).join(" \\u00b7 ");
  drawEeg($("eegViz"), data);
}

const fieldViewer = createFieldViewer($("fieldView"));
const agentViewer = createFieldViewer($("agentView"));
const headViewer = createHeadViewer($("headView"));

function updateFieldCaption() {
  const on = document.querySelector("#fieldModeSeg button.on");
  const mode = on ? on.getAttribute("data-mode") : "torus";
  const cap = $("fieldViewCaption");
  if (cap) cap.textContent = MODE_CAPTION[mode] || MODE_CAPTION.torus;
}
document.querySelectorAll("#fieldModeSeg button").forEach((btn) => {
  btn.addEventListener("click", () => {
    document.querySelectorAll("#fieldModeSeg button").forEach((b) => b.classList.remove("on"));
    btn.classList.add("on");
    if (fieldViewer && !fieldViewer.missing) fieldViewer.setMode(btn.getAttribute("data-mode"));
    updateFieldCaption();
  });
});
$("btnFieldPlay").addEventListener("click", () => {
  if (!fieldViewer || fieldViewer.missing) return;
  if (fieldViewer.playing()) {
    fieldViewer.stop();
    $("btnFieldPlay").textContent = "Play";
  } else {
    fieldViewer.play();
    $("btnFieldPlay").textContent = "Pause";
  }
});
$("fieldTime").addEventListener("input", () => {
  if (!fieldViewer || fieldViewer.missing) return;
  fieldViewer.stop();
  $("btnFieldPlay").textContent = "Play";
  fieldViewer.setFrame(Number($("fieldTime").value));
  if (fieldViewer.onframe) fieldViewer.onframe(Number($("fieldTime").value));
});
$("fieldHeight").addEventListener("input", () => {
  if (fieldViewer && !fieldViewer.missing) {
    fieldViewer.setScale(Number($("fieldHeight").value) / 100);
  }
});
$("fieldWire").addEventListener("change", () => {
  if (fieldViewer && !fieldViewer.missing) fieldViewer.setWire($("fieldWire").checked);
});
$("fieldName").addEventListener("change", () => {
  if (lastField) paintField(lastField, $("fieldName").value);
});

get("/api/modules").then((data) => {
  const row = ((data && data.modules) || []).find((m) => m.id === "neuro");
  $("version").textContent = row && row.available ? "v" + row.version : "unavailable";
});
loadDataKinds().then(loadBrain);
loadExamples().then(runField);
loadAgentEquations();
loadForward();
loadLadderSchema();
loadFbfmSchema();
"""


def neuro_page() -> bytes:
    return _page(
        "Franklin Neuro",
        "Type a neural-field equation, run the 3D ladder, run the "
        "Multiscale Brain Foundation Model (Experiment 0), or run the atlas "
        "plant and observe EEG, ECoG, and BOLD. Every stage is a result; "
        "there is no complete brain. Stage 16 maps a desired ΔW to an "
        "experience trajectory, not encoding. Semantic space remains "
        "a declared world model — not thought decoding.",
        _NEURO_BODY,
        _NEURO_JS,
    ).encode()


def nano_page() -> bytes:
    return _page(
        "Franklin Nano",
        "Not a nanoscale simulator — a system that decides what to compute. "
        "It selects the cheapest level of physics that can answer a question to "
        "the tolerance asked, and reports a level whose engine is absent as "
        "missing rather than substituting a cheaper one.",
        _NANO_BODY,
        _NANO_JS,
    ).encode()


_DISCOVER_BODY = """
<section>
  <h2>Model Discovery Engine</h2>
    <p class="note">Data in → ranked executable equations out. Searches model
    <em>structure</em> (SINDy library, evolutionary masks, beam, Weak-SINDy),
    not only coefficients of a fixed network. v0.1 recovers synthetic Euler
    ODE/PDE plants. v0.2 adds Weak-SINDy integration by parts and a
    <em>failure ladder</em> (smear, delay, nonlocal, hidden, missing drive).
    Latent-field discovery
    <span class="mono">{y,I}→û→F̂</span> is named, not implemented.
    Neural fields are one family; they are not assumed.
    Estimated; <span class="mono">physical_validation</span> stays false.
    Not the claim “first to learn brain equations.”</p>
  <p class="mutetext" style="font-size:.78rem" id="discPaper"></p>
  <div class="controls">
    <label class="field">benchmark
      <select id="discBench">
        <option value="oscillator">oscillator</option>
        <option value="van_der_pol">Van der Pol</option>
        <option value="lotka_volterra">Lotka–Volterra</option>
        <option value="diffusion">diffusion</option>
        <option value="burgers">Burgers</option>
        <option value="fisher_kpp">Fisher–KPP</option>
        <option value="a1_driven">A1-like driven field</option>
        <option value="all">v0.1 gate (all)</option>
        <option value="failure-ladder">failure ladder</option>
        <option value="latent-gap">latent-field gap</option>
      </select></label>
    <label class="field">backend
      <select id="discBackend">
        <option value="sparse_library">sparse library (SINDy)</option>
        <option value="weak_sindy">Weak-SINDy</option>
        <option value="symbolic_regression">symbolic regression</option>
        <option value="evolutionary">evolutionary</option>
        <option value="beam">beam</option>
        <option value="bayesian">Bayesian ensemble</option>
      </select></label>
    <label class="field">seed
      <input id="discSeed" type="number" step="1" value="0"></label>
    <button class="primary" id="btnDiscover">Run</button>
  </div>
  <div id="discStats" class="stats"><span class="empty">not run</span></div>
  <p class="mutetext" style="font-size:.74rem" id="discNotes"></p>
  <div class="scroll"><table id="discTable"></table></div>
</section>
"""

_DISCOVER_JS = """
const stat = (k, v) => '<div class="stat"><div class="k">' + esc(k)
  + '</div><div class="v">' + v + "</div></div>";

async function loadDiscoverSchema() {
  const data = await get("/api/discover/schema");
  if (!data || !data.ok) return;
  $("discPaper").textContent = [
    data.working_name || "",
    data.primary_loop || "",
    (data.search_backends || []).length
      ? (data.search_backends.length + " search backends")
      : "",
  ].filter(Boolean).join("  ·  ");
}

function renderDiscover(host, data) {
  const best = data.best || {};
  const eqs = (best.equations || []).map((eq) => eq.latex || "").filter(Boolean);
  if (data.rungs) {
    host.innerHTML = [
      stat("ladder", data.passed
        ? '<span class="pass">honest</span>' : '<span class="fail">unexpected</span>'),
      stat("rungs", String(data.n_rungs || (data.rungs || []).length)),
      stat("research gap", data.research_gap_open
        ? '<span class="fail">open</span>' : '<span class="pass">closed</span>'),
      stat("physical validation", data.physical_validation
        ? '<span class="fail">true</span>' : '<span class="pass">false</span>'),
    ].join("");
    $("discNotes").textContent = (data.notes || []).join(" · ");
    $("discTable").innerHTML =
      "<tr><th>rung</th><th>outcome</th><th>expect</th><th>needs</th></tr>"
      + (data.rungs || []).map((row) =>
        "<tr><td class='mono'>" + esc(row.id) + "</td>"
        + "<td class='mono'>" + esc(row.outcome || "") + "</td>"
        + "<td class='mono'>" + esc(String(row.expect)) + "</td>"
        + "<td>" + esc(row.needs || row.lesson || "") + "</td></tr>"
      ).join("");
    return;
  }
  if (data.target && data.missing) {
    host.innerHTML = [
      stat("target", esc(data.target)),
      stat("invention", data.invention_implemented
        ? '<span class="fail">claimed</span>' : '<span class="pass">not implemented</span>'),
      stat("research gap", data.research_gap_open
        ? '<span class="fail">open</span>' : '<span class="pass">closed</span>'),
      stat("physical validation", data.physical_validation
        ? '<span class="fail">true</span>' : '<span class="pass">false</span>'),
    ].join("");
    $("discNotes").textContent = (data.notes || []).join(" · ");
    $("discTable").innerHTML =
      "<tr><th>missing</th></tr>"
      + (data.missing || []).map((row) =>
        "<tr><td>" + esc(row) + "</td></tr>"
      ).join("");
    return;
  }
  if (data.benchmarks) {
    host.innerHTML = [
      stat("gate", data.passed
        ? '<span class="pass">passed</span>' : '<span class="fail">blocked</span>'),
      stat("backend", esc(data.backend || "")),
      stat("physical validation", data.physical_validation
        ? '<span class="fail">true</span>' : '<span class="pass">false</span>'),
    ].join("");
    $("discNotes").textContent = (data.notes || []).join(" · ");
    $("discTable").innerHTML =
      "<tr><th>system</th><th>passed</th><th>status</th><th>RMSE</th></tr>"
      + (data.benchmarks || []).map((row) =>
        "<tr><td class='mono'>" + esc(row.name) + "</td>"
        + "<td>" + pill(row.passed) + "</td>"
        + "<td class='mono'>" + esc(row.status || "") + "</td>"
        + "<td class='num'>" + num(row.future_rmse, 4) + "</td></tr>"
      ).join("");
    return;
  }
  host.innerHTML = [
    stat("benchmark", esc(data.benchmark || "dataset")),
    stat("result", data.passed
      ? '<span class="pass">passed</span>' : '<span class="fail">blocked</span>'),
    stat("status", esc(best.status || "")),
    stat("future RMSE", num((best.metrics || {}).future_rmse, 4)),
    stat("physical validation", data.physical_validation
      ? '<span class="fail">true</span>' : '<span class="pass">false</span>'),
  ].join("");
  $("discNotes").textContent = eqs.join("  ·  ") || (data.notes || []).join(" · ");
  const rows = [];
  (best.equations || []).forEach((eq) => {
    (eq.rhs || []).forEach((t) => {
      rows.push({ state: eq.state, term: t.term, coef: t.coefficient });
    });
  });
  $("discTable").innerHTML =
    "<tr><th>state</th><th>term</th><th>coefficient</th></tr>"
    + rows.map((r) =>
      "<tr><td class='mono'>" + esc(r.state) + "</td>"
      + "<td class='mono'>" + esc(r.term) + "</td>"
      + "<td class='num'>" + num(r.coef, 4) + "</td></tr>"
    ).join("");
}

async function runDiscover() {
  const host = $("discStats");
  const bench = $("discBench").value;
  host.innerHTML = '<span class="empty">discovering ' + esc(bench) + "…</span>';
  const params = new URLSearchParams({
    benchmark: bench,
    backend: $("discBackend").value,
    seed: $("discSeed").value,
  });
  const data = await get("/api/discover?" + params.toString());
  if (fail(host, data)) return;
  renderDiscover(host, data);
}

$("btnDiscover").addEventListener("click", runDiscover);
loadDiscoverSchema();
"""


def discover_page() -> bytes:
    return _page(
        "Model Discovery",
        "Observations → ranked executable equations. Structure search, "
        "sparse fit, held-out rollout, hashed artifacts. Synthetic recovery "
        "is not mechanistic identification, and physical_validation stays false.",
        _DISCOVER_BODY,
        _DISCOVER_JS,
    ).encode()


_INTERFACE_BODY = """
<section>
  <h2>Candidate couplings</h2>
  <p class="note">Start from the transducer search problem, not a device.
    v0.2 physics: EEG, ultrasound, acousto-electric, OPM, Pockels, Faraday.
    <span class="mono">physical_validation</span> stays false. Not a medical
    device, not thought decoding.</p>
  <div class="scroll" id="catTable"></div>
</section>
<section>
  <h2>Acousto-electric</h2>
  <p class="note">Focused ultrasound locally changes conductivity.
    <strong>neural_passive</strong> is the BCI hypothesis.
    <strong>injected_current</strong> is AET, not a neural decoder.</p>
  <div class="controls">
    <label class="field">mode
      <select id="aeMode">
        <option value="neural_passive">neural_passive</option>
        <option value="injected_current">injected_current</option>
      </select>
    </label>
    <label class="field">frequency (Hz)
      <input id="aeFreq" type="number" value="500000">
    </label>
    <label class="field">aperture (m)
      <input id="aeAperture" type="number" step="0.01" value="0.05">
    </label>
    <label class="field">focal depth (m)
      <input id="aeDepth" type="number" step="0.01" value="0.03">
    </label>
    <label class="field">P water (Pa)
      <input id="aeP" type="number" value="1000000">
    </label>
    <label class="field">duty cycle
      <input id="aeDuty" type="number" step="0.01" value="0.01">
    </label>
    <button class="primary" id="btnAnalyze">Analyze AE</button>
    <button id="btnSearch">Search AE</button>
  </div>
  <div class="stats" id="aeStats"></div>
  <p class="note" id="aeNotes"></p>
</section>
<section>
  <h2>Optoelectronics — scalp transduction</h2>
  <p class="note">Not laser → skull → neuron. Neural E/B at the scalp
    becomes an optical property, then a photodetector. OPM is the
    existence proof (light stays in the vapor cell). Pockels and Faraday
    ask whether another scheme can do better, including a dense passive
    optical array. Baseband thermal discards bulk EO; reported Pockels SNR
    is RF-bias lock-in.</p>
  <div class="controls">
    <label class="field">effect
      <select id="oeEffect">
        <option value="opm">opm</option>
        <option value="pockels">pockels</option>
        <option value="faraday">faraday</option>
        <option value="photoacoustic">photoacoustic</option>
        <option value="acoustooptic">acoustooptic</option>
      </select>
    </label>
    <label class="field">material
      <select id="oeMaterial">
        <option value="linbo3">linbo3</option>
        <option value="eo_polymer">eo_polymer</option>
        <option value="tgg">tgg</option>
        <option value="rb_vapor">rb_vapor</option>
      </select>
    </label>
    <label class="field">length (m)
      <input id="oeLength" type="number" step="0.001" value="0.01">
    </label>
    <label class="field">finesse
      <input id="oeFinesse" type="number" value="1">
    </label>
    <button class="primary" id="btnOeAnalyze">Analyze OE</button>
    <button id="btnOeSearch">Search OE</button>
  </div>
  <div class="stats" id="oeStats"></div>
  <p class="note" id="oeNotes"></p>
  <div class="scroll" id="searchBoard"></div>
</section>
"""

_INTERFACE_JS = """
function renderTable(payload) {
  const host = $("catTable");
  if (fail(host, payload)) return;
  const rows = payload.rows || [];
  const cols = [
    ["mechanism", "Mechanism"],
    ["brain_variable", "Brain variable"],
    ["carrier", "Carrier"],
    ["skull_tissue_penetration", "Penetration"],
    ["spatial_resolution", "Spatial"],
    ["temporal_resolution", "Temporal"],
    ["expected_signal_strength", "Signal"],
    ["can_stimulate", "Stimulate?"],
    ["main_bottleneck", "Bottleneck"],
    ["has_physics_model", "Model"],
  ];
  let html = "<table><thead><tr>"
    + cols.map((c) => "<th>" + esc(c[1]) + "</th>").join("")
    + "</tr></thead><tbody>";
  for (const row of rows) {
    html += "<tr>" + cols.map((c) => {
      const v = row[c[0]];
      return "<td>" + esc(v === true ? "yes" : v === false ? "no" : v) + "</td>";
    }).join("") + "</tr>";
  }
  host.innerHTML = html + "</tbody></table>";
}

function paintStats(hostId, noteId, payload) {
  const host = $(hostId);
  if (fail(host, payload)) return;
  const m = payload.metrics || {};
  const v = payload.verdict || "";
  host.innerHTML = [
    ["verdict", pill(v === "keep" || v === "refine", v, v)],
    ["SNR", sci(m.snr)],
    ["optimistic", sci(m.snr_lockin_optimistic)],
    ["broadband / thermal", sci(m.snr_broadband)],
    ["resolution (m)", sci(m.resolution_m)],
    ["depth (m)", sci(m.depth_m)],
    ["bandwidth (Hz)", sci(m.bandwidth_hz)],
    ["safety", m.safety_ok ? "ok" : (m.safety_ok === false ? "fail" : "—")],
    ["manufacturability", sci(m.manufacturability)],
  ].map((row) => '<div class="stat"><div class="k">' + row[0]
    + '</div><div class="v small">' + row[1] + "</div></div>").join("");
  $(noteId).textContent = ((m.detail && m.detail.notes) || m.notes || []).join(" · ");
}

function renderAnalyze(payload) { paintStats("aeStats", "aeNotes", payload); }
function renderOe(payload) { paintStats("oeStats", "oeNotes", payload); }

function renderBoard(payload) {
  const host = $("searchBoard");
  if (fail(host, payload)) return;
  const board = payload.leaderboard || {};
  const rows = board.rows || [];
  let html = "<table><thead><tr>"
    + "<th>verdict</th><th>effect</th><th>material / mode</th><th>F / f</th>"
    + "<th>SNR</th><th>res (m)</th><th>safety</th></tr></thead><tbody>";
  for (const row of rows.slice(0, 24)) {
    const m = row.metrics || {};
    const p = (row.candidate && row.candidate.params) || {};
    html += "<tr>"
      + "<td>" + pill(row.verdict !== "discard", row.verdict, row.verdict) + "</td>"
      + "<td>" + esc(m.effect || m.mode || "") + "</td>"
      + "<td>" + esc(p.material || m.mode || "") + "</td>"
      + "<td class='num'>" + sci(p.finesse || p.frequency_hz) + "</td>"
      + "<td class='num'>" + sci(m.snr) + "</td>"
      + "<td class='num'>" + sci(m.resolution_m) + "</td>"
      + "<td>" + (m.safety_ok ? "ok" : (m.safety_ok === false ? "fail" : "—")) + "</td></tr>";
  }
  host.innerHTML = html + "</tbody></table>";
}

async function loadCatalogue() {
  renderTable(await get("/api/modules/interface/catalogue"));
}

async function runAnalyze() {
  const q = new URLSearchParams({
    mechanism: "acoustoelectric",
    mode: $("aeMode").value,
    frequency_hz: $("aeFreq").value,
    aperture_m: $("aeAperture").value,
    focal_depth_m: $("aeDepth").value,
    p_water_pa: $("aeP").value,
    duty_cycle: $("aeDuty").value,
  });
  renderAnalyze(await get("/api/modules/interface/analyze?" + q.toString()));
}

async function runSearch() {
  renderBoard(await get("/api/modules/interface/search?mechanism=acoustoelectric"));
}

async function runOeAnalyze() {
  const q = new URLSearchParams({
    mechanism: "optoelectronic",
    effect: $("oeEffect").value,
    material: $("oeMaterial").value,
    length_m: $("oeLength").value,
    finesse: $("oeFinesse").value,
  });
  renderOe(await get("/api/modules/interface/analyze?" + q.toString()));
}

async function runOeSearch() {
  renderBoard(await get("/api/modules/interface/search?mechanism=optoelectronic"));
}

$("btnAnalyze").addEventListener("click", runAnalyze);
$("btnSearch").addEventListener("click", runSearch);
$("btnOeAnalyze").addEventListener("click", runOeAnalyze);
$("btnOeSearch").addEventListener("click", runOeSearch);
$("oeEffect").addEventListener("change", () => {
  const map = {opm: "rb_vapor", pockels: "linbo3", faraday: "tgg"};
  const next = map[$("oeEffect").value];
  if (next) $("oeMaterial").value = next;
});
get("/api/modules").then((data) => {
  const row = ((data && data.modules) || []).find((m) => m.id === "interface");
  $("version").textContent = row && row.available ? "v" + row.version : "unavailable";
});
loadCatalogue();
runAnalyze();
runOeAnalyze();
"""


def interface_page() -> bytes:
    return _page(
        "Franklin Interface",
        "Search physical couplings for a brain transducer. Mechanism → "
        "physical model → predicted signal → SNR, depth, resolution, "
        "safety. Optoelectronics is scalp transduction, not light through "
        "the skull. Not a wearable layout, not a medical device, not "
        "physical_validation.",
        _INTERFACE_BODY,
        _INTERFACE_JS,
    ).encode()

