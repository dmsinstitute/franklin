import {analysisFields, alternatives, bounds, build, categories, design, fieldsFor, readDesign, simulate} from "./model.mjs?v=3";
import {makePackage, stl} from "./export.mjs?v=3";
import {Viewport} from "./viewport.mjs?v=3";

const $ = (id) => document.getElementById(id);
const text = (tag, value, className) => {
  const node = document.createElement(tag);
  if (className) node.className = className;
  node.textContent = value;
  return node;
};
const storageKey = "physide.drones.current.v1";
const savedProjects = new Map();
function restore() {
  try {
    return readDesign(JSON.parse(localStorage.getItem(storageKey)));
  } catch {
    return design();
  }
}
function restoreTransfer() {
  const hash = new URLSearchParams(location.hash.slice(1));
  if (hash.has("project")) {
    history.replaceState(null, "", location.pathname + location.search);
    try {
      return readDesign(JSON.parse(hash.get("project")));
    } catch {
      // Ignore an invalid project link and use the locally saved project.
    }
  }
  return restore();
}
let project = restoreTransfer();
let model;
let pending = 0;
const viewport = new Viewport($("viewport"));

function remember() {
  try {
    localStorage.setItem(storageKey, JSON.stringify(project));
  } catch {
    // Project download remains available when storage is disabled or full.
  }
}

function status(message) {
  $("status").textContent = message;
}

function download(filename, data, type) {
  const url = URL.createObjectURL(data instanceof Blob ? data : new Blob([data], {type}));
  const link = document.createElement("a");
  link.href = url;
  link.download = filename;
  link.click();
  setTimeout(() => URL.revokeObjectURL(url), 30000);
}

function redrawSoon() {
  remember();
  if (!pending) pending = requestAnimationFrame(() => {
    pending = 0;
    refresh();
  });
}

function inputs() {
  for (const input of document.querySelectorAll("[name=category]")) input.checked = input.value === project.type;
  const presetNames = project.type === "quad" ? ["Open-frame quad", "Compact bench quad", "Wide-frame quad"] :
    [categories[project.type].preset, "Compact prototype", "Long-span prototype"];
  $("preset").replaceChildren(...["trainer", "compact", "glide"].map((key, i) => new Option(presetNames[i], key)));
  $("preset").value = project.preset;
  const open = new Set([...$("settings").querySelectorAll("details[open]")].map((entry) => entry.dataset.group));
  if (!$("settings").children.length) open.add("Airframe");
  const groups = new Map();
  for (const [key, spec] of Object.entries(fieldsFor(project.type))) {
    if (!groups.has(spec.group)) {
      const details = document.createElement("details");
      details.dataset.group = spec.group;
      details.open = open.has(spec.group);
      const container = text("div", "", "settings-group");
      details.append(text("summary", spec.group), container);
      groups.set(spec.group, {details, container});
    }
    const field = text("div", "", "setting");
    const label = text("label", spec.label);
    label.htmlFor = "field-" + key;
    field.append(label);
    if (spec.options) {
      const select = document.createElement("select");
      select.id = label.htmlFor;
      for (const [value, option] of Object.entries(spec.options)) select.add(new Option(option, value));
      select.value = project.values[key];
      select.addEventListener("change", () => { project.values[key] = select.value; redrawSoon(); });
      field.append(select);
    } else {
      const row = text("div", "", "number-row");
      const slider = document.createElement("input");
      const number = document.createElement("input");
      slider.type = "range";
      slider.id = label.htmlFor;
      number.type = "number";
      number.setAttribute("aria-label", `${spec.label} (${spec.unit})`);
      for (const control of [slider, number]) {
        control.min = spec.min;
        control.max = spec.max;
        control.step = spec.step;
        control.value = project.values[key];
      }
      slider.addEventListener("input", () => {
        number.value = slider.value;
        project.values[key] = slider.valueAsNumber;
        redrawSoon();
      });
      number.addEventListener("change", () => {
        const raw = number.valueAsNumber;
        const clamped = Math.min(spec.max, Math.max(spec.min, raw));
        const stepped = Number((spec.min + spec.step * Math.round((clamped - spec.min) / spec.step)).toFixed(4));
        if (Number.isFinite(stepped)) project.values[key] = stepped;
        number.value = slider.value = project.values[key];
        redrawSoon();
      });
      row.append(slider, number, text("span", spec.unit, "unit"));
      field.append(row);
    }
    groups.get(spec.group).container.append(field);
  }
  $("settings").replaceChildren(...[...groups.values()].map(({details}) => details));
  const analysisInputs = Object.entries(analysisFields).filter(([, spec]) =>
    !spec.mode || (spec.mode === "wing" ? project.type !== "quad" : project.type !== "fixed"));
  $("analysis-inputs").replaceChildren(...analysisInputs.map(([key, spec]) => {
    const item = text("label", "", "analysis-field");
    const field = document.createElement("input");
    field.id = "analysis-" + key;
    field.type = "number";
    field.step = "any";
    field.min = spec.min;
    field.max = spec.max;
    field.placeholder = "—";
    field.value = project.inputs[key] ?? "";
    field.addEventListener("input", () => {
      delete project.inputs[key];
      if (field.validity.valid && Number.isFinite(field.valueAsNumber)) project.inputs[key] = field.valueAsNumber;
      remember();
      renderEstimates();
      $("comparison").replaceChildren();
      $("review-status").replaceChildren();
    });
    item.append(text("span", spec.label), field, text("span", spec.unit, "unit"));
    return item;
  }));
}

const sizeLabel = (values) => values.map((value) => Math.round(value)).join(" × ") + " mm";

function updatePreview() {
  const selected = $("preview-part").value;
  const item = model.parts.find(({name}) => name === selected);
  $("scene-mode").textContent = item ? "PRINT ORIENTATION" : "ASSEMBLY";
  $("part-size").textContent = item ? sizeLabel(item.printSize) : "";
  $("export-part").disabled = !item;
  viewport.setScene(model, project, selected);
}

function format(value, unit, digits) {
  return value === null ? "—" : `${value.toFixed(digits)} ${unit}`.trim();
}

function renderEstimates() {
  const estimate = simulate(project, model);
  const values = [];
  if (model.wing) {
    values.push(["Projected wing area", format(model.wing.area * 100, "dm²", 1)],
      ["Wing loading", format(estimate.wingLoading, "N/m²", 1)],
      ["Required lift coefficient", format(estimate.liftCoefficient, "", 2)],
      ["Estimated cruise drag", format(estimate.drag, "N", 2)]);
  }
  if (model.rotors.length) values.push(["Ideal hover power", format(estimate.hoverPower, "W", 1)],
    ["Static thrust / weight", format(estimate.thrustRatio, "", 2)]);
  $("estimates").replaceChildren(...values.map(([label, value]) => {
    const metric = text("div", "", "metric");
    metric.append(text("span", label), text("b", value));
    return metric;
  }));
}

function reviewHost() {
  return ["localhost", "127.0.0.1", "[::1]", "physide.org"].includes(location.hostname);
}

function quoteLink(service) {
  const url = new URL("https://physide.org/build-quote");
  if (reviewHost()) {
    url.protocol = location.protocol;
    url.host = location.host;
  }
  url.searchParams.set("service", service);
  const name = $("preset").selectedOptions[0]?.textContent || categories[project.type].preset;
  url.searchParams.set("design", `PhysIDE Drones · ${name}`);
  const v = project.values;
  const description = project.type === "quad" ? `${v.wheelbase} mm motor diagonal` : `${v.span} mm wingspan`;
  url.searchParams.set("details", `${categories[project.type].label}, ${description}. I will attach my project JSON and the STL package.`);
  return url.href;
}

function refresh() {
  model = build(project);
  const selected = $("preview-part").value;
  $("preview-part").replaceChildren(new Option("Assembled airframe", ""),
    ...model.parts.map(({name}) => new Option(name.replaceAll("-", " "), name)));
  if (model.parts.some(({name}) => name === selected)) $("preview-part").value = selected;
  $("part-count").textContent = `${model.parts.length} printable parts`;
  const {size} = bounds(model.parts.flatMap(({triangles}) => triangles));
  $("dimensions").textContent = sizeLabel(size);
  $("checks").replaceChildren(...model.checks.map(({pass, label, detail}) => {
    const row = text("div", "", pass ? "check pass" : "check");
    const mark = text("span", pass ? "✓" : "!", "mark");
    mark.setAttribute("aria-label", pass ? "Pass" : "Review");
    const body = text("div", "");
    body.append(text("b", label), text("p", detail));
    row.append(mark, body);
    return row;
  }));
  const printed = model.parts.map(({name, printSize}) => [
    name.replaceAll("-", " "), 1, sizeLabel(printSize) + " in print orientation",
  ]);
  $("bom").replaceChildren(...[...model.bom, ...printed].map(([label, count, details]) => {
    const item = text("li", `${count} × ${label}`);
    item.append(text("span", details));
    return item;
  }));
  $("kit").href = quoteLink("Parts kit");
  $("review").href = quoteLink("AI-assisted design review");
  renderEstimates();
  updatePreview();
  $("comparison").replaceChildren();
  $("review-status").replaceChildren();
}

function setProject(next, message) {
  project = next;
  $("preview-part").value = "";
  inputs();
  remember();
  refresh();
  if (message) status(message);
}

function comparison() {
  const output = $("comparison");
  const baseline = simulate(project, model);
  const getMetric = (entry, estimate) => {
    if (project.type === "quad") return `Rotor gap ${format(entry.rotorGap, "mm", 1)} · hover ${format(estimate.hoverPower, "W", 1)}`;
    const wingMetric = `Wing area ${format(entry.wing.area * 100, "dm²", 1)} · cruise drag ${format(estimate.drag, "N", 2)}`;
    return project.type === "hybrid" ? wingMetric + ` · rotor gap ${format(entry.rotorGap, "mm", 1)}` : wingMetric;
  };
  const current = text("div", "", "candidate");
  current.append(text("h3", "Current design"), text("p", getMetric(model, baseline)));
  output.replaceChildren(current);
  const candidates = alternatives(project);
  for (const candidate of candidates) {
    const block = text("div", "", "candidate");
    const review = candidate.model.checks.filter(({pass}) => !pass).map(({label}) => label);
    const button = text("button", "Apply revision");
    button.type = "button";
    button.addEventListener("click", () => setProject({...project,
      values: {...project.values, ...candidate.settings}}, `Applied ${candidate.label.toLowerCase()}.`));
    block.append(text("h3", candidate.label), text("p", getMetric(candidate.model, candidate.estimate)));
    if (review.length) block.append(text("p", "Review: " + review.join(", ")));
    block.append(button);
    output.append(block);
  }
  if (baseline.sweep.length && baseline.drag !== null) {
    output.append(dragPlot(baseline.sweep));
  }
  if (!candidates.length) output.append(text("p", "Settings are at the comparison limits.", "subtle"));
}

function dragPlot(points) {
  const caption = text("figcaption", "Estimated drag across the cruise-speed sweep", "subtle");
  const figure = text("figure", "", "drag-plot");
  const canvas = document.createElement("canvas");
  canvas.width = 450;
  canvas.height = 210;
  const left = 77, right = 425, top = 22, bottom = 155;
  const minSpeed = points[0].speed, maxSpeed = points.at(-1).speed;
  const drag = points.map((point) => point.drag);
  const maxDrag = Math.max(...drag) * 1.07;
  const context = canvas.getContext("2d");
  canvas.setAttribute("role", "img");
  canvas.setAttribute("aria-label",
    `Drag from ${Math.min(...drag).toFixed(2)} to ${Math.max(...drag).toFixed(2)} newtons across ${minSpeed.toFixed(1)} to ${maxSpeed.toFixed(1)} metres per second.`);
  context.font = "21px system-ui";
  context.fillStyle = "#bab9bf";
  context.strokeStyle = "#55565a";
  context.lineWidth = 1;
  for (let i = 0; i <= 3; i++) {
    const y = bottom - (bottom - top) * i / 3;
    context.beginPath();
    context.moveTo(left, y);
    context.lineTo(right, y);
    context.stroke();
    context.fillText((maxDrag * i / 3).toFixed(1), 5, y + 7);
  }
  context.fillText(`${minSpeed.toFixed(1)} m/s`, left, 188);
  context.textAlign = "right";
  context.fillText(`${maxSpeed.toFixed(1)} m/s`, right, 188);
  context.strokeStyle = "#ffa577";
  context.lineWidth = 3;
  context.beginPath();
  for (const [index, point] of points.entries()) {
    const x = left + (right - left) * (point.speed - minSpeed) / (maxSpeed - minSpeed);
    const y = bottom - (bottom - top) * point.drag / maxDrag;
    if (index === 0) context.moveTo(x, y);
    else context.lineTo(x, y);
  }
  context.stroke();
  figure.append(caption, canvas);
  return figure;
}

function reviewPayload() {
  const entries = [{label: "Current design", model, estimate: simulate(project, model)}, ...alternatives(project)];
  return {
    airframe: project.type,
    comparisons: entries.map(({label, model: airframe, estimate}) => ({
      variant: label,
      wing_area_dm2: airframe.wing ? airframe.wing.area * 100 : null,
      wing_loading_n_m2: estimate.wingLoading,
      cruise_drag_n: estimate.drag,
      ideal_hover_power_w: estimate.hoverPower,
      rotor_gap_mm: airframe.rotorGap,
      geometry_checks_to_review: airframe.checks.filter(({pass}) => !pass).length,
    })),
  };
}

$("run-review").addEventListener("click", async () => {
  if (!reviewHost()) {
    const url = new URL("https://physide.org/drones");
    url.hash = new URLSearchParams({project: JSON.stringify(project)}).toString();
    location.href = url.href;
    return;
  }
  const button = $("run-review"), result = $("review-status");
  const payload = reviewPayload();
  const submitted = JSON.stringify(project);
  button.disabled = true;
  result.textContent = "Reviewing the current comparison…";
  try {
    const response = await fetch("/api/drones/review", {
      method: "POST",
      headers: {"Content-Type": "application/json"},
      body: JSON.stringify(payload),
    });
    const body = await response.json();
    if (submitted !== JSON.stringify(project)) return;
    if (response.status === 401) {
      const invite = body.error === "invite_required";
      const link = text("a", invite ? "Unlock Studio access" : "Sign in to Franklin Studio");
      link.href = invite ? "/auth/invite" : "/auth/google/login";
      link.target = "_blank";
      link.rel = "noopener";
      result.replaceChildren(link, text("span", " and run the review again."));
    } else {
      result.textContent = body.ok ? body.commentary : body.error;
    }
  } catch {
    if (submitted === JSON.stringify(project)) result.textContent = "Online review is unavailable.";
  } finally {
    button.disabled = false;
  }
});

for (const input of document.querySelectorAll("[name=category]")) {
  input.addEventListener("change", () => {
    savedProjects.set(project.type, project);
    viewport.orient("iso");
    setProject(savedProjects.get(input.value) || design(input.value), "");
  });
}
$("preset").addEventListener("change", () => setProject(design(project.type, $("preset").value), ""));
$("reset").addEventListener("click", () => setProject(design(project.type, project.preset), "Template defaults restored."));
$("open").addEventListener("click", () => $("project-file").click());
$("project-file").addEventListener("change", async () => {
  const [file] = $("project-file").files;
  if (!file) return;
  try {
    if (file.size > 128 * 1024) throw new Error("Project files must be smaller than 128 KB.");
    setProject(readDesign(JSON.parse(await file.text())), "Project opened.");
  } catch (error) {
    status(error instanceof SyntaxError ? "The project file is not valid JSON." : error.message);
  } finally {
    $("project-file").value = "";
  }
});
$("save").addEventListener("click", () => download(
  `physide-${project.type}.physide-drone.json`, JSON.stringify(project, null, 2) + "\n", "application/json"));
$("export").addEventListener("click", async () => {
  const button = $("export");
  button.disabled = true;
  status("Preparing package…");
  try {
    if (pending) {
      cancelAnimationFrame(pending);
      pending = 0;
      refresh();
    }
    const filename = `physide-${project.type}-airframe.zip`;
    download(filename, await makePackage(project, model));
    status("Package exported with individual STLs, project, parts list and check results.");
  } catch {
    status("The package could not be prepared. Open PhysIDE Drones over HTTPS or on localhost.");
  } finally {
    button.disabled = false;
  }
});
$("preview-part").addEventListener("change", updatePreview);
$("export-part").addEventListener("click", () => {
  const item = model.parts.find(({name}) => name === $("preview-part").value);
  if (item) download(`${item.name}.stl`, stl(item), "model/stl");
});
for (const button of document.querySelectorAll("[data-view]")) {
  button.addEventListener("click", () => {
    viewport.orient(button.dataset.view);
    for (const other of document.querySelectorAll("[data-view]")) other.setAttribute("aria-pressed", String(other === button));
  });
}
$("zoom-in").addEventListener("click", () => viewport.magnify(1.19));
$("zoom-out").addEventListener("click", () => viewport.magnify(1 / 1.19));
$("compare").addEventListener("click", comparison);
inputs();
remember();
refresh();
