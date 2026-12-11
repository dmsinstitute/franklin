export const categories = {
  fixed: {label: "Fixed wing", preset: "Classroom trainer"},
  hybrid: {label: "Hybrid", preset: "Lift-and-cruise prototype"},
  quad: {label: "Quadcopter", preset: "Open-frame quad"},
};

const slider = (label, unit, min, max, step, value, group = "Airframe") =>
  ({label, unit, min, max, step, value, group});
const choice = (label, options, value, group = "Airframe") => ({label, options, value, group});

const printFields = {
  wall: slider("Shell wall", "mm", 0.8, 2.4, 0.1, 1.2, "Print setup"),
  bedX: slider("Bed width", "mm", 100, 500, 5, 220, "Print setup"),
  bedY: slider("Bed depth", "mm", 100, 500, 5, 220, "Print setup"),
  bedZ: slider("Build height", "mm", 80, 500, 5, 250, "Print setup"),
};
const planeFields = {
  span: slider("Wingspan", "mm", 520, 1320, 10, 900),
  chord: slider("Root chord", "mm", 105, 245, 5, 160),
  length: slider("Fuselage length", "mm", 400, 900, 10, 580),
  planform: choice("Wing shape", {straight: "Rectangular", tapered: "Tapered", swept: "Swept"}, "tapered"),
  section: choice("Wing section", {cambered: "Cambered 12%", symmetric: "Symmetric 12%", thick: "Cambered 15%"}, "cambered"),
  dihedral: slider("Dihedral", "°", 0, 10, 1, 5),
  sweep: slider("Tip sweep", "°", 0, 15, 1, 2, "Advanced"),
  incidence: slider("Wing incidence", "°", -2, 6, 0.5, 2, "Advanced"),
  wingStation: slider("Wing station from nose", "%", 26, 46, 1, 34, "Advanced"),
  tailSpan: slider("Tail span", "mm", 145, 310, 5, 220, "Advanced"),
  aileron: slider("Aileron chord", "%", 12, 35, 1, 23, "Advanced"),
  elevator: slider("Elevator chord", "%", 18, 38, 1, 27, "Advanced"),
  hingeGap: slider("Hinge gap", "mm", 0.6, 2.5, 0.1, 1.2, "Advanced"),
  bodyWidth: slider("Fuselage width", "mm", 38, 80, 2, 52, "Advanced"),
  noseMotor: choice("Forward motor pattern", {"16": "16 mm square", "19": "19 mm square", "25": "25 mm square"}, "16", "Mounts"),
  packStation: slider("Battery station from nose", "%", 20, 55, 1, 32, "Mounts"),
  trayLength: slider("Battery tray length", "mm", 34, 130, 2, 74, "Mounts"),
  trayWidth: slider("Battery tray width", "mm", 18, 58, 2, 28, "Mounts"),
};
const rotorFields = {
  prop: slider("Propeller diameter", "in", 2.5, 8, 0.5, 5, "Mounts"),
  motor: choice("Lift motor pattern", {"9": "9 mm square", "12": "12 mm square", "16": "16 mm square", "19": "19 mm square"}, "16", "Mounts"),
  arm: slider("Arm width", "mm", 12, 34, 1, 20, "Advanced"),
  plate: slider("Plate thickness", "mm", 2, 6, 0.5, 3, "Print setup"),
};
export function fieldsFor(type) {
  if (type === "quad") {
    const {wall, ...bed} = printFields;
    return {
      wheelbase: slider("Diagonal motor spacing", "mm", 120, 380, 5, 240),
      bodyWidth: slider("Center plate width", "mm", 46, 100, 2, 68),
      frame: choice("Frame layout", {square: "True X", stretch: "Stretched X", wide: "Wide X"}, "square"),
      stack: choice("Electronics stack", {"20": "20 mm square", "25.5": "25.5 mm square", "30.5": "30.5 mm square"}, "20", "Mounts"),
      ...rotorFields, ...bed,
    };
  }
  return {
    ...planeFields,
    ...(type === "hybrid" ? {
      rotorTrack: slider("Lift motor track", "mm", 210, 650, 5, 440, "Mounts"),
      rotorPitch: slider("Lift motor fore/aft spacing", "mm", 160, 370, 5, 250, "Mounts"),
      ...rotorFields,
    } : {}),
    ...printFields,
  };
}

const addedV1Fields = new Set(["trayLength", "trayWidth", "aileron", "elevator", "hingeGap"]);

const presets = {
  fixed: {trainer: {}, compact: {span: 680, chord: 130, length: 480, tailSpan: 180}, glide: {span: 1160, chord: 170, length: 700, dihedral: 7}},
  hybrid: {trainer: {}, compact: {span: 760, chord: 145, length: 510, rotorTrack: 340, rotorPitch: 190, prop: 4}, glide: {span: 1100, chord: 185, length: 700, rotorTrack: 480, rotorPitch: 270, prop: 5.5}},
  quad: {trainer: {}, compact: {wheelbase: 160, bodyWidth: 52, motor: "12", prop: 3, arm: 14}, glide: {wheelbase: 310, bodyWidth: 82, motor: "19", prop: 6, arm: 25, frame: "wide"}},
};

export function design(type = "fixed", preset = "trainer") {
  const values = Object.fromEntries(Object.entries(fieldsFor(type)).map(([key, spec]) => [key, spec.value]));
  return {schema: "physide.drones.v1", type, preset, values: {...values, ...presets[type][preset]}, inputs: {}};
}

export const analysisFields = {
  mass: {label: "All-up mass", unit: "g", min: 20, max: 10000},
  speed: {label: "Cruise speed", unit: "m/s", min: 1, max: 45, mode: "wing"},
  cd0: {label: "Zero-lift drag coefficient", unit: "Cᴅ₀", min: 0.005, max: 0.25, mode: "wing"},
  thrust: {label: "Measured static thrust per lift motor", unit: "N", min: 0.1, max: 100, mode: "hover"},
};

export function readDesign(raw) {
  if (raw?.schema !== "physide.drones.v1" || !Object.hasOwn(categories, raw.type) ||
      !Object.hasOwn(presets[raw.type], raw.preset) || !raw.values || typeof raw.values !== "object") {
    throw new Error("Choose a PhysIDE Drones project file.");
  }
  const next = design(raw.type, raw.preset);
  for (const [key, spec] of Object.entries(fieldsFor(raw.type))) {
    const value = addedV1Fields.has(key) && !Object.hasOwn(raw.values, key) ?
      next.values[key] : raw.values[key];
    if (spec.options ? !Object.hasOwn(spec.options, value) :
        !Number.isFinite(value) || value < spec.min || value > spec.max ||
        Math.abs((value - spec.min) / spec.step - Math.round((value - spec.min) / spec.step)) > 1e-7) {
      throw new Error("Invalid setting: " + spec.label);
    }
    next.values[key] = value;
  }
  for (const [key, spec] of Object.entries(analysisFields)) {
    const value = raw.inputs?.[key];
    if (value === undefined) continue;
    if (!Number.isFinite(value) || value < spec.min || value > spec.max) {
      throw new Error("Invalid analysis input: " + spec.label);
    }
    next.inputs[key] = value;
  }
  return next;
}

const radians = (deg) => deg * Math.PI / 180;
const polar = (n, i) => i * 2 * Math.PI / n;
const interpolate = (a, b, fraction) => a + (b - a) * fraction;
const palette = {
  wing: "#ff9f65", body: "#e8e1ce", tail: "#93bcb4", mounts: "#8298ad", frame: "#f3a36d",
};
const part = (name, group, triangles, pose) => ({name, group, color: palette[group], triangles, pose});
const quad = (mesh, a, b, c, d) => mesh.push([a, b, c], [a, c, d]);

export function bounds(triangles) {
  const min = [Infinity, Infinity, Infinity], max = [-Infinity, -Infinity, -Infinity];
  for (const triangle of triangles) for (const point of triangle) {
    for (let axis = 0; axis < 3; axis++) {
      min[axis] = Math.min(min[axis], point[axis]);
      max[axis] = Math.max(max[axis], point[axis]);
    }
  }
  return {min, max, size: max.map((hi, axis) => hi - min[axis])};
}

function shellMesh(outer, inner) {
  const mesh = [];
  const last = outer.length - 1;
  const points = outer[0].length;
  for (let i = 0; i < points; i++) {
    const j = (i + 1) % points;
    for (let station = 0; station < last; station++) {
      quad(mesh, outer[station][i], outer[station][j], outer[station + 1][j], outer[station + 1][i]);
      quad(mesh, inner[station][j], inner[station][i], inner[station + 1][i], inner[station + 1][j]);
    }
    quad(mesh, outer[0][j], outer[0][i], inner[0][i], inner[0][j]);
    quad(mesh, outer[last][i], outer[last][j], inner[last][j], inner[last][i]);
  }
  return mesh;
}

function stations(length, count) {
  return Array.from({length: count + 1}, (_, i) => length * i / count);
}

function wingSection(chord, section, angle, wall, first, last) {
  const thickness = section === "thick" ? 0.15 : 0.12;
  const camber = section === "symmetric" ? 0 : 0.02;
  const mean = (x) => 4 * camber * x * (1 - x);
  const halfThickness = (x) => 5 * thickness * (0.2969 * Math.sqrt(x) - 0.126 * x -
    0.3516 * x ** 2 + 0.2843 * x ** 3 - 0.1015 * x ** 4) + 0.006 * x;
  const center = interpolate(first, last, 0.36);
  const centerHeight = mean(center) * chord;
  // The inner profile scales around an interior point. Wall thickness varies
  // locally, especially near the leading edge and along the hinge cut.
  const scale = Math.max(0.28, 1 - wall / (chord * halfThickness(center)));
  const profile = [];
  for (const sign of [1, -1]) {
    for (let i = 0; i <= 16; i++) {
      const theta = Math.PI * (sign === 1 ? 16 - i : i) / 16;
      const x = interpolate(first, last, (1 - Math.cos(theta)) / 2);
      if (sign === -1 && i === 0 && first === 0) continue;
      const skin = (mean(x) + sign * halfThickness(x)) * chord;
      const px = interpolate(chord * center, x * chord, scale);
      const pz = interpolate(centerHeight, skin, scale);
      profile.push([px * Math.cos(angle) - pz * Math.sin(angle), pz * Math.cos(angle) + px * Math.sin(angle)]);
    }
  }
  return profile;
}

function wingPanels(name, group, config, maxLength) {
  const {span, chord, taper, sweep, dihedral, incidence, section, wall, start, rootGap = 0,
    sides = [-1, 1], controlName, controlStart, hingeFraction, hingeGap} = config;
  const cuts = controlName && controlStart > 0 ? [
    ...stations(controlStart, Math.ceil(controlStart / maxLength)),
    ...stations(span - controlStart, Math.ceil((span - controlStart) / maxLength)).slice(1)
      .map((value) => value + controlStart),
  ] : stations(span, Math.ceil(span / maxLength));
  const panels = [];
  for (const side of sides) for (let i = 0; i < cuts.length - 1; i++) {
    const control = Boolean(controlName && cuts[i] >= controlStart);
    const makeRings = (skin, trailing) => Array.from({length: 5}, (_, j) => {
      const distance = interpolate(cuts[i], cuts[i + 1], j / 4);
      const localChord = chord * interpolate(1, taper, distance / span);
      const separation = control ? hingeGap / (2 * localChord) : 0;
      const first = trailing ? hingeFraction + separation : 0;
      const last = control && !trailing ? hingeFraction - separation : 1;
      const points = wingSection(localChord, section, radians(-incidence), skin, first, last)
        .map(([x, z]) => [
          start[0] + distance * Math.tan(radians(sweep)) + x,
          start[1] + side * (rootGap + distance),
          start[2] + distance * Math.tan(radians(dihedral)) + z,
        ]);
      return side < 0 ? points.reverse() : points;
    });
    const suffix = `${side < 0 ? "left" : "right"}-${i + 1}`;
    const makeShell = (trailing) =>
      shellMesh(makeRings(0, trailing), makeRings(wall, trailing)).map(([a, b, c]) => [a, c, b]);
    panels.push(part(`${name}-${suffix}`, group, makeShell(false), "vertical-y"));
    if (control) {
      panels.push(part(`${controlName}-${suffix}`, "tail", makeShell(true), "vertical-y"));
    }
  }
  return panels;
}

function fuselageEnvelope(fraction) {
  return Math.min(1, interpolate(0.78, 1.05, fraction / 0.16),
    interpolate(0.42, 1.05, (1 - fraction) / 0.47));
}

function fuselage(v) {
  const lengthCuts = stations(v.length, Math.ceil(v.length / Math.min(178, v.bedZ - 5)));
  const segments = [];
  for (let i = 0; i < lengthCuts.length - 1; i++) {
    const makeRings = (wall) => Array.from({length: 9}, (_, j) => {
      const x = interpolate(lengthCuts[i], lengthCuts[i + 1], j / 8);
      const width = v.bodyWidth * fuselageEnvelope(x / v.length) / 2;
      return Array.from({length: 24}, (_, vertex) => {
        const angle = polar(24, vertex);
        return [x, (width - wall) * Math.cos(angle), (width * 0.79 - wall) * Math.sin(angle)];
      });
    });
    segments.push(part(`fuselage-${i + 1}`, "body", shellMesh(makeRings(0), makeRings(v.wall)), "vertical-x"));
  }
  return segments;
}

// Each cell shares the same sampling along its edges. A holed cell connects
// its square boundary to a circular hole without overlapping neighboring cells.
function perforatedPlate(xs, ys, thickness, holes, placement) {
  const mesh = [];
  for (let row = 0; row < ys.length - 1; row++) for (let col = 0; col < xs.length - 1; col++) {
    const [x0, x1] = xs.slice(col, col + 2), [y0, y1] = ys.slice(row, row + 2);
    const corners = [[x0, y0], [x1, y0], [x1, y1], [x0, y1]];
    const hole = holes.get(row * (xs.length - 1) + col);
    const boundary = corners.flatMap(([x, y], i) => Array.from({length: 5}, (_, j) => [
      interpolate(x, corners[(i + 1) % 4][0], j / 5),
      interpolate(y, corners[(i + 1) % 4][1], j / 5),
    ]));
    const center = [(x0 + x1) / 2, (y0 + y1) / 2];
    const point = ([x, y], z) => placement(x, y, z);
    const inner = hole && boundary.map(([x, y]) => {
      const angle = Math.atan2(y - hole[1], x - hole[0]);
      return [hole[0] + hole[2] * Math.cos(angle), hole[1] + hole[2] * Math.sin(angle)];
    });
    for (let i = 0; i < boundary.length; i++) {
      const j = (i + 1) % boundary.length;
      const a = boundary[i], b = boundary[j];
      if (inner) {
        const c = inner[i], d = inner[j];
        quad(mesh, point(a, thickness), point(b, thickness), point(d, thickness), point(c, thickness));
        quad(mesh, point(b, 0), point(a, 0), point(c, 0), point(d, 0));
        quad(mesh, point(d, 0), point(c, 0), point(c, thickness), point(d, thickness));
      } else {
        mesh.push([point(a, thickness), point(b, thickness), point(center, thickness)]);
        mesh.push([point(b, 0), point(a, 0), point(center, 0)]);
      }
      const outer = [row === 0, col === xs.length - 2, row === ys.length - 2, col === 0];
      if (outer[Math.floor(i / 5)]) quad(mesh, point(a, 0), point(b, 0), point(b, thickness), point(a, thickness));
    }
  }
  return mesh;
}

function squareMount(floor, pitch, thickness, placement, diameter) {
  const half = floor / 2;
  const holes = new Map(Array.from({length: 4}, (_, i) => [i, [
    (i % 2 ? 1 : -1) * pitch / 2, (i >= 2 ? 1 : -1) * pitch / 2, diameter / 2,
  ]]));
  return perforatedPlate([-half, 0, half], [-half, 0, half], thickness, holes, placement);
}

function rotorFrame(type, v, wingX) {
  let dx, dy, xCenter, height;
  if (type === "quad") {
    const ratio = {square: 1, stretch: 1.2, wide: 0.8}[v.frame];
    dy = v.wheelbase / (2 * Math.hypot(1, ratio));
    dx = dy * ratio;
    xCenter = 0;
    height = 0;
  } else {
    dx = v.rotorPitch / 2;
    dy = v.rotorTrack / 2;
    xCenter = wingX + v.chord * 0.44;
    height = v.bodyWidth * 0.58 + 10;
  }
  const pitch = Number(v.motor);
  const motorPlate = Math.max(24, pitch + 10, v.arm);
  const parts = [];
  const rotors = [];
  for (const fore of [-1, 1]) for (const lateral of [-1, 1]) {
    const x = fore * dx, y = lateral * dy;
    const reach = Math.hypot(x, y);
    const [ux, uy] = [x / reach, y / reach];
    const side = `${fore < 0 ? "front" : "rear"}-${lateral < 0 ? "left" : "right"}`;
    const armStart = Math.min(v.bodyWidth * 0.33, reach * 0.55);
    const motorStart = reach - motorPlate / 2;
    const attach = Math.min(8, (motorStart - armStart) / 3);
    const length = motorStart + motorPlate / 2 - armStart;
    const armHoles = new Map([[0, [attach, 0, 1.6]], [2, [length - attach, 0, 1.6]]]);
    parts.push(part(`arm-${side}`, "frame",
      perforatedPlate([0, 2 * attach, length - 2 * attach, length], [-v.arm / 2, v.arm / 2], v.plate,
        armHoles, (a, b, z) => [xCenter + (armStart + a) * ux - b * uy, (armStart + a) * uy + b * ux, z + height])));
    const motorMesh = squareMount(motorPlate, pitch, v.plate, (a, b, z) => [
      xCenter + x + a * ux - b * uy, y + a * uy + b * ux, z + height + v.plate,
    ], pitch < 16 ? 2.2 : 3.2);
    parts.push(part(`motor-plate-${side}`, "mounts", motorMesh));
    rotors.push([xCenter + x, y, height + v.plate * 2 + 11]);
  }
  const stack = Number(v.stack || 20);
  parts.push(part(type === "quad" ? "center-plate" : "lift-frame-plate", "body",
    squareMount(v.bodyWidth, stack, v.plate, (x, y, z) => [xCenter + x, y, z + height - v.plate], 3.2)));
  return {parts, rotors, separation: 2 * Math.min(dx, dy), pitch, motorPlate};
}

export function printMesh(item) {
  const turn = ([x, y, z]) => {
    if (item.pose === "vertical-y") return [x, z, -y];
    if (item.pose === "vertical-x") return [y, z, x];
    return [x, y, z];
  };
  const triangles = item.triangles.map((triangle) => triangle.map(turn));
  const {min} = bounds(triangles);
  return triangles.map((triangle) => triangle.map((p) => p.map((value, i) => value - min[i])));
}

export function build(project) {
  const {type, values: v} = project;
  const hasWing = type !== "quad", hasRotors = type !== "fixed";
  const parts = [], checks = [], bom = [];
  let wing = null, rotors = [], rotorGap = null, battery = null;
  if (hasWing) {
    const taper = {straight: 1, tapered: 0.65, swept: 0.58}[v.planform];
    const sweep = v.sweep + (v.planform === "swept" ? 8 : 0);
    const wingX = v.length * v.wingStation / 100;
    const start = [wingX, 0, v.bodyWidth * 0.26];
    const maxLength = Math.min(205, v.bedZ - 7);
    const rootGap = v.bodyWidth * 0.3;
    const half = v.span / 2 - rootGap;
    parts.push(...fuselage(v));
    parts.push(...wingPanels("wing", "wing", {span: half, chord: v.chord, taper, sweep,
      dihedral: v.dihedral, incidence: v.incidence, section: v.section, wall: v.wall,
      start, rootGap, controlName: "aileron", controlStart: half * 0.6,
      hingeFraction: 1 - v.aileron / 100, hingeGap: v.hingeGap}, maxLength));
    const tailStart = [v.length - 83, 0, 8];
    parts.push(...wingPanels("stabilizer", "tail", {span: v.tailSpan / 2, chord: 68, taper: 0.62,
      sweep: 6, dihedral: 0, incidence: 0, section: "symmetric", wall: v.wall, start: tailStart,
      controlName: "elevator", controlStart: 0, hingeFraction: 1 - v.elevator / 100, hingeGap: v.hingeGap}, maxLength));
    const vertical = wingPanels("fin", "tail", {span: 95, chord: 82, taper: 0.52, sweep: 18, dihedral: 0,
      incidence: 0, section: "symmetric", wall: v.wall, start: [0, 0, 0], sides: [1],
      controlName: "rudder", controlStart: 0, hingeFraction: 0.7, hingeGap: v.hingeGap}, 100);
    for (const panel of vertical) {
      parts.push(part(panel.name.startsWith("rudder") ? "rudder" : "vertical-fin", "tail",
        panel.triangles.map((triangle) => triangle.map(([x, y, z]) => [x + tailStart[0], -z, y + 13]))));
    }
    const nosePitch = Number(v.noseMotor);
    parts.push(part("forward-motor-plate", "mounts",
      squareMount(nosePitch + 10, nosePitch, 3, (x, y, z) => [-z, y, x], 3.2), "vertical-x"));
    const area = half * v.chord * (1 + taper) / 1e6;
    wing = {area, aspect: (v.span / 1000) ** 2 / area, taper, sweep, wingX};
    battery = [v.length * v.packStation / 100, 0, 0];
    const [trayX] = battery;
    const halfLength = v.trayLength / 2;
    const halfWidth = v.trayWidth / 2;
    const holes = new Map(Array.from({length: 4}, (_, i) => [i, [
      (i % 2 ? 1 : -1) * (halfLength - 7), (i >= 2 ? 1 : -1) * (halfWidth - 4), 2.2,
    ]]));
    parts.push(part("battery-tray", "mounts", perforatedPlate(
      [-halfLength, 0, halfLength], [-halfWidth, 0, halfWidth], 2, holes,
      (x, y, z) => [trayX + x, y, z - 2],
    )));
    const trayClearance = Math.min(...[-halfLength, halfLength].map((x) =>
      fuselageEnvelope((trayX + x) / v.length) * v.bodyWidth)) - 2 * v.wall - v.trayWidth;
    checks.push({label: "Battery tray width", pass: trayClearance >= 2, detail:
      `${trayClearance.toFixed(1)} mm total clearance across the modeled inner fuselage at the tray ends.`});
    bom.push(["Forward motor", 1, `${nosePitch} mm square mounting pattern`],
      ["Forward propeller, ESC and servos", 1, "Choose compatible electronics and control hardware"],
      ["Wing and fuselage joinery", 1, "Specify spars, couplers, hinges and fasteners for this design"]);
    const wingBack = wingX + Math.max(v.chord, half * Math.tan(radians(sweep)) + v.chord * taper);
    checks.push({label: "Wing and tail separation", pass: wingBack < tailStart[0],
      detail: wingBack < tailStart[0] ? "Wing planform ends ahead of the tail." : "Wing reaches the tail station. Move it forward or shorten its chord."});
  }
  if (hasRotors) {
    const frame = rotorFrame(type, v, wing?.wingX);
    rotors = frame.rotors;
    parts.push(...frame.parts);
    rotorGap = frame.separation - v.prop * 25.4;
    checks.push({label: "Adjacent rotor discs", pass: rotorGap >= 10,
      detail: `${rotorGap.toFixed(1)} mm edge gap in plan. Layout screen uses a 10 mm margin.`});
    const halfBody = v.bodyWidth / 2;
    const lateralClearance = Math.max(0, Math.abs(rotors[0][1]) - halfBody);
    const foreClearance = type === "quad" ? Math.max(0, Math.abs(rotors[0][0]) - halfBody) : 0;
    const diskToBody = Math.hypot(lateralClearance, foreClearance) - v.prop * 12.7;
    checks.push({label: "Rotor-to-body plan clearance", pass: diskToBody >= 5,
      detail: `${diskToBody.toFixed(1)} mm edge gap to the body envelope.`});
    bom.push(["Lift motors", 4, `${frame.pitch} mm square mounting pattern`],
      ["Lift propellers", 4, `${v.prop} in nominal diameter`],
      ["Lift ESCs", 4, "Match to selected motors and battery"],
      ["Frame joinery", 1, "Specify motor plate and arm attachment hardware; verify fit on a dry assembly"]);
  }
  bom.push(["Battery, receiver and flight controller", 1, "Select components and check their mass, fit and ratings"]);
  const packed = parts.map((item) => ({...item, printSize: bounds(printMesh(item)).size}));
  const oversize = packed.filter(({printSize: [x, y, z]}) => {
    const fitsBed = (x <= v.bedX && y <= v.bedY) || (y <= v.bedX && x <= v.bedY);
    return !fitsBed || z > v.bedZ;
  });
  checks.unshift({label: "Individual part fit", pass: !oversize.length,
    detail: oversize.length ? `Exceeds build volume: ${oversize.map(({name}) => name).join(", ")}.` :
      `All ${parts.length} parts fit individually in the modeled orientations.`});
  return {parts: packed, wing, rotors, rotorGap, battery, checks, bom, physical_validation: false};
}

export function simulate(project, model = build(project)) {
  const {mass, speed, cd0, thrust} = project.inputs;
  const weight = mass ? mass * 0.00980665 : null;
  const rho = 1.225;
  const result = {weight, wingLoading: null, liftCoefficient: null, drag: null, hoverPower: null,
    thrustRatio: null, sweep: [], evidence: "estimated", physical_validation: false};
  if (weight && model.wing) {
    const {area, aspect} = model.wing;
    result.wingLoading = weight / area;
    if (speed) {
      const point = (velocity) => {
        const qS = 0.5 * rho * velocity ** 2 * area;
        const cl = weight / qS;
        return {speed: velocity, cl, drag: cd0 ? qS * (cd0 + cl ** 2 / (Math.PI * 0.75 * aspect)) : null};
      };
      const atCruise = point(speed);
      result.liftCoefficient = atCruise.cl;
      result.drag = atCruise.drag;
      result.sweep = Array.from({length: 15}, (_, i) => point(speed * (0.75 + i / 28)));
    }
  }
  if (weight && model.rotors.length) {
    const diskArea = model.rotors.length * Math.PI * (project.values.prop * 0.0254 / 2) ** 2;
    result.hoverPower = weight ** 1.5 / Math.sqrt(2 * rho * diskArea);
    result.thrustRatio = thrust ? thrust * model.rotors.length / weight : null;
  }
  return result;
}

export function alternatives(project) {
  const alternatives = project.type === "quad" ? [
    ["Wider frame", {wheelbase: Math.min(380, project.values.wheelbase + 30)}],
    ["Smaller prop discs", {prop: Math.max(2.5, project.values.prop - 0.5)}],
  ] : [
    ["More wing area", {span: Math.min(1320, project.values.span + 100)}],
    ["Shorter root chord", {chord: Math.max(105, project.values.chord - 15)}],
  ];
  if (project.type === "hybrid") alternatives.push(
    ["Wider lift motor track", {rotorTrack: Math.min(650, project.values.rotorTrack + 50)}]);
  return alternatives.filter(([, settings]) => Object.entries(settings).some(([key, value]) => value !== project.values[key]))
    .map(([label, settings]) => {
      const candidate = {...project, values: {...project.values, ...settings}};
      const model = build(candidate);
      return {label, settings, model, estimate: simulate(candidate, model)};
    });
}
