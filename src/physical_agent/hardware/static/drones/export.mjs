import {printMesh, simulate} from "./model.mjs?v=3";

const utf8 = new TextEncoder();

export function stl(item, printOrientation = true) {
  const triangles = printOrientation ? printMesh(item) : item.triangles;
  const buffer = new Uint8Array(84 + triangles.length * 50);
  const view = new DataView(buffer.buffer);
  buffer.set(utf8.encode("PhysIDE Drones / millimetres / " + item.name).slice(0, 80));
  view.setUint32(80, triangles.length, true);
  let offset = 84;
  for (const [a, b, c] of triangles) {
    const u = b.map((value, i) => value - a[i]), v = c.map((value, i) => value - a[i]);
    const n = [u[1] * v[2] - u[2] * v[1], u[2] * v[0] - u[0] * v[2], u[0] * v[1] - u[1] * v[0]];
    const size = Math.hypot(...n);
    for (const value of [...n.map((axis) => size ? axis / size : 0), ...a, ...b, ...c]) {
      view.setFloat32(offset, value, true);
      offset += 4;
    }
    offset += 2;
  }
  return buffer;
}

const crcTable = Array.from({length: 256}, (_, byte) => {
  let crc = byte;
  for (let bit = 0; bit < 8; bit++) crc = crc & 1 ? 0xedb88320 ^ (crc >>> 1) : crc >>> 1;
  return crc >>> 0;
});

function crc32(bytes) {
  let crc = 0xffffffff;
  for (const byte of bytes) crc = crcTable[(crc ^ byte) & 0xff] ^ (crc >>> 8);
  return (crc ^ 0xffffffff) >>> 0;
}

function record(size, signature, fields, tail = new Uint8Array()) {
  const buffer = new Uint8Array(size + tail.length);
  const view = new DataView(buffer.buffer);
  view.setUint32(0, signature, true);
  for (const [offset, bits, value] of fields) {
    if (bits === 16) view.setUint16(offset, value, true);
    else view.setUint32(offset, value, true);
  }
  buffer.set(tail, size);
  return buffer;
}

// Store method keeps the browser exporter independent of a compression library.
export function zip(files) {
  const chunks = [], directory = [];
  let offset = 0, directorySize = 0;
  for (const [filename, bytes] of files) {
    const name = utf8.encode(filename), crc = crc32(bytes), size = bytes.length;
    const local = record(30, 0x04034b50, [[4, 16, 20], [6, 16, 0x800], [12, 16, 33],
      [14, 32, crc], [18, 32, size], [22, 32, size], [26, 16, name.length]], name);
    const entry = record(46, 0x02014b50, [[4, 16, 20], [6, 16, 20], [8, 16, 0x800], [14, 16, 33],
      [16, 32, crc], [20, 32, size], [24, 32, size], [28, 16, name.length], [42, 32, offset]], name);
    chunks.push(local, bytes);
    directory.push(entry);
    offset += local.length + size;
    directorySize += entry.length;
  }
  return new Blob([...chunks, ...directory, record(22, 0x06054b50, [
    [8, 16, files.length], [10, 16, files.length], [12, 32, directorySize], [16, 32, offset],
  ])], {type: "application/zip"});
}

export async function makePackage(project, model) {
  const lines = model.parts.map(({name}) => [name, 1, "Geometry prototype", `stl/${name}.stl`]);
  const bom = [["Part", "Quantity", "Design record", "File"], ...lines, ...model.bom].map(
    (row) => row.map((field) => '"' + String(field).replaceAll('"', '""') + '"').join(",")).join("\r\n");
  const files = [
    ["project.physide-drone.json", utf8.encode(JSON.stringify(project, null, 2) + "\n")],
    ["parts.csv", utf8.encode(bom + "\r\n")],
    ["checks.json", utf8.encode(JSON.stringify({checks: model.checks,
      prototype_estimates: simulate(project, model), physical_validation: false}, null, 2) + "\n")],
    ["README.txt", utf8.encode([
      "PhysIDE Drones / Geometry prototype",
      "",
      "Import the individual STLs into your slicer in millimetres. Each file sits on its own print bed origin.",
      "Import assembly.stl into Franklin Studio for a mesh reference in assembled coordinates.",
      "Reopen the project JSON in PhysIDE Drones to edit the parameters.",
      "",
      "Review checks.json and parts.csv before printing. The shell wall setting controls a scaled",
      "inner contour on airfoils, so local thickness varies. Slicer walls, support and material need review.",
      "Airframe shells, control surfaces and individual mounting plates are prototypes.",
      "Hinges, spar placement, servo linkage and structural joinery need to be specified and tested.",
      "Review component compatibility, material strength and flight behavior on the physical build.",
      "physical_validation=false",
      "",
    ].join("\n"))],
    ["assembly.stl", stl({name: "assembly", triangles: model.parts.flatMap((item) => item.triangles)}, false)],
    ...model.parts.map((item) => [`stl/${item.name}.stl`, stl(item)]),
  ];
  const checksums = await Promise.all(files.map(async ([name, bytes]) => {
    const hash = new Uint8Array(await crypto.subtle.digest("SHA-256", bytes));
    return Array.from(hash, (value) => value.toString(16).padStart(2, "0")).join("") + "  " + name;
  }));
  files.push(["SHA256SUMS", utf8.encode(checksums.join("\n") + "\n")]);
  return zip(files);
}
