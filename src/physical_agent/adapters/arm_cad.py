"""Parametric CadQuery geometry and robot-model export for the planar arm."""

from __future__ import annotations

from dataclasses import dataclass
import hashlib
import importlib
import json
import math
from pathlib import Path
from typing import Any, Callable, Mapping, Sequence
import xml.etree.ElementTree as ET

from physical_agent.agent.design import DesignGoal, DesignProposal
from physical_agent.adapters.planar_arm import solve_planar_ik


class ArmCadUnavailable(RuntimeError):
    """Exact CAD was requested but the optional kernel is unavailable."""


@dataclass(frozen=True)
class RigidTransform:
    translation_m: tuple[float, float, float]
    rotation_z_rad: float = 0.0

    def as_dict(self) -> dict[str, Any]:
        return {"translation_m": list(self.translation_m), "rotation_z_rad": self.rotation_z_rad}


@dataclass(frozen=True)
class ArmPartSpec:
    part_id: str
    role: str
    builder: str
    parameters_m: Mapping[str, float]
    transform: RigidTransform
    material: str
    color_hex: str
    collision: Mapping[str, Any]

    def as_dict(self) -> dict[str, Any]:
        return {
            "part_id": self.part_id, "role": self.role, "builder": self.builder,
            "parameters_m": dict(self.parameters_m), "transform": self.transform.as_dict(),
            "material": self.material, "color_hex": self.color_hex,
            "collision": dict(self.collision),
        }


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _write_json(path: Path, payload: Mapping[str, Any]) -> Path:
    path.write_text(json.dumps(payload, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    return path


def _cadquery() -> Any:
    try:
        return importlib.import_module("cadquery")
    except ImportError as exc:
        raise ArmCadUnavailable(
            "CadQuery is unavailable; install the optional 'cad' dependency to emit STEP geometry"
        ) from exc


def _mm(value_m: float) -> float:
    return float(value_m) * 1000.0


def _pose(goal: DesignGoal, proposal: DesignProposal) -> tuple[float, float]:
    ik = solve_planar_ik(proposal.parameters, base_m=goal.base_m, target_m=goal.target_m)
    if ik is None or not ik.get("within_joint_limits", False):
        return 0.0, 0.0
    return float(ik["q1_rad"]), float(ik["q2_rad"])


def arm_part_specs(
    goal: DesignGoal | Mapping[str, Any], proposal: DesignProposal | Mapping[str, Any]
) -> list[ArmPartSpec]:
    """Return the complete SI-unit parametric assembly definition."""
    typed_goal = goal if isinstance(goal, DesignGoal) else DesignGoal.model_validate(goal)
    typed = proposal if isinstance(proposal, DesignProposal) else DesignProposal.model_validate(proposal)
    p = typed.parameters
    q1, q2 = _pose(typed_goal, typed)
    base = tuple(float(v) for v in typed_goal.base_m)
    section, l1, l2 = float(p.link_section_m), float(p.l1_m), float(p.l2_m)
    base_size = tuple(float(v) for v in p.base_size_m)
    elbow = (base[0] + l1 * math.cos(q1), base[1] + l1 * math.sin(q1), base[2])
    tool_angle = q1 + q2
    wrist = (elbow[0] + l2 * math.cos(tool_angle), elbow[1] + l2 * math.sin(tool_angle), base[2])
    link1_w, link1_h = max(section * 1.55, .029), max(section * .55, .010)
    link2_w, link2_h = max(section * 1.30, .024), max(section * .48, .008)
    hub_r, bore_r = max(section * .78, .015), max(section * .18, .0035)
    palm_l, palm_w, palm_h = max(section * 2.15, .043), max(section * 1.9, .038), max(section * .65, .013)
    tool_center = (wrist[0] + palm_l * .5 * math.cos(tool_angle), wrist[1] + palm_l * .5 * math.sin(tool_angle), wrist[2])
    normal = (-math.sin(tool_angle), math.cos(tool_angle), 0.0)
    jaw_offset, jaw_l, jaw_w, jaw_h = palm_w * .38, max(section * 2.2, .044), max(section * .32, .006), max(section * .55, .011)

    def box(size: Sequence[float]) -> dict[str, Any]:
        return {"primitive": "box", "size_m": [float(v) for v in size], "status": "estimated", "basis": "conservative_parametric_envelope"}

    def cylinder(radius: float, length: float) -> dict[str, Any]:
        return {"primitive": "cylinder", "radius_m": radius, "length_m": length, "axis": [0, 0, 1], "status": "estimated", "basis": "conservative_parametric_envelope"}

    aluminum, steel = "6061-T6 aluminum (assumed)", "tool steel (assumed)"
    polymer = "engineering polymer (assumed)"
    base_bottom = base[2] - base_size[2]
    motor_42 = {"length": .042, "width": .042, "depth": .038, "flange": .004, "shaft_radius": .0025, "shaft_length": .012, "corner_radius": .003}
    motor_35 = {"length": .035, "width": .035, "depth": .028, "flange": .0035, "shaft_radius": .0025, "shaft_length": .010, "corner_radius": .0026}
    shoulder_motor_z = base[2] - motor_42["depth"] - motor_42["flange"]
    elbow_motor_z = elbow[2] - motor_35["depth"] - motor_35["flange"]
    bearing = {"outer_radius": hub_r * .68, "inner_radius": bore_r, "height": .005}
    shaft = {"radius": bore_r * .88, "length": .026}
    specs = [
        ArmPartSpec("base_plate", "base", "base", {"length": base_size[0]*1.35, "width": base_size[1]*1.25, "height": .008, "hole_radius": .0032}, RigidTransform((base[0], base[1], base_bottom)), aluminum, "#3D4448", box((base_size[0]*1.35, base_size[1]*1.25, .008))),
        ArmPartSpec("shoulder_motor", "actuator", "motor", motor_42, RigidTransform((base[0], base[1], shoulder_motor_z)), "42 mm stepper envelope (estimated)", "#343A3D", box((.042, .042, .054))),
        ArmPartSpec("shoulder_gearbox", "transmission", "gearbox", {"outer_radius": hub_r, "boss_radius": hub_r*.62, "height": .012, "bore_radius": bore_r, "bolt_radius": .0016}, RigidTransform((base[0], base[1], base[2]-.005)), "planetary gearbox envelope (estimated)", "#A46F3E", cylinder(hub_r, .012)),
        ArmPartSpec("shoulder_bearing", "bearing", "bearing", bearing, RigidTransform((base[0], base[1], base[2]+.002)), "bearing steel (estimated)", "#C4C9C8", cylinder(bearing["outer_radius"], bearing["height"])),
        ArmPartSpec("shoulder_shaft", "shaft", "shaft", shaft, RigidTransform(base), steel, "#D7DAD9", cylinder(shaft["radius"], shaft["length"])),
        ArmPartSpec("arm_link_1", "structural_link", "link", {"length": l1, "width": link1_w, "height": link1_h, "bore_radius": bore_r, "window_count": 2}, RigidTransform(base, q1), aluminum, "#82949B", box((l1, link1_w, link1_h))),
        ArmPartSpec("elbow_motor", "actuator", "motor", motor_35, RigidTransform((elbow[0], elbow[1], elbow_motor_z), q1), "35 mm stepper envelope (estimated)", "#30373A", box((.035, .035, .042))),
        ArmPartSpec("elbow_gearbox", "transmission", "gearbox", {"outer_radius": hub_r*.88, "boss_radius": hub_r*.55, "height": .010, "bore_radius": bore_r, "bolt_radius": .0014}, RigidTransform((elbow[0], elbow[1], elbow[2]-.003)), "planetary gearbox envelope (estimated)", "#9A673A", cylinder(hub_r*.88, .010)),
        ArmPartSpec("elbow_bearing", "bearing", "bearing", {**bearing, "outer_radius": hub_r*.58}, RigidTransform((elbow[0], elbow[1], elbow[2]+.003)), "bearing steel (estimated)", "#C4C9C8", cylinder(hub_r*.58, bearing["height"])),
        ArmPartSpec("elbow_shaft", "shaft", "shaft", shaft, RigidTransform(elbow), steel, "#D7DAD9", cylinder(shaft["radius"], shaft["length"])),
        ArmPartSpec("arm_link_2", "structural_link", "link", {"length": l2, "width": link2_w, "height": link2_h, "bore_radius": bore_r*.85, "window_count": 3}, RigidTransform(elbow, tool_angle), aluminum, "#A7B280", box((l2, link2_w, link2_h))),
        ArmPartSpec("wrist_bearing", "bearing", "bearing", {"outer_radius": hub_r*.46, "inner_radius": bore_r*.65, "height": .0045}, RigidTransform(wrist), "bearing steel (estimated)", "#C4C9C8", cylinder(hub_r*.46, .0045)),
        ArmPartSpec("wrist_servo", "actuator", "servo", {"length": .028, "width": .014, "height": .024, "ear_length": .035, "ear_height": .003, "shaft_radius": .0024}, RigidTransform((wrist[0], wrist[1], wrist[2]-.012), tool_angle), "micro-servo envelope (estimated)", "#23282B", box((.035, .014, .027))),
        ArmPartSpec("gripper_palm", "end_effector", "palm", {"length": palm_l, "width": palm_w, "height": palm_h, "mount_radius": bore_r}, RigidTransform(wrist, tool_angle), aluminum, "#C45A3C", box((palm_l, palm_w, palm_h))),
    ]
    for side, sign in (("left", 1), ("right", -1)):
        center = (tool_center[0] + sign*normal[0]*jaw_offset, tool_center[1] + sign*normal[1]*jaw_offset, tool_center[2])
        specs.append(ArmPartSpec(f"gripper_jaw_{side}", "end_effector", "jaw", {"length": jaw_l, "width": jaw_w, "height": jaw_h}, RigidTransform(center, tool_angle), steel, "#252A2D", box((jaw_l, jaw_w, jaw_h))))
        pad_center = (center[0] + math.cos(tool_angle)*(jaw_l-.008), center[1] + math.sin(tool_angle)*(jaw_l-.008), center[2]+jaw_h*.36)
        specs.append(ArmPartSpec(f"gripper_pad_{side}", "contact_pad", "pad", {"length": .013, "width": jaw_w*1.22, "height": jaw_h*.95, "groove_count": 3}, RigidTransform(pad_center, tool_angle), polymer, "#111516", box((.013, jaw_w*1.22, jaw_h*.95))))
    bolt_offset_x, bolt_offset_y = base_size[0]*.49, base_size[1]*.44
    for index, (sx, sy) in enumerate(((-1,-1),(-1,1),(1,-1),(1,1)), start=1):
        point = (base[0]+sx*bolt_offset_x, base[1]+sy*bolt_offset_y, base_bottom+.006)
        specs.append(ArmPartSpec(f"base_fastener_{index}", "fastener", "bolt", {"shaft_radius": .0024, "shaft_length": .014, "head_radius": .0044, "head_height": .0032}, RigidTransform(point), steel, "#BFC4C3", cylinder(.0044, .0172)))
    return specs


def _build_base(cq: Any, p: Mapping[str, float]) -> Any:
    length, width, height, hole_r = (_mm(p[k]) for k in ("length", "width", "height", "hole_radius"))
    body = cq.Workplane("XY").box(length, width, height, centered=(True, True, False))
    points = [(sx*length*.38, sy*width*.38) for sx in (-1, 1) for sy in (-1, 1)]
    body = body.faces(">Z").workplane().pushPoints(points).hole(hole_r*2)
    center_bore = cq.Workplane("XY").circle(max(hole_r*1.8, 5)).extrude(height*2)
    rail_a = cq.Workplane("XY").box(length*.72, 2.2, 1.2, centered=(True, True, False)).translate((0, width*.33, height))
    rail_b = cq.Workplane("XY").box(length*.72, 2.2, 1.2, centered=(True, True, False)).translate((0, -width*.33, height))
    return body.cut(center_bore).union(rail_a).union(rail_b)


def _build_link(cq: Any, p: Mapping[str, float]) -> Any:
    length, width, height, bore = (_mm(p[k]) for k in ("length", "width", "height", "bore_radius"))
    radius = width*.5
    core = cq.Workplane("XY").box(max(length-2*radius, .5), width, height, centered=(False, True, True)).translate((radius, 0, 0))
    ends = cq.Workplane("XY").center(radius, 0).circle(radius).extrude(height*.5, both=True).union(cq.Workplane("XY").center(length-radius, 0).circle(radius).extrude(height*.5, both=True))
    bores = cq.Workplane("XY").center(radius, 0).circle(bore).extrude(height, both=True).union(cq.Workplane("XY").center(length-radius, 0).circle(bore).extrude(height, both=True))
    solid = core.union(ends).cut(bores)
    window_count = max(1, int(p.get("window_count", 2)))
    usable = max(length - 4.6*radius, width)
    gap = max(radius*.34, 1.5)
    window_l = max((usable-gap*(window_count-1))/window_count, width*.58)
    cursor = 2.3*radius
    for _ in range(window_count):
        pocket = cq.Workplane("XY").box(window_l, width*.48, height*2.2, centered=(False, True, True)).translate((cursor, 0, 0))
        solid = solid.cut(pocket)
        cursor += window_l + gap
    top_rib = cq.Workplane("XY").box(max(length-3.4*radius, 1), width*.11, height*.22, centered=(False, True, False)).translate((1.7*radius, width*.34, height*.5))
    bottom_rib = cq.Workplane("XY").box(max(length-3.4*radius, 1), width*.11, height*.22, centered=(False, True, False)).translate((1.7*radius, -width*.34, height*.5))
    return solid.union(top_rib).union(bottom_rib)


def _build_hub(cq: Any, p: Mapping[str, float]) -> Any:
    radius, height, bore = (_mm(p[k]) for k in ("radius", "height", "bore_radius"))
    return cq.Workplane("XY").circle(radius).extrude(height*.5, both=True).cut(cq.Workplane("XY").circle(bore).extrude(height, both=True))


def _build_palm(cq: Any, p: Mapping[str, float]) -> Any:
    length, width, height, mount = (_mm(p[k]) for k in ("length", "width", "height", "mount_radius"))
    body = cq.Workplane("XY").box(length, width, height, centered=(False, True, True))
    return body.cut(cq.Workplane("XY").center(mount*1.8, 0).circle(mount).extrude(height, both=True))


def _build_jaw(cq: Any, p: Mapping[str, float]) -> Any:
    length, width, height = (_mm(p[k]) for k in ("length", "width", "height"))
    beam = cq.Workplane("XY").box(length, width, height, centered=(False, True, True))
    finger = cq.Workplane("XY").box(height, width, height*1.8, centered=(False, True, False)).translate((length-height, 0, -height*.5))
    return beam.union(finger)


def _build_motor(cq: Any, p: Mapping[str, float]) -> Any:
    length, width, depth, flange, shaft_r, shaft_l, corner_r = (
        _mm(p[k]) for k in ("length", "width", "depth", "flange", "shaft_radius", "shaft_length", "corner_radius")
    )
    body = cq.Workplane("XY").box(length*.91, width*.91, depth, centered=(True, True, False))
    front = cq.Workplane("XY").box(length, width, flange, centered=(True, True, False)).translate((0, 0, depth))
    rear = cq.Workplane("XY").box(length*.96, width*.96, flange*.65, centered=(True, True, False)).translate((0, 0, -flange*.65))
    boss = cq.Workplane("XY").circle(min(length,width)*.17).extrude(flange*.9).translate((0,0,depth+flange))
    shaft = cq.Workplane("XY").circle(shaft_r).extrude(shaft_l).translate((0,0,depth+flange))
    solid = body.union(front).union(rear).union(boss).union(shaft)
    inset_x, inset_y = length*.38, width*.38
    corner_holes = cq.Workplane("XY").pushPoints([(sx*inset_x,sy*inset_y) for sx in (-1,1) for sy in (-1,1)]).circle(corner_r*.42).extrude(flange*3).translate((0,0,depth-flange))
    solid = solid.cut(corner_holes)
    for band in (.22,.46,.70):
        groove = cq.Workplane("XY").box(length*.94, width*.94, .75, centered=(True,True,False)).translate((0,0,depth*band))
        solid = solid.cut(groove)
    return solid


def _build_gearbox(cq: Any, p: Mapping[str, float]) -> Any:
    outer, boss, height, bore, bolt = (_mm(p[k]) for k in ("outer_radius","boss_radius","height","bore_radius","bolt_radius"))
    shell = cq.Workplane("XY").circle(outer).extrude(height*.5,both=True)
    front = cq.Workplane("XY").circle(boss).extrude(height*.18).translate((0,0,height*.5))
    solid = shell.union(front).cut(cq.Workplane("XY").circle(bore).extrude(height*2,both=True))
    radius = (outer+boss)*.48
    holes = cq.Workplane("XY").pushPoints([(radius*math.cos(a),radius*math.sin(a)) for a in (0,math.pi*.5,math.pi,math.pi*1.5)]).circle(bolt).extrude(height*2,both=True)
    return solid.cut(holes)


def _build_bearing(cq: Any, p: Mapping[str, float]) -> Any:
    outer, inner, height = (_mm(p[k]) for k in ("outer_radius","inner_radius","height"))
    ring = cq.Workplane("XY").circle(outer).circle(inner).extrude(height*.5,both=True)
    race_a = cq.Workplane("XY").circle(outer*.82).circle(inner*1.15).extrude(height*.12).translate((0,0,height*.5))
    race_b = cq.Workplane("XY").circle(outer*.82).circle(inner*1.15).extrude(height*.12).translate((0,0,-height*.62))
    return ring.union(race_a).union(race_b)


def _build_shaft(cq: Any, p: Mapping[str, float]) -> Any:
    radius, length = (_mm(p[k]) for k in ("radius","length"))
    shaft = cq.Workplane("XY").circle(radius).extrude(length*.5,both=True)
    flat = cq.Workplane("XY").box(radius*.55,radius*2.2,length*1.2,centered=(False,True,True)).translate((radius*.63,0,0))
    return shaft.cut(flat)


def _build_servo(cq: Any, p: Mapping[str, float]) -> Any:
    length,width,height,ear_l,ear_h,shaft_r = (_mm(p[k]) for k in ("length","width","height","ear_length","ear_height","shaft_radius"))
    body = cq.Workplane("XY").box(length,width,height,centered=(False,True,True))
    ears = cq.Workplane("XY").box(ear_l,width*1.22,ear_h,centered=(False,True,True)).translate(((length-ear_l)*.5,0,height*.34))
    cap = cq.Workplane("XY").box(length*.82,width*1.04,ear_h,centered=(False,True,True)).translate((length*.09,0,height*.5))
    shaft = cq.Workplane("XY").center(length*.72,0).circle(shaft_r).extrude(height*.16).translate((0,0,height*.5))
    return body.union(ears).union(cap).union(shaft)


def _build_bolt(cq: Any, p: Mapping[str, float]) -> Any:
    shaft_r,shaft_l,head_r,head_h = (_mm(p[k]) for k in ("shaft_radius","shaft_length","head_radius","head_height"))
    shaft = cq.Workplane("XY").circle(shaft_r).extrude(shaft_l)
    head = cq.Workplane("XY").polygon(6,head_r*2).extrude(head_h).translate((0,0,shaft_l))
    recess = cq.Workplane("XY").polygon(6,head_r*.72).extrude(head_h*.55).translate((0,0,shaft_l+head_h*.55))
    return shaft.union(head).cut(recess)


def _build_pad(cq: Any, p: Mapping[str, float]) -> Any:
    length,width,height = (_mm(p[k]) for k in ("length","width","height"))
    body = cq.Workplane("XY").box(length,width,height,centered=(False,True,True))
    count=max(1,int(p.get("groove_count",3)))
    for index in range(count):
        x=length*(index+1)/(count+1)
        groove=cq.Workplane("XY").box(.7,width*1.4,height*.22,centered=(True,True,True)).translate((x,0,height*.42))
        body=body.cut(groove)
    return body


_BUILDERS: Mapping[str, Callable[[Any, Mapping[str, float]], Any]] = {
    "base": _build_base, "link": _build_link, "hub": _build_hub,
    "palm": _build_palm, "jaw": _build_jaw, "motor": _build_motor,
    "gearbox": _build_gearbox, "bearing": _build_bearing, "shaft": _build_shaft,
    "servo": _build_servo, "bolt": _build_bolt, "pad": _build_pad,
}


def _world_model(cq: Any, model: Any, transform: RigidTransform) -> Any:
    angle_deg = math.degrees(transform.rotation_z_rad)
    if abs(angle_deg) > 1e-12:
        model = model.rotate((0, 0, 0), (0, 0, 1), angle_deg)
    return model.translate(tuple(_mm(v) for v in transform.translation_m))


def _xml_text(root: ET.Element) -> str:
    ET.indent(root, space="  ")
    return ET.tostring(root, encoding="unicode", xml_declaration=True) + "\n"


def _inertial(link: ET.Element, mass: float, size: tuple[float, float, float]) -> None:
    node = ET.SubElement(link, "inertial")
    ET.SubElement(node, "origin", {"xyz": "0 0 0", "rpy": "0 0 0"})
    ET.SubElement(node, "mass", {"value": f"{mass:.9g}"})
    x, y, z = size
    ET.SubElement(node, "inertia", {
        "ixx": f"{mass*(y*y+z*z)/12:.9g}", "ixy": "0", "ixz": "0",
        "iyy": f"{mass*(x*x+z*z)/12:.9g}", "iyz": "0",
        "izz": f"{mass*(x*x+y*y)/12:.9g}",
    })


def verify_arm_package_manifest(payload: Mapping[str, Any]) -> dict[str, Any]:
    """Deterministically reject incomplete or internally inconsistent packages."""
    findings: list[dict[str, str]] = []
    units = payload.get("units", {})
    if units.get("system_boundary") != "m" or units.get("cad_kernel") != "mm":
        findings.append({"code": "invalid_unit_boundary", "status": "fail"})
    parts = payload.get("parts", [])
    ids = [str(item.get("part_id", "")) for item in parts if isinstance(item, Mapping)]
    if not ids or "" in ids:
        findings.append({"code": "missing_part_id", "status": "fail"})
    if len(ids) != len(set(ids)):
        findings.append({"code": "duplicate_part_id", "status": "fail"})
    geometry = payload.get("geometry", {})
    kinds = {item.get("kind") for item in payload.get("artifacts", []) if isinstance(item, Mapping)}
    if geometry.get("status") == "generated" and not {"assembly_step", "assembly_stl"}.issubset(kinds):
        findings.append({"code": "generated_geometry_missing_exchange_artifact", "status": "fail"})
    status = payload.get("engineering_status", {})
    for field in ("motor_sizing", "fastener_specification", "manufacturing_tolerances"):
        if status.get(field) not in {"missing", "estimated"}:
            findings.append({"code": f"unsupported_{field}_claim", "status": "fail"})
    if not findings:
        findings.append({"code": "package_contract_complete", "status": "pass"})
    return {"passed": all(item["status"] == "pass" for item in findings), "findings": findings}


def export_robot_models(
    goal: DesignGoal,
    proposal: DesignProposal,
    output_dir: Path,
    *,
    mesh_paths: Mapping[str, str] | None,
) -> dict[str, Any]:
    """Write XML-valid URDF/MJCF; dynamics remain explicitly unverified."""
    p = proposal.parameters
    density, section, l1, l2 = 2700.0, p.link_section_m, p.l1_m, p.l2_m
    records = [
        ("base", "base_plate", tuple(float(v) for v in p.base_size_m), density*math.prod(p.base_size_m)),
        ("link1", "arm_link_1", (l1, section, section), density*l1*section*section*.72),
        ("link2", "arm_link_2", (l2, section*.9, section*.9), density*l2*(section*.9)**2*.72),
        ("tool", "gripper_palm", (section*1.45, section*1.25, section*.7), density*(section*1.45)*(section*1.25)*(section*.7)),
    ]
    masses = {name: mass for name, _, _, mass in records}
    urdf = ET.Element("robot", {"name": f"franklin_{proposal.design_id}"})
    ET.SubElement(urdf, "link", {"name": "world"})
    for name, part, size, mass in records:
        link = ET.SubElement(urdf, "link", {"name": name})
        _inertial(link, mass, size)
        for tag in ("visual", "collision"):
            node = ET.SubElement(link, tag)
            use_mesh = bool(mesh_paths and part in mesh_paths)
            origin = "0 0 0" if use_mesh else f"{size[0]*.5:.9g} 0 0"
            ET.SubElement(node, "origin", {"xyz": origin, "rpy": "0 0 0"})
            geometry = ET.SubElement(node, "geometry")
            if use_mesh:
                ET.SubElement(geometry, "mesh", {"filename": mesh_paths[part], "scale": "0.001 0.001 0.001"})
            else:
                ET.SubElement(geometry, "box", {"size": " ".join(f"{v:.9g}" for v in size)})
    joints = [
        ("world_mount", "fixed", "world", "base", tuple(float(v) for v in goal.base_m), 0.0),
        ("shoulder", "revolute", "base", "link1", (0., 0., 0.), p.joint_limit_deg),
        ("elbow", "revolute", "link1", "link2", (l1, 0., 0.), p.joint_limit_deg),
        ("tool_mount", "fixed", "link2", "tool", (l2, 0., 0.), 0.0),
    ]
    for name, kind, parent, child, xyz, limit_deg in joints:
        joint = ET.SubElement(urdf, "joint", {"name": name, "type": kind})
        ET.SubElement(joint, "parent", {"link": parent})
        ET.SubElement(joint, "child", {"link": child})
        ET.SubElement(joint, "origin", {"xyz": " ".join(f"{v:.9g}" for v in xyz), "rpy": "0 0 0"})
        if kind == "revolute":
            limit = math.radians(limit_deg)
            ET.SubElement(joint, "axis", {"xyz": "0 0 1"})
            ET.SubElement(joint, "limit", {"lower": f"{-limit:.9g}", "upper": f"{limit:.9g}", "effort": "0", "velocity": "0"})
    urdf_path = output_dir / "planar_arm.urdf"
    urdf_path.write_text(_xml_text(urdf), encoding="utf-8")

    mj = ET.Element("mujoco", {"model": f"franklin_{proposal.design_id}"})
    ET.SubElement(mj, "compiler", {"angle": "radian", "coordinate": "local"})
    ET.SubElement(mj, "option", {"gravity": "0 0 -9.81", "timestep": "0.002"})
    world = ET.SubElement(mj, "worldbody")
    base = ET.SubElement(world, "body", {"name": "base", "pos": " ".join(str(float(v)) for v in goal.base_m)})
    ET.SubElement(base, "geom", {"name": "base_collision", "type": "box", "size": " ".join(f"{v*.5:.9g}" for v in p.base_size_m), "mass": f"{masses['base']:.9g}"})
    b1 = ET.SubElement(base, "body", {"name": "link1"})
    limit = math.radians(p.joint_limit_deg)
    ET.SubElement(b1, "joint", {"name": "shoulder", "type": "hinge", "axis": "0 0 1", "range": f"{-limit:.9g} {limit:.9g}"})
    ET.SubElement(b1, "geom", {"name": "link1_collision", "type": "box", "pos": f"{l1*.5:.9g} 0 0", "size": f"{l1*.5:.9g} {section*.5:.9g} {section*.5:.9g}", "mass": f"{masses['link1']:.9g}"})
    b2 = ET.SubElement(b1, "body", {"name": "link2", "pos": f"{l1:.9g} 0 0"})
    ET.SubElement(b2, "joint", {"name": "elbow", "type": "hinge", "axis": "0 0 1", "range": f"{-limit:.9g} {limit:.9g}"})
    ET.SubElement(b2, "geom", {"name": "link2_collision", "type": "box", "pos": f"{l2*.5:.9g} 0 0", "size": f"{l2*.5:.9g} {section*.45:.9g} {section*.45:.9g}", "mass": f"{masses['link2']:.9g}"})
    ET.SubElement(b2, "site", {"name": "tool_center_point", "pos": f"{l2:.9g} 0 0", "size": ".004"})
    mjcf_path = output_dir / "planar_arm.mjcf.xml"
    mjcf_path.write_text(_xml_text(mj), encoding="utf-8")
    ET.parse(urdf_path); ET.parse(mjcf_path)
    dynamics: dict[str, Any]
    try:
        mujoco = importlib.import_module("mujoco")
    except ImportError:
        dynamics = {
            "status": "missing",
            "reason": "optional MuJoCo dependency unavailable",
            "compile_only": False,
            "simulation_steps": 0,
        }
    else:
        try:
            from physical_agent.sim.runtime import MuJoCoRuntime

            runtime = MuJoCoRuntime(
                mjcf_path.read_text(encoding="utf-8"),
                adapter="mujoco_planar_arm_v1",
            )
            model = runtime.model
            data = runtime.data
            runtime.forward()
            runtime.mark_initial_state()
            duration_s = 0.5
            steps = max(1, int(duration_s / float(model.opt.timestep)))
            for _ in range(steps):
                runtime.step()
            tip = mujoco.mj_name2id(
                model, mujoco.mjtObj.mjOBJ_SITE, "tool_center_point"
            )
            tip_pos = (
                [float(v) for v in data.site_xpos[tip]]
                if tip >= 0
                else None
            )
            speed = 0.0
            if model.nv:
                speed = float(
                    sum(float(data.qvel[i]) ** 2 for i in range(model.nv)) ** 0.5
                )
            dynamics = {
                "status": "pass",
                "backend": "mujoco",
                "backend_version": getattr(mujoco, "__version__", "unknown"),
                "nq": int(model.nq),
                "nv": int(model.nv),
                "body_count": int(model.nbody),
                "geometry_count": int(model.ngeom),
                "compile_only": False,
                "simulation_steps": steps,
                "duration_s": duration_s,
                "timestep_s": float(model.opt.timestep),
                "contact_count": int(data.ncon),
                "final_speed_m_s": speed,
                "settled": speed < 0.05,
                "tool_center_point_m": tip_pos,
                "simulation_trace": runtime.trace().as_dict(),
                "fidelity": "estimated",
                "note": (
                    "gravity settle under MuJoCo; not calibrated dynamics"
                ),
            }
        except Exception as exc:  # pragma: no cover - version-specific kernel diagnostics
            dynamics = {
                "status": "fail",
                "backend": "mujoco",
                "detail": str(exc),
                "compile_only": False,
                "simulation_steps": 0,
            }
    return {
        "status": "structurally_valid", "dynamics_validation": dynamics,
        "inertial_parameters": {"status": "estimated", "density_kg_m3": density, "basis": "assumed_6061_density_and_parametric_envelopes", "masses_kg": masses},
        "artifacts": [
            {"kind": "urdf", "path": urdf_path.name, "sha256": _sha256(urdf_path)},
            {"kind": "mjcf", "path": mjcf_path.name, "sha256": _sha256(mjcf_path)},
        ],
    }


def generate_parametric_arm_package(
    goal: DesignGoal | Mapping[str, Any],
    proposal: DesignProposal | Mapping[str, Any],
    output_dir: str | Path,
    *, require_cadquery: bool = False,
) -> dict[str, Any]:
    """Generate exact B-rep/mesh assets plus robot exchange models."""
    typed_goal = goal if isinstance(goal, DesignGoal) else DesignGoal.model_validate(goal)
    typed = proposal if isinstance(proposal, DesignProposal) else DesignProposal.model_validate(proposal)
    output = Path(output_dir).resolve()
    if output.exists() and not output.is_dir():
        raise ValueError(f"CAD output is not a directory: {output}")
    output.mkdir(parents=True, exist_ok=True)
    if output.is_symlink():
        raise ValueError("CAD output directory cannot be a symlink")
    parts_dir = output / "parts"; parts_dir.mkdir(exist_ok=True)
    specs = arm_part_specs(typed_goal, typed)
    manifest: dict[str, Any] = {
        "schema_version": "1.0", "design_id": typed.design_id,
        "proposal_sha256": typed.proposal_sha256, "seed": typed.seed,
        "units": {"system_boundary": "m", "cad_kernel": "mm", "source_unit_retained": True},
        "geometry": {"status": "missing", "backend": "cadquery", "reason": None},
        "parts": [spec.as_dict() for spec in specs], "artifacts": [],
        "human_review_status": "required",
        "engineering_status": {"kinematics": "verified_by_planar_adapter", "geometry": "generated_not_tolerance_verified", "motor_sizing": "missing", "fastener_specification": "missing", "manufacturing_tolerances": "missing"},
    }
    meshes: dict[str, str] | None = None
    try:
        cq = _cadquery()
    except ArmCadUnavailable as exc:
        if require_cadquery: raise
        manifest["geometry"]["reason"] = str(exc)
    else:
        meshes, world_models, part_records = {}, [], []
        for spec in specs:
            model = _BUILDERS[spec.builder](cq, spec.parameters_m)
            step_path, stl_path = parts_dir/f"{spec.part_id}.step", parts_dir/f"{spec.part_id}.stl"
            cq.exporters.export(model, str(step_path))
            cq.exporters.export(model, str(stl_path), tolerance=.08, angularTolerance=.08)
            meshes[spec.part_id] = f"parts/{stl_path.name}"
            world_models.append(_world_model(cq, model, spec.transform))
            part_records.append({"part_id": spec.part_id, "step": {"path": f"parts/{step_path.name}", "sha256": _sha256(step_path), "size_bytes": step_path.stat().st_size}, "stl": {"path": f"parts/{stl_path.name}", "sha256": _sha256(stl_path), "size_bytes": stl_path.stat().st_size}})
        compound = world_models[0]
        for model in world_models[1:]: compound = compound.union(model)
        assembly_step, assembly_stl = output/"planar_arm_assembly.step", output/"planar_arm_assembly.stl"
        cq.exporters.export(compound, str(assembly_step))
        cq.exporters.export(compound, str(assembly_stl), tolerance=.08, angularTolerance=.08)
        manifest["geometry"] = {"status": "generated", "backend": "cadquery", "backend_version": getattr(cq, "__version__", "unknown"), "representation": "exact_brep_step_and_tessellated_stl", "validation": "kernel_export_completed", "determinism": "seed_and_artifact_hash_recorded; kernel serialization may vary by version"}
        manifest["part_artifacts"] = part_records
        manifest["artifacts"].extend([
            {"kind": "assembly_step", "path": assembly_step.name, "sha256": _sha256(assembly_step), "size_bytes": assembly_step.stat().st_size},
            {"kind": "assembly_stl", "path": assembly_stl.name, "sha256": _sha256(assembly_stl), "size_bytes": assembly_stl.stat().st_size, "display_asset": True, "source_unit": "mm"},
        ])
    models = export_robot_models(typed_goal, typed, output, mesh_paths=meshes)
    manifest["robot_models"] = models; manifest["artifacts"].extend(models["artifacts"])
    manifest["package_validation"] = verify_arm_package_manifest(manifest)
    manifest_path = output/"manifest.json"; _write_json(manifest_path, manifest)
    return {**manifest, "manifest": {"path": manifest_path.name, "sha256": _sha256(manifest_path)}}
