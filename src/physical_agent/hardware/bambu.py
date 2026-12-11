"""3MF export and Bambu Lab dispatch, over the local network.

Bambu printers do not want a bare .gcode file. Their native unit is a **3MF
project** — a zip holding the model, per-object print settings and a plate
layout — and the machine talks two protocols on the LAN: FTPS on 990 to put the
file on its SD card, and MQTT over TLS on 8883 to tell it to print. Both work
in LAN mode with nothing but the printer's access code, so the whole path stays
local. No cloud account, no backend.

This writes real 3MF (the OPC zip layout with the 3D Manufacturing Format
namespace, not a renamed STL) and drives that dispatch.

The refusal still comes first
-----------------------------
Everything here goes through :mod:`gcode`'s printability refusals before a byte
is written. A part that has never been DFM-screened does not reach a printer,
because the moment a file is on an SD card the next step costs filament and
hours. `force=True` exists and stamps the file as unverified.
"""

from __future__ import annotations

from ..harness_gate import gated

import hashlib
import zipfile
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

CONTENT_TYPES = """<?xml version="1.0" encoding="UTF-8"?>
<Types xmlns="http://schemas.openxmlformats.org/package/2006/content-types">
 <Default Extension="rels" ContentType="application/vnd.openxmlformats-package.relationships+xml"/>
 <Default Extension="model" ContentType="application/vnd.ms-package.3dmanufacturing-3dmodel+xml"/>
 <Default Extension="gcode" ContentType="text/x.gcode"/>
 <Default Extension="png" ContentType="image/png"/>
</Types>"""

RELS = """<?xml version="1.0" encoding="UTF-8"?>
<Relationships xmlns="http://schemas.openxmlformats.org/package/2006/relationships">
 <Relationship Target="/3D/3dmodel.model" Id="rel-1"
  Type="http://schemas.microsoft.com/3dmanufacturing/2013/01/3dmodel"/>
</Relationships>"""


@dataclass
class Dispatch:
    """What was sent where, or why it was not."""

    part: str = ""
    printer: str = ""
    path: str = ""
    sent: bool = False
    refused_because: list[str] = field(default_factory=list)
    sha256: str = ""
    note: str = ""

    def render(self) -> str:
        if self.refused_because and not self.sent:
            return f"  {self.part} -> REFUSED: {'; '.join(self.refused_because)}"
        where = self.printer or self.path
        return f"  {self.part} -> {where} ({self.sha256[:12]}){' ' + self.note if self.note else ''}"


def _model_xml(name: str, points: Any, faces: Any, unit: str = "millimeter") -> str:
    """The 3MF model part: vertices and triangles in an OPC-packaged XML."""

    vertices = "\n".join(
        f'    <vertex x="{p[0] * 1000:.4f}" y="{p[1] * 1000:.4f}" z="{p[2] * 1000:.4f}"/>'
        for p in points)
    triangles = "\n".join(
        f'    <triangle v1="{int(f[0])}" v2="{int(f[1])}" v3="{int(f[2])}"/>'
        for f in faces)
    return f"""<?xml version="1.0" encoding="UTF-8"?>
<model unit="{unit}" xml:lang="en-US"
       xmlns="http://schemas.microsoft.com/3dmanufacturing/core/2015/02">
 <metadata name="Application">Franklin</metadata>
 <metadata name="Title">{name}</metadata>
 <resources>
  <object id="1" type="model">
   <mesh>
    <vertices>
{vertices}
    </vertices>
    <triangles>
{triangles}
    </triangles>
   </mesh>
  </object>
 </resources>
 <build>
  <item objectid="1"/>
 </build>
</model>"""


@gated("physical_agent.hardware.bambu.export_3mf")
def export_3mf(assembly: Any, instance_id: str, path: str | Path, *,
               machine: str = "bambu_x1c", include_gcode: bool = True,
               force: bool = False) -> Dispatch:
    """Write a real 3MF project for one part, with its G-code inside.

    Bambu Studio and Orca both open this; a plain STL renamed .3mf does not
    carry plate settings and will not.
    """

    from .gcode import MACHINES, printability_refusals, slice_part

    target = MACHINES.get(machine)
    if target is None:
        raise ValueError(f"unknown machine {machine!r}; expected {sorted(MACHINES)}")
    report = Dispatch(part=instance_id, printer=target.name, path=str(path))

    refusals = printability_refusals(assembly, instance_id, target)
    if refusals and not force:
        report.refused_because = refusals
        return report

    mesh = assembly.instance(instance_id).part.mesh()
    points, faces = mesh.as_arrays()
    model = _model_xml(instance_id, points, faces)

    destination = Path(path)
    destination.parent.mkdir(parents=True, exist_ok=True)
    with zipfile.ZipFile(destination, "w", zipfile.ZIP_DEFLATED) as archive:
        archive.writestr("[Content_Types].xml", CONTENT_TYPES)
        archive.writestr("_rels/.rels", RELS)
        archive.writestr("3D/3dmodel.model", model)
        if include_gcode:
            gcode, _ = slice_part(assembly, instance_id, machine=machine, force=True)
            archive.writestr(f"Metadata/plate_1.gcode", gcode)
        archive.writestr("Metadata/franklin.txt",
                         f"part={instance_id}\nassembly={getattr(assembly,'id','')}\n"
                         f"machine={target.name}\n"
                         f"verified={'NO - forced' if refusals else 'yes'}\n")

    report.sent = True
    report.sha256 = hashlib.sha256(destination.read_bytes()).hexdigest()
    if refusals:
        report.refused_because = [f"OVERRIDDEN: {r}" for r in refusals]
        report.note = "UNVERIFIED"
    return report


@gated("physical_agent.hardware.bambu.send_to_printer")
def send_to_printer(file: str | Path, *, host: str, access_code: str,
                    serial: str, start: bool = False,
                    timeout_s: float = 60.0) -> dict[str, Any]:
    """Upload to a Bambu printer over LAN, and optionally start the print.

    Two protocols, both local: implicit FTPS on 990 puts the file on the SD
    card, MQTT over TLS on 8883 issues the print command. LAN mode has to be
    enabled on the printer and the access code comes off its screen.

    Starting a print is a physical action that consumes material and runs a
    heater unattended, so ``start`` defaults to False: upload is safe, printing
    is a decision. Never call this with ``start=True`` on behalf of someone who
    did not ask for it.
    """

    import json
    import ssl

    source = Path(file)
    if not source.is_file():
        return {"ok": False, "error": f"no such file: {source}"}

    result: dict[str, Any] = {"file": str(source), "host": host,
                              "uploaded": False, "started": False}
    try:
        from ftplib import FTP_TLS

        class ImplicitFTPS(FTP_TLS):
            """Bambu speaks implicit FTPS; ftplib only does explicit."""

            def __init__(self, *args: Any, **kwargs: Any) -> None:
                self._sock = None
                super().__init__(*args, **kwargs)

            @property
            def sock(self) -> Any:
                return self._sock

            @sock.setter
            def sock(self, value: Any) -> None:
                if value is not None and not isinstance(value, ssl.SSLSocket):
                    value = self.context.wrap_socket(value, server_hostname=host)
                self._sock = value

        context = ssl.create_default_context()
        context.check_hostname = False
        context.verify_mode = ssl.CERT_NONE
        ftp = ImplicitFTPS(context=context)
        ftp.connect(host=host, port=990, timeout=timeout_s)
        ftp.login("bblp", access_code)
        ftp.prot_p()
        with source.open("rb") as handle:
            ftp.storbinary(f"STOR /{source.name}", handle)
        ftp.quit()
        result["uploaded"] = True
    except Exception as exc:                                  # noqa: BLE001
        result["error"] = f"upload failed: {type(exc).__name__}: {exc}"[:200]
        return result

    if not start:
        result["ok"] = True
        result["note"] = ("uploaded only. Printing is a physical action and is "
                          "not started unless explicitly asked for.")
        return result

    try:
        import paho.mqtt.client as mqtt            # type: ignore

        payload = {"print": {"sequence_id": "0", "command": "project_file",
                             "param": "Metadata/plate_1.gcode",
                             "subtask_name": source.stem,
                             "url": f"file:///sdcard/{source.name}",
                             "timelapse": False, "bed_leveling": True,
                             "use_ams": False}}
        client = mqtt.Client()
        client.username_pw_set("bblp", access_code)
        client.tls_set(cert_reqs=ssl.CERT_NONE)
        client.tls_insecure_set(True)
        client.connect(host, 8883, int(timeout_s))
        client.publish(f"device/{serial}/request", json.dumps(payload))
        client.disconnect()
        result["started"] = True
        result["ok"] = True
    except ImportError:
        result["ok"] = True
        result["error"] = ("uploaded, but paho-mqtt is not installed so the "
                           "print was not started: pip install paho-mqtt")
    except Exception as exc:                                  # noqa: BLE001
        result["ok"] = True
        result["error"] = f"uploaded, start failed: {type(exc).__name__}: {exc}"[:160]
    return result


__all__ = ["Dispatch", "export_3mf", "send_to_printer"]
