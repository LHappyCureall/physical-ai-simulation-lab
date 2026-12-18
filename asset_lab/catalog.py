"""Procedural rigid assets. Geometry, inertia, viewport and both writers share one model."""
from __future__ import annotations

import argparse
from dataclasses import asdict, dataclass
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import json
from math import isfinite, prod
from pathlib import Path
from urllib.parse import parse_qsl
from xml.etree import ElementTree as ET

DEFAULTS = {
    "crate": (.58, .38, .32, 3.6),
    "worktable": (1.36, .72, .84, 32.),
    "shelving": (.96, .42, 1.58, 26.),
}
FIELDS = ("width", "depth", "height", "mass")
V3 = tuple[float, float, float]
TEAL, BALTIC, WOOD, AMBER = "#197568", "#243d44", "#d4a675", "#df6736"


def _nums(values, sep=" "):
    return sep.join(f"{n:.12g}" for n in values)


def _rgb(color):
    # Display colours are sRGB. USD displayColor stores linear RGB.
    return tuple(((int(color[i:i+2], 16) / 255 + .055) / 1.055) ** 2.4
                 for i in (1, 3, 5))


@dataclass(frozen=True)
class Box:
    name: str
    center: V3
    size: V3
    color: str


@dataclass(frozen=True)
class Asset:
    kind: str
    width: float
    depth: float
    height: float
    mass: float
    boxes: tuple[Box, ...]
    com: V3
    inertia: V3

    def usda(self):
        def vec(v):
            return "(" + _nums(v, ", ") + ")"

        blocks = [f'''#usda 1.0
(
    defaultPrim = "Asset"
    metersPerUnit = 1
    upAxis = "Z"
)

def Xform "Asset" (
    prepend apiSchemas = ["PhysicsRigidBodyAPI", "PhysicsMassAPI"]
)
{{
    bool physics:rigidBodyEnabled = true
    float physics:mass = {self.mass:.12g}
    point3f physics:centerOfMass = {vec(self.com)}
    float3 physics:diagonalInertia = {vec(self.inertia)}
    quatf physics:principalAxes = (1, 0, 0, 0)
''']
        for box in self.boxes:
            blocks.append(f'''
    def Cube "{box.name}" (
        prepend apiSchemas = ["PhysicsCollisionAPI"]
    )
    {{
        bool physics:collisionEnabled = true
        double size = 1
        color3f[] primvars:displayColor = [{vec(_rgb(box.color))}]
        double3 xformOp:translate = {vec(box.center)}
        double3 xformOp:scale = {vec(box.size)}
        uniform token[] xformOpOrder = ["xformOp:translate", "xformOp:scale"]
    }}
''')
        return "".join(blocks) + "}\n"

    def urdf(self):
        robot = ET.Element("robot", name=self.kind)
        link = ET.SubElement(robot, "link", name="base_link")
        inertial = ET.SubElement(link, "inertial")
        ET.SubElement(inertial, "origin", xyz=_nums(self.com), rpy="0 0 0")
        ET.SubElement(inertial, "mass", value=f"{self.mass:.12g}")
        ix, iy, iz = _nums(self.inertia).split()
        ET.SubElement(inertial, "inertia", ixx=ix, iyy=iy, izz=iz, ixy="0", ixz="0", iyz="0")
        for box in self.boxes:
            for key in ("visual", "collision"):
                part = ET.SubElement(link, key, name=f"{box.name}_{key}")
                ET.SubElement(part, "origin", xyz=_nums(box.center), rpy="0 0 0")
                ET.SubElement(ET.SubElement(part, "geometry"), "box", size=_nums(box.size))
                if key == "visual":
                    material = ET.SubElement(part, "material", name=box.name)
                    ET.SubElement(material, "color", rgba=_nums((*_rgb(box.color), 1)))
        ET.indent(robot, space="  ")
        return ET.tostring(robot, encoding="unicode") + "\n"


def generate(kind: str, width=None, depth=None, height=None, mass=None) -> Asset:
    """Build a bilaterally symmetric, uniform-density body with a floor origin."""
    if kind not in DEFAULTS:
        raise ValueError("Choose crate, worktable or shelving.")
    params = []
    for key, x, default in zip(FIELDS, (width, depth, height, mass), DEFAULTS[kind]):
        try:
            v = float(default if x is None else x)
        except (TypeError, ValueError, OverflowError):
            raise ValueError(f"Enter a number for {key}.") from None
        lo, hi = (.1, 500.) if key == "mass" else (.15, 3.)
        if not isfinite(v) or not lo <= v <= hi:
            raise ValueError(f"{key.capitalize()} must be between {lo:g} and {hi:g}.")
        params.append(v)

    w, d, h, m = params
    parts = []

    def box(name, x, y, z, a, b, c, color):
        parts.append(Box(name, (x, y, z), (a, b, c), color))

    if kind == "crate":
        t = min(.025, .055 * min(w, d, h))
        box("floor", 0, 0, t/2, w, d, t, BALTIC)
        for sign, end in [(-1, "a"), (1, "b")]:
            box("side_" + end, sign*(w-t)/2, 0, (h+t)/2, t, d, h-t, TEAL)
            box("end_" + end, 0, sign*(d-t)/2, (h+t)/2, w-2*t, t, h-t, TEAL)
            # Rails sit inside the opening, leaving room for a payload.
            box("lip_" + end, 0, sign*(d-3*t)/2, h-t/2, w-2*t, t, t, AMBER)
    elif kind == "worktable":
        t = min(.055, .10 * min(w, d, h))
        box("surface", 0, 0, h-t/2, w, d, t, WOOD)
        for i, sx in enumerate((-1, 1)):
            for j, sy in enumerate((-1, 1)):
                x, y = sx*(w/2-t), sy*(d/2-t)
                box(f"leg_{i}{j}", x, y, h/2, t, t, h-2*t, BALTIC)
                box(f"foot_{i}{j}", x, y, t/2, t, t, t, AMBER)
            box(f"apron_{i}", 0, sx*(d/2-t), h-2*t, w-3*t, t, 2*t, TEAL)
    else:
        t = min(.034, .07 * min(w, d, h))
        for i, sign in enumerate((-1, 1)):
            box(f"panel_{i}", sign*(w-t)/2, 0, h/2, t, d, h, BALTIC)
        for i in range(5):
            box(f"deck_{i}", 0, 0, t/2 + i*(h-t)/4, w-2*t, d, t, WOOD if i else TEAL)

    # The reflection symmetries in X and Y cancel all cross terms.
    rho = m / sum(prod(b.size) for b in parts)
    com = (0., 0., sum(rho * prod(b.size) * b.center[2] for b in parts) / m)
    inertia = tuple(sum(rho * prod(b.size) * sum(
        b.size[j]**2 / 12 + (b.center[j] - com[j])**2
        for j in range(3) if j != i) for b in parts) for i in range(3))
    return Asset(kind, *params, tuple(parts), com, inertia)


def parse_brief(brief):
    """Small explicit grammar, e.g. 'crate width=0.6 mass=4'."""
    tokens = brief.split()
    opts = {}
    for token in tokens[1:]:
        key, _, number = token.partition("=")
        if key not in FIELDS or key in opts or not number:
            raise ValueError("Use unique width, depth, height or mass assignments.")
        opts[key] = number
    return generate(tokens[0] if tokens else "", **opts)


class Preview(BaseHTTPRequestHandler):
    """Read-only, loopback-only HTTP endpoint. No path on disk comes from the client."""
    def do_GET(self):
        if self.headers.get("Host") != f"127.0.0.1:{self.server.server_port}":
            self.send_error(403)
            return
        path, _, query = self.path.partition("?")
        if path == "/":
            body = Path(__file__).with_name("catalog.html").read_bytes()
            return self.reply("text/html", body)
        if path != "/build":
            self.send_error(404)
            return
        try:
            pairs = parse_qsl(query, max_num_fields=5, keep_blank_values=True)
            opts = dict(pairs)
            if len(pairs) != len(opts) or set(opts) - {"kind", *FIELDS}:
                raise ValueError("Invalid or repeated parameter.")
            asset = generate(opts.pop("kind", ""), **opts)
        except ValueError as exc:
            return self.reply("application/json", json.dumps({"error": str(exc)}).encode(), 400)
        payload = dict(asdict(asset), usda=asset.usda(), urdf=asset.urdf())
        self.reply("application/json", json.dumps(payload).encode())

    def reply(self, mime, body, status=200):
        self.send_response(status)
        self.send_header("Content-Type", mime + "; charset=utf-8")
        self.send_header("Content-Length", str(len(body)))
        self.send_header("Cache-Control", "no-store")
        self.send_header("X-Content-Type-Options", "nosniff")
        self.send_header("Content-Security-Policy", "default-src 'none'; script-src 'unsafe-inline'; "
                         "style-src 'unsafe-inline'; connect-src 'self'; frame-ancestors 'none'")
        self.end_headers()
        self.wfile.write(body)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--all", action="store_true", help="Export all three default assets")
    mode.add_argument("--brief", help='Example: "crate width=0.6 mass=4"')
    mode.add_argument("--serve", action="store_true", help="Run the loopback editor")
    parser.add_argument("--port", type=int, default=8731)
    parser.add_argument("--out", default=Path("runs/catalog"), type=Path)
    args = parser.parse_args()
    if args.serve:
        with ThreadingHTTPServer(("127.0.0.1", args.port), Preview) as server:
            print(f"Open http://127.0.0.1:{server.server_port}/  (Ctrl+C to stop)", flush=True)
            try:
                server.serve_forever()
            except KeyboardInterrupt:
                return
    try:
        assets = [generate(k) for k in DEFAULTS] if args.all else [parse_brief(args.brief)]
    except ValueError as exc:
        parser.error(str(exc))
    args.out.mkdir(exist_ok=True, parents=True)
    for a in assets:
        for ext, content in [("usda", a.usda()), ("urdf", a.urdf())]:
            path = args.out / f"{a.kind}.{ext}"
            path.write_text(content, encoding="utf-8", newline="\n")
            print(path)


if __name__ == "__main__":
    main()
