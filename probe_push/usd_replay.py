"""Standalone OpenUSD playback of four recorded x traces. No dynamics or assets."""

import json
import math
from textwrap import indent


# Linear RGB for both the preview materials and the display-color fallback.
_COLORS = {
    "Floor": (.045, .063, .084),
    "Frame": (.015, .029, .046),
    "Lane": (.62, .69, .71),
    "Target": (.15, .65, .46),
    "White": (.96, .98, .98),
    "Scale": (.52, .65, .70),
    "Blind": (.145, .205, .275),
    "MLP": (.98, .165, .017),
    "Fit": (.008, .185, .17),
    "Oracle": (.29, .18, .435),
}


def _vec(values):
    return "(" + ", ".join(f"{v:.10g}" for v in values) + ")"


def _material(name):
    return f'''def Material "{name}"
{{
    token outputs:surface.connect = </World/Looks/{name}/Matte.outputs:surface>
    def Shader "Matte"
    {{
        uniform token info:id = "UsdPreviewSurface"
        color3f inputs:diffuseColor = {_vec(_COLORS[name])}
        float inputs:roughness = 0.68
        token outputs:surface
    }}
}}'''


def _shape(kind, name, color, body):
    return f'''def {kind} "{name}" (
    prepend apiSchemas = ["MaterialBindingAPI"]
)
{{
    rel material:binding = </World/Looks/{color}>
    color3f[] primvars:displayColor = [{_vec(_COLORS[color])}]
{indent(body, "    ")}
}}'''


def _box(name, color, pos, size, trace=None):
    body = f'''double size = 1
double3 xformOp:translate = {_vec(pos)}
float3 xformOp:scale = {_vec(size)}
uniform token[] xformOpOrder = ["xformOp:translate", "xformOp:scale"]'''
    if trace is not None:
        samples = ",\n".join(f"    {i}: {_vec((x, *pos[1:]))}" for i, x in enumerate(trace))
        body += "\ndouble3 xformOp:translate.timeSamples = {\n" + samples + "\n}\n"
        # The child follows its parent's unit cube, including the scale.
        body += _box("CenterMark", "White", (0, 0, .504), (.03, .98, .008))
    return _shape("Cube", name, color, body)


# Three-bit scanlines for the instrument lettering. Combine all painted
# rectangles of a label into one mesh to avoid fonts and external textures.
_FONT = {
    "A": "25755", "B": "65656", "C": "34443", "D": "65556", "E": "74647",
    "F": "74644", "I": "72227", "L": "44447", "M": "57755", "N": "57775",
    "O": "25552", "P": "65644", "R": "65655", "T": "72222",
    "0": "75557", "1": "26227", "2": "71747", "3": "71717", "4": "55711",
    "5": "74717", "6": "34757", "7": "71122", "8": "75757", "9": "75716",
    ".": "00002", " ": "00000",
}


def _lettering(text, x, y, pitch):
    for j, char in enumerate(text):
        for row, bits in enumerate(_FONT[char]):
            for col in range(3):
                if int(bits) & (4 >> col):
                    yield x + (4*j + col)*pitch, y + (4-row)*pitch, pitch, pitch


def _paint(name, color, rects, z):
    points = []
    for x, y, w, h in rects:
        points.extend([(x, y, z), (x+w, y, z), (x+w, y+h, z), (x, y+h, z)])
    return _shape("Mesh", name, color, f'''uniform token subdivisionScheme = "none"
int[] faceVertexCounts = [{", ".join(["4"] * (len(points)//4))}]
int[] faceVertexIndices = [{", ".join(map(str, range(len(points))))}]
point3f[] points = [{", ".join(map(_vec, points))}]''')


def _ruler(right):
    yield from _lettering("MM", -.058, .306, .003)
    for i in range(math.floor((right - .024) * 100) + 1):
        major = i % 10 == 0
        w = .002 if major else .001
        h = .019 if major else (.014 if i % 5 == 0 else .007)
        yield i / 100 - w / 2, .282, w, h
        if major:
            label = str(10 * i)
            yield from _lettering(label, i / 100 - (4*len(label)-1)*.0015, .306, .003)


def _lane(name, y, right, goal, data):
    x = [float(v) for v in data["x"]]
    if len(x) != 181 or not all(map(math.isfinite, x)):
        raise ValueError(f"{name} requires 181 finite positions")
    force = float(data["force"])
    objects = [
        f'custom double forceN = {force:.10g}',
        f'custom bool hit = {str(bool(data["hit"])).lower()}',
        _box("Track", "Lane", ((right-.080)/2, y, -.006), (right+.06, .128, .012)),
        _box("Origin", "Blind", (0, y, .00005), (.002, .126, .0001)),
        _box("Tolerance", "Target", (goal, y, .00005), (.04, .126, .0001)),
        _box("Goal", "White", (goal, y, .00015), (.002, .126, .0001)),
        _box("Block", name, (x[0], y, .01), (.1, .08, .02), trace=x),
        _box("Key", name, (-.224, y, -.005), (.007, .084, .002)),
        _paint("Method", "White", _lettering(name.upper(), -.21, y+.007, .0052), -.0057),
        _paint("Force", "Scale", _lettering(f"{force:.2f} N", -.21, y-.031, .0035), -.0057),
    ]
    return f'def Xform "{name}"\n{{\n' + indent("\n".join(objects), "    ") + "\n}"


def export_replay(path, case):
    """Write a metre-scale, Z-up .usda stage. Press Play for frames 0–180."""
    methods = case["methods"]
    names = ("Blind", "MLP", "Fit", "Oracle")
    goal = float(case["goal"])
    far = max(max(methods[k.lower()]["x"]) for k in names)
    right = math.ceil((max(far, goal) + .09) * 100) / 100
    width, cx = right + .24, (right - .24) / 2
    angle = math.radians(35)
    distance = 1.14 * max(width, .965) * 50 / 36 + .20
    eye = (cx, .02 - distance*math.sin(angle), distance*math.cos(angle))
    parts = [
        '#usda 1.0\n(\n    defaultPrim = "World"\n    upAxis = "Z"',
        '''    metersPerUnit = 1
    framesPerSecond = 60
    timeCodesPerSecond = 60
    startTimeCode = 0
    endTimeCode = 180
    customLayerData = {
        dictionary cameraSettings = {
            string boundCamera = "/World/Overview"
        }
    }
)

def Xform "World"
{''',
        f'''    custom string recording = "Recorded x displacement at 60 Hz. Playback only."
    custom string trialId = {json.dumps(case["id"])}
    custom string split = {json.dumps(case["split"])}
    custom double massKg = {case["mass"]:.10g}
    custom double friction = {case["mu"]:.10g}
    custom double targetMeters = {goal:.10g}
    custom double toleranceMeters = 0.02
    def Camera "Overview"
    {{
        float focalLength = 50
        float horizontalAperture = 36
        float verticalAperture = 20.25
        float2 clippingRange = (0.01, 100)
        double3 xformOp:translate = {_vec(eye)}
        float xformOp:rotateX = 35
        uniform token[] xformOpOrder = ["xformOp:translate", "xformOp:rotateX"]
    }}
    def DomeLight "Fill"
    {{
        float inputs:intensity = 520
    }}
    def DistantLight "Key"
    {{
        float inputs:intensity = 1200
        float inputs:angle = 8
        float3 xformOp:rotateXYZ = (-28, 24, -12)
        uniform token[] xformOpOrder = ["xformOp:rotateXYZ"]
    }}
    def Scope "Looks"
    {{''',
        *(indent(_material(k), "        ") for k in _COLORS),
        "    }",
        indent(_box("Floor", "Floor", (cx, 0, -.062), (width+8, 8, .02)), "    "),
        indent(_box("Bench", "Frame", (cx, .02, -.029), (width, .63, .046)), "    "),
        indent(_paint("MillimeterScale", "Scale", _ruler(right), -.0057), "    "),
        *(indent(_lane(k, .21 - .14*i, right, goal, methods[k.lower()]), "    ")
          for i, k in enumerate(names)),
        "}",
    ]
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("\n".join(parts) + "\n", encoding="utf-8")


def validate_replays(root):
    """Read back the authored frames with Isaac Sim's OpenUSD runtime."""
    import numpy as np
    from pxr import Usd, UsdGeom

    with np.load(root / "physx.npz") as result:
        for label, row in [("ID-001", 1), ("OOD-001", 96*3+1)]:
            stage = Usd.Stage.Open((root / f"{label}.usda").as_posix())
            if not stage or not UsdGeom.Camera.Get(stage, "/World/Overview"):
                raise RuntimeError(f"Missing stage or overview camera: {label}")
            for k, name in enumerate(("Blind", "MLP", "Fit", "Oracle")):
                box = stage.GetPrimAtPath(f"/World/{name}/Block")
                attr = box.GetAttribute("xformOp:translate")
                if attr.GetTimeSamples() != list(range(181)):
                    raise ValueError(f"Expected 181 frames in {label}/{name}")
                x = [attr.Get(f)[0] for f in range(181)]
                np.testing.assert_allclose(x, result["x"][4*row+k], rtol=0., atol=1e-8)
            print(f"[usd] {label} validated 4 × 181 position samples", flush=True)
