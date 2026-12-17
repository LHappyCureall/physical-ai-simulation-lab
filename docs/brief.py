"""Render the reference study as an English one-page PDF with vector charts."""
import json
import os
from pathlib import Path

import numpy as np
from reportlab.lib.colors import HexColor
from reportlab.lib.pagesizes import A4
from reportlab.pdfbase import pdfmetrics
from reportlab.pdfbase.ttfonts import TTFont
from reportlab.pdfgen.canvas import Canvas

ROOT = Path(__file__).resolve().parents[1]
SRC = ROOT / "reference"
OUT = ROOT / "output" / "pdf" / "Probe-to-Push.pdf"
OUT.parent.mkdir(exist_ok=True, parents=True)
fonts = Path(os.environ.get("WINDIR", "C:/Windows")) / "Fonts"
for key, file in [("Body","segoeui"), ("Medium","seguisb"), ("Bold","segoeuib")]:
    pdfmetrics.registerFont(TTFont(key, str(fonts / (file + ".ttf"))))
W, H = A4
c = Canvas(str(OUT), pagesize=A4)
c.setTitle("Probe to Push | One-shot physical system identification")
c.setAuthor("Probe to Push")
c.setCreator("Probe to Push")
c.setSubject("Testing physics-based fallback for one-shot inverse dynamics")
ink, teal, orange, gray, line = "#152F2E", "#006B60", "#CF4918", "#4E6260", "#D1DCD8"
slate, purple = "#475E7C", "#75618B"
left, right = 37, W-37


def text(x, y, s, size=10.5, face="Body", color=ink, align="left"):
    c.setFillColor(HexColor(color))
    c.setFont(face, size)
    width = pdfmetrics.stringWidth(s, face, size)
    start = x - width * {"left":0, "center":.5, "right":1}[align]
    if start < 16 or start+width > W-16:
        raise ValueError(s)
    c.drawString(start, H-y, s)


def rect(x, y, w, h, color):
    c.setFillColor(HexColor(color))
    c.rect(x, H-y-h, w, h, stroke=0, fill=1)


def rule(y, color=line):
    rect(left, y, right-left, .8, color)


def para(y, s, size=10.5, limit=right-left):
    words = s.split()
    row = ""
    for word in words:
        nxt = (row + " " + word).strip()
        if pdfmetrics.stringWidth(nxt, "Body", size) > limit:
            text(left, y, row, size)
            y += 14.5
            row = word
        else:
            row = nxt
    text(left, y, row, size)
    return y


stats = json.loads((SRC/"summary.json").read_text())
f = stats["second"]["physx"]
with np.load(SRC/"physx.npz") as evidence:
    motion = evidence["x"][1156:1160] * 1000  # 96 ID objects × 12, then second goal

rect(0, 0, W, H, "#FBFAF6")
rect(left, 30, 17, 3, orange)
rect(left+4, 36, 20, 3, teal)
text(left+33, 39, "PHYSICAL AI    /    RESEARCH ENGINEERING", 9, "Bold", teal)
text(right, 39, "ISAAC SIM   +   MUJOCO", 9, "Bold", teal, "right")
text(left, 83, "Probe to Push", 38, "Bold")
text(left, 109, "Can 300 ms of motion tell an agent how hard to push?", 16, "Medium", teal)
para(133, "A 5 N pulse acts for 50 ms on a block of unknown mass and friction. An estimator sees 18 noisy displacement samples. After a reset, a controller uses the estimates to place the block at 180, 350 or 550 mm. A hit requires at most 20 mm error at 3 s and at most 10 mm/s over the last 100 ms.")
rule(177, ink)

text(left, 200, "01   A network that works in range can miss by 108 mm", 14, "Bold")
text(left, 217, "Recorded PhysX motion   /   388 g block   /   friction coefficient 0.402   /   target 350 mm", 9.5, "Medium", gray)
x0, x1 = 67, 364
X = lambda frame: x0 + (x1-x0) * frame/60
Y = lambda mm: 342 - mm * .285
rect(x0,Y(370),x1-x0,Y(330)-Y(370),"#D7EEE6")
for d in (0,100,200,300,350):
    rect(x0,Y(d),x1-x0,.55,teal if d==350 else line)
    text(x0-7,Y(d)+3,str(d),8.5,"Body",gray,"right")
for frame in (0,15,30,45,60):
    text(X(frame),355, f"{frame/60:g} s",8.3,"Body",gray,"center")
for k, desc, color, y in [(2,"Physics fit",teal,248),(1,"Original MLP",orange,281),(0,"Training medians",slate,329)]:
    c.setStrokeColor(HexColor(color))
    c.setLineWidth(1.9)
    p=c.beginPath()
    p.moveTo(x0,H-Y(0))
    for j in range(1,61):
        p.lineTo(X(j),H-Y(motion[k,j]))
    c.drawPath(p)
    c.setFillColor(HexColor(color))
    c.circle(x1,H-Y(motion[k,60]),2.3,fill=1,stroke=0)
    text(381, y-6, desc, 9.5, "Bold", color)
    text(381, y+7, f"{motion[k,-1]:.1f} mm at rest", 9.5)
text(left,373,"Displacement in mm over the first second. The green band shows the allowed final position.",9,"Body",gray)
rule(387)
text(left,411,"02   Detect unreliable predictions before the target push",14,"Bold")
para(431, "The original network hit 284 of 288 in-range targets and 4 of 144 on heavier, rougher blocks. A second experiment used 192 new blocks. One model trained on a wider range. Another checked the original model’s predicted path against the probe and switched to a physics fit above 0.645 mm RMS error.")
text(left,487,"PhysX hits / attempts",9.5,"Medium",gray)
cols = [247, 373, 500]
for x, name in zip(cols, ["In range","Heavy, rough","Light, slippery"]):
    text(x,487,name,9.5,"Medium",gray,"center")
rule(496)
for i, (key, name, color) in enumerate([
    ("original","Original network",orange),("wide","Wider training",purple),
    ("guarded","Network + check",slate),("fit","Always fit physics",teal)]):
    y = 514+i*28
    rect(left,y-9,3,11,color)
    text(left+9,y,name,10.4,"Medium")
    for x, group in zip(cols, ["ID","heavy","light"]):
        a=f[group][key]
        rate=a["hits"]/a["trials"]
        text(x,y,f"{rate:.1%}   ({a['hits']}/{a['trials']})",9.7,"Medium",ink,"center")
        rect(x-47,y+5,94,2.5,"#E0E7E3")
        rect(x-47,y+5,94*rate,2.5,color)
rule(616)
text(left,638,"The physics fit explains the recovery.",13,"Bold",teal)
para(657, "The check sent all 96 shifted blocks to the solver. On light, slippery blocks, hit rate rose from 34.7% to 93.1%. Always fitting physics tied that result and hit two more in-range targets. Wider training included the heavy group but still missed 122 of 144 light-block targets.")
text(left,715,"Cross-engine check",11,"Bold")
para(732, "With fresh MuJoCo probes and frozen weights, all 12 follow-up hit counts were within one hit of PhysX. The study uses a simulated center-of-mass force and measured positions. Robot contact, camera perception and real-world transfer remain open.",10)
rule(782,ink)
text(left,800,"8,064 target pushes   /   336 held-out blocks   /   240 Hz",9,"Bold",teal)
text(right,800,"Independent study inspired by 3DSceneBench",9,"Medium",teal,"right")
c.linkURL("https://github.com/PranaLabs/3DSceneBench/blob/main/docs/reference/VERIFIERS.md#42-response",
          (right-188,H-806,right,H-790),relative=0)
text(left,815,"Reproduce with run.ps1 -Mode Full. Open reference/replay.html for every trial.",8.7,"Body",gray)
c.showPage()
c.save()
print(OUT)
