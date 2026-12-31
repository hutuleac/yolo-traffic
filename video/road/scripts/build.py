"""Write index.html and compositions/road.html from data.json.

    uv run python video/road/scripts/build.py       # from the repo root, after prep.py
"""
import json
import shutil
from pathlib import Path

import cv2
import numpy as np

OUT = Path(__file__).resolve().parents[1]
SFX = Path.home() / ".claude/skills/media-use/audio/assets/sfx"
D = json.loads((OUT / "data.json").read_text())
COL = {"scooter": "#FFC400", "car": "#FF5C9D", "truck": "#18C37D", "bus": "#3BA7FF", "bicycle": "#F4F1E8"}
INK = "#F4F1E8"
DUR, FREEZE, H = 40.0, 3.82, 1920
# camera stops down the road: (time the move starts, station)
MOVES = [(14.9, 1), (19.0, 2), (24.4, 3), (28.7, 4), (35.9, 5)]

els, tl = [], []


def el(id_, style, inner="", cls="", tag="div"):
    els.append(f'<{tag} id="{id_}" class="{cls}" style="{style}">{inner}</{tag}>')


def text(id_, x, y, w, size, body, color=INK, font="League Gothic", extra=""):
    el(id_, f"left:{x}px;top:{y}px;width:{w}px;font:{'700 ' if font == 'Oswald' else ''}{size}px/0.98 "
            f"'{font}';color:{color};{extra}", body, "t")


def show(sel, t, d=0.25, y=60, ease="power4.out", stagger=0):
    s = f",stagger:{stagger}" if stagger else ""
    tl.append(f"tl.fromTo('{sel}',{{opacity:0,y:{y}}},{{opacity:1,y:0,duration:{d},ease:'{ease}'{s}}},{t});")


def hide(sel, t, d=0.2):
    tl.append(f"tl.to('{sel}',{{opacity:0,duration:{d}}},{t});")


def to(sel, t, **kw):
    body = ",".join(f"{k}:{json.dumps(v)}" for k, v in kw.items())
    tl.append(f"tl.to('{sel}',{{{body}}},{t});")


def assets():
    plate = cv2.imread(str(OUT / "assets/plate.jpg"))
    tile = plate[1500:1860, 290:650]
    tile = np.vstack([np.hstack([tile, tile[:, ::-1]]), np.hstack([tile[::-1], tile[::-1, ::-1]])])
    tile = (cv2.resize(tile, (1080, 1080)) * 0.42).astype(np.uint8)
    cv2.imwrite(str(OUT / "assets/asphalt.jpg"), tile)
    (OUT / "assets/sfx").mkdir(exist_ok=True)
    for n in ("pop", "click", "whoosh", "riser", "impact-bass-1", "impact-bass-2"):
        shutil.copy(SFX / f"{n}.mp3", OUT / f"assets/sfx/{n}.mp3")


def scene():
    veh = D["vehicles"]
    n = {c: sum(v["cls"] == c for v in veh) for c in COL}
    share, area = D["share"], D["area"]

    # ---- the road itself: asphalt, paint, the frozen frame at the top
    el("asphalt", f"left:0;top:1700px;width:1080px;height:{6 * H - 1700}px;opacity:0;"
                  "background:url(assets/asphalt.jpg) repeat", cls="a")
    el("plate", "left:0;top:0;width:1080px;height:1920px;opacity:0", cls="a")
    els[-1] = ('<div id="plate" class="a" style="left:0;top:0;width:1080px;height:1920px;opacity:0;'
               '-webkit-mask-image:linear-gradient(#000 88%,transparent)">'
               '<img src="assets/plate.jpg" style="width:1080px;height:1920px" alt=""></div>')
    el("dim", "left:0;top:0;width:1080px;height:1920px;background:#101216;opacity:0", cls="a")
    for i in range(1, 30):
        el(f"dash{i}", f"left:1040px;top:{1600 + i * 340}px;width:14px;height:170px;background:{INK};opacity:.55", cls="a")
    for i, x in enumerate((34, 56)):
        el(f"line{i}", f"left:{x}px;top:1920px;width:10px;height:{5 * H}px;background:{COL['scooter']};opacity:.7", cls="a")

    # ---- station 0: hook, freeze, sort
    shadow = "text-shadow:0 6px 30px rgba(0,0,0,.85),0 2px 4px rgba(0,0,0,.9);"
    text("q1", 120, 310, 800, 190, "WHO OWNS", extra=shadow + "opacity:1;")
    text("q2", 120, 482, 800, 190, f'THIS <span style="color:{COL["scooter"]}">ROAD?</span>', extra=shadow + "opacity:1;")
    tl.append("tl.fromTo('#q2',{scale:1.25,transformOrigin:'0% 50%'},{scale:1,duration:.35,ease:'power4.out',immediateRender:false},0.9);")
    hide("#q1,#q2", FREEZE - 0.05, 0.05)
    el("flash", "left:0;top:0;width:1080px;height:1920px;background:#fff;opacity:0", cls="a")
    tl.append(f"tl.set('#plate,#asphalt',{{opacity:1}},{FREEZE});")
    tl.append(f"tl.fromTo('#flash',{{opacity:.85}},{{opacity:0,duration:.35,ease:'power2.out',immediateRender:false}},{FREEZE});")
    tl.append(f"tl.fromTo('#plate',{{scale:1.035}},{{scale:1,duration:.5,ease:'power3.out',immediateRender:false}},{FREEZE});")

    for v in veh:  # boxes snap on, back of the queue first
        x1, y1, x2, y2 = v["box"]
        el(f"bx{v['n']}", f"left:{x1}px;top:{y1}px;width:{x2 - x1}px;height:{y2 - y1}px;"
                          f"border:5px solid {COL[v['cls']]};border-radius:8px;opacity:0", cls="a bx")
    tl.append("tl.fromTo('.bx',{opacity:0,scale:1.5},{opacity:1,scale:1,duration:.22,ease:'back.out(2)',stagger:.028},4.5);")
    text("f1", 120, 322, 800, 150, "FREEZE.", extra=shadow)
    show("#f1", 3.9, 0.2, 40)
    text("f2", 120, 462, 200, 170, "0", COL["scooter"], extra=shadow + "font-variant-numeric:tabular-nums;")
    show("#f2", 4.5)
    tl.append(f"(function(){{const o={{v:0}};tl.to(o,{{v:{len(veh)},duration:1.5,ease:'none',onUpdate:()=>"
              f"{{document.getElementById('f2').textContent=Math.round(o.v)}}}},4.5);}})();")
    text("f3", 320, 500, 520, 46, "vehicles detected<br>in this one frame", font="Oswald", extra=shadow)
    show("#f3", 5.2)
    hide("#f1,#f2,#f3", 8.5)

    # silhouettes stay behind, painted flat on the road, while the vehicles leave
    for v in veh:
        src = f"assets/cut/{v['n']:02d}.png"
        pos = f"left:{v['x']}px;top:{v['y']}px;width:{v['w']}px;height:{v['h']}px"
        el(f"sh{v['n']}", f"{pos};background:{COL[v['cls']]};opacity:0;-webkit-mask:url({src}) 0 0/100% 100%", cls="a sh")
    to(".bx", 8.4, opacity=0, duration=0.3)
    to("#dim", 8.6, opacity=0.86, duration=0.8)
    to(".sh", 9.0, opacity=0.16, duration=0.6)

    # lanes of the unit chart: (class, columns, x0, top, cell w, cell h)
    lanes = {"car": (8, 130, 510, 93, 90), "scooter": (9, 130, 862, 83, 112),
             "truck": (4, 130, 1162, 100, 86), "bicycle": (1, 760, 1162, 80, 86), "bus": (1, 590, 1162, 150, 86)}
    seen = {c: 0 for c in lanes}
    order = {"car": 0, "scooter": 1, "truck": 2, "bus": 3, "bicycle": 4}
    scooters = []
    wrong = next(v for v in veh if v["cls"] == "truck")  # seen by eye: it is a city bus
    for k, v in enumerate(sorted(veh, key=lambda v: (order[v["cls"]], v["x"]))):
        cols, x0, top, cw, ch = lanes[v["cls"]]
        i = seen[v["cls"]]
        seen[v["cls"]] += 1
        s = min((cw - 4) / v["w"], (ch - 4) / v["h"])
        cx, cy = x0 + (i % cols) * cw + cw / 2, top + (i // cols) * ch + ch / 2
        dx, dy = cx - (v["x"] + v["w"] / 2), cy - (v["y"] + v["h"] / 2)
        el(f"v{v['n']}", f"left:{v['x']}px;top:{v['y']}px;width:{v['w']}px;height:{v['h']}px;opacity:0", cls="a v",
           inner=f'<img src="assets/cut/{v["n"]:02d}.png" style="width:100%;height:100%" alt="">')
        sel = f"#v{v['n']}"
        if v is wrong:
            wrong_cell = (cx, cy)
        tl.append(f"tl.set('{sel}',{{opacity:1}},8.4);")
        t = 8.75 + k * 0.022
        tl.append(f"tl.to('{sel}',{{y:-46,scale:1.12,duration:.45,ease:'power2.out'}},{t:.3f});")
        tl.append(f"tl.to('{sel}',{{x:{dx:.1f},y:{dy:.1f},scale:{s:.3f},duration:.9,ease:'back.out(1.1)'}},{t + .55:.3f});")
        if v["cls"] == "scooter":
            scooters.append((v, dx, dy, s))
        else:
            hide(sel, 14.7, 0.3)

    text("s0", 120, 322, 800, 74, "SAME FRAME, SORTED BY THE MODEL", extra=shadow)
    show("#s0", 9.6)
    many = lambda k, word: f"{n[k]} {word}{'S' if n[k] != 1 else ''}"
    text("lc", 130, 442, 700, 58, many("car", "CAR"), COL["car"], "Oswald")
    text("ls", 130, 796, 700, 58, many("scooter", "SCOOTER"), COL["scooter"], "Oswald")
    text("lt", 130, 1094, 360, 58, many("truck", "TRUCK"), COL["truck"], "Oswald")
    text("lb", 590, 1094, 300, 58, many("bus", "BUS"), COL["bus"], "Oswald")
    for i, sel in enumerate(("#lc", "#ls", "#lt", "#lb")):
        show(sel, 10.4 + i * 0.55, 0.25, 30)
    el("ring", f"left:{wrong_cell[0] - 58:.0f}px;top:{wrong_cell[1] - 52:.0f}px;width:116px;height:104px;"
               f"border:8px solid {COL['scooter']};border-radius:50%;opacity:0", cls="a")
    tl.append("tl.fromTo('#ring',{opacity:0,scale:2.6},{opacity:1,scale:1,duration:.35,ease:'back.out(2)'},12.8);")
    hide("#s0", 12.7, 0.1)
    text("s1", 120, 322, 800, 92, 'ONE "TRUCK" IS A BUS.', COL["scooter"], extra=shadow)
    show("#s1", 12.8)
    hide("#s1,#ring,#lc,#ls,#lt,#lb,.sh", 14.7, 0.3)

    # ---- station 1: the average, with the scooters riding along
    y = H
    text("p0", 130, y + 312, 760, 72, "ONE FRAME CAN LIE. SO AVERAGE ALL OF THEM.", font="Oswald")
    text("p1", 120, y + 700, 800, 450, f"{round(share['scooter'])}%", COL["scooter"])
    text("p2", 130, y + 1100, 750, 40, "of the vehicles detected in a typical frame<br>are scooters", font="Oswald")
    text("p3", 130, y + 1196, 750, 30, f"{D['seconds']} s, one clip · distant vehicles are often missed", "#B9BCC2", "Oswald")
    show("#p0", 15.5)
    tl.append("tl.fromTo('#p1',{opacity:0,scale:1.8,transformOrigin:'30% 50%'},{opacity:1,scale:1,duration:.28,ease:'power4.out'},16.4);")
    show("#p2", 16.9)
    show("#p3", 17.2)
    for i, (v, dx, dy, s) in enumerate(scooters):  # ride down the road into two rows above the number
        cx = 172 + (i % 9) * 83
        cy = H + 510 + (i // 9) * 110
        ndx, ndy = cx - (v["x"] + v["w"] / 2), cy - (v["y"] + v["h"] / 2)
        ns = min(70 / v["w"], 92 / v["h"])
        tl.append(f"tl.to('#v{v['n']}',{{x:{ndx:.1f},y:{ndy:.1f},scale:{ns:.3f},duration:1.1,ease:'power3.inOut'}},{14.9 + i * .02:.2f});")

    # ---- station 2: share of vehicles against share of picture
    y = 2 * H
    text("a0", 120, y + 300, 800, 128, "BUT THEY LOOK<br>SMALLER", extra="line-height:1.02;")

    def bar(prefix, top, values):
        x = 0.0
        total = sum(values[c] for c in ("scooter", "car", "truck", "bus"))
        for c in ("scooter", "car", "truck", "bus"):
            w = 750 * values[c] / total
            el(f"{prefix}{c}", f"left:{130 + x:.1f}px;top:{y + top}px;width:{w:.1f}px;height:170px;background:{COL[c]}",
               cls=f"a {prefix}")
            x += w

    text("a1", 130, y + 610, 750, 54, "SHARE OF VEHICLES", font="Oswald")
    bar("b1", 690, share)
    text("a2", 140, y + 715, 300, 100, f"{round(share['scooter'])}%", "#15161a")
    text("a3", 130, y + 920, 750, 46, "SHARE OF VEHICLE AREA ON SCREEN", font="Oswald")
    bar("b2", 1000, area)
    text("a4", 140, y + 1025, 200, 100, f"{round(area['scooter'])}%", "#15161a")
    text("a5", 130, y + 1184, 750, 30, "pink cars · green trucks · blue buses<br>area of the boxes, not road space", "#B9BCC2", "Oswald")
    show("#a0", 19.60)
    show("#a1", 20.20)
    tl.append("tl.fromTo('.b1',{scaleX:0,transformOrigin:'0 50%'},{scaleX:1,duration:.55,stagger:.09,ease:'power3.out'},20.30);")
    show("#a2", 20.90)
    show("#a3", 21.80)
    tl.append("tl.fromTo('.b2',{scaleX:0,transformOrigin:'0 50%'},{scaleX:1,duration:.55,stagger:.09,ease:'power3.out'},21.90);")
    show("#a4", 22.60)
    show("#a5", 20.9)

    # ---- station 3: the camera changes the answer
    y = 3 * H
    pan = D["pan"]
    text("c0", 120, y + 300, 800, 108, "POINT THE CAMERA<br>ELSEWHERE, GET<br>ANOTHER ANSWER", extra="line-height:1.02;")
    show("#c0", 25.00)
    for k in range(3):
        el(f"ph{k}", f"left:{130 + k * 260}px;top:{y + 636}px;width:230px;height:409px;border:6px solid {INK};opacity:0",
           inner=f'<img src="assets/pan{k}.jpg" style="width:100%;height:100%" alt="">', cls="a")
        tl.append(f"tl.fromTo('#ph{k}',{{opacity:0,x:260,rotation:6}},{{opacity:1,x:0,rotation:0,duration:.45,ease:'power3.out'}},{25.4 + k * .8:.2f});")
    for i, v in enumerate(pan):
        h = 90 * v / max(pan)
        x = 130 + (i // 2) * 260 + (i % 2) * 120
        el(f"col{i}", f"left:{x}px;top:{y + 1194 - h:.0f}px;width:110px;height:{h:.0f}px;background:{COL['scooter']}", cls="a")
        text(f"cv{i}", x, int(y + 1194 - h - 50), 110, 48, f"{v}%", extra="text-align:center;")
        t = 25.7 + (i // 2) * .8 + (i % 2) * .3
        tl.append(f"tl.fromTo('#col{i}',{{scaleY:0,transformOrigin:'50% 100%'}},{{scaleY:1,duration:.35,ease:'back.out(1.5)'}},{t:.2f});")
        show(f"#cv{i}", round(t + .15, 2), 0.2, 16)
    text("c2", 130, y + 1210, 750, 30, "scooter share per 10 s, second clip<br>it panned off the stop line", "#B9BCC2", "Oswald")
    show("#c2", 25.9)

    # ---- station 4: what one clip gives you, as highway signs
    y = 4 * H
    text("g0", 120, y + 290, 800, 140, "ONE PHONE CLIP<br>GIVES YOU", extra="line-height:1.02;")
    show("#g0", 29.20)
    signs = [("THE MIX", "cars, scooters, trucks, buses"),
             ("THE CHANGE", "shown every 10 seconds"),
             ("THE PROOF", "boxes drawn back on video")]
    for i, (h, body) in enumerate(signs):
        el(f"sg{i}", f"left:130px;top:{y + 650}px;width:750px;height:400px;background:#0B6B45;opacity:0;"
                     f"border:8px solid {INK};border-radius:28px;color:{INK}",
           inner=f'<div style="position:absolute;left:40px;top:44px;font:150px/1 \'League Gothic\'">{h}</div>'
                 f'<div style="position:absolute;left:40px;top:230px;font:700 46px/1.2 Oswald;white-space:nowrap">{body}</div>'
                 f'<div style="position:absolute;right:40px;top:290px;font:90px/1 \'League Gothic\'">&#8594;</div>',
           cls="a")
        t = 29.5 + i * 2.1
        tl.append(f"tl.fromTo('#sg{i}',{{opacity:0,y:420,scale:.7}},{{opacity:1,y:0,scale:1,duration:.5,ease:'back.out(1.4)'}},{t:.2f});")
        if i < 2:
            tl.append(f"tl.to('#sg{i}',{{opacity:0,y:-300,scale:.8,duration:.35,ease:'power2.in'}},{t + 1.8:.2f});")
    text("g1", 130, y + 1180, 750, 40, f"{D['boxes']:,} boxes · about 9 min on a laptop · no model training", "#B9BCC2", "Oswald")
    show("#g1", 31.6)

    # ---- station 5: end card
    y = 5 * H
    text("e0", 120, y + 300, 800, 170, f'CHECK THE<br>CAMERA.<br><span style="color:{COL["scooter"]}">THEN TRUST<br>THE NUMBER.</span>',
         extra="line-height:.98;")
    for i in range(8):
        el(f"z{i}", f"left:{130 + i * 98}px;top:{y + 1290}px;width:56px;height:330px;background:{INK};opacity:.8", cls="a")
    text("e1", 130, y + 1185, 750, 46, "github.com/hutuleac/yolo-traffic", font="Oswald")
    show("#e0", 36.40, 0.4, 80)
    show("#e1", 37.30)
    hero = max(scooters, key=lambda s: s[0]["w"] * s[0]["h"])[0]
    el("hero", f"left:-200px;top:{y + 1330}px;width:{hero['w'] * 1.7:.0f}px;height:{hero['h'] * 1.7:.0f}px", cls="a",
       inner=f'<img src="assets/cut/{hero["n"]:02d}.png" style="width:100%;height:100%" alt="">')
    tl.append("tl.fromTo('#hero',{x:0},{x:780,duration:2.6,ease:'power2.out'},36.90);")

    pool = [v for v in veh if v["h"] > 75]
    n_used = 0
    for k, (start, end) in enumerate(((14.9, 19.9), (19.0, 25.3), (24.4, 29.6), (28.7, 36.8)), 1):
        for lane, (top, height, speed, sign) in enumerate(((1360, 180, 250, 1), (1590, 200, 190, -1))):
            for j in range(4):
                v = pool[n_used % len(pool)]
                n_used += 3
                w = v["w"] * height / v["h"]
                x0 = (-w - j * 430 + lane * 200) if sign > 0 else (1080 + j * 430 - lane * 100)
                el(f"rd{k}{lane}{j}", f"left:{x0:.0f}px;top:{k * H + top}px;width:{w:.0f}px;height:{height}px", cls="a",
                   inner=f'<img src="assets/cut/{v["n"]:02d}.png" style="width:100%;height:100%" alt="">')
                tl.append(f"tl.fromTo('#rd{k}{lane}{j}',{{x:0}},{{x:{sign * speed * (end - start):.0f},"
                          f"duration:{end - start:.2f},ease:'none'}},{start});")
    for t, k in MOVES:
        tl.append(f"tl.to('#world',{{y:{-k * H},duration:.9,ease:'power3.inOut'}},{t});")


def audio():
    out = []

    def a(id_, src, start, dur, vol, media=0.0, extra=""):
        out.append(f'<audio id="{id_}" src="{src}" data-start="{start:.3f}" data-duration="{dur:.3f}" '
                   f'data-media-start="{media:.3f}" data-volume="{vol}" data-track-index="{2 if id_[0] == "m" else 3 + len(out)}" {extra}></audio>')

    a("m1", "assets/music.wav", 0, FREEZE, 0.9)
    a("m2", "assets/music.wav", FREEZE + 0.55, DUR - FREEZE - 0.55, 0.9, FREEZE + 0.55, 'data-fade-in="0.15" data-fade-out="2"')
    sfx = [("impact-bass-1", FREEZE, 2.0, 1.0)]
    sfx += [("pop", 4.5 + i * 0.42, 0.5, 0.5) for i in range(4)]
    sfx += [("whoosh", t, 0.57, 0.8) for t in (8.75, 9.35)]
    sfx += [("click", 10.4 + i * 0.55, 0.3, 0.7) for i in range(4)]
    sfx += [("whoosh", t + 0.15, 0.57, 0.6) for t, _ in MOVES]
    sfx += [("impact-bass-2", 16.4, 2.4, 0.9)]
    sfx += [("click", 29.5 + i * 2.1 + 0.25, 0.3, 0.8) for i in range(3)]
    sfx += [("pop", 12.8, 0.6, 0.9)]
    for i, (name, t, d, vol) in enumerate(sfx):
        lead = {"pop": .11, "click": .04, "whoosh": .06, "impact-bass-1": .04, "impact-bass-2": .02}[name]
        a(f"fx{i}", f"assets/sfx/{name}.mp3", t + 0.033, {"pop": .6, "click": .31, "whoosh": .5}.get(name, d), vol, lead)
    return "\n      ".join(out)


def main():
    assets()
    scene()
    (OUT / "compositions").mkdir(exist_ok=True)
    (OUT / "compositions/road.html").write_text(f"""<template>
  <style>
    #root {{ position: absolute; inset: 0; overflow: hidden; }}
    #world {{ position: absolute; left: 0; top: 0; width: 1080px; height: {6 * H}px; }}
    #world .a, #world .t {{ position: absolute; }}
    #world .t {{ opacity: 0; margin: 0; }}
    #world img {{ display: block; }}
  </style>
  <div id="root" data-composition-id="road" data-width="1080" data-height="1920">
    <div id="world" data-layout-allow-overflow data-layout-allow-overlap>
      {chr(10).join(els)}
    </div>
  </div>
  <script>
    (function () {{
      const tl = gsap.timeline({{ paused: true }});
      {chr(10).join(tl)}
      tl.set({{}}, {{}}, {DUR});
      window.__timelines = window.__timelines || {{}};
      window.__timelines["road"] = tl;
    }})();
  </script>
</template>
""")
    (OUT / "index.html").write_text(f"""<!doctype html>
<html lang="en">
  <head>
    <meta charset="UTF-8" />
    <meta name="viewport" content="width=1080, height=1920" />
    <script src="https://cdn.jsdelivr.net/npm/gsap@3.15.0/dist/gsap.min.js"></script>
    <style>
      * {{ margin: 0; padding: 0; box-sizing: border-box; }}
      html, body {{ width: 1080px; height: 1920px; overflow: hidden; background: #101216; }}
    </style>
  </head>
  <body>
    <div id="root" data-composition-id="main" data-start="0" data-duration="{DUR}" data-width="1080" data-height="1920">
      <video id="street" class="clip" src="assets/street.mp4" muted playsinline data-start="0" data-duration="{FREEZE}"
             data-media-start="{121 / 30 - FREEZE:.3f}" data-track-index="0" style="position:absolute;inset:0;width:1080px;height:1920px"></video>
      <div id="road" class="clip" data-composition-id="road" data-composition-src="compositions/road.html" data-start="0"
           data-duration="{DUR}" data-track-index="1" data-track-kind="graphics" data-width="1080" data-height="1920"
           style="position:absolute;inset:0"></div>
      {audio()}
    </div>
    <script>
      window.__timelines = window.__timelines || {{}};
      window.__timelines["main"] = gsap.timeline({{ paused: true }});
    </script>
  </body>
</html>
""")
    print("built", len(els), "elements")


if __name__ == "__main__":
    main()
