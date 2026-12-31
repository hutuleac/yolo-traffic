"""The other three films, one per clip, each with its own look. All open on running, tracked video.

    uv run python video/road/scripts/films.py prep    # tracked footage and data.json (minutes)
    uv run python video/road/scripts/films.py build   # index.html and compositions/film.html

launch = IMG_0650 (who leaves first), bridge = IMG_0655 (two sides), giant = IMG_0656 (the truck).
"""
import json
import shutil
import sys

import numpy as np
import pandas as pd

import common
from common import ROOT

sys.path.insert(0, str(ROOT))
import fleet  # noqa: E402

VIDEO = ROOT / "video"
SFX = common.Path.home() / ".claude/skills/media-use/audio/assets/sfx"
REPO = "github.com/hutuleac/yolo-traffic"
WHITE, BLACK, YELLOW = "#F6F4EE", "#0C0D10", "#FFD400"


def smooth(values, n=15):
    a = np.array(values, float)
    return [round(float(a[max(0, i - n + 1):i + 1].mean()), 1) for i in range(len(a))]


def mean_share(data, a, b, column=3):
    part = data[(data.video_time_s >= a) & (data.video_time_s < b)]
    return float(part.groupby("frame_idx").class_id.apply(lambda c: (c == column).mean()).mean() * 100)


# ---------------------------------------------------------------- footage and numbers
def prep_launch(out):
    style = lambda c: ((0, 212, 255), 5, .18, True, 40) if c == 3 else ((238, 238, 238), 2, 0, False, 0)
    st = common.render("0650", 0, 420, style, out / "assets/a.mp4")
    d = common.tracks("0650")
    end = int(d.frame_idx.max()) + 1
    common.render("0650", end - 90, end, style, out / "assets/b.mp4")
    return dict(share=smooth([s["scooter_share"] for s in st]), scooters=[s["scooters"] for s in st],
                cars=[s["cars"] for s in st], first=round(mean_share(d, 0, 3)),
                last=round(mean_share(d, (end - 90) / 30, end / 30)), seconds=round(float(d.video_time_s.max())))


def prep_bridge(out):
    style = lambda c: (common.BGR[c], 3, 0, False, 30)
    a = common.render("0655", 0, 240, style, out / "assets/a.mp4", crop=(400, 960))
    b = common.render("0655", 876, 948, style, out / "assets/b.mp4", crop=(560, 960), slow=3)
    d = common.tracks("0655")
    return dict(a=smooth([s["scooter_share"] for s in a]), b=smooth([s["scooter_share"] for s in b]),
                mean_a=round(mean_share(d, 0, 8)), mean_b=round(mean_share(d, 29.2, 31.6)))


def prep_giant(out):
    style = lambda c: ((0, 212, 255), 7, .42, True, 30) if c == 7 else ((200, 200, 200), 1, 0, False, 0)
    st = common.render("0656", 480, 900, style, out / "assets/a.mp4")
    d = common.tracks("0656")
    truck = merged_area_share(d[d.frame_idx.isin(range(480, 900))])
    whole = merged_area_share(d[d.frame_idx % 5 == 0])
    return dict(area=smooth(list(truck)), count_share=round(float(fleet.frame_shares(d).mean()[7]) * 100),
                area_share=round(float(whole.mean())), seconds=round(float(d.video_time_s.max())))


def merged_area_share(d, column=7):
    """Per frame, one class's share of the boxed area, with overlapping boxes of a class counted
    once: a lorry's cab and container are often boxed apart."""
    out = {}
    for f, rows in d.groupby("frame_idx"):
        covered = {}
        for c in (1, 2, 3, 5, 7):
            m = np.zeros((480, 270), bool)
            for r in rows[rows.class_id == c].itertuples():
                m[int(r.y1 / 4):int(r.y2 / 4) + 1, int(r.x1 / 4):int(r.x2 / 4) + 1] = True
            covered[c] = m.sum()
        out[f] = covered[column] / sum(covered.values()) * 100
    return pd.Series(out)


# ---------------------------------------------------------------- page building
class Film:
    def __init__(self, name, dur, data):
        self.name, self.dur, self.data = name, dur, data
        self.els, self.tl, self.videos, self.sounds, self.css = [], [], [], [], ""

    def el(self, id_, style, inner="", hidden=True):
        self.els.append(f'<div id="{id_}" style="position:absolute;{style};{"opacity:0;" if hidden else ""}">{inner}</div>')

    def text(self, id_, x, y, size, body, colour=WHITE, font="League Gothic", w=760, extra="", hidden=True):
        weight = "700 " if font != "League Gothic" else ""
        self.el(id_, f"left:{x}px;top:{y}px;width:{w}px;font:{weight}{size}px/1 '{font}';color:{colour};{extra}",
                body, hidden)

    def anim(self, sel, t, frm, to, d=.3, ease="power4.out"):
        if "opacity" in frm:  # a cold seek must see the opacity in both ends
            to = {"opacity": frm["opacity"], **to}
        frm_js, to_js = json.dumps(frm), json.dumps(dict(to, duration=d, ease=ease, immediateRender=False))
        self.tl.append(f"tl.fromTo('{sel}',{frm_js},{to_js},{t});")

    def show(self, sel, t, y=50, d=.3):
        self.anim(sel, t, {"opacity": 0, "y": y}, {"opacity": 1, "y": 0}, d)

    def hide(self, sel, t, d=.2):
        self.tl.append(f"tl.to('{sel}',{{opacity:0,duration:{d}}},{t});")

    def live(self, start, series, js):
        """Run `js` (which sees `v`) for every frame of a per-frame series."""
        self.tl.append(f"(function(){{const S={json.dumps(series)},o={{i:0}},f=v=>{{{js}}};f(S[0]);"
                       f"tl.to(o,{{i:S.length-1,duration:{len(series) / 30:.3f},ease:'none',"
                       f"onUpdate:()=>f(S[Math.round(o.i)])}},{start});}})();")

    def video(self, id_, src, dur, style="inset:0;width:1080px;height:1920px", start=0):
        self.videos.append(f'<video id="{id_}" class="clip" src="assets/{src}" muted playsinline data-start="{start}" '
                           f'data-duration="{dur}" data-track-index="{len(self.videos)}" '
                           f'style="position:absolute;{style}"></video>')

    def sound(self, name, t, dur, volume):
        self.sounds.append((name, t, dur, volume))

    def write(self, out):
        (out / "compositions").mkdir(exist_ok=True)
        (out / "assets/sfx").mkdir(parents=True, exist_ok=True)
        audio = [f'<audio id="music" src="assets/music.wav" data-start="0" data-duration="{self.dur}" '
                 f'data-volume="0.9" data-fade-out="1.5" data-track-index="10"></audio>']
        for i, (name, t, dur, volume) in enumerate(self.sounds):
            shutil.copy(SFX / f"{name}.mp3", out / f"assets/sfx/{name}.mp3")
            audio.append(f'<audio id="fx{i}" src="assets/sfx/{name}.mp3" data-start="{t}" data-duration="{dur}" '
                         f'data-volume="{volume}" data-track-index="{11 + i}"></audio>')
        nl = "\n      "
        (out / "compositions/film.html").write_text(f"""<template>
  <style>
    #root {{ position: absolute; inset: 0; overflow: hidden; }}
    {self.css}
  </style>
  <div id="root" data-composition-id="film" data-width="1080" data-height="1920" data-layout-allow-overflow data-layout-allow-overlap>
      {nl.join(self.els)}
  </div>
  <script>
    (function () {{
      const tl = gsap.timeline({{ paused: true }});
      {nl.join(self.tl)}
      tl.set({{}}, {{}}, {self.dur});
      window.__timelines = window.__timelines || {{}};
      window.__timelines["film"] = tl;
    }})();
  </script>
</template>
""")
        (out / "index.html").write_text(f"""<!doctype html>
<html lang="en">
  <head>
    <meta charset="UTF-8" />
    <meta name="viewport" content="width=1080, height=1920" />
    <script src="https://cdn.jsdelivr.net/npm/gsap@3.15.0/dist/gsap.min.js"></script>
    <style>
      * {{ margin: 0; padding: 0; box-sizing: border-box; }}
      html, body {{ width: 1080px; height: 1920px; overflow: hidden; background: {BLACK}; }}
    </style>
  </head>
  <body>
    <div id="root" data-composition-id="main" data-start="0" data-duration="{self.dur}" data-width="1080" data-height="1920">
      {nl.join(self.videos)}
      <div id="film" class="clip" data-composition-id="film" data-composition-src="compositions/film.html" data-start="0"
           data-duration="{self.dur}" data-track-index="5" data-track-kind="graphics" data-width="1080" data-height="1920"
           style="position:absolute;inset:0"></div>
      {nl.join(audio)}
    </div>
    <script>
      window.__timelines = window.__timelines || {{}};
      window.__timelines["main"] = gsap.timeline({{ paused: true }});
    </script>
  </body>
</html>
""")


def set_text(id_, expr):
    return f"document.getElementById('{id_}').textContent={expr};"


# ---------------------------------------------------------------- film: who leaves first
def build_launch(D):
    f, red = Film("launch", 22.0, D), "#FF3B30"
    f.video("a", "a.mp4", 14)
    f.video("b", "b.mp4", 3, start=15.8)
    lean = "transform:skewX(-9deg);"
    # timing panel
    f.el("tower", f"left:120px;top:300px;width:470px;height:330px;background:{BLACK}E6;border-top:14px solid {red}", hidden=True)
    f.text("tl1", 150, 340, 34, "SCOOTERS IN FRAME", font="Oswald", w=420, hidden=True)
    f.text("big", 150, 385, 200, "", YELLOW, w=420, extra=lean + "font-variant-numeric:tabular-nums;", hidden=True)
    f.text("sub", 150, 570, 34, "", "#C9CCD2", "Oswald", w=420, hidden=True)
    f.live(0, D["share"], set_text("big", "Math.round(v)+'%'"))
    pairs = [f"{s} scooters · {c} cars" for s, c in zip(D["scooters"], D["cars"])]
    f.live(0, pairs, set_text("sub", "v"))
    # live trace of the share
    top = 60.0
    points = " ".join(f"{i / (len(D['share']) - 1) * 700:.1f},{150 - min(v, top) / top * 150:.1f}"
                      for i, v in enumerate(D["share"]))
    f.el("chart", f"left:120px;top:1030px;width:750px;height:220px;background:{BLACK}E6", hidden=True,
         inner=f'<div style="position:absolute;left:24px;top:12px;font:700 30px Oswald;color:#C9CCD2">scooter share, live · 0–60%</div>'
               f'<svg width="700" height="150" style="position:absolute;left:24px;top:56px;overflow:visible">'
               f'<line x1="0" x2="700" y1="75" y2="75" stroke="#3A3D45" stroke-width="2"/>'
               f'<polyline points="{points}" fill="none" stroke="{YELLOW}" stroke-width="7" stroke-linejoin="round"/></svg>')
    f.el("veil", f"left:144px;top:1086px;width:712px;height:158px;background:{BLACK};transform-origin:100% 50%")
    f.anim("#veil", 0, {"scaleX": 1}, {"scaleX": 0}, 14, "none")
    # hook
    f.el("slab", f"left:80px;top:700px;width:860px;height:330px;background:{red};{lean}", hidden=False)
    f.text("h1", 130, 718, 160, "WHO LEAVES", extra=lean, hidden=False)
    f.text("h2", 130, 868, 160, "FIRST?", extra=lean, hidden=False)
    for i, s in enumerate(("#slab", "#h1", "#h2")):
        f.anim(s, 2.0 + i * .06, {"x": 0, "opacity": 1}, {"x": 1100, "opacity": 0}, .45, "power3.in")
    # verdict
    f.el("bg2", f"inset:0;background:{BLACK}")
    f.anim("#bg2", 13.7, {"opacity": 0}, {"opacity": 1}, .3)
    f.text("v1", 120, 320, 130, "SCOOTERS WERE<br>AT THE FRONT.", extra=lean)
    f.text("v2", 120, 640, 40, "scooter share, first 3 seconds", "#C9CCD2", "Oswald")
    f.text("v3", 120, 690, 230, f"{D['first']}%", YELLOW, extra=lean)
    f.show("#v1", 14.0)
    f.show("#v2", 14.3)
    f.anim("#v3", 14.4, {"opacity": 0, "x": -500}, {"opacity": 1, "x": 0})
    f.hide("#v1,#v2,#v3", 15.6)
    # the real last three seconds of the clip, tracked
    f.hide("#bg2", 15.8, .2)
    f.el("card", f"left:120px;top:300px;width:620px;height:330px;background:{BLACK}E6;border-top:14px solid {red}")
    f.text("v4", 150, 340, 34, f"{D['seconds']} s clip · last 3 seconds", font="Oswald", w=580)
    f.text("v5", 150, 385, 190, f"{D['last']}%", red, w=580, extra=lean)
    f.text("v6", 150, 580, 32, "scooter share", "#C9CCD2", "Oswald", w=580)
    for sel in ("#card", "#v4", "#v5", "#v6"):
        f.show(sel, 15.95, 30)
    f.anim("#bg3", 18.7, {"opacity": 0}, {"opacity": 1}, .2)
    f.el("bg3", f"inset:0;background:{BLACK}")
    f.text("e1", 120, 420, 180, "CHECK<br>WHEN YOU<br>LOOKED.", extra=lean)
    f.text("e2", 120, 1030, 46, REPO, font="Oswald")
    f.el("stripe", f"left:120px;top:1110px;width:750px;height:22px;background:{red}")
    f.show("#e1", 18.9, 80)
    f.show("#e2", 19.5)
    f.anim("#stripe", 19.4, {"opacity": 1, "scaleX": 0, "transformOrigin": "0 50%"}, {"scaleX": 1}, .6)
    for s in ("#tower", "#tl1", "#big", "#sub", "#chart", "#veil"):
        f.anim(s, 2.1, {"opacity": 0}, {"opacity": 1}, .3)
    f.hide("#tower,#tl1,#big,#sub,#chart,#veil", 13.9)
    f.sound("whoosh", 2.0, .5, .8)
    f.sound("whoosh", 13.7, .5, .8)
    f.sound("impact-bass-1", 14.4, 2.0, .9)
    f.sound("impact-bass-2", 16.0, 2.4, .9)
    f.sound("whoosh", 18.7, .5, .7)
    return f


# ---------------------------------------------------------------- film: two sides of a bridge
def build_bridge(D):
    f, blue, orange = Film("bridge", 17.0, D), "#2F5BFF", "#FF6A13"
    f.video("a", "a.mp4", 8, "left:0;top:0;width:1080px;height:960px")
    f.video("b", "b.mp4", 7.2, "left:0;top:960px;width:1080px;height:960px")
    num = "font-variant-numeric:tabular-nums;"
    for key, y, colour, label in (("a", 300, blue, "ONE SIDE · 8 s"), ("b", 1000, orange, "OTHER SIDE · 2.4 s, slowed")):
        f.el(f"card{key}", f"left:120px;top:{y}px;width:400px;height:240px;background:{colour}", hidden=False)
        ink = WHITE if key == "a" else BLACK
        f.text(f"lab{key}", 140, y + 14, 34, label, ink, "Oswald", w=380, hidden=False)
        f.text(f"n{key}", 140, y + 60, 170, "", ink, w=370, extra=num, hidden=False)
        f.live(0, D[key], set_text(f"n{key}", "Math.round(v)+'%'"))
    f.el("seam", f"left:0;top:930px;width:1080px;height:60px;background:{WHITE}", hidden=False)
    f.text("seamt", 120, 938, 44, "scooters in frame, live", BLACK, "Oswald", hidden=False)
    f.el("hb", f"left:80px;top:700px;width:880px;height:260px;background:{WHITE}", hidden=False)
    f.text("h1", 120, 712, 130, "SAME BRIDGE.", BLACK, hidden=False)
    f.text("h2", 120, 832, 130, "TWO ANSWERS.", BLACK, hidden=False)
    for s in ("#hb", "#h1", "#h2"):
        f.anim(s, 2.0, {"opacity": 1, "y": 0}, {"opacity": 0, "y": -200}, .35, "power3.in")
    # the two answers
    f.el("pa", f"left:0;top:0;width:1080px;height:960px;background:{blue}")
    f.el("pb", f"left:0;top:960px;width:1080px;height:960px;background:{orange}")
    f.anim("#pa", 7.8, {"opacity": 1, "x": -1080}, {"x": 0}, .4, "power3.out")
    f.anim("#pb", 7.8, {"opacity": 1, "x": 1080}, {"x": 0}, .4, "power3.out")
    f.text("ra", 120, 330, 420, f"{D['mean_a']}%")
    f.text("la", 120, 760, 46, "scooters, one side of the bridge (8 s)", font="Oswald")
    f.text("rb", 120, 1000, 220, f"{D['mean_b']}%", BLACK)
    f.text("lb", 120, 1210, 34, "the other side, a 2.4 s look", BLACK, "Oswald")
    f.anim("#ra", 8.3, {"opacity": 0, "scale": 1.8}, {"opacity": 1, "scale": 1})
    f.show("#la", 8.7)
    f.anim("#rb", 9.4, {"opacity": 0, "scale": 1.8}, {"opacity": 1, "scale": 1})
    f.show("#lb", 9.8)
    f.el("end", f"inset:0;background:{BLACK}")
    f.anim("#end", 12.6, {"opacity": 0}, {"opacity": 1}, .3)
    f.text("e1", 120, 420, 170, "CHECK<br>WHERE YOU<br>STOOD.")
    f.text("e0", 120, 940, 42, "short samples, same night, one footbridge", "#C9CCD2", "Oswald")
    f.text("e2", 120, 1040, 46, REPO, font="Oswald")
    f.show("#e1", 12.9, 80)
    f.show("#e0", 13.5)
    f.show("#e2", 14.0)
    f.hide("#carda,#laba,#na,#cardb,#labb,#nb,#seam,#seamt", 8.1)
    f.hide("#ra,#la,#rb,#lb", 12.6)
    f.sound("whoosh", 2.0, .5, .7)
    f.sound("whoosh", 7.8, .5, .9)
    f.sound("pop", 8.3, .6, .9)
    f.sound("pop", 9.4, .6, .9)
    f.sound("whoosh", 12.6, .5, .7)
    return f


# ---------------------------------------------------------------- film: the giant
def build_giant(D):
    f = Film("giant", 21.0, D)
    f.video("a", "a.mp4", 14)
    # hazard tape, then the number that is its own chart
    tape = f"background:repeating-linear-gradient(-45deg,{YELLOW} 0 34px,{BLACK} 34px 68px)"
    f.el("tape1", f"left:0;top:286px;width:1080px;height:26px;{tape}", hidden=False)
    f.el("plate", f"left:0;top:312px;width:1080px;height:200px;background:{BLACK}", hidden=False)
    f.text("h1", 120, 340, 150, "HOW BIG IS A TRUCK?", YELLOW, w=860, extra="font-size:112px;top:352px;")
    f.anim("#h1", 0, {"opacity": 1}, {"opacity": 1}, .1)
    f.text("h2", 120, 328, 44, "MARKED AS TRUCKS BY THE MODEL", WHITE, "Oswald", w=800)
    f.text("h3", 120, 392, 44, "their share of the boxed vehicle area", "#C9CCD2", "Oswald", w=800)
    f.hide("#h1", 2.4)
    f.show("#h2", 2.6, 20)
    f.show("#h3", 2.8, 20)
    f.el("num", "left:124px;bottom:690px;width:760px;font:400 300px/.9 'League Gothic';"
                f"color:{YELLOW};-webkit-text-stroke:6px {BLACK};font-variant-numeric:tabular-nums", "", hidden=False)
    f.live(0, D["area"], "const e=document.getElementById('num');e.textContent=Math.round(v)+'%';"
                         "e.style.fontSize=(170+v*5)+'px';")
    f.el("y", f"inset:0;background:{YELLOW}")
    f.anim("#y", 13.8, {"opacity": 1, "y": 1920}, {"y": 0}, .35, "power3.out")
    f.text("s1", 120, 340, 52, "IN THE WHOLE CLIP, TRUCKS ARE", BLACK, "Oswald")
    f.text("s2", 120, 430, 260, f"{D['count_share']}%", BLACK)
    f.text("s3", 120, 690, 46, "of the vehicles", BLACK, "Oswald")
    f.text("s4", 120, 760, 400, f"{D['area_share']}%", BLACK)
    f.text("s5", 120, 1150, 46, "of the boxed vehicle area", BLACK, "Oswald")
    f.text("s6", 120, 1215, 30, "average; one lorry passing close drives it", BLACK, "Oswald")
    f.show("#s6", 15.5)
    f.show("#s1", 14.2)
    f.show("#s2", 14.5)
    f.show("#s3", 14.7)
    f.anim("#s4", 15.4, {"opacity": 0, "scale": .3, "transformOrigin": "0 100%"}, {"opacity": 1, "scale": 1}, .5, "back.out(1.6)")
    f.show("#s5", 15.6)
    f.el("end", f"inset:0;background:{BLACK}")
    f.anim("#end", 18.3, {"opacity": 0}, {"opacity": 1}, .2)
    f.text("e1", 120, 430, 210, "BIG ISN'T<br>MANY.", YELLOW)
    f.text("e2", 120, 940, 46, REPO, font="Oswald")
    f.el("tape2", f"left:0;top:1040px;width:1080px;height:40px;{tape}")
    f.show("#e1", 18.5, 90)
    f.show("#e2", 18.8)
    f.anim("#tape2", 18.8, {"opacity": 1, "x": -1080}, {"x": 0}, .5)
    f.hide("#tape1,#plate,#h2,#h3,#num", 14.1)
    f.hide("#s1,#s2,#s3,#s4,#s5,#s6", 18.3)
    f.sound("whoosh", 2.4, .5, .6)
    f.sound("whoosh", 13.8, .5, .9)
    f.sound("impact-bass-2", 15.4, 2.4, 1.0)
    f.sound("impact-bass-1", 18.4, 2.0, .8)
    return f


FILMS = {"launch": (prep_launch, build_launch), "bridge": (prep_bridge, build_bridge),
         "giant": (prep_giant, build_giant)}


def main():
    step = sys.argv[1]
    for name in sys.argv[2:] or FILMS:
        out, (prep, build) = VIDEO / name, FILMS[name]
        (out / "assets").mkdir(parents=True, exist_ok=True)
        if step == "prep":
            (out / "data.json").write_text(json.dumps(prep(out)))
        else:
            for copy in ("hyperframes.json", "package.json", "meta.json"):
                (out / copy).write_text((VIDEO / "road" / copy).read_text().replace('"road"', f'"{name}"'))
            build(json.loads((out / "data.json").read_text())).write(out)
        print(step, name, "done")


if __name__ == "__main__":
    main()
