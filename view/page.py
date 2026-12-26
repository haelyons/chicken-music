"""What every page is made of: its HTML, its Vega-Lite charts, its sound. After styx's (haelyons/styx, view/page.py)."""

import html
import json
import math
import re

import numpy as np
import soundfile

OUT = "view/dist"
BARS = 75  # of a waveform
INK, GREY = "#010203", "#888888"  # INK stands for the page's text colour, which its script puts in
COLOUR = {"chicken": "#f58518", "duck": "#4c78a8", "cow": "#54a24b", "other": "#bab0ac"}

HEAD = """<!doctype html><html lang="en"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width, initial-scale=1"><title>{title}</title>
<script src="https://cdn.jsdelivr.net/npm/vega@6.4.0"></script><script src="https://cdn.jsdelivr.net/npm/vega-lite@6.4.1"></script><script src="https://cdn.jsdelivr.net/npm/vega-embed@7.3.0"></script><style>
:root { color-scheme: light; --bg: #fff; --fg: #1d1d1f; --muted: #5f6368; --line: #dadce0; --link: #1a5fb4; }
@media (prefers-color-scheme: dark) { :root:not([data-theme="light"]) { color-scheme: dark; --bg: #17181a; --fg: #e8eaed; --muted: #9aa0a6; --line: #3c4043; --link: #8ab4f8; } }
:root[data-theme="dark"] { color-scheme: dark; --bg: #17181a; --fg: #e8eaed; --muted: #9aa0a6; --line: #3c4043; --link: #8ab4f8; }
body { font: 15px/1.5 system-ui, sans-serif; color: var(--fg); background: var(--bg); margin: 0 auto; max-width: 1080px; padding: 24px 16px; }
h1 { font-size: 22px; margin: 0 0 8px; padding-right: 120px; }
h2 { font-size: 21px; margin: 64px 0 4px; padding-top: 16px; border-top: 1px solid var(--line); }
h3 { font-size: 17px; margin: 40px 0 10px; }
a { color: var(--link); } a.ref { color: var(--muted); text-decoration: none; margin-right: 6px; }
p { max-width: 760px; } p.nav { margin: 0 0 12px; font-size: 13px; } p.note { color: var(--muted); font-size: 13px; margin: 4px 0; }
p.lead { font-size: 13px; font-style: italic; margin: 20px 0 2px; } p.lead + p { margin-top: 0; }
.wide { max-width: 100%; overflow-x: auto; }
table { border-collapse: collapse; font-size: 13px; margin: 8px 0; }
th, td { border-bottom: 1px solid var(--line); padding: 4px 10px; text-align: left; vertical-align: middle; }
th { color: var(--muted); font-weight: 600; } td.n, th.n { text-align: right; font-variant-numeric: tabular-nums; }
img.diagram { display: block; box-sizing: border-box; width: 100%; background: #fff; padding: 12px; border: 1px solid var(--line); border-radius: 6px; margin: 12px 0 4px; }
.clip { display: inline-flex; align-items: center; gap: 6px; width: 190px; height: 32px; margin-right: 10px; vertical-align: middle; }
.clip button { flex: none; display: grid; place-items: center; width: 28px; height: 28px; padding: 0; border: 1px solid var(--line); border-radius: 50%; background: var(--bg); color: var(--fg); cursor: pointer; }
.clip button::before { content: ""; box-sizing: border-box; width: 10px; height: 10px; background: currentColor; clip-path: polygon(15% 0, 100% 50%, 15% 100%); }
.clip.on button::before { background: none; clip-path: none; border: solid currentColor; border-width: 0 3px; }
.wave { position: relative; flex: 1; height: 100%; color: var(--link); cursor: pointer; }
.wave svg { display: block; width: 100%; height: 100%; }
.wave::after { content: ""; position: absolute; inset: 0 0 0 var(--at, 0%); background: var(--bg); opacity: .5; }
.clip.lost .wave::after { content: "Reload the page to play"; inset: 0; opacity: 1; color: var(--muted); font-size: 12px; line-height: 32px; }
nav { font-size: 14px; margin: 28px 0 0; } nav b { display: block; margin-bottom: 4px; } nav a { display: block; padding: 2px 0; text-decoration: none; } nav a:hover { text-decoration: underline; }
.vega-embed { max-width: 100%; overflow-x: auto; }
#theme { position: fixed; top: 12px; right: 16px; font: 13px system-ui, sans-serif; padding: 4px 10px; border: 1px solid var(--line); border-radius: 6px; background: var(--bg); color: var(--fg); cursor: pointer; }
@media (max-width: 600px) { body { padding-top: 56px; } h1 { padding-right: 0; } }
</style><script>
try { const t = localStorage.getItem("theme"); if (t) document.documentElement.dataset.theme = t; } catch (e) {}
const charts = [];
const dark = () => (document.documentElement.dataset.theme || (matchMedia("(prefers-color-scheme: dark)").matches ? "dark" : "light")) === "dark";
function draw() {
  const ink = dark() ? "#e8eaed" : "#1d1d1f";
  for (const [id, spec] of charts) vegaEmbed("#" + id, JSON.parse(JSON.stringify(spec).replaceAll("#010203", ink)), {actions: false, theme: dark() ? "dark" : undefined, tooltip: {theme: dark() ? "dark" : "light"}, config: {background: "transparent"}});
  document.getElementById("theme").textContent = dark() ? "Light mode" : "Dark mode";
}
function toggle() { const t = dark() ? "light" : "dark"; document.documentElement.dataset.theme = t; try { localStorage.setItem("theme", t); } catch (e) {} draw(); }
// A private Space signs only the address of the page it frames. Its cookie is not sent from inside a frame, and a browser may trim the Referer, so the page signs what it links to and loads.
function signed(path) {
  const key = new URLSearchParams(location.search).get("__sign"), url = new URL(path, location);
  if (key && url.host === location.host) url.searchParams.set("__sign", key);
  return url.href;
}
function sign() {
  for (const e of document.querySelectorAll('a[href]:not([href^="#"])')) e.href = signed(e.getAttribute("href"));
  if (location.search) for (const e of document.images) e.src = signed(e.getAttribute("src"));
}
// Clips are played by Web Audio. With an <audio> each, Safari opens every file as the page loads, whatever preload says, and Chrome skips frames whenever another starts.
// A clip is fetched as it comes into view, and decoded when played.
const held = new Map();
let context = null, clip = null, decoded = null, source = null, began = 0, rest = 0, turn = 0, frame = 0;
if (navigator.audioSession) navigator.audioSession.type = "playback";  // or an iPhone's silent switch silences it
const near = new IntersectionObserver(seen => {
  for (const {isIntersecting, target} of seen) if (isIntersecting) { near.unobserve(target); bytes(target.dataset.src); }
});
function bytes(path) {
  if (!held.has(path)) held.set(path, fetch(signed(path)).then(got => {
    if (!got.ok) throw new Error(`${got.status} for ${path}`);
    return got.arrayBuffer();
  }));
  return held.get(path);
}
function place(seconds) { rest = seconds; clip.style.setProperty("--at", 100 * seconds / clip.dataset.seconds + "%"); }
function follow() { place(context.currentTime - began); frame = requestAnimationFrame(follow); }
function stop() {
  turn++;
  cancelAnimationFrame(frame);
  if (clip) clip.classList.remove("on");
  if (source) { source.onended = null; source.stop(); source = null; }
}
async function play(next, seconds) {
  stop();
  const mine = turn;
  if (next !== clip) { if (clip) place(0); decoded = null; }
  clip = next;
  clip.classList.remove("lost");
  clip.classList.add("on");
  place(seconds);
  context ??= new AudioContext();
  context.resume();
  try {
    const heard = decoded ?? await context.decodeAudioData((await bytes(next.dataset.src)).slice(0));
    if (mine !== turn) return;
    decoded = heard;
  } catch (e) {
    held.delete(next.dataset.src);
    if (mine === turn) stop();
    next.classList.add("lost");
    throw e;
  }
  source = new AudioBufferSourceNode(context, {buffer: decoded});
  source.connect(context.destination);
  source.onended = () => { stop(); place(0); };
  source.start(0, seconds);
  began = context.currentTime - seconds;
  follow();
}
document.addEventListener("click", e => {
  const next = e.target.closest(".clip"), wave = e.target.closest(".wave");
  if (wave) { const box = wave.getBoundingClientRect(); play(next, next.dataset.seconds * (e.clientX - box.left) / box.width); }
  else if (next) { if (next === clip && next.classList.contains("on")) stop(); else play(next, next === clip ? rest : 0); }
});
document.addEventListener("keydown", e => {
  const by = {ArrowLeft: -1, ArrowRight: 1}[e.key], next = e.target.closest(".clip");
  if (by && next) { e.preventDefault(); play(next, Math.min(Math.max((next === clip ? rest : 0) + by, 0), next.dataset.seconds)); }
});
matchMedia("(prefers-color-scheme: dark)").addEventListener("change", () => { if (!document.documentElement.dataset.theme) draw(); });
</script></head><body><button id="theme" onclick="toggle()">Dark mode</button>"""


def clean(v):
    """A value JSON and Vega read: nan as null, a float to six figures, numpy's as Python's."""
    if isinstance(v, dict):
        return {k: clean(x) for k, x in v.items()}
    if isinstance(v, (list, tuple)):
        return [clean(x) for x in v]
    if hasattr(v, "item"):
        v = v.item()
    if isinstance(v, float):
        return float(f"{v:.6g}") if math.isfinite(v) else None
    return v


class Page:
    """Text is written as Markdown's links and nothing else of it: [words](href). A figure is cited as {key}, or as [the finding]{key}, a link that ends in its number."""

    def __init__(self, title, num=0):
        self.parts, self.charts, self.figs, self.sections, self.title, self.num = [], 0, {}, [], title, num
        self.add(f"<h1>{html.escape(title)}</h1>")

    def add(self, s):
        self.parts.append(s)

    @staticmethod
    def inline(text):
        return re.sub(r"\[([^\]]+)\]\(([^)]+)\)", r'<a href="\2">\1</a>', html.escape(text, quote=False))

    def para(self, text, cls=None):
        self.add(f'<p class="{cls}">{self.inline(text)}</p>' if cls else f"<p>{self.inline(text)}</p>")

    def lead(self, text):
        self.para(text, "lead")

    def note(self, text):
        self.para(text, "note")

    def contents(self):
        self.add("\x03")

    def h2(self, text, anchor):
        self.sections.append((anchor, text))
        self.add(f'<h2 id="{anchor}">{html.escape(text)}</h2>')

    def fig(self, text, key):
        self.figs[key] = f"{self.num}.{len(self.figs) + 1}"
        self.add(f'<h3 id="fig-{key}"><a class="ref" href="#fig-{key}">Fig. {self.figs[key]}</a> {html.escape(text)}</h3>')

    def diagram(self, d):
        """A diagram of view/sources.py, linked to where it was published, and its credit."""
        self.add(f'<a href="{html.escape(d.page)}"><img class="diagram" src="{d.file}" alt="{html.escape(d.alt)}" style="max-width: {d.width}px"></a>')
        self.note(d.credit())

    def chart(self, **spec):
        self.charts += 1
        whole = {"$schema": "https://vega.github.io/schema/vega-lite/v6.4.1.json", "config": {"axis": {"labelLimit": 320}, "legend": {"labelLimit": 300}}, **clean(spec)}
        self.add(f'<div class="wide" id="c{self.num}_{self.charts}"></div><script>charts.push(["c{self.num}_{self.charts}", {json.dumps(whole, separators=(",", ":"), allow_nan=False)}]);</script>')

    def table(self, header, rows, numeric=()):
        """A cell is text, or HTML that player() made."""
        cell = lambda i, v, tag="td": f'<{tag}{" class=n" if header[i] in numeric else ""}>{v if str(v).startswith('<span class="clip"') else self.inline(str(v))}</{tag}>'
        body = "".join("<tr>" + "".join(cell(i, v) for i, v in enumerate(r)) + "</tr>" for r in rows)
        self.add(f'<div class="wide"><table><tr>{"".join(cell(i, h, "th") for i, h in enumerate(header))}</tr>{body}</table></div>')

    def write(self, path):
        toc = "<nav><b>Contents</b>" + "".join(f'<a href="#{a}">{html.escape(t)}</a>' for a, t in self.sections) + "</nav>"
        body = "".join(self.parts).replace("\x03", toc)
        body = re.sub(r"\[([^\]]+)\]\{(\w+)\}", lambda m: f'<a href="#fig-{m[2]}">{m[1]} (Fig. {self.figs[m[2]]})</a>', body)
        body = re.sub(r"\{(\w+)\}", lambda m: f'<a href="#fig-{m[1]}">Fig. {self.figs[m[1]]}</a>' if m[1] in self.figs else m[0], body)
        with open(path, "w") as f:
            f.write(HEAD.replace("{title}", html.escape(self.title)) + body + "<script>sign(); draw(); for (const c of document.querySelectorAll('.clip')) near.observe(c);</script></body></html>")


def nth(n):
    """1st, 22nd, 113th."""
    return f"{n:,}" + ("th" if n % 100 in (11, 12, 13) else {1: "st", 2: "nd", 3: "rd"}.get(n % 10, "th"))


def player(file):
    """A clip of OUT to play: a button and its waveform, the loudest level in each of BARS equal parts of it over the loudest of all."""
    audio, rate = soundfile.read(f"{OUT}/{file}")
    level = np.array([np.abs(part).max() for part in np.array_split(audio, BARS)])
    bars = "".join(f"M{i}.5 {10 - h:.1f}v{2 * h:.1f}" for i, h in enumerate(np.maximum(9.5 * level / level.max(), 0.4)))
    return (f'<span class="clip" data-src="{file}" data-seconds="{len(audio) / rate:.2f}"><button aria-label="Play or pause"></button><span class="wave">'
            f'<svg viewBox="0 0 {BARS} 20" preserveAspectRatio="none" aria-hidden="true"><path d="{bars}" stroke="currentColor" stroke-width=".6"/></svg></span></span>')
