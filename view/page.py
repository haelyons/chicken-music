"""What every page is made of: its HTML, its Vega-Lite charts, its sound. After styx's (haelyons/styx, view/page.py)."""

import html
import json
import math
import re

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
audio { height: 32px; width: 190px; vertical-align: middle; }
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
function sign() {
  const key = new URLSearchParams(location.search).get("__sign");
  if (key) for (const e of document.querySelectorAll('a[href]:not([href^="#"]), img[src], audio[src]')) {
    const at = e.hasAttribute("src") ? "src" : "href", url = new URL(e.getAttribute(at), location);
    if (url.host === location.host) { url.searchParams.set("__sign", key); e.setAttribute(at, url); }
  }
}
document.addEventListener("play", e => { for (const a of document.querySelectorAll("audio")) if (a !== e.target) a.pause(); }, true);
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
        cell = lambda i, v, tag="td": f'<{tag}{" class=n" if header[i] in numeric else ""}>{v if str(v).startswith("<audio") else self.inline(str(v))}</{tag}>'
        body = "".join("<tr>" + "".join(cell(i, v) for i, v in enumerate(r)) + "</tr>" for r in rows)
        self.add(f'<div class="wide"><table><tr>{"".join(cell(i, h, "th") for i, h in enumerate(header))}</tr>{body}</table></div>')

    def write(self, path):
        toc = "<nav><b>Contents</b>" + "".join(f'<a href="#{a}">{html.escape(t)}</a>' for a, t in self.sections) + "</nav>"
        body = "".join(self.parts).replace("\x03", toc)
        body = re.sub(r"\[([^\]]+)\]\{(\w+)\}", lambda m: f'<a href="#fig-{m[2]}">{m[1]} (Fig. {self.figs[m[2]]})</a>', body)
        body = re.sub(r"\{(\w+)\}", lambda m: f'<a href="#fig-{m[1]}">Fig. {self.figs[m[1]]}</a>' if m[1] in self.figs else m[0], body)
        with open(path, "w") as f:
            f.write(HEAD.replace("{title}", html.escape(self.title)) + body + "<script>sign(); draw();</script></body></html>")


def nth(n):
    """1st, 22nd, 113th."""
    return f"{n:,}" + ("th" if n % 100 in (11, 12, 13) else {1: "st", 2: "nd", 3: "rd"}.get(n % 10, "th"))


def player(file):
    return f'<audio controls preload="none" src="{file}"></audio>'
