"""把 art/*.svg 里的自绘插画画到 matplotlib 画布上（矢量，不转位图）。

  from art import draw
  draw(f, "mouse_anatomy", 1470, 90, width=190)      # f = Canvas.full()，(x, y) 是插画中心
  python art.py 预览.png                             # 把全部插画排在一页上，放大检查用

只认 art_build.py 生成的简单 SVG（<path> 的绝对坐标 M、L、C、Z），不是通用 SVG 解析器。
"""
import re
import sys
import xml.etree.ElementTree as ET
from pathlib import Path
import numpy as np
from matplotlib.patches import PathPatch
from matplotlib.path import Path as Curve
from kit import Canvas, pt

ART = Path(__file__).resolve().parent / "art"
_CODE = {"M": (Curve.MOVETO, 1), "L": (Curve.LINETO, 1), "C": (Curve.CURVE4, 3)}


def names():
    return sorted(p.stem for p in ART.glob("*.svg"))


def load(name):
    root = ET.parse(ART / f"{name}.svg").getroot()
    return [float(v) for v in root.get("viewBox").split()[2:]], [e.attrib for e in root]


def _curve(d, k, off, flip, w):
    verts, codes = [], []
    for cmd, body in re.findall(r"([MLCZ])([^MLCZ]*)", d):
        if cmd == "Z":
            verts.append((0, 0)); codes.append(Curve.CLOSEPOLY); continue
        code, n = _CODE[cmd]
        p = np.array(re.findall(r"-?\d+\.?\d*", body), float).reshape(-1, 2)
        if flip:
            p[:, 0] = w - p[:, 0]
        verts += list(p * k + off); codes += [code] * len(p)
    return Curve(verts, codes)


def draw(ax, name, x, y, width=None, height=None, flip=False, zorder=3, angle=0):
    """ax 须是画布坐标（y 向下、横纵同尺度）。width 或 height 给一个即可，单位是画布像素"""
    (w, h), items = load(name)
    k = width / w if width else height / h
    off = np.array([x - w * k / 2, y - h * k / 2])
    a = np.deg2rad(angle); R = np.array([[np.cos(a), -np.sin(a)], [np.sin(a), np.cos(a)]])
    for i, s in enumerate(items):
        c = _curve(s["d"], k, off, flip, w)
        if angle:
            c = Curve((c.vertices - (x, y)) @ R.T + (x, y), c.codes)
        ec = s.get("stroke", "none")
        ax.add_patch(PathPatch(c, fc=s.get("fill", "none"), ec=ec, lw=pt(float(s.get("stroke-width", 0)) * k) if ec != "none" else 0,
                               alpha=float(s.get("opacity", 1)), capstyle="round", joinstyle="round", zorder=zorder + i * 1e-3))


def sheet(path):
    n = names(); c = Canvas((0, 0, 1600, 1300)); f = c.full()
    spots = [("mouse_side", 420, 250, dict(width=720)), ("mouse_anatomy", 1180, 250, dict(width=720)), ("mouse_supine", 330, 870, dict(height=700)),
             ("tube_blood", 800, 870, dict(height=600)), ("syringe", 1050, 870, dict(height=640))]
    for name, x, y, size in spots + [(m, 1350, 870, dict(width=300)) for m in n if m not in [s[0] for s in spots]]:
        draw(f, name, x, y, **size)
    c.fig.savefig(path, dpi=233, facecolor="white")


if __name__ == "__main__":
    sheet(sys.argv[1] if len(sys.argv) > 1 else "art_sheet.png")
