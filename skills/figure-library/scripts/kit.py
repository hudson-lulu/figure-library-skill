"""复刻图工具：按原图像素坐标摆放、量原图线宽、按原图字宽定字号、自查文字重叠和出界、生成对比图。

命令行：
  kit.py line 编号 x0 y0 x1 y1 [线条颜色]   量线宽（框住一小段线，框的两侧要露出底色）
  kit.py zoom 编号 x0 y0 x1 y1              把原图和复刻的同一处放大，上下对照
"""
import json
import logging
import sys
import tempfile
from pathlib import Path
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.colors import to_rgb
from matplotlib.font_manager import FontProperties, findfont, fontManager
from matplotlib.text import Text
from matplotlib.textpath import TextPath
from PIL import Image, ImageDraw, ImageFont

PPI = 233   # 1600 px 宽的原图约等于 174 mm 版面
FOOT = 20   # 图下方单独留给“示例数据”标记的高度，保证不压图
_have = {f.name for f in fontManager.ttflist}
pick = lambda *names: [n for n in names if n in _have] or ["DejaVu Sans"]   # 只留本机装了的字体
CJK = pick("Arial Unicode MS", "Hiragino Sans GB", "Microsoft YaHei", "Noto Sans CJK SC", "SimHei")
logging.getLogger("fontTools").setLevel(logging.ERROR)
plt.rcParams.update({"font.family": pick("Arial", "Helvetica", "Liberation Sans"), "pdf.fonttype": 42, "axes.linewidth": 0.35,
                     "xtick.major.width": 0.35, "ytick.major.width": 0.35, "xtick.major.size": 2,
                     "ytick.major.size": 2, "xtick.major.pad": 1.5, "ytick.major.pad": 1.5,
                     "mathtext.fontset": "custom", "mathtext.it": "Arial:italic", "mathtext.rm": "Arial"})


def pt(px):
    """原图像素换成磅，字号和线宽都用它"""
    return px * 72 / PPI


def fit(text, width_px, **font):
    """字号（磅）：让 text 的宽度等于在原图里量到的像素宽度"""
    font.setdefault("family", plt.rcParams["font.family"])
    return 100 * pt(width_px) / TextPath((0, 0), text, size=100, prop=FontProperties(**font)).get_extents().width


def dot(d_px):
    """scatter 的 s：由原图里圆点的像素直径换算"""
    return pt(np.asarray(d_px, float)) ** 2


def _corners(t, r):
    """文字框的四角（支持任意旋转角），略微内缩以忽略字体自带的空白"""
    box, ang = t.get_window_extent(r), t.get_rotation()
    t.set_rotation(0); flat = t.get_window_extent(r); t.set_rotation(ang)
    w, h, a = flat.width * .47, flat.height * .36, np.deg2rad(ang)
    m = np.array([[np.cos(a), np.sin(a)], [-np.sin(a), np.cos(a)]])
    return np.array([[-w, -h], [w, -h], [w, h], [-w, h]]) @ m + [(box.x0 + box.x1) / 2, (box.y0 + box.y1) / 2]


def _hit(p, q):
    for s in (p, q):
        for k in (0, 1):
            e = s[k + 1] - s[k]
            if (p @ e).max() <= (q @ e).min() or (q @ e).max() <= (p @ e).min():
                return False
    return True


class Canvas:
    """box = 原图裁剪区 (x0, y0, x1, y1)，坐标直接用原图像素；画新图就写 (0, 0, 宽, 高)，1600 px ≈ 174 mm"""

    def __init__(self, box):
        self.box = box
        self.w, self.h = box[2] - box[0], box[3] - box[1]
        self.H = self.h + FOOT
        self.fig = plt.figure(figsize=(self.w / PPI, self.H / PPI))

    def ax(self, x0, y0, x1, y1, **kw):
        bx, by = self.box[:2]
        return self.fig.add_axes([(x0 - bx) / self.w, 1 - (y1 - by) / self.H, (x1 - x0) / self.w, (y1 - y0) / self.H], **kw)

    def full(self):
        """整幅透明画布，坐标 = 原图像素，y 向下"""
        a = self.ax(*self.box)
        a.set(xlim=(self.box[0], self.box[2]), ylim=(self.box[3], self.box[1]))
        a.axis("off")
        return a

    def lint(self):
        """找出互相重叠或超出画布的文字；只查文字，线条和图形仍要靠眼睛看"""
        drawn, draw = [], Text.draw

        def spy(t, r, *a, **k):
            if t.get_visible() and t.get_text().strip():
                drawn.append(t)
            return draw(t, r, *a, **k)
        Text.draw = spy
        try:
            self.fig.canvas.draw()
        finally:
            Text.draw = draw
        r = self.fig.canvas.get_renderer()
        W, H = self.fig.bbox.width, self.fig.bbox.height
        foot, box, bad = H * FOOT / self.H, [(t.get_text().replace("\n", " "), _corners(t, r)) for t in dict.fromkeys(drawn)], []
        for i, (s, p) in enumerate(box):
            if p[:, 0].min() < 0 or p[:, 0].max() > W or p[:, 1].min() < foot or p[:, 1].max() > H:
                bad.append(f"出界：{s}")
            bad += [f"重叠：{s} × {s2}" for s2, q in box[i + 1:] if _hit(p, q)]
        return bad

    def export(self, path, label=None, dpr=2):
        """导出 path.png 和 path.pdf；label 用于标注“示例数据”，画真实数据时留空"""
        path, bad = Path(path), self.lint()
        if label:
            self.fig.text(1 - 3 / self.w, 3 / self.H, label, ha="right", va="bottom", fontsize=min(4.5, max(2.2, pt(self.w) / 80)), color="#888888", family=CJK)
        self.fig.savefig(f"{path}.png", dpi=PPI * dpr, facecolor="white")
        self.fig.savefig(f"{path}.pdf", facecolor="white")
        print(f"{path.parent.name}/{path.name}：" + ("文字检查通过" if not bad else f"文字问题 {len(bad)} 处\n  " + "\n  ".join(bad)))

    def save(self, script, label="示例数据", dpr=2):
        """复刻图专用：存进条目并生成对比图。原图分辨率很低时把 dpr 调到 4–6，复刻图才不发糊"""
        entry = Path(script).resolve().parent.parent
        self.export(entry / "replica", label, dpr)
        compare(entry, self.box)


def compare(entry, box):
    """带“原图 / 复刻”标注的对比图；扁图上下排，其余左右排"""
    o = Image.open(entry / "figure.png").convert("RGB").crop(box)
    r = Image.open(entry / "replica.png").convert("RGB")
    wide = o.width > o.height * 1.6
    w, g, lab = (1500 if wide else 1100), 40, 50
    o, r = (im.resize((w, round(im.height * w / im.width)), Image.LANCZOS) for im in (o, r))
    size = (w + 2 * g, o.height + r.height + 2 * lab + 2 * g) if wide else (2 * w + 3 * g, max(o.height, r.height) + lab + g)
    out = Image.new("RGB", size, "white"); d = ImageDraw.Draw(out)
    f = ImageFont.truetype(findfont(FontProperties(family=CJK)), 26)
    src = json.loads((entry / "source.json").read_text("utf-8")) if (entry / "source.json").exists() else {}
    for (x, y), im, s, col in (((g, 0), o, f"原图  {src.get('journal', '')} {src.get('figure', '')}", "#1F5FA8"),
                               ((g, lab + o.height + g) if wide else (2 * g + w, 0), r, "复刻", "#B5402A")):
        d.text((x, y + 9), s, font=f, fill=col); out.paste(im, (x, y + lab))
        d.rectangle((x - 1, y + lab - 1, x + w, y + lab + im.height), outline="#CCCCCC")
    out.save(entry / "compare.png")


def _entry(id_):
    return Path(__file__).resolve().parent.parent / "entries" / id_


def line(id_, x0, y0, x1, y1, color="black"):
    a = np.asarray(Image.open(_entry(id_) / "figure.png").convert("RGB").crop((x0, y0, x1, y1)), float)
    v = a.mean(0) if a.mean(0).std(0).sum() > a.mean(1).std(0).sum() else a.mean(1)
    ink = np.array(to_rgb(color)) * 255
    k = int(np.abs(v - ink).sum(1).argmin())
    if k in (0, len(v) - 1):
        sys.exit("线条贴着框边，请把框放宽一点")
    bg = np.where(np.arange(len(v))[:, None] < k, v[0], v[-1]); bg[k] = (v[0] + v[-1]) / 2
    px = (np.clip(((bg - v) * (bg - ink)).sum(1) / np.maximum(((bg - ink) ** 2).sum(1), 1), 0, 1)).sum()
    print(f"线宽约 {px:.1f} px = {pt(px):.2f} pt（按线条颜色 {color} 估算）")


def zoom(id_, x0, y0, x1, y1):
    e = _entry(id_); k = max(1, 1400 // (x1 - x0)); ims = [Image.open(e / "figure.png").convert("RGB").crop((x0, y0, x1, y1))]
    code = (e / "code" / "replica.py").read_text("utf-8") if (e / "code" / "replica.py").exists() else ""
    if "Canvas((" in code:
        bx, by = [int(s) for s in code.split("Canvas((")[1].split(")")[0].split(",")][:2]
        rep = Image.open(e / "replica.png").convert("RGB")
        q = rep.width / (int(code.split("Canvas((")[1].split(")")[0].split(",")[2]) - bx)     # 复刻图相对原图的放大倍数
        ims.append(rep.crop([round(q * n) for n in (x0 - bx, y0 - by, x1 - bx, y1 - by)]))
    ims = [i.resize(((x1 - x0) * k, (y1 - y0) * k), Image.LANCZOS) for i in ims]
    out = Image.new("RGB", (ims[0].width, sum(i.height + 12 for i in ims)), "#FF00AA")
    for n, i in enumerate(ims):
        out.paste(i, (0, n * (i.height + 12)))
    p = Path(tempfile.gettempdir()) / f"zoom_{id_}_{x0}_{y0}.png"; out.save(p); print(p)


if __name__ == "__main__":
    if len(sys.argv) < 7 or sys.argv[1] not in ("line", "zoom"):
        sys.exit(__doc__)
    {"line": line, "zoom": zoom}[sys.argv[1]](sys.argv[2], *map(int, sys.argv[3:7]), *sys.argv[7:8])
