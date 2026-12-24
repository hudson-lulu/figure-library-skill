"""可复用的绘图模块。先想清楚要回答的问题和手里的数据，再来这里挑；挑不到才写新的，写完补进来。

  parts.py list         列出每个模块：回答什么问题、要什么数据、为什么这样编码、什么时候别用
  parts.py demo 目录    用随机数据把全部模块画一遍，检查能否正常使用

约定：同一组行（或列）的模块都以 0, 1, 2… 为中心，放进等高（等宽）的坐标区就自动对齐。
注明“画布”的模块画在 kit.Canvas.full() 上：坐标是像素，y 向下。颜色、字号都由调用者给，不绑定某篇论文。
"""
import sys
import numpy as np
from matplotlib.colors import LinearSegmentedColormap, ListedColormap
from matplotlib.patches import Circle, Ellipse, PathPatch, Polygon, Rectangle
from matplotlib.path import Path as Curve
from kit import Canvas, dot, fit, plt, pt

PARTS = {}


def part(**info):
    def add(f):
        PARTS[f.__name__] = (f, info)
        return f
    return add


def bare(ax):
    ax.tick_params(length=0)
    for s in ax.spines.values():
        s.set_visible(False)


def ramp(*colors):
    return LinearSegmentedColormap.from_list("ramp", colors)


# ---------- 共用行或列的图 ----------
@part(问题="每一行属于哪一类", 数据="n 个颜色", 编码="窄色条只管认类别，后面各图不必重复图例", 别用="类别少于 3 个", 出处="quan2026-f2")
def strip(ax, colors):
    ax.imshow(np.arange(len(colors))[:, None], cmap=ListedColormap(list(colors)), aspect="auto")
    ax.set(xticks=[], yticks=[]); bare(ax)


@part(问题="总量多少、各部分占多少", 数据="k×n 矩阵（k 个部分，n 行或列），ok 标出有数据的行",
      编码="长度从 0 起可直接比较；缺失整格填浅灰，和 0 区分开", 别用="要精确比较中间几段时（没有共同起点）", 出处="quan2026-f2, bai2026-f1")
def stacked(ax, V, colors, ok=None, horizontal=False, width=.9, missing="#CCCCCC", full=100):
    V = np.asarray(V, float); n = V.shape[1]; at = np.arange(n); base = np.zeros(n)
    ok = np.ones(n, bool) if ok is None else np.asarray(ok, bool)
    draw = (lambda i, v, b, c: ax.barh(at[i], v, width, left=b, color=c)) if horizontal else (lambda i, v, b, c: ax.bar(at[i], v, width, bottom=b, color=c))
    for v, c in zip(V, colors):
        draw(ok, v[ok], base[ok], c); base = base + np.where(ok, v, 0)
    if (~ok).any():
        draw(~ok, full, 0, missing)
    if horizontal:
        ax.set(ylim=(n - .5, -.5), yticks=[])
    else:
        ax.set(xlim=(-.5, n - .5), xticks=[])


@part(问题="行×列的数值有什么规律", 数据="矩阵；NaN 表示缺失", 编码="有正负就用双色、中点为白，只有大小就用单色渐变；行列按生物学顺序或数值排，不按字母",
      别用="需要读出精确数值时", 出处="quan2026-f2, vilarrasa2026-f2")
def heat(ax, M, cmap, vmin, vmax, grid=None, missing="#8C8C8C"):
    M = np.ma.masked_invalid(np.asarray(M, float)); r, c = M.shape
    cmap = plt.get_cmap(cmap).copy(); cmap.set_bad(missing)
    kw = dict(edgecolor=grid[0], linewidth=grid[1]) if grid else dict(edgecolor="none", linewidth=0, rasterized=True)
    ax.pcolormesh(np.arange(c + 1) - .5, np.arange(r + 1) - .5, M, cmap=cmap, vmin=vmin, vmax=vmax, **kw)
    ax.set(xlim=(-.5, c - .5), ylim=(r - .5, -.5))


@part(问题="同一格里另外两个量是否与底色一致", 数据="与热图同形、已缩放到 0–1 的两个矩阵", 编码="点大小管一个量，透明度管次要的一个；最重要的量留给底色",
      别用="格子小于约 12 px，或三个量都要精确比较", 出处="vilarrasa2026-f2")
def dots(ax, size01, alpha01, d=(5, 11.7), ink=(.137, .122, .125)):
    size01, alpha01 = np.asarray(size01, float), np.asarray(alpha01, float)
    y, x = np.mgrid[:size01.shape[0], :size01.shape[1]]
    ax.scatter(x.ravel(), y.ravel(), s=dot_size(size01, d).ravel(), c=dot_ink(alpha01, ink), lw=0)


def dot_size(v, d=(5, 11.7)):
    return dot(d[0] + (d[1] - d[0]) * np.asarray(v, float) ** .45)


def dot_ink(a, ink=(.137, .122, .125)):
    return [(*ink, .1 + .9 * q) for q in np.ravel(a)]


@part(问题="每个样本有哪些临床特征、哪些数据齐全", 数据="{特征名: n 个颜色}", 编码="一列一个样本，先按主要分组排序；下面的图共用同一列序",
      别用="样本超过约 100 个（格子太窄）", 出处="bai2026-f1")
def tracks(ax, rows, size, cell=.9):
    n = len(next(iter(rows.values())))
    for i, cols in enumerate(rows.values()):
        ax.bar(np.arange(n), cell, cell, bottom=i - cell / 2, color=list(cols))
    ax.set(xlim=(-.5, n - .5), ylim=(len(rows) - .5, -.5), xticks=[]); ax.set_yticks(range(len(rows)), list(rows), fontsize=size); bare(ax)


@part(问题="谁排在前面", 数据="名称和得分", 编码="按得分降序，横排便于读名称；颜色重复编码得分，只为强调", 别用="没有排序含义的类别", 出处="liu2026-f3")
def rank(ax, names, score, cmap, size, ink="#4D4D4D", lw=None, grid=True):
    score = np.asarray(score, float); o = np.argsort(-score, kind="stable"); s, n = score[o], len(o)
    ax.barh(range(n), s, .9, color=cmap((s - s.min()) / max(np.ptp(s), 1e-12)), edgecolor="black", lw=pt(1.5) if lw is None else lw)
    ax.set(ylim=(n - .4, -.6)); ax.set_yticks(range(n), [names[k] for k in o], fontsize=size, color=ink)
    if grid:
        ax.grid(color="#E9E9E9", lw=pt(1.3)); ax.set_axisbelow(True)
    bare(ax)


# ---------- 画布上的图 ----------
@part(问题="谁和谁关系强，枢纽是谁", 数据="名称和对称权重矩阵（≥0）", 编码="圆形排布不暗示远近，只看连线；强边深且粗、最后画，弱边做底；自动换顺序避免名称相撞",
      别用="节点超过约 60 个，或距离本身有意义", 出处="liu2026-f3")
def ring(ax, names, W, center, radius, cmap, size, lw=(.45, 1.2), gamma=1.8, keep=1.0, fc="#87CEEB", tries=6000, seed=0):
    n = len(names); th = np.linspace(0, 2 * np.pi, n, endpoint=False)
    px, py = center[0] + radius * np.cos(th), center[1] - radius * np.sin(th)
    wid = np.array([size / fit(g, 1) for g in names]) + 2.5; high = size / pt(1) * 1.25
    rng, best = np.random.default_rng(seed), (-np.inf, None)
    for _ in range(tries):
        o = rng.permutation(n); w = wid[o]
        gap = np.maximum(abs(px - np.roll(px, -1)) - (w + np.roll(w, -1)) / 2, abs(py - np.roll(py, -1)) - high).min()
        if gap > best[0]:
            best = (gap, o)
    x, y = np.empty(n), np.empty(n); x[best[1]], y[best[1]] = px, py
    i, j = np.triu_indices(n, 1); w = np.asarray(W, float)[i, j]
    m = (w > 0) & (w >= np.quantile(w, 1 - keep)); i, j, w = i[m], j[m], w[m]
    u = ((w - w.min()) / max(np.ptp(w), 1e-12)) ** gamma
    for k in np.argsort(u):
        ax.plot(x[[i[k], j[k]]], y[[i[k], j[k]]], color=cmap(u[k]), lw=pt(lw[0] + (lw[1] - lw[0]) * u[k]), zorder=1, solid_capstyle="round")
    for g, p, q in zip(names, x, y):
        ax.text(p, q, g, fontsize=size, ha="center", va="center", zorder=3, bbox=dict(boxstyle="square,pad=.1", fc=fc, ec="none"))


@part(问题="各组什么时候做了什么处理", 数据="每组一串 (终点x, 颜色, 文字, 类型)，类型为 bar / break / arrow", 编码="各组左端对齐处理起点；太长的间隔用断口，避免误当成真实长度；箭头段表示到取材",
      别用="时间点多到需要真实刻度时（改用带刻度的轴）", 出处="yin2026-f5")
def timeline(ax, y, x0, segs, size, h=16, lw=None):
    lw = pt(1.8) if lw is None else lw; u, v = y - h / 2, y + h / 2
    def poly(p, c): ax.add_patch(Polygon(p, fc=c, ec="black", lw=lw, joinstyle="miter", zorder=3))
    for x1, col, text, *kind in segs:
        kind = kind[0] if kind else "bar"; text, tx = text if isinstance(text, tuple) else (text, None); mid = (x0 + x1) / 2
        if kind == "arrow":
            head = 1.7 * h; b = x1 - head; mid = (x0 + b) / 2
            poly([(x0, u), (b, u), (b, y - 1.06 * h), (x1, y), (b, y + 1.06 * h), (b, v), (x0, v)], col)
        elif kind == "break":
            a, b, s = x0 + .2 * (x1 - x0), x0 + .372 * (x1 - x0), .875 * h
            poly([(x0, u), (a, u), (a + s, v), (x0, v)], col); poly([(b, u), (x1, u), (x1, v), (b + s, v)], col)
            ax.plot(np.linspace(a + s / 2, b + s / 2, 6), y + h * np.array([0, -.31, .06, -.31, .06, -.06]), color="black", lw=lw)
        else:
            poly([(x0, u), (x1, u), (x1, v), (x0, v)], col)
        if text:
            ax.text(mid if tx is None else tx, y - 1.4 * h, text, fontsize=size, ha="center", va="center")
        x0 = x1


@part(问题="颜色对应多少", 数据="色带、范围、刻度", 编码="刻度画在色标内侧，省位置；范围必须和热图用同一组 vmin/vmax", 别用="颜色只表示类别时（用 swatches）", 出处="quan2026-f2, vilarrasa2026-f2, liu2026-f3")
def colorbar(ax, box, cmap, lo, hi, ticks, labels, size, ink="black", tick=None, dx=9, horizontal=False, **font):
    x0, y0, x1, y1 = box; lim = ax.get_xlim(), ax.get_ylim(); g = np.linspace(lo, hi, 300)
    if horizontal:
        ax.imshow(g[None], cmap=cmap, vmin=lo, vmax=hi, extent=(x0, x1, y1, y0), aspect="auto", zorder=2)
    else:
        ax.imshow(g[::-1, None], cmap=cmap, vmin=lo, vmax=hi, extent=(x0, x1, y1, y0), aspect="auto", zorder=2)
        for t, s in zip(ticks, labels):
            y = y1 - (t - lo) / (hi - lo) * (y1 - y0)
            if tick:
                for a, b in ((x0, x0 + .24 * (x1 - x0)), (x1 - .24 * (x1 - x0), x1)):
                    ax.plot((a, b), (y, y), color=tick[0], lw=tick[1], solid_capstyle="butt")
            ax.text(x1 + dx, y, s, fontsize=size, va="center_baseline", color=ink, **font)
    ax.set(xlim=lim[0], ylim=lim[1])


@part(问题="颜色对应哪一类", 数据="[(名称, 颜色)] 和每项的 y", 编码="图例顺序与图中堆叠顺序一致，减少来回找", 别用="能把名称直接写在图上时", 出处="bai2026-f1, quan2026-f2")
def swatches(ax, x, ys, items, size, box=(30, 31), dx=39, title=None, title_size=None):
    if title:
        ax.text(x, title[1], title[0], fontsize=title_size or size, fontweight="bold", va="center")
    for y, (s, c) in zip(ys, items):
        ax.add_patch(Rectangle((x, y - box[1] / 2), *box, color=c, lw=0)); ax.text(x + dx, y, s, fontsize=size, va="center")


# ---------- 示意图小图标（画布） ----------
def arrow_down(ax, x, y, col, length=31, lw=3.6):
    """箭头尖落在 (x, y)"""
    kw = dict(color=col, lw=pt(lw), solid_capstyle="round", solid_joinstyle="round")
    ax.plot([x, x], [y - length, y - 2], **kw); ax.plot([x - 7, x, x + 7], [y - 9, y - 1.5, y - 9], **kw)


def syringe(ax, x, y, col="#4DB2C9", dark="#3E9DBD", light="#A6DBE8"):
    """针尖落在 (x, y)"""
    ax.plot([x, x], [y, y - 8], color=dark, lw=pt(1.2))
    ax.add_patch(Polygon([(x - 5.5, y - 12), (x + 5.5, y - 12), (x + 1.5, y - 7), (x - 1.5, y - 7)], fc=col, lw=0))
    for top, w, h, c in ((-28, 11.5, 9, light), (-20, 11.5, 9, col), (-31, 15, 3.4, dark), (-35, 5, 4.2, light), (-38, 9.5, 3.6, light)):
        ax.add_patch(Rectangle((x - w / 2, y + top), w, h, fc=c, lw=0))


def mouse(ax, x, y):
    """自绘简化小鼠，朝左；(x, y) 约为身体中心"""
    C, M, line = Curve.CURVE4, Curve.MOVETO, dict(ec="#222222", lw=pt(1.3), joinstyle="round")
    def shape(p, fc, z): ax.add_patch(PathPatch(Curve([(x + a, y + b) for a, b in p], [M] + [C] * (len(p) - 1)), fc=fc, zorder=z, **line))
    shape([(13, 3), (20, 4), (25, 7), (31, 0), (28, 7), (20, 8), (13, 6)], "#C9A08C", 2)
    shape([(-30, 3), (-26, -5), (-21, -10), (-14, -11), (-7, -17), (3, -18), (10, -8), (14, -2), (15, 9), (9, 9.5),
           (0, 10), (-8, 10), (-14, 9.5), (-20, 8), (-28, 7), (-30, 3)], "#CBCBCB", 3)
    ax.add_patch(Ellipse((x - 16, y - 10), 7.5, 10.5, angle=-12, fc="#F2A3AE", zorder=5, **line))
    ax.add_patch(Circle((x - 22, y - 2), 1.1, fc="black", lw=0, zorder=5))
    ax.plot([x - 30, x - 24], [y + 3.5, y + 4], color="#222222", lw=pt(.9), zorder=5)
    for dx in (-17, 9): ax.add_patch(Ellipse((x + dx, y + 9.5), 7, 2.6, fc="#C98088", zorder=4, **line))


def demo(folder):
    """换一套和原论文无关的数据与尺寸，把模块拼成一张新图"""
    from pathlib import Path
    rng = np.random.default_rng(7); c = Canvas((0, 0, 1600, 1130)); f = c.full(); S, B = pt(20), pt(24)
    CT, IR = "#2FAAA9", "#E16D69"; head = lambda x, y, s: f.text(x, y, s, fontsize=B, fontweight="bold", va="center")
    head(20, 28, "a  Design (timeline)")
    for y, name, segs in ((120, "Sham", [(1500, CT, "28 d", "arrow")]), (215, "Irradiated", [(420, IR, "Day 0"), (1080, "#F3C494", "14 d", "break"), (1500, CT, "14 d", "arrow")])):
        mouse(f, 200, y); f.text(20, y, name, fontsize=S, va="center"); timeline(f, y, 250, segs, S)
    arrow_down(f, 250, 203, IR); syringe(f, 1080, 205)
    types = ["Keratinocyte", "Fibroblast", "Endothelial", "Macrophage", "T cell", "Neutrophil", "Mast"]; n = len(types)
    pal = ["#4C78A8", "#F2A65A", "#54A24B", "#B279A2", "#E45756", "#72B7B2", "#9D755D"]
    head(20, 290, "b  Composition (strip, stacked, heat)")
    a = c.ax(170, 330, 184, 600); strip(a, pal); a.set_yticks(range(n), types, fontsize=S)
    p = rng.uniform(.25, .75, n); a = c.ax(192, 330, 370, 600); stacked(a, [p, 1 - p], [CT, IR], horizontal=True, width=.7); a.tick_params(labelsize=S); a.set_xticks([0, .5, 1])
    M = rng.normal(0, 1.5, (n, 5)); M[2, 3] = np.nan; dv = ramp("#17469C", "#FFFFFF", "#E8331E")
    a = c.ax(385, 330, 620, 600); heat(a, M, dv, -4, 4, ("#444444", .2)); a.set_yticks([]); a.set_xticks(range(5), ["1 d", "3 d", "7 d", "14 d", "28 d"], fontsize=S); a.tick_params(length=0)
    colorbar(f, (640, 345, 655, 440), dv, -4, 4, [-4, 0, 4], ["−4", "0", "4"], S, tick=("white", .4))
    swatches(f, 640, [490, 520, 550], [("Sham", CT), ("Irradiated", IR), ("No data", "#8C8C8C")], S, (18, 18), 26)
    head(830, 290, "c  Three values per cell (heat, dots)")
    E, A, T = rng.random((6, 18)), rng.random((6, 18)), rng.random((6, 18)); sq = ramp("#5E94C8", "#FBF7B7", "#E24A37")
    a = c.ax(900, 330, 1450, 600); heat(a, E, sq, 0, 1); dots(a, A, T, (6, 20)); a.set_xticks([]); a.set_yticks(range(6), [f"Stage {k + 1}" for k in range(6)], fontsize=S); bare(a)
    colorbar(f, (1475, 345, 1492, 440), sq, 0, 1, [0, .5, 1], ["0", "0.5", "1"], S, tick=("black", .3))
    head(20, 680, "d  Samples (tracks, stacked with missing)")
    N = 14; g = np.arange(N) < 6; ok = rng.random(N) > .2
    a = c.ax(170, 710, 700, 800); tracks(a, {"Group": np.where(g, CT, IR), "Sex": rng.choice(["#6B5D7A", "#F8B295"], N), "RNA-seq": np.where(ok, "#A59692", "#CCCCCC")}, S)
    a = c.ax(170, 815, 700, 1080); stacked(a, 100 * rng.dirichlet(np.ones(4) * 2, N).T, pal[:4], ok); a.set_ylim(0, 100); a.tick_params(labelsize=S)
    head(830, 680, "e  Hubs (rank, ring)")
    genes = "COL1A1 COL3A1 TGFB1 ACTA2 FN1 SPP1 IL6 CXCL12 POSTN VIM MMP9 TIMP1 PDGFRA DCN LUM CD68 KRT14 VEGFA".split(); h = np.linspace(1, .2, len(genes))
    a = c.ax(930, 710, 1180, 1070); rank(a, genes[:9], 2 * h[:9], ramp("#5993C2", "#AF8598", "#E74545"), S); a.tick_params(labelsize=S)
    ring(f, genes, np.outer(h, h) * rng.uniform(.6, 1.2, (len(h),) * 2), (1405, 890), 145, ramp("#FEEAE3", "#EE6A50", "#9E1B1E"), pt(15), (.8, 3), tries=500)
    c.export(Path(folder) / "模块总览", "示例数据")


if __name__ == "__main__":
    if sys.argv[1:2] == ["list"]:
        for name, (_, info) in PARTS.items():
            print(f"\n{name}\n  " + "\n  ".join(f"{k}：{v}" for k, v in info.items()))
    elif sys.argv[1:2] == ["demo"] and len(sys.argv) == 3:
        demo(sys.argv[2])
    else:
        sys.exit(__doc__)
