"""可复用的绘图模块。先想清楚要回答的问题和手里的数据，再来这里挑；挑不到才写新的，写完补进来。

  parts.py list         列出每个模块：回答什么问题、要什么数据、为什么这样编码、什么时候别用
  parts.py demo 目录    用随机数据把全部模块画一遍，检查能否正常使用

约定：同一组行（或列）的模块都以 0, 1, 2… 为中心，放进等高（等宽）的坐标区就自动对齐。
注明“画布”的模块画在 kit.Canvas.full() 上：坐标是像素，y 向下。颜色、字号都由调用者给，不绑定某篇论文。
"""
import sys
import numpy as np
from matplotlib.colors import LinearSegmentedColormap, ListedColormap
from matplotlib.patches import Circle, Ellipse, FancyBboxPatch, PathPatch, Polygon, Rectangle, Wedge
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


# ---------- 分组比较与时间过程 ----------
def bracket(ax, x0, x1, y, text, size, lw, gap=0, va="bottom"):
    """两组之间的比较线，文字在线上方；坐标随所在坐标区"""
    ax.plot([x0, x1], [y, y], color="black", lw=lw, solid_capstyle="butt", clip_on=False)
    ax.text((x0 + x1) / 2, y + gap, text, fontsize=size, ha="center", va=va, clip_on=False)


@part(问题="几组的水平差多少、个体离散如何", 数据="每组一串原始值；组的颜色和空心标记形状；要标的比较 (i, j, 高度, 文字)",
      编码="空心柱给均值、误差线给标准差、空心点给每个个体；组别用颜色和形状双重编码，黑白打印也分得开", 别用="每组超过约 30 个点（改箱线或小提琴）", 出处="kim2026-f6")
def bardots(ax, groups, colors, markers, size, sig=(), lw=None, ms=6.5, width=.64, seed=0, gap=0):
    lw = pt(2.6) if lw is None else lw; rng = np.random.default_rng(seed)
    for i, (v, c, m) in enumerate(zip(groups, colors, markers)):
        v = np.asarray(v, float); mean, sd = v.mean(), v.std(ddof=1)
        ax.bar(i, mean, width, fc="none", ec=c, lw=lw)
        ax.errorbar(i, mean, sd, color=c, lw=lw * .8, capsize=pt(width * 14), capthick=lw * .8, zorder=3)
        x = i + rng.permutation(np.linspace(-.24, .24, len(v)))
        ax.scatter(x, v, s=dot(ms * 1.6), marker=m, fc="none", ec=c, lw=lw * .65, zorder=4, clip_on=False)
    for i, j, y, t in sig:
        bracket(ax, i, j, y, t, size, lw, gap)


@part(问题="每一组加了哪些处理", 数据="行名和每组的 +/−", 编码="组名换成加减号矩阵，因子设计一眼可读，横轴不用写长组名", 别用="组之间不是因子组合时", 出处="kim2026-f6, deng2026-f5")
def signs(ax, xs, ys, names, table, size, name_x, **font):
    """画布坐标。table[行][组] 为真写 +，否则写 −"""
    for y, name, row in zip(ys, names, table):
        ax.text(name_x, y, name, fontsize=size, ha="center", va="center", linespacing=1.05, **font)
        for x, v in zip(xs, row):
            ax.text(x, y, "+" if v else "−", fontsize=size * 1.15, ha="center", va="center", **font)


@part(问题="几组随时间怎么长、从何时分开", 数据="x 位置；每组 (均值, 标准误, 颜色, 标记)", 编码="线给趋势、点给取样时刻、误差线给标准误；处理时刻用向下箭头标在曲线上方",
      别用="组数超过约 6 个（改分面）", 出处="ji2026-f1")
def growth(ax, x, series, lw=None, ms=8, cap=7):
    lw = pt(2.6) if lw is None else lw; ax.patch.set_visible(False)     # 底色透明，图例和箭头画在画布上时不被盖住
    for mean, sem, c, m in series:
        ax.errorbar(x, mean, sem, color=c, lw=lw, marker=m, ms=pt(ms), markeredgecolor="none", capsize=pt(cap), capthick=lw, elinewidth=lw, clip_on=False)
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)


@part(问题="各组何时给药照射、哪些天监测、哪天取材", 数据="时间点 (x, 标签, 类型)：done 实心、watch 空心、test 强调色；事件 (x, 文字)",
      编码="点的实心与空心区分干预日和仅监测日；长间隔用 // 断开；下方大括号概括整段在做什么", 别用="需要真实时间比例时", 出处="deng2026-f5")
def dot_timeline(ax, y, x0, x1, points, size, gap=None, events=(), brace=None, lw=None, r=13, accent="#C65A3C", event_top=62):
    """画布坐标，y 向下。gap=(左端, 右端) 为断口；brace=(x左, x右, 文字)"""
    lw = pt(4) if lw is None else lw
    for a, b in (((x0, gap[0]), (gap[1], x1 - 22)) if gap else ((x0, x1 - 22),)):
        ax.plot([a, b], [y, y], color="black", lw=lw, solid_capstyle="butt")
    ax.add_patch(Polygon([(x1 - 24, y - 9), (x1, y), (x1 - 24, y + 9)], fc="black", lw=0))
    if gap:
        ax.text(sum(gap) / 2, y + 1, "//", fontsize=size, ha="center", va="center")
    for x, label, kind in points:
        fc, ec = {"done": ("black", "black"), "watch": ("white", "#A6A6A6"), "test": (accent, accent)}[kind]
        ax.add_patch(Circle((x, y), r - (3 if kind == "watch" else 0), fc=fc, ec=ec, lw=pt(6 if kind == "watch" else 1), zorder=3))
        ax.text(x, y + 2.9 * r, label, fontsize=size, ha="center", va="center")
    for x, text in events:
        ax.plot([x, x], [y - event_top - 45, y - r - 20], color="black", lw=lw)
        ax.add_patch(Polygon([(x - 11, y - r - 24), (x + 11, y - r - 24), (x, y - r - 3)], fc="black", lw=0))
        ax.text(x, y - event_top - 62, text, fontsize=size, ha="center", va="center")
    if brace:
        a, b, text = brace; top, mid, m = y + 4.1 * r, y + 5.3 * r, (a + b) / 2
        path = [(a, top), (a, mid), (a, mid), (a + 14, mid), (m - 12, mid), (m, mid), (m, mid + 14), (m, mid), (m + 12, mid), (b - 14, mid), (b, mid), (b, mid), (b, top)]
        codes = [1, 3, 3, 2, 2, 3, 3, 3, 3, 2, 3, 3, 2]
        ax.add_patch(PathPatch(Curve(path, codes), fc="none", ec="#A6A6A6", lw=pt(4)))
        ax.text(m, mid + 36, text, fontsize=size, ha="center", va="center")


def radiation(ax, x, y, r=18, disk="#F4C84A", ink="#222222"):
    """电离辐射标志"""
    ax.add_patch(Circle((x, y), r, fc=disk, ec=ink, lw=pt(1.5), zorder=4))
    for t in (30, 150, 270):
        ax.add_patch(Wedge((x, y), r * .82, t - 30, t + 30, fc=ink, lw=0, zorder=5))
    ax.add_patch(Circle((x, y), r * .24, fc=disk, lw=0, zorder=6)); ax.add_patch(Circle((x, y), r * .13, fc=ink, lw=0, zorder=7))


@part(问题="多个条件在几类通路上整体偏高还是偏低", 数据="k×n 矩阵（k 圈 = 指标，n 个扇区 = 条件）和扇区名", 编码="圆环省横向空间，缺口处放圈的图例；相似条件用树状图排在一起，颜色以 0 为中点",
      别用="需要比较不同圈的精确大小（外圈面积天然更大），或条件少于约 12 个", 出处="chen2026-f1")
def ring_heat(ax, M, cmap, norm, center, r0, r1, labels, size, gap=45, ann=(), tree=True, label_pad=3, **font):
    """画布坐标，y 向下；从正右方起顺时针排，缺口 gap 度留在右上"""
    M = np.asarray(M, float); k, n = M.shape; cx, cy = center; step = (360 - gap) / n; h = (r1 - r0) / k; cmap = plt.get_cmap(cmap)
    for i in range(k):                                   # 第 0 行在最外圈
        for j in range(n):
            ax.add_patch(Wedge(center, r1 - i * h, j * step, (j + 1) * step, width=h, fc=cmap(norm(M[i, j])), ec="none"))
    for j, s in enumerate(labels):
        t = (j + .5) * step; c, q = np.cos(np.deg2rad(t)), np.sin(np.deg2rad(t))
        left = 90 < t % 360 < 270
        ax.text(cx + (r1 + label_pad) * c, cy + (r1 + label_pad) * q, s, fontsize=size, rotation=180 - t if left else -t,
                rotation_mode="anchor", ha="right" if left else "left", va="center", **font)
    for i, col in enumerate(ann):                        # 缺口起点处的小色条，对应每一圈
        ax.add_patch(Wedge(center, r1 - i * h - h * .12, 360 - gap + .6, 360 - gap + 4.2, width=h * .76, fc=col, lw=0))
    if tree:
        order, merges = cluster(M.T)
        pos = {j: (np.deg2rad((j + .5) * step), 0.) for j in range(n)}; top = merges[-1][2] or 1
        for new, (p, q, d) in enumerate(merges, n):
            (tp, rp), (tq, rq) = pos[p], pos[q]; rr = (d / top) ** .5
            R = lambda v: r0 - 2 - r0 * .36 * v
            arc = np.linspace(tp, tq, 30)
            ax.plot(cx + np.r_[R(rp) * np.cos(tp), R(rr) * np.cos(arc), R(rq) * np.cos(tq)],
                    cy + np.r_[R(rp) * np.sin(tp), R(rr) * np.sin(arc), R(rq) * np.sin(tq)], color="#555555", lw=pt(.5))
            pos[new] = ((tp + tq) / 2, rr)
        return order


def cluster(X):
    """平均连接层次聚类（不依赖 scipy）。返回 (叶子顺序, [(左, 右, 距离)])；新节点编号从 len(X) 起"""
    X = np.asarray(X, float); n = len(X); active = {i: [i] for i in range(n)}; merges = []
    D = np.sqrt(((X[:, None] - X[None]) ** 2).sum(-1))
    while len(active) > 1:
        ids = list(active)
        d, p, q = min((D[np.ix_(active[p], active[q])].mean(), p, q) for i, p in enumerate(ids) for q in ids[i + 1:])
        merges.append((p, q, d)); active[n + len(merges) - 1] = active.pop(p) + active.pop(q)
    return next(iter(active.values())), merges


@part(问题="几组里哪些功能的基因变了", 数据="点的 x、y、直径（像素）和颜色值；分类框的边界与类名", 编码="同一功能的基因用竖线框在一起并写类名，点大小表示表达比例、颜色表示高低；要讲的基因名标红",
      别用="组数很多（改热图）", 出处="zhu2026-f3")
def framed_dots(ax, xs, ys, D, V, cmap, lo, hi, box, dividers, titles, title_y, size, lw=None):
    """画布坐标。D、V 为 len(ys)×len(xs)；box=(x0,y0,x1,y1)；titles=[(中心x, 类名)]"""
    lw = pt(2.2) if lw is None else lw; x0, y0, x1, y1 = box; cmap = plt.get_cmap(cmap)
    ax.add_patch(Rectangle((x0, y0), x1 - x0, y1 - y0, fc="none", ec="black", lw=lw))
    for x in dividers:
        ax.plot([x, x], [y0, y1], color="black", lw=lw)
    for i, y in enumerate(ys):
        for j, x in enumerate(xs):
            ax.add_patch(Circle((x, y), D[i][j] / 2, fc=cmap((V[i][j] - lo) / (hi - lo)), ec="none"))
    for x, t in titles:
        ax.text(x, title_y, t, fontsize=size, ha="center", va="center")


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


@part(问题="几种给药方案各从哪天开始、打几次、和造模时段怎样对应", 数据="X：天数换成横坐标的函数；每组给药日；造模时段 (起, 止, 文字, 底色, 边色)",
      编码="所有组共用最下面一条真实比例的天数轴，竖着看就能对上造模时段；一个三角 = 一次给药；开始晚的组整行右移，省掉文字说明", 别用="间隔悬殊到真实比例放不下时（用 timeline 的断口）", 出处="zhao2026-f6")
def dose_rows(ax, X, rows, lw=None, tick=9, tri=(11, 12), gap=5):
    """画布坐标。rows = [(基线 y, 给药日列表, 三角颜色)]"""
    lw = pt(1.8) if lw is None else lw
    for y, days, col in rows:
        x = [X(d) for d in days]
        ax.plot([min(x), max(x)], [y, y], color="black", lw=lw, solid_capstyle="projecting")
        for q in x:
            ax.plot([q, q], [y - tick, y], color="black", lw=lw, solid_capstyle="butt")
            b = y - tick - gap
            ax.add_patch(Polygon([(q - tri[0] / 2, b - tri[1]), (q + tri[0] / 2, b - tri[1]), (q, b)], fc=col, lw=0))


def phase_axis(ax, X, y, phases, days, size, h=17, tick=9, lw=None, edge_lw=None):
    """dose_rows 配套的共用天数轴：y 是轴线，刻度朝上，时段色块贴在轴线下方。时段必须首尾相接"""
    lw = pt(1.8) if lw is None else lw; edge_lw = lw if edge_lw is None else edge_lw
    assert all(a[1] == b[0] for a, b in zip(phases, phases[1:])), "时段没有首尾相接"
    for d0, d1, text, fc, ec in sorted(phases, key=lambda p: p[4] != "black"):
        ax.add_patch(Rectangle((X(d0), y), X(d1) - X(d0), h, fc=fc, ec=ec, lw=edge_lw, zorder=2 + (ec != "black") * .1))
        ax.text((X(d0) + X(d1)) / 2, y + h / 2, text, fontsize=size, ha="center", va="center_baseline", zorder=4)
    ax.plot([X(phases[0][0]), X(phases[-1][1])], [y, y], color="black", lw=lw * 1.3, zorder=3)
    for d in days:
        ax.plot([X(d)] * 2, [y - tick, y], color="black", lw=lw, zorder=3); ax.text(X(d), y - tick - 13, f"{d}", fontsize=size, ha="center", va="center")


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


@part(问题="DNA 是完整、断裂还是修好了", 数据="左右端、中线 y、断口位置列表", 编码="两股正弦带交替压叠，碱基对用细竖线；断口处留白并散落碎片；同一张图里完整与断裂用同一套颜色和周期，差别只在断口",
      别用="要表示真实序列或碱基数时（改用轨道图）", 出处="fan2026-f4")
def dna(ax, x0, x1, y, breaks=(), h=15, period=64, colors=("#2E0F3F", "#8A2C6B"), lw=5, gap=26, phase=0, debris=True, zorder=3, rungs=None, rung_lw=1.6, step=.1, lesions=(), spark="#FFE600"):
    """画布坐标。breaks = 断口中心 x；lesions = 链还连着、只有碱基受损的位置（碱基对断成半截，两股各放一个火花）。rungs 给一个颜色就让碱基对统一用它；step = 碱基对间距占周期的比例"""
    cuts = [x0] + [q for b in sorted(breaks) for q in (b - gap / 2, b + gap / 2)] + [x1]
    for a, b in zip(cuts[::2], cuts[1::2]):
        x = np.linspace(a, b, max(int((b - a) * 1.5), 8)); t = 2 * np.pi * (x - x0) / period + phase
        for q in np.arange(a + 3, b - 1, period * step):
            v = h * np.cos(2 * np.pi * (q - x0) / period + phase); hurt = any(abs(q - m) < period * .13 for m in lesions)
            if abs(v) > h * .35 and not hurt:             # 交叉点附近不画碱基对
                ax.plot([q, q], [y - v, y], color=rungs or colors[0], lw=pt(rung_lw), zorder=zorder); ax.plot([q, q], [y, y + v], color=rungs or colors[1], lw=pt(rung_lw), zorder=zorder)
        up = np.sin(t) > 0                                # 每过半个周期换一股在上面
        for s, c in ((1, colors[0]), (-1, colors[1])):
            ax.plot(x, y - s * h * np.cos(t), color=c, lw=pt(lw), solid_capstyle="butt", zorder=zorder + .1)
        for s, c, on in ((1, colors[0], up), (-1, colors[1], ~up)):
            ax.plot(x, np.where(on, y - s * h * np.cos(t), np.nan), color=c, lw=pt(lw), solid_capstyle="butt", zorder=zorder + .2)
    if debris:
        for b in breaks:
            fragments(ax, b, y, h, zorder=zorder + .3)
    for m in lesions:
        v = h * abs(np.cos(2 * np.pi * (m - x0) / period + phase))
        for dx, up, c in ((-.075, 1, "#1E9E50"), (.0, -1, "#E60012"), (.055, -1, "#1E9E50"), (-.03, 1, "#1E9E50")):
            ax.plot([m + dx * period] * 2, [y - up * v * .92, y - up * v * .12], color=c, lw=pt(rung_lw), zorder=zorder)
        for dx, yy in ((.03, y - v), (-.03, y + v)):
            burst(ax, m + dx * period, yy, "", 5, h * .46, h * .4, 11, .72, spark, "#F5A800", .8, zorder + .5)


def fragments(ax, x, y, h=15, top="#C4161C", low="#0F7FA8", zorder=4):
    """断口处的碎片：上红下蓝，代表两侧断端"""
    for dx, dy, a, w, c in ((-7, -1.7, 35, 5, top), (6, -1.95, 40, 6, top), (-2, -2.1, 10, 4, top), (-3, -1.25, 95, 6, top), (3, -1.3, 80, 6, top), (1, -.7, 45, 5, low), (-4, -.1, 40, 5, low),
                            (4, .1, 100, 5, low), (0, .65, 60, 5, low), (-6, 1.25, 30, 5, low), (6, 1.35, 45, 6, low)):
        r = np.deg2rad(a); u = np.array([np.cos(r), np.sin(r)]) * w / 2; p = np.array([x + dx, y + dy * h])
        ax.plot(*np.array([p - u, p + u]).T, color=c, lw=pt(4 if abs(dy) > 1.2 and w > 4 and a < 60 else 2.4), solid_capstyle="butt", zorder=zorder)


def burst(ax, x, y, text, size, w=29, h=17, n=8, inner=.66, fc="white", ec="#F9B115", lw=3, zorder=5, angle=0, **font):
    """爆炸形标签，用于 ROS 等；angle 让文字略歪，几个放一起不呆板"""
    t = np.linspace(0, 2 * np.pi, 2 * n, endpoint=False) - np.pi / 2; r = np.where(np.arange(2 * n) % 2, inner, 1)
    ax.add_patch(Polygon(np.c_[x + w * r * np.cos(t), y + h * r * np.sin(t)], fc=fc, ec=ec, lw=pt(lw), joinstyle="miter", zorder=zorder))
    ax.text(x, y, text, fontsize=size, ha="center", va="center" if angle else "center_baseline", rotation=angle, zorder=zorder + .1, **font)


def bolt(ax, x, y, h=66, fc="#EE8012", zorder=5, flip=False, slim=1.0):
    """闪电，表示照射；尖端落在 (x, y)。默认从右上劈下，flip 改成从左上；slim 小于 1 更细"""
    p = np.array([(.17, 1), (.33, 1), (.22, .74), (.34, .74), (.2, .46), (.33, .46), (0, 0), (.1, .38), (.0, .38), (.12, .62), (.01, .62)])
    ax.add_patch(Polygon(np.c_[x + p[:, 0] * h * slim * (-1 if flip else 1), y - p[:, 1] * h], fc=fc, lw=0, zorder=zorder))


def tag(ax, x, y, w, h, text, size, fc, ec="#14284A", lw=3.4, r=6, zorder=5, **font):
    """圆角方块蛋白标签，(x, y) 是中心"""
    ax.add_patch(FancyBboxPatch((x - w / 2 + r, y - h / 2 + r), w - 2 * r, h - 2 * r, boxstyle=f"round,pad={r}", fc=fc, ec=ec, lw=pt(lw), zorder=zorder))
    ax.text(x, y, text, fontsize=size, ha="center", va="center_baseline", zorder=zorder + .1, **font)


def flow(ax, points, color="black", lw=1.6, head=(12, 17), end="arrow", zorder=4):
    """折线连线。end：arrow 实心箭头 = 促进或下一步，bar = 抑制，none = 只连线"""
    p = np.asarray(points, float); d = p[-1] - p[-2]; d = d / np.hypot(*d); nrm = np.array([-d[1], d[0]])
    q = p.copy()
    if end == "arrow":
        q[-1] = p[-1] - d * head[1] * .9
        ax.add_patch(Polygon([p[-1], p[-1] - d * head[1] + nrm * head[0] / 2, p[-1] - d * head[1] - nrm * head[0] / 2], fc=color, lw=0, zorder=zorder))
    elif end == "bar":
        ax.plot(*np.array([p[-1] - nrm * head[0], p[-1] + nrm * head[0]]).T, color=color, lw=pt(lw), solid_capstyle="butt", zorder=zorder)
    ax.plot(*q.T, color=color, lw=pt(lw), solid_joinstyle="miter", solid_capstyle="butt", zorder=zorder)


def trend(ax, x, y, up=True, color="#C00000", w=6.5, h=33):
    """粗箭头，表示升高或降低；(x, y) 是中心"""
    s = 1 if up else -1; k = h / 2
    ax.add_patch(Polygon([(x, y - s * k), (x + w, y - s * (k - 10)), (x + w * .55, y - s * (k - 10)), (x + w * .55, y + s * k), (x - w * .55, y + s * k), (x - w * .55, y - s * (k - 10)), (x - w, y - s * (k - 10))], fc=color, lw=0, zorder=5))


def membrane(ax, center, rx, ry, a0, a1, n=9, fc="#A9C6EE", ec="#6E93C9", lw=7, gap=.24, zorder=1):
    """虚线段组成的核膜或细胞膜弧线；角度按 y 向下的画布算，0 = 右，90 = 下。提示这只是边界的一部分"""
    e = np.linspace(a0, a1, n + 1); s = (a1 - a0) / n * gap / 2
    for a, b in zip(e[:-1] + s, e[1:] - s):
        t = np.deg2rad(np.linspace(a, b, 24)); p = center[0] + rx * np.cos(t), center[1] + ry * np.sin(t)
        for w, c in ((lw, ec), (lw * .55, fc)):
            ax.plot(*p, color=c, lw=pt(w), solid_capstyle="round", zorder=zorder)


def receptor_cell(ax, x, y, r=40, n=12, body="#E9F5E7", rim="#8CC08A", stem="#A65A3A", knob="#6F57A3", zorder=3):
    """表面带受体的工程细胞，自绘：受体、膜、内质网、高尔基体、线粒体、囊泡"""
    for t in np.linspace(0, 2 * np.pi, n, endpoint=False) + .13:
        d, m = np.array([np.cos(t), np.sin(t)]), np.array([-np.sin(t), np.cos(t)]); o = np.array([x, y])
        for k in (-.035, .035):
            ax.plot(*np.array([o + d * r + m * k * r, o + d * r * 1.24 + m * k * r]).T, color=stem, lw=pt(r * .045), zorder=zorder)
        for a, b, s in ((1.26, -.1, .085), (1.26, .1, .085), (1.34, 0, .095)):
            ax.add_patch(Circle(o + d * r * a + m * r * b, r * s, fc=knob, ec="#4A3778", lw=pt(.7), zorder=zorder + .1))
    ax.add_patch(Circle((x, y), r, fc=body, ec=rim, lw=pt(r * .05), zorder=zorder + .2)); z = zorder + .3
    for k in range(4):                                    # 内质网
        t = np.linspace(.5, 4.1 - .3 * k, 40); q = r * (.2 + .075 * k)
        ax.plot(x + .12 * r + q * np.cos(t), y + .3 * r + q * .9 * np.sin(t), color="#6C62A6", lw=pt(r * .04), zorder=z)
    for k in range(4):                                    # 高尔基体
        t = np.linspace(-.9, .9, 20); ax.plot(x - .5 * r + k * .075 * r + .1 * r * np.cos(t), y - .3 * r + (.24 - .03 * k) * r * np.sin(t), color="#B79AD1", lw=pt(r * .05), solid_capstyle="round", zorder=z)
    for dx, dy, a in ((-.1, -.6, 20), (.45, .62, -30), (-.62, .2, 70)):   # 线粒体
        ax.add_patch(Ellipse((x + dx * r, y + dy * r), .3 * r, .15 * r, angle=a, fc="#F3B6BC", ec="#C96A78", lw=pt(.9), zorder=z))
    ax.add_patch(Ellipse((x + .5 * r, y - .32 * r), .24 * r, .4 * r, angle=20, fc="#DCEBFA", ec="#8FB2DA", lw=pt(.9), zorder=z))
    for dx, dy, q in ((.12, -.35, .07), (-.25, .62, .06), (.18, -.72, .05), (.68, .15, .055)):
        ax.add_patch(Circle((x + dx * r, y + dy * r), q * r, fc="#F6E3F3", ec="#B0468C", lw=pt(.9), zorder=z))


def badge(ax, x, y, n, size, r=12, fc="#1A1311", ink="white", zorder=6):
    """圆底编号：机制图里的步骤号和时间轴上的同一个号互相对应"""
    ax.add_patch(Circle((x, y), r, fc=fc, lw=0, zorder=zorder)); ax.text(x, y, n, fontsize=size, color=ink, fontweight="bold", ha="center", va="center_baseline", zorder=zorder + .1)


def bilayer(ax, x0, x1, y0, y1, d=5.6, gap=.9, head="#E0591B", tail="#C9C9C9", lw=2, zorder=1):
    """平直的磷脂双分子层：两排头部、两截尾部，中间留缝。d = 头部直径"""
    x = np.linspace(x0 + d / 2, x1 - d / 2, int((x1 - x0) / (d + gap))); m = (y0 + y1) / 2
    for a, b in ((y0, m - 2), (y1, m + 2)):
        ax.vlines(x, min(a, b), max(a, b), color=tail, lw=pt(lw), zorder=zorder)
    for y in (y0, y1):
        for q in x: ax.add_patch(Circle((q, y), d / 2, fc=head, lw=0, zorder=zorder + .1))


@part(问题="一串事件按什么次序发生，各在什么时刻", 数据="事件 (x, 上方名称, 下方时刻)；区间编号；处理时段 (起, 止, 颜色)", 编码="横轴只表示先后，不按真实比例，所以每个刻度都写明时刻；区间中点放编号，和上方机制图里的步骤号一一对应",
      别用="要比较间隔长短时（用真实比例的轴，见 phase_axis）", 出处="go2026-f3")
def event_axis(ax, y, events, size, tick=23, lw=5, treat=None, numbers=True, first=1, up=42, down=34, r=12, color="#1A1311", num_dy=-19, skip=0, **font):
    """画布坐标。skip = 前几段不编号（如照射时段）"""
    xs = [e[0] for e in events]
    if treat: ax.add_patch(Rectangle((treat[0], y - lw * 2.1), treat[1] - treat[0], lw * 4.2, fc=treat[2], lw=0, zorder=2))
    ax.plot([xs[0], xs[-1]], [y, y], color=color, lw=pt(lw), solid_capstyle="butt", zorder=3)
    for x, top, low in events:
        ax.plot([x, x], [y - tick, y + tick], color=color, lw=pt(lw), solid_capstyle="butt", zorder=3)
        if top: ax.text(x, y - up, top, fontsize=size, ha="center", va="center", **font)
        if low: ax.text(x, y + down, low, fontsize=size, ha="center", va="center", **font)
    if numbers:
        for k, (a, b) in enumerate(zip(xs[skip:-1], xs[skip + 1:])): badge(ax, (a + b) / 2, y + num_dy, str(first + k), size, r, color)


@part(问题="过程分几个阶段，各阶段长什么样", 数据="阶段名和每段的左右端", 编码="燕尾条首尾相咬表示连续推进；下面每个状态用同一底图、同一视角，只改变化的部分，读者只看差别", 别用="阶段有精确时刻时（用 event_axis 或 phase_axis）", 出处="cao2026-f1")
def chevrons(ax, spans, y, h, labels, size, fc="#EFEFEF", tip=18, flat=True, label_x=None, zorder=2, **font):
    """画布坐标。spans = [(左, 右尖)]；flat 让第一段左端平直"""
    for k, ((a, b), s) in enumerate(zip(spans, labels)):
        n = 0 if flat and k == 0 else tip
        ax.add_patch(Polygon([(a, y - h / 2), (b - tip, y - h / 2), (b, y), (b - tip, y + h / 2), (a, y + h / 2), (a + n, y)], fc=fc, lw=0, zorder=zorder))
        ax.text(label_x[k] if label_x else (a + n + b - tip) / 2, y, s, fontsize=size, ha="center", va="center_baseline", zorder=zorder + .1, **font)


def block_arrow(ax, x0, x1, y, h, fc="none", ec="black", lw=2.4, neck=.5, head=.5, zorder=4):
    """空心或实心的宽箭头，表示进入下一状态。neck = 杆高占比，head = 箭头长占比"""
    m = x1 - (x1 - x0) * head; q = h * neck / 2
    ax.add_patch(Polygon([(x0, y - q), (m, y - q), (m, y - h / 2), (x1, y), (m, y + h / 2), (m, y + q), (x0, y + q)], fc=fc, ec=ec, lw=pt(lw), joinstyle="miter", zorder=zorder))


def titled_panel(ax, x0, y0, x1, y1, head, title, size, r=36, fc="#D9D9D9", hc="#767171", ink="white", zorder=0, **font):
    """带通栏标题的圆角底板；head = 标题条高度"""
    body = FancyBboxPatch((x0 + r, y0 + r), x1 - x0 - 2 * r, y1 - y0 - 2 * r, boxstyle=f"round,pad={r}", fc=fc, lw=0, zorder=zorder); ax.add_patch(body)
    bar = Rectangle((x0, y0), x1 - x0, head, fc=hc, lw=0, zorder=zorder + .1); ax.add_patch(bar); bar.set_clip_path(body)
    ax.text((x0 + x1) / 2, y0 + head / 2, title, fontsize=size, color=ink, ha="center", va="center_baseline", zorder=zorder + .2, **font)


def demo(folder):
    """换一套和原论文无关的数据与尺寸，把模块拼成一张新图"""
    from pathlib import Path
    rng = np.random.default_rng(7); c = Canvas((0, 0, 1600, 2860)); f = c.full(); S, B = pt(20), pt(24)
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
    head(20, 1150, "f  Groups (bardots, signs, growth)")
    a = c.ax(170, 1190, 470, 1430); bardots(a, [rng.normal(m, 1, 7) for m in (5, 6, 11, 8)], ["black", "#1B6B2F", "#E0261B", "#6A1B9A"], "os^v", S, [(0, 2, 13.5, "< 0.001")]); a.set(xlim=(-.6, 3.6), ylim=(0, 16), xticks=[]); a.tick_params(labelsize=S)
    signs(f, [208, 283, 358, 433], [1460, 1495], ["IR", "Drug"], [[0, 0, 1, 1], [0, 1, 0, 1]], S, 110)
    a = c.ax(580, 1190, 850, 1430); growth(a, range(6), [(np.linspace(100, t, 6), np.linspace(5, 60, 6), col, m) for t, col, m in ((900, "black", "o"), (600, "#1F4FD8", "^"), (300, "#F39C12", "v"))]); a.tick_params(labelsize=S)
    dot_timeline(f, 1330, 900, 1560, [(940, "0", "done"), (1040, "1", "done"), (1140, "2", "watch"), (1240, "3", "watch"), (1480, "30", "test")], S, gap=(1300, 1400), events=[(940, "IR"), (1040, "Drug")], brace=(940, 1480, "Monitoring"))
    radiation(f, 985, 1270)
    head(20, 1560, "g  Circular heatmap (ring_heat)")
    V = rng.normal(0, 1, (3, 20)); ring_heat(f, V, ramp("#23306F", "#FFFFFF", "#D9534F"), plt.Normalize(-2.5, 2.5), (330, 1800), 90, 170, [f"Cond {k + 1}" for k in range(20)], pt(14), ann=["#8DB580", "#CFC24E", "#5A9BB5"])
    framed_dots(f, [760 + 40 * k for k in range(10)], [1880, 1960], rng.uniform(10, 34, (2, 10)), rng.random((2, 10)), ramp("#D9D9D9", "#B2182B"), 0, 1, (735, 1840, 1145, 2000), [940], [(840, "Migration"), (1040, "Adhesion")], 1815, S)
    X = lambda d: 1270 + 9 * d
    dose_rows(f, X, [(1800, range(0, 29, 7), IR), (1860, range(14, 29, 7), CT)], tri=(14, 15)); phase_axis(f, X, 1940, [(0, 7, "IR", "#FBE3DF", IR), (7, 28, "Recovery", "white", "black")], (0, 7, 14, 28), S, h=26)
    head(20, 2110, "h  Mechanism symbols (dna, burst, bolt, tag, flow, trend, membrane, receptor_cell)")
    dna(f, 60, 420, 2200, colors=("#1B4F72", "#D98880"), h=18, period=76); dna(f, 60, 420, 2350, [180, 320], colors=("#1B4F72", "#D98880"), h=18, period=76); flow(f, [(240, 2235), (240, 2305)])
    burst(f, 330, 2160, "ROS", S); bolt(f, 120, 2195); membrane(f, (900, 2270), 380, 125, 100, 260, 8)
    for k, (s, col) in enumerate((("ATM", "#CFE3F5"), ("53BP1", "#FDE9A9"), ("KU70", "#D8D8D8"))): tag(f, 700 + 130 * k, 2270, 110, 44, s, S, col)
    flow(f, [(1030, 2270), (1090, 2270), (1090, 2350), (1180, 2350)]); flow(f, [(1350, 2235), (1220, 2330)], "#C00000", 4, (14, 0), "bar"); trend(f, 1230, 2370, False); receptor_cell(f, 1430, 2210, 62)
    head(20, 2450, "i  Event order and stages (event_axis, badge, bilayer, titled_panel, chevrons, block_arrow, dna lesions)")
    bilayer(f, 60, 760, 2490, 2525); bolt(f, 150, 2560, 80, "#F2C500", flip=True, slim=.6); dna(f, 330, 600, 2590, colors=("#1B4F72",) * 2, h=20, period=110, lw=3, rungs="#D98880", step=.08, lesions=[440])
    event_axis(f, 2720, [(80, "IR", "0"), (300, "DSB", "10 min"), (520, "p53", "2 h"), (740, "p21", "1 d")], S, treat=(80, 130, "#F5D76E"))
    titled_panel(f, 860, 2490, 1570, 2830, 50, "Wound closure", S, hc="#4C78A8", fc="#E8EEF5"); chevrons(f, [(900, 1130), (1115, 1345), (1330, 1540)], 2575, 40, ["Inflammation", "Proliferation", "Remodeling"], S, "white")
    from art import draw
    for x, k in ((980, "skin_bare"), (1215, "skin_follicle"), (1450, "skin_hair")): draw(f, k, x, 2710, width=150)
    for x in (1078, 1313): block_arrow(f, x, x + 40, 2725, 50)
    c.export(Path(folder) / "模块总览", "示例数据")


if __name__ == "__main__":
    if sys.argv[1:2] == ["list"]:
        for name, (_, info) in PARTS.items():
            print(f"\n{name}\n  " + "\n  ".join(f"{k}：{v}" for k, v in info.items()))
    elif sys.argv[1:2] == ["demo"] and len(sys.argv) == 3:
        demo(sys.argv[2])
    else:
        sys.exit(__doc__)
