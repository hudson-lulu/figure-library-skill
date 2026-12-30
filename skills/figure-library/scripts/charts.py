"""通用图型：传数据进来，图里的量按图型本身的规则算出来；各论文的画法差别放在样式里改。

  from charts import style, survival, median_bars, bar_points, growth_curves, bubble, circular_heat, upset, paired_change, coverage, wound_overlay, violin, value_table, enrich_dots, model_fit, cuminc, corr_heat, embed
  st = style("prism", palette=["#000000", "#D62728"], lw=1.2)
  medians = survival(ax, {"IR": (天数, 是否死亡), "IR+药": (天数, 是否死亡)}, st)

  python charts.py 输出文件夹      用模拟数据把每种图按三套样式各画一遍，并核对计算
规则说明见技能的 references/charts.md。本模块不做统计检验，p 值由调用者给。
"""
import sys
import numpy as np
from matplotlib.colors import TwoSlopeNorm
from matplotlib.patches import Arc
from matplotlib.ticker import MaxNLocator
from kit import Canvas, plt, pt
from parts import cluster, ramp, ring_heat

BASE = dict(palette=["#222222", "#2E8B57", "#D62728", "#7B1FA2", "#1F77B4", "#E69F00"],
            markers=["o", "s", "^", "v", "D", "P"], lw=1.0, font=7, frame="open", fill="none", ms=4.5, cap=2.5,
            diverging=("#2F4A8C", "#FFFFFF", "#C8282D"), gray="#D9D9D9")
STYLES = {
    "prism": {},                                                        # 白底、只留左下轴、空心点
    "boxed": dict(frame="box", fill="solid", lw=1.4, palette=["#A2A2A6", "#4A4AA6", "#C0504D", "#C49454", "#92C2F0", "#0A10B4"]),
    "soft": dict(fill="light", lw=.8, font=6.5, palette=["#4C78A8", "#F2A65A", "#54A24B", "#B279A2", "#E45756", "#72B7B2"],
                 diverging=("#3B7EA1", "#F7F7F7", "#D1603D")),
}


def style(name="prism", **over):
    unknown = set(over) - set(BASE)
    if unknown:
        raise KeyError(f"没有这个样式项：{sorted(unknown)}；可改 {sorted(BASE)}")
    return {**BASE, **STYLES[name], **over}


def _color(st, i):
    return st["palette"][i % len(st["palette"])]


def _frame(ax, st):
    ax.tick_params(labelsize=st["font"], width=st["lw"] * .8, length=3, pad=1.5)
    for side, s in ax.spines.items():
        s.set_linewidth(st["lw"] * .8); s.set_visible(st["frame"] == "box" or side in ("left", "bottom"))


def _labels(ax, st, x=None, y=None):
    if x:
        ax.set_xlabel(x, fontsize=st["font"], labelpad=2)
    if y:
        ax.set_ylabel(y, fontsize=st["font"], labelpad=2)


# ---------- 生存分析 ----------
def km(times, events):
    """Kaplan–Meier。events：1 = 发生终点，0 = 删失。返回 (阶梯时间, 生存率, 删失时间, 删失处生存率)"""
    t, e = np.asarray(times, float), np.asarray(events, int)
    steps, surv, s = [0.0], [1.0], 1.0
    for u in np.unique(t[e == 1]):
        s *= 1 - ((t == u) & (e == 1)).sum() / (t >= u).sum()      # 同一天删失的仍算在风险集里
        steps.append(u); surv.append(s)
    cx = t[e == 0]
    cy = np.array([surv[np.searchsorted(steps, c, "right") - 1] for c in cx])
    return np.array(steps), np.array(surv), cx, cy


def median_survival(times, events):
    """生存率首次降到 50% 及以下的时间；恰好停在 50% 时取这段的中点；一直高于 50% 返回 None"""
    t, s, *_ = km(times, events)
    for i in range(len(s)):
        if np.isclose(s[i], .5) and i + 1 < len(s):
            return float(t[i] + t[i + 1]) / 2
        if s[i] < .5 or np.isclose(s[i], .5):
            return float(t[i])
    return None


def survival(ax, groups, st, ylabel="Survival rate (%)", xlabel="Time (days)", end=None, offset=1.6, legend=True):
    """groups = {组名: (时间列表, 事件列表)}。重合的曲线上下错开 offset 个百分点。返回 {组名: 中位生存期或 None}"""
    end = end or max(max(t) for t, _ in groups.values())
    shift = (np.arange(len(groups)) - (len(groups) - 1) / 2) * offset
    for i, (name, (times, events)) in enumerate(groups.items()):
        t, s, cx, cy = km(times, events); c = _color(st, i)
        last = max(times)                                            # 曲线只画到本组最后一次随访
        ax.step(np.r_[t, last], np.r_[s, s[-1]] * 100 + shift[i], where="post", color=c, lw=st["lw"] * 1.3, label=name, clip_on=False)
        ax.plot(cx, cy * 100 + shift[i], "|", color=c, ms=st["ms"] * 1.2, mew=st["lw"], clip_on=False)
    ax.set(xlim=(0, end * 1.02), ylim=(0, 108), yticks=range(0, 101, 20))
    _frame(ax, st); _labels(ax, st, xlabel, ylabel)
    if legend:
        ax.legend(fontsize=st["font"], frameon=False, loc="center left", bbox_to_anchor=(1.02, .5), handlelength=1.4)
    return {n: median_survival(*v) for n, v in groups.items()}


def median_bars(ax, medians, st, end, colors=None, ylabel="Median survival (days)"):
    """medians 来自 survival()。没到中位数的组柱高画到观察终点，标 >终点"""
    for i, (name, m) in enumerate(medians.items()):
        v = end if m is None else m; c = colors[i] if colors else _color(st, i)
        ax.bar(i, v, .62, fc=c if st["fill"] != "none" else "white", ec=c, lw=st["lw"] * 1.3, alpha=.55 if st["fill"] == "light" else 1)
        ax.text(i, v + end * .02, f">{end:g}" if m is None else f"{m:g}", fontsize=st["font"], ha="center", va="bottom")
    ax.set_xticks(range(len(medians)), list(medians), rotation=30, ha="right", rotation_mode="anchor")
    ax.set(ylim=(0, end * 1.4), xlim=(-.6, len(medians) - .4))
    _frame(ax, st); _labels(ax, st, y=ylabel)


# ---------- 分组比较 ----------
def p_text(p):
    if isinstance(p, str):
        return p
    return "p < 0.0001" if p < .0001 else f"p = {p:.4f}" if p < .001 else f"p = {p:.3f}"


def bar_points(ax, data, st, compare=(), error="sd", ylabel=None, names=True, seed=0):
    """柱 = 均值，误差线 = sd 或 sem，点 = 每个独立样本。compare = [(组序号, 组序号, p 值或文字)]，短的自动放在下层"""
    rng = np.random.default_rng(seed); tops = []
    for i, v in enumerate(data.values()):
        v = np.asarray(v, float); m, sd = v.mean(), v.std(ddof=1); err = sd / np.sqrt(len(v)) if error == "sem" else sd
        c = _color(st, i); face = {"none": "none", "solid": c, "light": c}[st["fill"]]
        ax.bar(i, m, .62, fc=face, ec=c, lw=st["lw"], alpha={"light": .35}.get(st["fill"]))
        ax.errorbar(i, m, err, fmt="none", ecolor="black" if st["fill"] == "solid" else c, elinewidth=st["lw"] * .8, capsize=st["cap"], capthick=st["lw"] * .8, zorder=3)
        ax.scatter(i + rng.permutation(np.linspace(-.2, .2, len(v))), v, s=st["ms"] ** 2 * .7, marker=st["markers"][i % len(st["markers"])],
                   fc="white" if st["fill"] != "none" else "none", ec="black" if st["fill"] == "solid" else c, lw=st["lw"] * .7, zorder=4, clip_on=False)
        tops.append(max(v.max(), m + err))
    top = max(tops); step = top * .11; levels = []
    for i, j, p in sorted(compare, key=lambda t: (abs(t[1] - t[0]), min(t[:2]))):
        a, b = sorted((i, j))
        y = max([max(tops[a:b + 1]) + step * .5] + [h + step for x0, x1, h in levels if a <= x1 and b >= x0])
        levels.append((a, b, y))
        ax.plot([a + .04, a + .04, b - .04, b - .04], [y - step * .2, y, y, y - step * .2], color="black", lw=st["lw"] * .7, clip_on=False)
        ax.text((a + b) / 2, y, p_text(p), fontsize=st["font"] * .92, ha="center", va="bottom")
    ax.set(ylim=(0, max([top * 1.1] + [h + step for *_, h in levels])), xlim=(-.6, len(data) - .4))
    ax.set_xticks(range(len(data)), list(data) if names else [], rotation=30, ha="right", rotation_mode="anchor")
    _frame(ax, st); _labels(ax, st, y=ylabel)


def growth_curves(ax, x, data, st, treat=None, ylabel="Tumor volume (mm³)", xlabel="Days post implantation", legend=True):
    """data = {组名: 二维数组（动物 × 时间点）}。画均值 ± 标准误；treat = (x, 文字) 用箭头标处理时刻。缺测写 nan"""
    high = 0
    for i, (name, M) in enumerate(data.items()):
        M = np.asarray(M, float); n = (~np.isnan(M)).sum(0)
        mean, sem = np.nanmean(M, 0), np.nanstd(M, 0, ddof=1) / np.sqrt(n)
        ax.errorbar(x, mean, sem, color=_color(st, i), lw=st["lw"], marker=st["markers"][i % len(st["markers"])], ms=st["ms"] * .85,
                    mfc="white" if st["fill"] == "none" else _color(st, i), capsize=st["cap"], capthick=st["lw"] * .8,
                    elinewidth=st["lw"] * .8, label=f"{name} (n={M.shape[0]})", clip_on=False)
        high = max(high, np.nanmax(mean + sem))
    ax.set(xlim=(x[0], x[-1] * 1.02), ylim=(0, high * 1.45)); ax.set_xticks(x)
    if treat:
        base = max(np.interp(treat[0], x, np.nanmean(np.asarray(M, float), 0)) for M in data.values())
        ax.annotate(treat[1], (treat[0], base + high * .05), (treat[0], base + high * .3), ha="center", fontsize=st["font"],
                    arrowprops=dict(arrowstyle="-|>", color="black", lw=st["lw"]))
    _frame(ax, st); _labels(ax, st, xlabel, ylabel)
    if legend:
        ax.legend(fontsize=st["font"] * .9, frameon=False, loc="upper left", handlelength=1.4, borderaxespad=.1, labelspacing=.25)


# ---------- 矩阵 ----------
def bubble(ax, size, color, rows, cols, st, blocks=(), mark=(), size_range=None, color_lim=None, max_d=9.0):
    """点图。size（如表达比例 %）决定圆面积，color（如标准化表达）决定颜色。blocks = [(类名, 起列, 止列)]，mark = 要标红的列名。
    返回 (颜色映射对象, 面积换算函数)，画色标和大小图例用同一套换算"""
    S, C = np.asarray(size, float), np.asarray(color, float)
    lo_s, hi_s = size_range or (0, np.nanmax(S))
    area = lambda v: (max_d ** 2) * np.clip((np.asarray(v, float) - lo_s) / (hi_s - lo_s), 0, 1)     # 面积正比于数值，不是直径
    lo, hi = color_lim or (np.nanmin(C), np.nanmax(C))
    cmap = ramp(st["gray"], st["diverging"][2]) if lo >= 0 else ramp(*st["diverging"])
    norm = plt.Normalize(lo, hi) if lo >= 0 or hi <= 0 else TwoSlopeNorm(0, lo, hi)
    X, Y = np.meshgrid(np.arange(S.shape[1]), np.arange(S.shape[0]))
    sc = ax.scatter(X.ravel(), Y.ravel(), s=area(S).ravel(), c=C.ravel(), cmap=cmap, norm=norm, ec="none")
    ax.set(xlim=(-.7, S.shape[1] - .3), ylim=(S.shape[0] - .4, -.6))
    ax.set_yticks(range(len(rows)), rows); ax.set_xticks(range(len(cols)), cols, rotation=90)
    _frame(ax, {**st, "frame": "box"}); ax.tick_params(length=0, pad=3)
    for t in ax.get_xticklabels():
        t.set_fontstyle("italic")
        if t.get_text() in mark:
            t.set_color(st["diverging"][2])
    for name, a, b in blocks:
        ax.text((a + b) / 2, -.75, name, fontsize=st["font"], ha="center", va="bottom")
        if b < S.shape[1] - 1:
            ax.axvline(b + .5, color="black", lw=st["lw"] * .7)
    return sc, area


def circular_heat(ax, M, labels, st, center, radius, ring=None, colors=(), gap=50, lim=None, size=None, cluster=True):
    """圆环热图。ax 是画布坐标（Canvas.full()）。M：圈 × 条件；颜色以 0 为中点，cluster=True 时按列聚类重排。
    返回 (排好的列顺序, 色带, 归一化)"""
    M = np.asarray(M, float); lo, hi = lim or (min(M.min(), -1e-9), max(M.max(), 1e-9))
    cmap, norm = ramp(*st["diverging"]), TwoSlopeNorm(0, lo, hi)
    size = size or st["font"]; r0, r1 = radius - (ring or radius * .38), radius
    order = list(range(M.shape[1]))
    if cluster:
        from parts import cluster as linkage
        order = linkage(M.T)[0]
    ring_heat(ax, M[:, order], cmap, norm, center, r0, r1, [labels[j] for j in order], size, gap=gap, ann=colors, tree=cluster)
    for r in np.linspace(r0, r1, M.shape[0] + 1):      # 淡色圈线：接近 0 的白格子不至于看成缺口
        ax.add_patch(Arc(center, 2 * r, 2 * r, theta1=0, theta2=360 - gap, ec="#D5D5D5", lw=st["lw"] * .4, zorder=2))
    return order, cmap, norm


# ---------- 演示与自检 ----------
# ---------- 集合、双组学、轨道、创面 ----------
def intersections(sets):
    """{集合名: 元素集合} → {成员组合（元组）: 只属于这一组合的元素数}。各组合互不重叠，相加等于并集大小"""
    names = list(sets); out = {}
    for e in set().union(*sets.values()):
        k = tuple(n for n in names if e in sets[n]); out[k] = out.get(k, 0) + 1
    return out


def upset(ax_bar, ax_dot, ax_set, sets, st, ink="#3A3A3A", off="#E8E8E8", set_color="#5CB2E0", width=.6, dot_ms=8, link=2.0, scale=1000, pad=0, label_dx=0):
    """UpSet：上 = 各交集大小（从大到小），中 = 成员点阵，左 = 每个集合总数。柱高、数字和点阵都由 sets 算出。
    数字比柱距宽、压到左边高柱时，用 label_dx 整体右移（单位：柱距）"""
    n = list(sets); inter = sorted(intersections(sets).items(), key=lambda t: (-t[1], len(t[0])))
    v = [c for _, c in inter]; x = np.arange(len(v))
    ax_bar.bar(x, v, width, color=ink)
    for i, c in enumerate(v):
        ax_bar.text(i + label_dx, c + max(v) * .035, f"{c}", fontsize=st["font"], ha="center", va="bottom")
    ax_bar.set(xlim=(-1 + pad, len(v)), ylim=(0, max(v) * 1.16), xticks=[])
    for i, (k, _) in enumerate(inter):
        on = [n.index(s) for s in k]; rest = [j for j in range(len(n)) if j not in on]
        ax_dot.plot([i] * len(rest), rest, "o", color=off, ms=dot_ms, mew=0)
        ax_dot.plot([i, i], [min(on), max(on)], color=ink, lw=link); ax_dot.plot([i] * len(on), on, "o", color=ink, ms=dot_ms, mew=0)
    ax_dot.set(xlim=(-1 + pad, len(v)), ylim=(len(n) - .5, -.5), xticks=[]); ax_dot.set_yticks([]); ax_dot.axis("off")
    ax_set.barh(range(len(n)), [len(sets[s]) / scale for s in n], .42, color=set_color)
    ax_set.set(ylim=(len(n) - .5, -.5), yticks=[]); ax_set.invert_xaxis()
    for a, keep in ((ax_bar, ("left", "bottom")), (ax_set, ("bottom",))):
        a.tick_params(labelsize=st["font"], width=st["lw"], length=3)
        for side, s in a.spines.items():
            s.set_visible(side in keep); s.set_linewidth(st["lw"])
    return inter


def paired_change(ax, ax_top, ax_right, x, y, cls, st, colors, lim, bins, cut=None, size=1.2, rest=None):
    """两种倍数变化的散点 + 上、右边缘直方图。cls = 每点类别，colors = {类别: 颜色}（先画的在下，rest 类垫底）。
    边缘直方图与散点同轴、同一批点，按类别堆叠，每层之和等于该类点数"""
    x, y, cls = np.asarray(x, float), np.asarray(y, float), np.asarray(cls)
    order = ([rest] if rest else []) + [k for k in colors if k != rest]
    for k in order:
        ax.scatter(x[cls == k], y[cls == k], s=size, c=colors[k], lw=0, rasterized=True)
    if cut:
        for q in (-cut, cut):
            ax.axvline(q, color="#777777", lw=st["lw"], ls=(0, (6, 4)), zorder=0); ax.axhline(q, color="#777777", lw=st["lw"], ls=(0, (6, 4)), zorder=0)
    ax.set(xlim=lim, ylim=lim)
    for a, v, horizontal in ((ax_top, x, False), (ax_right, y, True)):
        base = np.zeros(len(bins) - 1)
        for k in order[1:] + order[:1] if rest else order:
            h = np.histogram(v[cls == k], bins)[0]; w = np.diff(bins); mid = bins[:-1] + w / 2
            (a.barh(mid, h, w, left=base, fc=colors[k], ec="black", lw=st["lw"] * .8) if horizontal else a.bar(mid, h, w, bottom=base, fc=colors[k], ec="black", lw=st["lw"] * .8))
            base = base + h
        assert base.sum() == ((v >= bins[0]) & (v <= bins[-1])).sum()
        a.set_ylim(lim) if horizontal else a.set_xlim(lim)
    for a in (ax, ax_top, ax_right):
        a.tick_params(labelsize=st["font"], width=st["lw"], length=3, pad=2); a.patch.set_visible(False)
        for s in a.spines.values():
            s.set_linewidth(st["lw"])


def coverage(axes, pos, signals, colors, st, regions=(), top=None, label_xy=(.013, .66)):
    """基因组覆盖度轨道：每组一行，所有行共用同一个纵轴上限（否则峰高不能互相比较）；regions = [(起, 止, 颜色)] 竖贯所有行。
    位置必须是同一条染色体上的碱基坐标。返回共用的上限"""
    top = max(np.max(v) for v in signals.values()) if top is None else top
    assert all(np.max(v) <= top * 1.0001 for v in signals.values()), "有轨道超出共用上限，会被截断"
    for i, (a, (name, v), c) in enumerate(zip(axes, signals.items(), colors)):
        for r0, r1, rc in regions:
            a.axvspan(r0, r1, fc=rc, lw=0, zorder=0)
        a.fill_between(pos, v, color=c, lw=0, zorder=2)
        a.set(xlim=(pos[0], pos[-1]), ylim=(0, top), yticks=[]); a.text(*label_xy, name, transform=a.transAxes, fontsize=st["font"], va="center", zorder=5)
        last = i == len(signals) - 1
        a.tick_params(labelsize=st["font"], width=st["lw"], length=3 if last else 0, labelbottom=last, pad=2); a.patch.set_visible(False)
        a.xaxis.set_major_locator(MaxNLocator(5)); a.xaxis.set_major_formatter(lambda v, _: f"{v:,.0f}")
        for s in a.spines.values():
            s.set_linewidth(st["lw"]); s.set_zorder(4)
    return top


def polygon_area(P):
    x, y = np.asarray(P, float).T
    return abs((x * np.roll(y, -1) - y * np.roll(x, -1)).sum()) / 2


def wound_overlay(ax, outlines, colors, center=None):
    """创面轮廓叠加：outlines = 按天排列的描边点（同一比例尺）。先画早的、后画晚的；返回各天面积占第一天的比例，由描边算出，不手填"""
    base = np.asarray(outlines[0], float); shift = 0 if center is None else np.array(center) - (base.max(0) + base.min(0)) / 2
    for P, c in zip(outlines, colors):
        ax.add_patch(plt.Polygon(np.asarray(P, float) + shift, closed=True, fc=c, lw=0))
    return [polygon_area(P) / polygon_area(base) for P in outlines]


# ---------- 分布、数字表、富集、模型对照 ----------
def kde(v, y, bw=None):
    """高斯核密度，积分为 1。bw 不给时用 Silverman 带宽；全部相同的数据给一个很小的带宽"""
    v = np.asarray(v, float); q = np.subtract(*np.percentile(v, [75, 25])) / 1.34
    s = min(x for x in (v.std(ddof=1), q) if x > 0) if v.std() > 0 else 0
    bw = bw or .9 * s * len(v) ** -.2 or 1e-3 * max(abs(v).max(), 1)
    return np.exp(-.5 * ((y[:, None] - v) / bw) ** 2).sum(1) / (len(v) * bw * np.sqrt(2 * np.pi)), bw


def swarm(v, half, r, gap=1.0):
    """蜂群点的横向偏移：从中线向两侧找第一个不与已放点相撞的位置，出了 half 就允许重叠。r = (横向半径, 纵向半径)，数据单位"""
    v = np.asarray(v, float); x = np.zeros(len(v)); done = []
    for k in np.argsort(v):
        lim = half[k]; cand = [0.] + [q * d for d in np.arange(.5, 40, .5) * r[0] for q in (1, -1) if d <= lim]
        x[k] = next((c for c in cand if all(((c - x[j]) / r[0]) ** 2 + ((v[k] - v[j]) / r[1]) ** 2 >= 4 * gap for j in done)), cand[len(done) % len(cand)])
        done.append(k)
    return x


def violin(ax, data, st, at=None, width=.8, cut=2.0, bw=None, edge=None, quartiles=True, points=True, zero=False, floor=None):
    """小提琴 = 核密度，虚线 = 中位数，点线 = 上下四分位，点 = 每个独立样本。data = {组名: 数值}；at = 各组横坐标。
    每把琴的最宽处相同，宽度不代表样本量，所以图上要另写 n。cut = 尾巴超出最小、最大值几个带宽：尾巴是平滑的产物，不是测到的值；
    数据有硬边界（如百分比不小于 0）时给 floor 截住，要仿 Prism 的样子才留尾巴。少于 5 个点不画琴，只画点。返回 {组名: (琴底, 琴顶)}"""
    at = list(range(len(data))) if at is None else list(at); ends = {}; fill = []
    for i, (name, v) in enumerate(data.items()):
        v = np.asarray(v, float); v = v[np.isfinite(v)]; c = _color(st, i); e = edge[i % len(edge)] if edge else "black" if st["fill"] == "solid" else c
        lo, hi = v.min(), v.max()
        if len(v) >= 5:
            _, b = kde(v, np.array([0.]), bw); lo, hi = lo - cut * b, hi + cut * b
            lo = lo if floor is None else max(lo, floor)
            y = np.linspace(lo, hi, 300); d, _ = kde(v, y, bw); h = d / d.max() * width / 2
            ax.fill_betweenx(y, at[i] - h, at[i] + h, fc=c if st["fill"] != "none" else "white", ec=e, lw=st["lw"], alpha=.45 if st["fill"] == "light" else 1, zorder=2)
            half = lambda q: np.interp(q, y, h)
            if quartiles:
                for q, ls in zip(np.percentile(v, [25, 50, 75]), ((0, (1, 1.2)), (0, (3, 1.2)), (0, (1, 1.2)))):
                    ax.plot([at[i] - half(q), at[i] + half(q)], [q, q], color=e, lw=st["lw"] * .6, ls=ls, zorder=3)
        else:
            half = lambda q: np.full(np.shape(q), width / 4)
        fill.append((at[i], v, half, e)); ends[name] = (lo, hi)
    if points:                                       # 等坐标范围定下来再排点，点才不会相撞
        def place(size):
            ax.figure.canvas.draw(); T = ax.transData.inverted(); o, q = T.transform([(0, 0), (1, 1)]); px = st["ms"] * .5 * ax.figure.dpi / 72
            for x, v, half, e in fill:
                ax.scatter(x + swarm(v, np.asarray(half(v)) * .92, abs(q - o) * px), v, s=st["ms"] ** 2 * size, c=e, lw=0, zorder=4, clip_on=False)
        ax.place_points = lambda size=1.0: place(size)
    if zero:
        ax.axhline(0, color="black", lw=st["lw"] * .6, ls=(0, (1, 1.4)), zorder=1)
    ax.set_xticks(at, list(data)); _frame(ax, st)
    return ends


EXCEL3 = ("#5A8AC6", "#FCFCFF", "#F8696B")


def value_table(ax, M, st, by="col", colors=None, fmt="{:.2f}", size=None):
    """带数字的热图表：格里写数，底色帮忙找高低。by="col" 每列各自按 最小–中位数–最大 上色（列的量纲或范围不同时用），
    此时颜色只能在同一列里比，图注必须写明；by="all" 全表共用一套颜色。nan 填灰、写 –。行列从 0 起，行名列名由调用者写"""
    M = np.asarray(M, float); r, n = M.shape; cmap = ramp(*(colors or st["diverging"]))
    def shade(V):
        lo, mid, hi = np.nanmin(V), np.nanmedian(V), np.nanmax(V)
        return np.interp(V, [lo, mid, hi], [0, .5, 1]) if lo < mid < hi else np.full(V.shape, .5) if lo == hi else (V - lo) / (hi - lo)
    U = shade(M) if by == "all" else np.column_stack([shade(M[:, j]) for j in range(n)])
    for i in range(r):
        for j in range(n):
            ok = np.isfinite(M[i, j]); fc = cmap(U[i, j]) if ok else st["gray"]
            ax.add_patch(plt.Rectangle((j - .5, i - .5), 1, 1, fc=fc, ec=fc, lw=.2))
            dark = np.dot(fc[:3], (.299, .587, .114)) < .5 if ok else False          # 底色太深时换白字
            ax.text(j, i, fmt.format(M[i, j]) if ok else "–", fontsize=size or st["font"], ha="center", va="center_baseline", color="white" if dark else "black")
    ax.set(xlim=(-.5, n - .5), ylim=(r - .5, -.5)); ax.axis("off")
    return U


def enrich_dots(ax, names, x, count, p, st, colors=None, p_lim=None, max_d=None, count_max=None, mark=(), mark_fc="#F7B7A0", ink="#4D4D4D", xlabel="Gene ratio", grid=True):
    """富集排序点图：横轴 = 富集程度，从大到小排；圆面积 ∝ 基因数（从 0 起算）；颜色 = 校正后 P 值。mark = 要讲的条目，名称加底色和粗体。
    返回 (面积换算函数, 色带, 归一化)，图例和色标必须用它们画"""
    x, count, p = (np.asarray(v, float) for v in (x, count, p)); o = np.argsort(-x, kind="stable"); n = len(o)
    top = count_max or count.max(); max_d = max_d or st["ms"] * 1.6; area = lambda v: max_d ** 2 * np.asarray(v, float) / top
    cmap = ramp(*(colors or (st["diverging"][2], st["gray"]))); norm = plt.Normalize(*(p_lim or (p.min(), p.max())))
    if grid:
        ax.grid(color="#E9E9E9", lw=st["lw"] * .6); ax.set_axisbelow(True)
    ax.scatter(x[o], range(n), s=area(count[o]), c=p[o], cmap=cmap, norm=norm, lw=0, zorder=3, clip_on=False)
    ax.set(ylim=(n - .3, -.9)); ax.set_yticks(range(n), [names[k] for k in o]); _frame(ax, st)
    for t in ax.get_yticklabels():
        t.set_color(ink)
        if t.get_text() in mark:
            t.set_fontweight("bold"); t.set_bbox(dict(boxstyle="square,pad=.12", fc=mark_fc, ec="none"))
    _labels(ax, st, x=xlabel)
    return area, cmap, norm


def model_fit(ax, x, obs, err, fit, lo, hi, st, color, ylabel=None, xlabel=None, dot_px=None, line=1.0):
    """观测与模型对照：点 + 误差棒 = 实测，线 = 模型均值，浅色带 = 模型的区间。两者不能都画成线。
    分面比较时所有小图共用纵轴；横轴范围不同的要各写各的刻度，不能借用下一行的"""
    lo, hi, fit = (np.asarray(v, float) for v in (lo, hi, fit)); assert (lo <= fit + 1e-9).all() and (fit <= hi + 1e-9).all(), "区间没有包住模型均值"
    ax.fill_between(x, lo, hi, color=color, alpha=.35, lw=0, zorder=2)
    ax.plot(x, fit, color=color, lw=st["lw"] * line, alpha=.85, zorder=3, solid_joinstyle="round")
    ax.errorbar(x, obs, err, fmt="o", color=color, ms=dot_px or st["ms"], mew=0, elinewidth=st["lw"] * .9, capsize=0, zorder=4, clip_on=False)
    _frame(ax, st); _labels(ax, st, xlabel, ylabel)


# ---------- 累积发生率、相关矩阵、降维散点 ----------
def cuminc_curve(times, events, start=None):
    """Aalen–Johansen 累积发生率。events：0 = 删失，1 = 要看的结局，2 = 竞争事件（如死亡）。start = 各人进入随访的时间（左截断），不给就都从头算。
    返回 (事件时间, 发生率, 95% 下限, 95% 上限)，区间用 log(-log) 变换，方差用 delta 法。没有竞争事件时等于 1 − Kaplan–Meier"""
    t, e = np.asarray(times, float), np.asarray(events, int); u = np.unique(t[e > 0])
    count = lambda v, side: np.searchsorted(np.sort(v), u, side)
    n = (len(t) if start is None else count(np.asarray(start, float), "left")) - count(t, "left")
    d1 = count(t[e == 1], "right") - count(t[e == 1], "left"); d = count(t[e > 0], "right") - count(t[e > 0], "left")
    S = np.r_[1, np.cumprod(1 - d / n)[:-1]]; I = np.cumsum(S * d1 / n)
    a = np.where(n > d, d / (n * np.maximum(n - d, 1)), 0.); b = S * d1 / n ** 2; c = np.cumsum
    var = I ** 2 * c(a) - 2 * I * c(a * I) + c(a * I ** 2) + c(S ** 2 * d1 * (n - d1) / n ** 3) - 2 * (I * c(b) - c(b * I))
    with np.errstate(divide="ignore", invalid="ignore"):
        q = np.where((I > 0) & (I < 1), 1.96 * np.sqrt(np.maximum(var, 0)) / (I * np.log(I)), 0.)
        lo, hi = I ** np.exp(-q), I ** np.exp(q)
    return u, I, np.minimum(lo, hi), np.maximum(lo, hi)


def cuminc(ax, groups, st, per=100, end=None, band=(), label_colors=None, gap=None, dashes=None, ylabel=None, xlabel="Time (years)", starts=None, line=1.0, legend=True):
    """累积发生率阶梯线。groups = {组名: (时间, 事件)}；per = 每多少人；band = 画置信带的组名（一般只给参照组，几条带叠在一起看不清）。
    线尾直接写终点值和 95% 区间，由数据算；相邻标签自动拉开 gap。返回 {组名: (值, 下限, 上限)}"""
    out = {}; end = end or max(max(t) for t, _ in groups.values())
    for i, (k, (t, e)) in enumerate(groups.items()):
        u, I, lo, hi = cuminc_curve(t, e, None if starts is None else starts[k]); ok = u <= end; c = _color(st, i)
        u, I, lo, hi = u[ok], I[ok] * per, lo[ok] * per, hi[ok] * per; stop = min(end, max(t))
        x = np.r_[u, stop]; ext = lambda v: np.r_[v, v[-1]]
        if k in band: ax.fill_between(x, ext(lo), ext(hi), step="post", color=st["gray"], lw=0, alpha=.55, zorder=1)
        ax.step(x, ext(I), where="post", color=c, lw=st["lw"], ls=(dashes or {}).get(k, "-"), label=k, zorder=3 + (len(groups) - i) * .01, solid_joinstyle="miter")
        out[k] = I[-1], lo[-1], hi[-1], stop
    gap = gap or max(v[0] for v in out.values()) * .055; low = -np.inf
    for k in sorted(out, key=lambda k: out[k][0]):
        v, lo, hi, stop = out[k]; i = list(groups).index(k); y = max(v, low + gap); low = y
        ax.annotate(f"{v:.0f} ({lo:.0f}, {hi:.0f})", (stop, y), xytext=(st["font"] * .5, 0), textcoords="offset points", fontsize=st["font"], va="center_baseline", color=(label_colors or {}).get(k, _color(st, i)), annotation_clip=False)
    _frame(ax, st); _labels(ax, st, xlabel, ylabel or f"Cumulative incidence per {per:,}")
    if legend: ax.legend(fontsize=st["font"], frameon=False, loc="upper left", handlelength=1.6)
    return {k: v[:3] for k, v in out.items()}


def spearman(X, Y=None):
    """列与列的 Spearman 相关（并列名次取平均）。有缺失请先按成对完整的样本处理，不在这里悄悄补值"""
    def rank(V):
        V = np.asarray(V, float); assert np.isfinite(V).all(), "有缺失值"
        return np.column_stack([(np.searchsorted(s, v, "left") + np.searchsorted(s, v, "right") - 1) / 2 for v in V.T for s in [np.sort(v)]])
    A = rank(X); B = A if Y is None else rank(Y); A, B = A - A.mean(0), B - B.mean(0)
    return np.einsum("ij,ik->jk", A, B) / np.outer(np.sqrt((A ** 2).sum(0)), np.sqrt((B ** 2).sum(0)))


def bh(p):
    """Benjamini–Hochberg 校正，形状不变"""
    v = np.asarray(p, float); f = v.ravel(); o = np.argsort(f); q = np.empty_like(f)
    q[o] = np.minimum.accumulate((f[o] * len(f) / np.arange(1, len(f) + 1))[::-1])[::-1]
    return np.minimum(q, 1).reshape(v.shape)


def dendro(ax, merges, n, st, order):
    """与热图同宽的树状图：叶子落在 0…n-1，高度 = 合并距离"""
    pos = {k: (i, 0.) for i, k in enumerate(order)}
    for new, (p, q, d) in enumerate(merges, n):
        (a, ha), (b, hb) = pos[p], pos[q]; ax.plot([a, a, b, b], [ha, d, d, hb], color="black", lw=st["lw"], solid_joinstyle="miter", clip_on=False); pos[new] = ((a + b) / 2, d)
    ax.set(xlim=(-.5, n - .5), ylim=(0, merges[-1][2] * 1.01)); ax.axis("off")


def corr_heat(ax, R, names, st, q=None, marks=((.05, "+"), (.1, "#")), lim=1.0, order=None, ax_tree=None, side=None, ax_side=None, side_q=None, side_colors=("#AEDFF7", "#FFFFFF", "#8CC63F"), side_lim=.55, mark_size=None, grid="white"):
    """相关矩阵：行列用同一个顺序（默认按聚类），对角线从左下到右上；颜色以 0 为中点且正负同一把尺；格内符号 = 校正后 q 值的档位，由 q 决定，不手填。
    side = n×k 的外部变量相关，换一套色带、隔开放，避免被当成矩阵的一部分。返回 (顺序, 色带, 归一化, 侧栏色带, 侧栏归一化)"""
    R = np.asarray(R, float); n = len(R); assert np.allclose(R, R.T, equal_nan=True), "相关矩阵不对称"
    if order is None: order, merges = cluster(R)
    else: merges = None
    cmap, norm = ramp(*st["diverging"]), plt.Normalize(-lim, lim); sc, sn = ramp(*side_colors), plt.Normalize(-side_lim, side_lim)
    def cells(a, M, Q, cm, nm):
        for i in range(M.shape[0]):
            for j in range(M.shape[1]):
                ok = np.isfinite(M[i, j]); a.add_patch(plt.Rectangle((j - .5, i - .5), 1, 1, fc=cm(nm(M[i, j])) if ok else st["gray"], ec=grid, lw=st["lw"] * .8))
                s = next((m for c, m in marks if Q is not None and ok and Q[i, j] <= c), "")
                if s: a.text(j, i, s, fontsize=mark_size or st["font"], ha="center", va="center_baseline")
        a.set(xlim=(-.5, M.shape[1] - .5), ylim=(-.5, M.shape[0] - .5)); a.tick_params(length=0, labelsize=st["font"])
        for s in a.spines.values(): s.set_visible(False)
    ix = np.ix_(order, order); cells(ax, R[ix], None if q is None else np.asarray(q)[ix], cmap, norm)
    lab = [names[k] for k in order]; ax.set_yticks(range(n), lab); ax.set_xticks(range(n), lab, rotation=90)
    if side is not None:
        cells(ax_side, np.asarray(side)[order], None if side_q is None else np.asarray(side_q)[order], sc, sn); ax_side.set_yticks([])
    if ax_tree is not None and merges: dendro(ax_tree, merges, n, st, order)
    return order, cmap, norm, sc, sn


def embed(ax, xy, cls, colors, st, size=1.5, frame="box", paths=(), grid=None, names=("PC1", "PC2"), seed=0, rest=None, head=9):
    """降维散点。所有类别混在一起打乱次序再画，后画的类才不会整片盖住先画的；rest = 当背景的类，最先画。
    frame="box"：PCA 一类坐标有量纲的，留刻度；frame="corner"：UMAP、t-SNE，坐标没有意义，不写刻度，只在左下角放短箭头。
    paths = 轨迹折线（由轨迹分析给出，不手画方向），末端带箭头"""
    xy, cls = np.asarray(xy, float), np.asarray(cls); o = np.random.default_rng(seed).permutation(len(xy))
    assert set(np.unique(cls)) <= set(colors), "有类别没有配色"
    if rest is not None: o = np.r_[o[cls[o] == rest], o[cls[o] != rest]]
    if grid: ax.grid(color=grid, lw=st["lw"], which="both"); ax.set_axisbelow(True)
    ax.scatter(*xy[o].T, s=size, c=[colors[k] for k in cls[o]], lw=0, zorder=2, rasterized=len(xy) > 20000)
    for P in paths:
        P = np.asarray(P, float); ax.plot(*P.T, color="black", lw=st["lw"], zorder=4, solid_joinstyle="round")
        ax.annotate("", P[-1], P[-2], arrowprops=dict(arrowstyle="-|>", color="black", lw=st["lw"], mutation_scale=head, shrinkA=0, shrinkB=0), zorder=5)
    if frame == "corner":
        ax.set_xticks([]); ax.set_yticks([]); kw = dict(xycoords="axes fraction", textcoords="axes fraction", arrowprops=dict(arrowstyle="-|>", color="black", lw=st["lw"], mutation_scale=head, shrinkA=0, shrinkB=0))
        for s in ax.spines.values(): s.set_visible(False)
        ax.annotate("", (.28, 0), (0, 0), **kw); ax.annotate("", (0, .28), (0, 0), **kw)
        ax.text(0, -.03, names[0], transform=ax.transAxes, fontsize=st["font"], va="top"); ax.text(-.03, 0, names[1], transform=ax.transAxes, fontsize=st["font"], rotation=90, ha="right", va="bottom")
    else:
        _frame(ax, {**st, "frame": "box"}); _labels(ax, st, *names)


def _check():
    u, I, lo, hi = cuminc_curve([1, 2, 2, 3, 4, 5], [1, 1, 0, 1, 0, 1]); t, s, *_ = km([1, 2, 2, 3, 4, 5], [1, 1, 0, 1, 0, 1])
    assert np.allclose(I, 1 - s[1:])                                # 没有竞争事件时等于 1 − KM
    _, I, *_ = cuminc_curve([1, 2, 3, 4], [1, 2, 1, 0]); assert np.allclose(I, [.25, .25, .5])      # 手算：1/4，竞争事件不增加，+ 1/2×1/2
    rg = np.random.default_rng(0); T = rg.exponential(1, 4000); C = rg.uniform(0, 3, 4000); u, I, lo, hi = cuminc_curve(np.minimum(T, C), (T <= C) * 1)
    n = np.array([(np.minimum(T, C) >= x).sum() for x in u]); g = (1 - I) * np.sqrt(np.cumsum(1 / (n * np.maximum(n - 1, 1)))); k = len(u) // 2     # Greenwood 标准误
    q = 1.96 * g[k] / (I[k] * np.log(I[k])); assert np.allclose(sorted([I[k] ** np.exp(q), I[k] ** np.exp(-q)]), [lo[k], hi[k]], rtol=1e-3)
    assert np.allclose(bh([.01, .04, .03, .005]), [.02, .04, .04, .02]) and np.isclose(spearman(np.c_[[1, 2, 3, 4], [1, 3, 2, 4]])[0, 1], .8)
    y = np.linspace(-20, 40, 6001); d, _ = kde(np.array([1, 2, 3, 5, 8, 13.]), y); assert abs(d.sum() * (y[1] - y[0]) - 1) < 1e-3
    assert intersections({"A": {1, 2, 3}, "B": {2, 3, 4}, "C": {3}}) == {("A",): 1, ("A", "B"): 1, ("A", "B", "C"): 1, ("B",): 1}
    assert np.isclose(polygon_area([(0, 0), (4, 0), (4, 3), (0, 3)]), 12)
    t, s, *_ = km([1, 2, 2, 3, 4, 5], [1, 1, 0, 1, 0, 1])
    assert np.allclose(s, [1, 5 / 6, 2 / 3, 4 / 9, 0]), s           # 手算值：5/6，×4/5，×2/3，×0
    assert median_survival([1, 2, 2, 3, 4, 5], [1, 1, 0, 1, 0, 1]) == 3
    assert median_survival([30] * 5, [0] * 5) is None
    assert median_survival([2, 4, 6, 8], [1, 1, 1, 1]) == 5


def demo(folder):
    from pathlib import Path
    _check(); out = Path(folder); out.mkdir(parents=True, exist_ok=True)
    for name in ("prism", "boxed", "soft"):
        st = style(name); rng = np.random.default_rng(3)
        c = Canvas((0, 0, 1600, 1600)); f = c.full()
        head = lambda x, y, s: f.text(x, y, s, fontsize=9, fontweight="bold", va="center")
        dead = {"IR": [6, 7, 8, 9, 10, 12, 14, 30], "IR + A": [9, 12, 15, 21, 30, 30, 30, 30], "IR + B": [18, 30, 30, 30, 30, 30, 30, 30]}
        groups = {k: (v, [int(d < 30) for d in v]) for k, v in dead.items()}
        med = survival(c.ax(130, 60, 560, 430), groups, st, offset=1.6)
        median_bars(c.ax(900, 60, 1180, 400), med, st, 30)
        bar_points(c.ax(1330, 60, 1570, 400), {k: rng.normal(m, m * .15, 7) for k, m in (("Ctrl", 20), ("IR", 48), ("IR+Ab", 31))},
                   st, compare=[(0, 1, .00002), (1, 2, .0045)], ylabel="ILC1 (%)")
        x = [0, 4, 8, 12, 16, 20]
        data = {k: np.outer(rng.normal(1, .15, 6), 80 + top * np.linspace(0, 1, 6) ** 1.8) for k, top in (("Vehicle", 1000), ("IR", 650), ("IR+drug", 260))}
        growth_curves(c.ax(130, 600, 560, 920), x, data, st, treat=(8, "IR"))
        genes = ["Mmp3", "Mmp9", "Krt16", "Ccl27", "Fn1", "Timp1", "Gja1", "Dsg3", "Krt1", "Lor"]
        sc, area = bubble(c.ax(760, 670, 1360, 850), rng.uniform(10, 90, (2, 10)), rng.uniform(-1.5, 1.5, (2, 10)), ["Ctrl", "SF"], genes, st,
                          blocks=[("Migration", 0, 3), ("Scar", 4, 5), ("Adhesion", 6, 7), ("Keratin", 8, 9)], mark=("Ccl27",), size_range=(0, 90), color_lim=(-1.5, 1.5))
        cb = c.ax(1410, 670, 1430, 790); c.fig.colorbar(sc, cax=cb); cb.tick_params(labelsize=st["font"], length=2)
        for y, v in ((835, 20), (875, 50), (915, 80)):
            f.scatter(1420, y, s=area(v), color="#555555"); f.text(1445, y, f"{v}%", fontsize=st["font"], va="center")
        drugs = [f"Drug {i + 1}" for i in range(18)]
        base = rng.uniform(-2.2, 1.2, 18)
        _, cmap, norm = circular_heat(f, np.clip(base + rng.normal(0, .3, (3, 18)), -3, 1.5), drugs, st, (420, 1320), 180,
                                      colors=("#8DB580", "#D9C35C", "#5B9BB5"), lim=(-3, 1.5))
        for i, (s, col) in enumerate((("Activation", "#8DB580"), ("Matrix", "#D9C35C"), ("Collagen", "#5B9BB5"))):
            f.add_patch(plt.Rectangle((800, 1140 + 45 * i), 60, 20, fc=col, lw=0)); f.text(880, 1150 + 45 * i, s, fontsize=st["font"], va="center")
        for k, v in enumerate(np.linspace(1.5, -3, 40)):
            f.add_patch(plt.Rectangle((800, 1300 + k * 3), 24, 3.2, fc=cmap(norm(v)), lw=0))
        for v in (1, 0, -1, -2, -3):
            f.text(840, 1300 + (1.5 - v) / 4.5 * 120, f"{v:g}", fontsize=st["font"], va="center")
        for x0, y0, s in ((20, 25, "Survival (Kaplan–Meier)"), (780, 25, "Median survival"), (1230, 25, "Bar + points"),
                          (20, 560, "Growth curves"), (700, 560, "Dot plot"), (20, 1030, "Circular heatmap")):
            head(x0, y0, s)
        c.export(out / f"charts_{name}", "模拟数据")


def demo_more(folder, name):
    """UpSet、双组学散点、覆盖度轨道、创面叠加：换一套与原论文无关的数据"""
    from pathlib import Path
    st = style(name); rng = np.random.default_rng(11); c = Canvas((0, 0, 1600, 1500)); f = c.full(); p = st["palette"]
    genes = np.arange(900); sets = {k: set(rng.choice(genes, m, False)) for k, m in (("Skin", 420), ("Gut", 300), ("Lung", 160))}
    b, d, s = c.ax(420, 60, 760, 330), c.ax(420, 345, 760, 460), c.ax(60, 345, 240, 460)
    got = upset(b, d, s, sets, st, ink=p[1], set_color=p[2], scale=1); assert sum(v for _, v in got) == len(set().union(*sets.values()))
    for i, k in enumerate(sets):
        f.text(250, 364 + 38 * i, k, fontsize=st["font"], va="center")
    x = rng.normal(0, 1, 1500); y = .7 * x + rng.normal(0, .6, 1500); cls = np.where((abs(x) > 1) & (abs(y) > 1), "Both", np.where(abs(x) > 1, "RNA", np.where(abs(y) > 1, "Protein", "n.s.")))
    paired_change(c.ax(960, 200, 1360, 570), c.ax(960, 60, 1360, 150), c.ax(1410, 200, 1530, 570), x, y, cls, st, {"RNA": p[1], "Protein": p[2], "Both": p[3], "n.s.": "#BBBBBB"}, (-4, 4), np.linspace(-4, 4, 33), 1, 3, "n.s.")
    pos = np.linspace(1e6, 1.02e6, 800); pk = lambda *q: sum(h * np.exp(-((pos - m) / 150) ** 2) for m, h in q)
    coverage([c.ax(60, 640 + 90 * i, 760, 730 + 90 * i) for i in range(3)], pos, {"0 Gy": pk((1.004e6, 1), (1.012e6, .3)), "10 Gy": pk((1.004e6, .5), (1.012e6, .9)), "20 Gy": pk((1.004e6, .2), (1.012e6, 1.4))}, p, st, [(1.0113e6, 1.0127e6, "#FBDEDE")])
    t = np.linspace(0, 2 * np.pi, 60, endpoint=False)
    outs = [np.c_[q * np.cos(t) * (1 + .06 * np.sin(3 * t + q)), q * np.sin(t) * (1 + .05 * np.cos(2 * t))] for q in (110, 85, 50)]
    frac = wound_overlay(f, outs, ["#FEE0D2", "#FC9272", "#CB181D"], (1130, 800)); assert frac[0] == 1 and frac[0] > frac[1] > frac[2]
    f.text(1130, 950, " → ".join(f"{100 * q:.0f}%" for q in frac), fontsize=st["font"], ha="center")
    c.export(Path(folder) / f"charts_more_{name}", "模拟数据")


def demo_dist(folder, name):
    """小提琴、数字热图表、富集点图、模型对照：换一套与原论文无关的数据"""
    from pathlib import Path
    st = style(name); rng = np.random.default_rng(5); c = Canvas((0, 0, 1600, 1150)); f = c.full(); p = st["palette"]
    a = c.ax(130, 60, 700, 480); dose = {"0 Gy": rng.gamma(2, 1.5, 40), "10 Gy": rng.gamma(4, 2, 30), "20 Gy": np.r_[rng.normal(6, 1, 14), rng.normal(16, 2, 14)], "n = 3": [4, 9, 7]}
    e = violin(a, dose, st, floor=0); a.set_ylim(0, 27); a.place_points(); _labels(a, st, y="Lesion score")
    for i, (k, v) in enumerate(dose.items()): a.text(i, e[k][1] + .6, f"n={len(v)}", fontsize=st["font"], ha="center")
    M = np.c_[rng.uniform(0, 1, 7), rng.uniform(50, 900, 7), rng.uniform(-3, 3, 7)]; M[2, 1] = np.nan
    U = value_table(c.ax(950, 90, 1500, 480), M, st); assert np.nanmin(U[:, 1]) == 0 and np.nanmax(U[:, 1]) == 1
    for j, k in enumerate(("Score", "Count", "log2FC")): f.text(950 + 550 * (j + .5) / 3, 70, k, fontsize=st["font"], ha="center")
    terms = ["Wound healing", "Collagen fibril organization", "Response to X-ray", "Hair follicle development", "Angiogenesis", "Keratinization", "Apoptosis"]
    area, cm, nm = enrich_dots(c.ax(420, 600, 800, 1000), terms, rng.uniform(.02, .2, 7), rng.integers(4, 30, 7), rng.uniform(0, .05, 7), st, mark=("Response to X-ray",), p_lim=(0, .05), count_max=30)
    for y, v in ((700, 10), (740, 20), (780, 30)): f.scatter(850, y, s=area(v), c="black"); f.text(875, y, v, fontsize=st["font"], va="center")
    x = np.arange(12); m = .4 * np.exp(-x / 3) * (1 + .4 * (-1) ** x)
    model_fit(c.ax(1050, 600, 1500, 1000), x, m * rng.normal(1, .12, 12), m * .1, m, m * .85, m * 1.15, st, p[1], "Fraction", "Foci per nucleus", line=2)
    c.export(Path(folder) / f"charts_dist_{name}", "模拟数据")


def demo_cohort(folder, name):
    """累积发生率、相关矩阵、降维散点：换一套与原论文无关的数据"""
    from pathlib import Path
    st = style(name, font=6); rng = np.random.default_rng(8); c = Canvas((0, 0, 1600, 1250)); p = st["palette"]; g = {}
    for k, h, m in (("RT + drug", .05, 900), ("RT", .03, 900), ("Surgery", .012, 900)):
        t = rng.exponential(1 / h, m); d = rng.exponential(60, m); q = rng.uniform(5, 15, m); s = np.minimum(np.minimum(t, d), q); g[k] = (s, np.where(s == t, 1, np.where(s == d, 2, 0)))
    r = cuminc(c.ax(130, 60, 620, 500), g, st, per=100, end=12, band=("Surgery",)); assert r["RT + drug"][0] > r["Surgery"][0]
    z = rng.normal(0, 1, (70, 3)); X = np.repeat(z, 4, 1) + rng.normal(0, .8, (70, 12)); X[:, 8:] *= -1; X[:, 8] *= -1; R = spearman(X); P = np.array([[0 if i == j else np.exp(-.5 * 67 * np.arctanh(R[i, j]) ** 2) for j in range(12)] for i in range(12)])
    corr_heat(c.ax(1000, 140, 1420, 560), R, [f"Marker {i + 1}" for i in range(12)], st, q=bh(P), ax_tree=c.ax(1000, 60, 1420, 130), side=R[:, :2], ax_side=c.ax(1440, 140, 1510, 560))
    lab = np.repeat(["Basal", "Spinous", "Fibroblast", "Immune"], 300); mu = np.repeat([[0, 0], [3, 1], [-4, 4], [4, 6]], 300, 0); xy = mu + rng.normal(0, 1, mu.shape); col = dict(zip(["Basal", "Spinous", "Fibroblast", "Immune"], p))
    embed(c.ax(130, 760, 600, 1180), xy, lab, col, st, 3, "corner", names=("UMAP1", "UMAP2")); embed(c.ax(1000, 760, 1500, 1160), xy, lab, col, st, 3, paths=[[(0, 0), (1.5, .8), (3, 1)]], grid="#EBEBEB")
    c.export(Path(folder) / f"charts_cohort_{name}", "模拟数据")


if __name__ == "__main__":
    out = sys.argv[1] if len(sys.argv) > 1 else "charts_demo"
    demo(out); [g(out, n) for n in ("prism", "boxed", "soft") for g in (demo_more, demo_dist, demo_cohort)]
