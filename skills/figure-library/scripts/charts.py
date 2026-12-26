"""通用图型：传数据进来，图里的量按图型本身的规则算出来；各论文的画法差别放在样式里改。

  from charts import style, survival, median_bars, bar_points, growth_curves, bubble, circular_heat, upset, paired_change, coverage, wound_overlay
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
from parts import ramp, ring_heat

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


def _check():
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


if __name__ == "__main__":
    out = sys.argv[1] if len(sys.argv) > 1 else "charts_demo"
    demo(out); [demo_more(out, n) for n in ("prism", "boxed", "soft")]
