"""自绘科研插画的源文件：运行本脚本生成 art/*.svg。全部原创，不描摹任何论文或素材库。

改插画只改这里的控制点，再运行一次。生成的 SVG 只含 <path>（M、L、C、Z），
可直接拖进 PowerPoint、Illustrator，也可用 art.draw() 画到 matplotlib 画布上。
"""
from pathlib import Path
import numpy as np

OUT = Path(__file__).resolve().parent / "art"
INK = "#7D7069"       # 轮廓线：暖灰，比纯黑柔和


def smooth(pts, closed=True, tension=1.0):
    """过控制点的平滑曲线（Catmull-Rom → 三次贝塞尔）。控制点写 (x, y) 或 (x, y, "c")，"c" 表示尖角"""
    P = [np.array(p[:2], float) for p in pts]; sharp = [len(p) > 2 for p in pts]; n = len(P)
    f = lambda v: f"{v[0]:.1f},{v[1]:.1f}"
    d = f"M{f(P[0])}"
    for i in range(n if closed else n - 1):
        j = (i + 1) % n
        a = P[(i - 1) % n] if closed or i else P[i]
        b = P[(j + 1) % n] if closed or j + 1 < n else P[j]
        c1 = P[i] if sharp[i] else P[i] + (P[j] - a) * tension / 6
        c2 = P[j] if sharp[j] else P[j] - (b - P[i]) * tension / 6
        d += f" C{f(c1)} {f(c2)} {f(P[j])}"
    return d + (" Z" if closed else "")


def taper(line, widths):
    """沿中心线按给定宽度生成外轮廓控制点：尾巴、四肢、手指都用它"""
    P = np.array(line, float); w = np.array(widths, float) / 2
    t = np.gradient(P, axis=0); t /= np.linalg.norm(t, axis=1)[:, None]
    nrm = np.c_[-t[:, 1], t[:, 0]]
    L, R = P + nrm * w[:, None], P - nrm * w[:, None]
    tip = P[-1] + t[-1] * w[-1]; root = P[0] - t[0] * w[0]
    return [tuple(root), *map(tuple, L), tuple(tip), *map(tuple, R[::-1])]


class Art:
    def __init__(self, w, h):
        self.w, self.h, self.items = w, h, []

    def path(self, d, fill="none", stroke=None, width=1.2, opacity=1.0):
        a = f'<path d="{d}" fill="{fill}"'
        if stroke:
            a += f' stroke="{stroke}" stroke-width="{width}" stroke-linecap="round" stroke-linejoin="round"'
        if opacity < 1:
            a += f' opacity="{opacity}"'
        self.items.append(a + "/>")

    def blob(self, pts, fill, stroke=INK, width=1.3, opacity=1.0, tension=1.0):
        self.path(smooth(pts, True, tension), fill, stroke, width, opacity)

    def line(self, pts, stroke=INK, width=1.2, opacity=1.0):
        self.path(smooth(pts, False), "none", stroke, width, opacity)

    def oval(self, x, y, rx, ry, fill, angle=0, stroke=None, width=1.0, opacity=1.0):
        a = np.deg2rad(angle); R = np.array([[np.cos(a), -np.sin(a)], [np.sin(a), np.cos(a)]]); k = .5523
        unit = [(1, 0), (1, k), (k, 1), (0, 1), (-k, 1), (-1, k), (-1, 0), (-1, -k), (-k, -1), (0, -1), (k, -1), (1, -k), (1, 0)]
        q = [R @ (np.array(u) * (rx, ry)) + (x, y) for u in unit]
        f = lambda v: f"{v[0]:.1f},{v[1]:.1f}"
        d = f"M{f(q[0])}" + "".join(f" C{f(q[i])} {f(q[i+1])} {f(q[i+2])}" for i in range(1, 13, 3)) + " Z"
        self.path(d, fill, stroke, width, opacity)

    def save(self, name):
        OUT.mkdir(exist_ok=True)
        (OUT / f"{name}.svg").write_text(
            f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 {self.w} {self.h}">\n' + "\n".join(self.items) + "\n</svg>\n", "utf-8")


FUR, SHADE, LIGHT, SKIN, SKIN2, PINK = "#F1EDE8", "#D8D0C8", "#FBF9F6", "#EFC3BC", "#DDA39C", "#D9827F"


def paw(a, wrist, toes, width=5.2, pad=9):
    """爪：掌垫 + 若干根逐渐变细的趾，趾端留小爪尖"""
    wx, wy = wrist
    for tx, ty in toes:
        mid = ((wx + tx) / 2 + (tx - wx) * .08, (wy + ty) / 2 + (ty - wy) * .08)
        a.blob(taper([(wx, wy), mid, (tx, ty)], [width * 1.4, width, width * .7]), SKIN, SKIN2, .9)
        d = np.array([tx - wx, ty - wy], float); d /= np.linalg.norm(d)
        a.line([tuple(np.array([tx, ty]) + d * 2.2), tuple(np.array([tx, ty]) + d * 5)], "#A89C95", .9)
    a.oval(wx, wy, pad * .8, pad * .72, SKIN)


def tail(a, line, widths, rings=26):
    P = np.array(line, float); w = np.array(widths, float)
    a.blob(taper(line, widths), SKIN, SKIN2, 1.1)
    seg = np.r_[0, np.cumsum(np.linalg.norm(np.diff(P, axis=0), axis=1))]
    for s in np.linspace(seg[-1] * .05, seg[-1] * .93, rings):        # 环纹
        p = np.array([np.interp(s, seg, P[:, 0]), np.interp(s, seg, P[:, 1])])
        q = np.array([np.interp(s + 1, seg, P[:, 0]), np.interp(s + 1, seg, P[:, 1])])
        t = (q - p) / max(np.linalg.norm(q - p), 1e-9); n = np.array([-t[1], t[0]]); h = np.interp(s, seg, w) * .4
        a.line([tuple(p + n * h), tuple(p + t * h * .45), tuple(p - n * h)], SKIN2, .7, .75)


def whiskers(a, root, ends):
    for ex, ey in ends:
        rx, ry = root
        a.line([(rx, ry), ((rx + ex) / 2, (ry + ey) / 2 - 3), (ex, ey)], "#A79C94", .7)


def mouse_supine():
    """仰卧小鼠（腹面观，头朝上），常用于腹腔注射示意"""
    a = Art(220, 340)
    tail(a, [(110, 250), (112, 272), (119, 292), (121, 310), (115, 326), (103, 334)], [13, 10.5, 8, 6, 4, 2])
    for s in (-1, 1):                                                  # 四肢
        X = lambda dx: 110 + s * dx
        a.blob(taper([(X(30), 118), (X(48), 106), (X(62), 92)], [21, 14, 10]), FUR)
        paw(a, (X(65), 87), [(X(63), 70), (X(72), 72), (X(80), 79), (X(82), 89)], 4.6, 8)
        a.blob(taper([(X(32), 218), (X(55), 236), (X(60), 254)], [34, 21, 11]), FUR)
        paw(a, (X(63), 260), [(X(54), 283), (X(62), 289), (X(71), 287), (X(78), 280), (X(81), 267)], 4.8, 9)
    body = [(110, 22), (120, 30), (130, 50), (137, 68), (134, 84), (142, 104), (150, 135), (156, 172), (158, 205), (150, 236), (132, 256), (110, 262),
            (88, 256), (70, 236), (62, 205), (64, 172), (70, 135), (78, 104), (86, 84), (83, 68), (90, 50), (100, 30)]
    a.blob(body, FUR)
    a.blob([(110, 96), (129, 122), (139, 172), (136, 216), (122, 246), (110, 252), (98, 246), (84, 216), (81, 172), (91, 122)], LIGHT, None, opacity=.95)
    for s in (-1, 1):
        X = lambda dx: 110 + s * dx
        a.line([(X(37), 128), (X(45), 170), (X(44), 205), (X(34), 236)], SHADE, 5, .55)      # 侧腹阴影
        a.line([(X(20), 232), (X(32), 222), (X(38), 208)], SHADE, 2.2, .8)                  # 大腿根
        a.line([(X(14), 100), (X(24), 112), (X(30), 126)], SHADE, 1.6, .8)                  # 前肢根
        a.oval(X(31), 74, 14, 15, FUR, s * 30, INK, 1.3)                                    # 耳
        a.oval(X(32), 74, 8.5, 10, SKIN, s * 30)
        a.oval(X(15), 50, 3.2, 4.4, "#8E2F38", s * 28)                                      # 眼
        a.oval(X(14.2), 48.5, 1.1, 1.3, "#FFFFFF")
        whiskers(a, (X(6), 36), [(X(34), 27), (X(38), 38), (X(33), 48)])
    a.line([(104, 70), (110, 74), (116, 70)], SHADE, 1.4)                                   # 下颌
    a.oval(110, 26, 6.5, 5, PINK, 0, "#B96A68", .9)                                         # 鼻
    a.line([(110, 31), (110, 38)], INK, .9); a.line([(104, 42), (110, 38), (116, 42)], INK, .9)
    a.save("mouse_supine")


def _side_body(a, fur=FUR):
    """侧面小鼠（朝左）的躯干、头、耳、眼、爪和尾；mouse_side 与 mouse_anatomy 共用"""
    tail(a, [(300, 122), (322, 140), (330, 160), (316, 176), (284, 182), (240, 184), (196, 186)], [13, 10, 8, 6.5, 5, 3.6, 2], 34)
    a.blob(taper([(120, 140), (114, 162), (104, 175)], [17, 11, 8]), SHADE)                  # 远侧前肢
    a.blob(taper([(262, 140), (272, 160), (260, 176)], [26, 14, 8]), SHADE)                  # 远侧后肢
    paw(a, (101, 177), [(84, 181), (87, 185), (93, 187)], 4, 6)
    paw(a, (257, 177), [(236, 181), (240, 185), (247, 187)], 4.2, 6)
    body = [(14, 112), (24, 98), (48, 82), (70, 66), (96, 56), (122, 60), (148, 50), (188, 34), (232, 36), (270, 52), (298, 80), (310, 112),
            (304, 140), (284, 156), (250, 160), (206, 164), (164, 164), (128, 156), (96, 142), (70, 134), (44, 128), (22, 122)]
    a.blob(body, fur)


def _side_front(a, haunch=True):
    """近侧耳、眼、鼻、胡须和四肢"""
    a.oval(98, 54, 20, 23, FUR, -18, INK, 1.3); a.oval(99, 56, 13.5, 16.5, SKIN, -18); a.oval(101, 59, 8, 10, "#E5ADA8", -18, None, 1, .8)
    a.oval(58, 93, 6, 5.6, "#8E2F38", 0, "#5E1F26", .8); a.oval(56, 91, 1.9, 1.9, "#FFFFFF")
    a.line([(49, 86), (58, 83), (68, 87)], INK, 1)
    a.oval(16, 112, 5.6, 6.4, PINK, 20, "#B96A68", .9)
    a.line([(18, 121), (28, 122), (38, 118)], INK, .9)
    whiskers(a, (32, 110), [(4, 84), (0, 100), (6, 132), (14, 142), (30, 146)])
    a.blob(taper([(106, 136), (96, 160), (84, 177)], [22, 13, 9]), FUR)
    paw(a, (80, 179), [(62, 183), (65, 188), (72, 190), (80, 190)], 4.6, 7)
    if haunch:
        a.blob([(226, 100), (256, 92), (284, 108), (292, 136), (278, 160), (250, 172), (230, 184, "c"), (212, 186), (214, 176), (236, 164), (224, 146), (214, 122)], FUR)
        a.line([(226, 102), (256, 94), (282, 110), (288, 134), (276, 156)], SHADE, 4, .6)
    else:
        a.blob(taper([(258, 148), (250, 168), (226, 182)], [24, 13, 9]), FUR)
    paw(a, (218, 183), [(196, 184), (198, 189), (206, 192), (214, 192)], 4.6, 7)


def mouse_side():
    """站立小鼠（侧面观，朝左）"""
    a = Art(344, 200)
    _side_body(a)
    a.line([(130, 148), (170, 154), (214, 152), (244, 146)], SHADE, 8, .55)                  # 腹部阴影
    a.line([(150, 58), (190, 44), (232, 46), (266, 60)], LIGHT, 8, .9)                       # 背部高光
    a.line([(132, 92), (122, 116), (124, 136)], SHADE, 2, .8)                                # 肩
    _side_front(a)
    a.save("mouse_side")


def _intestine(a, pts, width, dark, light):
    a.line(pts, dark, width + 2); a.line(pts, light, width); a.line(pts, "#FFFFFF", width * .22, .45)


def mouse_anatomy():
    """侧面剖视小鼠：脑、气管食管、肺、心、肝、胃、脾、肾、小肠、盲肠、结肠、膀胱"""
    a = Art(344, 200)
    _side_body(a)
    window = [(116, 76), (148, 62), (188, 48), (232, 50), (266, 68), (286, 98), (288, 128), (270, 146), (236, 150), (196, 156), (158, 154), (130, 144), (112, 122), (108, 96)]
    a.blob(window, "#F9E7E3", "#C9A49C", 1.0)
    a.line([(36, 112), (62, 108), (90, 112), (120, 106), (150, 100), (170, 98)], "#C98B7E", 5)      # 食管
    a.line([(38, 119), (64, 117), (92, 122), (118, 112), (138, 102)], "#A9C3CC", 6); a.line([(38, 119), (64, 117), (92, 122), (118, 112), (138, 102)], "#E3EEF1", 2.4)
    a.blob([(66, 82), (74, 73), (90, 70), (100, 78), (94, 89), (76, 91)], "#E9B7BE", "#B8737F", 1)  # 脑
    for p in ([(72, 80), (78, 77), (81, 83)], [(84, 74), (86, 81), (93, 80)], [(80, 88), (86, 85), (91, 87)]):
        a.line(p, "#B8737F", .8)
    a.blob([(128, 84), (146, 72), (168, 70), (178, 82), (170, 100), (150, 110), (132, 108), (122, 98)], "#EDA9A3", "#B96D68", 1.1)   # 肺
    for p in ([(138, 100), (146, 90), (160, 80)], [(146, 90), (164, 92)], [(143, 94), (140, 82)]):
        a.line(p, "#FBE0DC", 1.2)
    a.blob([(128, 110), (138, 102), (150, 108), (158, 104), (164, 116), (158, 132), (145, 142, "c"), (132, 128), (124, 118)], "#B4413F", "#7E2A2B", 1.1)  # 心
    a.line([(143, 108), (142, 96), (152, 90), (160, 96)], "#C9605A", 5); a.line([(138, 116), (146, 126), (147, 136)], "#E08A82", 1.4)
    a.blob([(170, 74), (188, 66), (202, 78), (204, 100), (196, 128), (176, 146), (162, 140), (166, 118), (162, 96)], "#8E3B34", "#5F231F", 1.2)   # 肝（多叶）
    a.blob([(172, 112), (190, 108), (200, 118), (190, 138), (172, 150), (160, 146), (164, 130)], "#A2483E", "#5F231F", 1)
    a.line([(172, 84), (180, 100), (176, 118), (166, 132)], "#5F231F", .9, .8)
    a.blob([(198, 84), (214, 74), (232, 80), (236, 96), (226, 110), (210, 112), (202, 104), (210, 96), (202, 92)], "#EBB59C", "#B37760", 1.1)    # 胃
    for p in ([(212, 80), (222, 90), (222, 102)], [(220, 79), (229, 90), (229, 101)]):
        a.line(p, "#C98C74", .8)
    a.blob([(214, 62), (232, 60), (246, 70), (248, 80), (238, 80), (228, 70), (216, 70)], "#7C2F4A", "#511C30", 1)                                  # 脾
    a.blob([(246, 80), (260, 78), (272, 90), (270, 104), (258, 112), (248, 106), (254, 96), (246, 90)], "#A4524A", "#6E2F2A", 1.1)                  # 肾
    a.line([(254, 96), (246, 108), (250, 124), (264, 136)], "#D8B27A", 2)                                                                          # 输尿管
    _intestine(a, [(206, 108), (214, 120), (200, 126), (196, 140), (210, 146), (222, 134), (214, 124), (230, 116), (240, 126), (228, 144), (244, 146), (252, 134), (242, 118), (256, 114), (268, 120)], 8.5, "#B9655F", "#EBA9A0")
    a.blob([(182, 146), (196, 144), (204, 152), (196, 158), (180, 156), (174, 150)], "#C58B6C", "#8E5A42", 1)                                        # 盲肠
    _intestine(a, [(196, 152), (220, 152), (232, 134), (222, 112), (240, 100), (258, 126), (276, 130), (292, 126)], 7, "#9E6B55", "#D6A58B")
    a.blob([(262, 134), (272, 132), (280, 142), (272, 150), (262, 146)], "#F3D98B", "#B99A45", 1)                                                    # 膀胱
    _side_front(a, haunch=False)
    a.save("mouse_anatomy")


def tube_blood():
    """采血管"""
    a = Art(48, 160)
    glass = "M11,30 L37,30 L37,132 C37,149 31,156 24,156 C17,156 11,149 11,132 Z"
    a.path(glass, "#EEF5F8", None)
    a.path("M12,66 C18,70 30,62 36,66 L36,132 C36,148 30,155 24,155 C18,155 12,148 12,132 Z", "#9C2327")
    a.path("M12,66 C18,62 30,70 36,66 C30,72 18,72 12,66 Z", "#B93A3C")
    a.path("M28,70 L36,69 L36,132 C36,147 31,153 27,154 C31,148 28,140 28,132 Z", "#6F1519", opacity=.65)
    a.path("M15,36 L19,36 L19,134 C19,143 21,148 23,151 C18,149 15,143 15,134 Z", "#FFFFFF", opacity=.55)
    a.path("M11,84 L37,84 L37,112 L11,112 Z", "#FFFFFF", "#B9C2C8", .8, .93)
    for y, x1 in ((90, 33), (96, 30), (102, 32), (107, 25)):
        a.path(f"M15,{y} L{x1},{y}", stroke="#9AA4AB", width=1.4)
    a.path(glass, "none", "#8796A0", 1.4)
    a.path("M7,10 C7,6 10,4 14,4 L34,4 C38,4 41,6 41,10 L41,26 L7,26 Z", "#7B4FA0", "#553472", 1.2)
    a.path("M9,26 L39,26 L39,34 L9,34 Z", "#9A72BC", "#553472", 1.2)
    for x in (13, 19, 25, 31, 37):
        a.path(f"M{x - 1},9 L{x - 1},24", stroke="#553472", width=1, opacity=.7)
    a.path("M11,7 L17,7 L17,24 L11,24 Z", "#FFFFFF", opacity=.25)
    a.save("tube_blood")


def syringe():
    """注射器（针尖朝下），针尖位于 (30, 218)"""
    a = Art(60, 220)
    a.path("M30,168 L30,218", stroke="#7F8A92", width=2.2); a.path("M30.4,172 L30.4,214", stroke="#E9EEF1", width=.7)
    a.path("M24,152 L36,152 L34,170 L26,170 Z", "#4DB2C9", "#2F7F93", 1.1)
    a.path("M26,142 L34,142 L34,152 L26,152 Z", "#CFE3EA", "#6F8C99", 1)
    barrel = "M17,56 L43,56 L43,136 C43,140 40,142 36,143 L24,143 C20,142 17,140 17,136 Z"
    a.path(barrel, "#F2F8FA")
    a.path("M18,92 L42,92 L42,136 C42,139 39,141 35,141 L25,141 C21,141 18,139 18,136 Z", "#9ED3E4")
    a.path("M17,82 L43,82 L43,92 L17,92 Z", "#4A4F55", "#2E3236", 1)
    a.path("M27,14 L33,14 L33,82 L27,82 Z", "#DCE3E7", "#8796A0", 1)
    a.path("M14,6 L46,6 C48,6 48,14 46,14 L14,14 C12,14 12,6 14,6 Z", "#C3CCD2", "#77858F", 1.2)
    a.path(barrel, "none", "#6F8C99", 1.5)
    a.path("M8,50 L52,50 C54,50 54,58 52,58 L8,58 C6,58 6,50 8,50 Z", "#E4EDF1", "#6F8C99", 1.3)
    for i in range(11):
        a.path(f"M17,{64 + i * 7} L{29 if i % 5 == 0 else 24},{64 + i * 7}", stroke="#4F6570", width=1)
    a.path("M37,62 L40,62 L40,136 L37,136 Z", "#FFFFFF", opacity=.6)
    a.save("syringe")


def _hair(a, root, tip, bend, w=6.5):
    """一根毛发：根粗尖细，带高光"""
    r, t = np.array(root, float), np.array(tip, float); u = np.linspace(0, 1, 9)[:, None]
    mid = (r + t) / 2 + np.array([bend, 0]); line = (1 - u) ** 2 * r + 2 * u * (1 - u) * mid + u ** 2 * t
    a.blob(taper(line, np.linspace(w, .5, 9)), "#4A2C17", "#24140A", .7)
    a.line([tuple(q) for q in line[1:7] + [-w * .16, 0]], "#A87440", .9, .85)


def _follicle(a, x, top, depth, tilt=0, hair=None):
    """毛囊：表皮下陷形成的外根鞘、毛球和真皮乳头。hair = 毛尖坐标，不给就只有发育中的毛芽"""
    y = top + depth; b = x + tilt
    a.blob([(x - 7, top - 5), (x - 5.5, top + depth * .3), (b - 8.5, y - 11), (b - 10, y), (b, y + 9), (b + 10, y), (b + 8.5, y - 11), (x + 5.5, top + depth * .3), (x + 7, top - 5)], "#E3A3A3", "#C97F82", 1)
    a.blob([(b, y - 17), (b - 6, y - 5), (b - 5.5, y + 2), (b, y + 5.5), (b + 5.5, y + 2), (b + 6, y - 5)], "#6E4526", "#3E2412", .8)
    a.oval(b, y + 1.5, 2.3, 2.8, "#D9A25C")
    if hair:
        _hair(a, (b, y - 3), hair, -(hair[0] - b) * .28)


def skin(name, follicles=(), back=()):
    """皮肤剖面立体块：角质层、表皮（下缘有表皮突）、真皮（胶原、成纤维细胞、动静脉）、皮下脂肪。
    同一底图只换毛囊，几张并排时读者只会看到变化的部分。follicles = [(x, 深度, 倾斜, 毛尖)]"""
    a = Art(204, 232); T, F = 52, 204                       # 正面上缘、脂肪层上缘
    a.path(f"M0,{T} L15,36 L189,36 L204,{T} Z", "#EDBDBD", "#D79C9D", .8)
    a.path(f"M0,{T} L204,{T} L204,232 L0,232 Z", "#F5E1DE")
    for i, (x, y) in enumerate((x, y) for y in range(104, 196, 15) for x in range(8 + (y % 2) * 9, 178, 34)):          # 胶原纤维
        a.line([(x, y), (x + 8, y - 2.5 + i % 3), (x + 17, y + 1.5), (x + 25, y - 1)], "#E6C3BF", 1, .8)
    for x, y, r in ((30, 128, -12), (92, 112, 10), (150, 134, -8), (184, 112, 14), (60, 160, 6), (122, 152, -14)):     # 成纤维细胞
        a.oval(x, y, 8, 1.9, "#DDB0B6", r); a.oval(x, y, 2.6, 1.3, "#9C6B86", r)
    a.path(smooth([(0, F + 2, "c"), (40, F - 1), (90, F + 3), (150, F - 1), (204, F + 1, "c"), (204, 232, "c"), (0, 232, "c")]), "#FAEBCB")
    for x, y, r in ((10, 220, 9), (29, 218, 10), (50, 221, 10), (71, 218, 10), (92, 222, 10), (113, 218, 10), (134, 221, 10), (155, 218, 10), (176, 221, 10), (195, 219, 9)):
        a.oval(x, y, r, r * .88, "#FDF5E0", 0, "#E8CE97", .9)
    art, vein = "#C4353B", "#3D57B8"
    a.line([(0, 201), (45, 206), (100, 203), (150, 208), (204, 204)], art, 2.4); a.line([(0, 208), (50, 202), (105, 208), (160, 203), (204, 209)], vein, 2.4)
    for pts, w in (([(34, 205), (35, 185), (31, 168), (36, 152)], 1.8), ([(35, 180), (43, 166)], 1.2), ([(80, 204), (79, 178), (72, 156), (76, 134)], 2.2), ([(79, 176), (90, 160), (96, 145)], 1.6), ([(74, 160), (62, 148)], 1.2), ([(90, 160), (101, 157)], 1),
                   ([(134, 206), (142, 184), (152, 166), (148, 146)], 2.2), ([(142, 184), (162, 174), (180, 160)], 1.7), ([(152, 166), (163, 150)], 1.2), ([(162, 174), (178, 177)], 1)):
        a.line(pts, art, w)
    for pts, w in (([(56, 203), (52, 190), (58, 178)], 1.7), ([(52, 190), (45, 184)], 1.1), ([(106, 208), (114, 192), (110, 176)], 1.7), ([(114, 192), (123, 184)], 1.1), ([(178, 206), (188, 190), (186, 172)], 1.9), ([(188, 190), (197, 182)], 1.1)):
        a.line(pts, vein, w)
    wave = [(x, 88 + (6 if k % 2 else -4) + (k % 3 - 1) * 1.2) for k, x in enumerate(np.linspace(204, 0, 17))]
    for x, d, tilt, tip in follicles: _follicle(a, x, 88, d, tilt)
    a.path(smooth([(0, T, "c"), (204, T, "c"), *[(x, y, "c") if x in (0, 204) else (x, y) for x, y in wave]]), "#E6A9A9")
    a.line(wave, "#C77A7E", 2.6)
    for k, (x, y) in enumerate(wave[1:-1]):                                                                          # 基底层和棘层细胞核
        a.oval(x, y - 5, 1.7, 2.3, "#A8596C"); a.oval(x + 6, y - 12 - k % 2 * 2, 1.9, 1.5, "#B9707E"); a.oval(x - 3, 71 - k % 3, 2.1, 1.2, "#C58891")
    a.path(f"M0,{T} L204,{T} L204,62 L0,62 Z", "#D98F90")
    for y in (55.5, 59): a.line([(0, y), (68, y + .8), (136, y - .6), (204, y + .3)], "#EFC4C2", .9)
    a.path(f"M0,{T} L15,36 L189,36 L204,{T} L204,232 L0,232 Z", "none", "#C99A98", .9)
    for x, tip in back: _hair(a, (x, 46), tip, -(tip[0] - x) * .28, 4.6); a.oval(x, 46.5, 3.4, 1.3, "#C77A7E")
    for x, d, tilt, tip in follicles:
        if tip: _hair(a, (x + tilt, 88 + d - 3), tip, -(tip[0] - x) * .28)
    a.save(name)


def skin_bare(): skin("skin_bare")


def skin_follicle(): skin("skin_follicle", [(32, 24, 0, None), (63, 36, 0, None), (93, 24, 0, None), (116, 38, -1, None), (141, 20, 0, None), (164, 34, 0, None)])


def skin_hair():
    skin("skin_hair", [(34, 32, -3, (48, 30)), (64, 50, -2, (84, 32)), (96, 34, -2, (110, 32)), (118, 56, -6, (142, 44)), (146, 30, -3, (164, 24)), (170, 48, -6, (184, 46))],
         [(34, (46, 6)), (62, (77, 3)), (90, (102, 5)), (116, (131, 4)), (144, (158, 3)), (168, (186, 5))])


def scaffold_patch():
    """载细胞的网格水凝胶贴片：外圈水凝胶，内部致密细胞团，顶面规则孔"""
    a = Art(200, 96); rng = np.random.default_rng(4)
    t = np.linspace(0, 2 * np.pi, 40, endpoint=False)
    ring = lambda rx, ry, dy, j: [(100 + (rx + rng.normal(0, j)) * np.cos(q), 40 + dy * (np.sin(q) > -.05) + (ry + rng.normal(0, j * .6)) * np.sin(q)) for q in t]
    a.blob(ring(97, 35, 20, 1.6), "#DDEBF6", "#A9C9E2", 1.4, .95)
    a.blob(ring(88, 29, 17, 1.1), "#CDB768", "#A08C40", 1.3)
    for y in range(50, 84, 7):                                                                                       # 侧壁细胞团
        half = 86 * np.sqrt(max(0, 1 - ((y - 57) / 30) ** 2)) if y > 57 else 86
        for x in np.arange(100 - half + 7, 100 + half - 5, 8.6): a.oval(x + rng.normal(0, 1), y + rng.normal(0, 1), 5.4, 4.6, rng.choice(["#E2CF86", "#D9C474", "#EBDB9C"]), 0, "#B29E50", .6)
    a.oval(100, 37, 86, 28, "#EBDC9F", 0, "#B7A354", 1.1)
    for i in range(-5, 6):
        for j in range(-3, 4):
            x, y = 100 + 15.5 * i + 5 * j, 37 + 7.6 * j
            if ((x - 100) / 78) ** 2 + ((y - 37) / 23.5) ** 2 < 1: a.oval(x, y, 4.9, 2.5, "#C2AA55", 0, "#A38D40", .6); a.oval(x, y + .8, 3.6, 1.5, "#A8923F")
    for _ in range(90):
        q, r = rng.uniform(0, 2 * np.pi), np.sqrt(rng.uniform(0, 1)); a.oval(100 + 83 * r * np.cos(q), 37 + 26 * r * np.sin(q), 1.2, .9, "#F8EFC8", opacity=.8)
    a.save("scaffold_patch")


def cell_germ():
    """分化中的细胞团：四角外突，角上各有一个深色细胞"""
    a = Art(60, 60); rng = np.random.default_rng(2)
    a.blob([(30, 4), (38, 14), (47, 14), (56, 30), (47, 38), (46, 47), (30, 56), (21, 46), (13, 46), (4, 30), (14, 21), (14, 13)], "#EBD98E", "#B49B45", 1.6)
    for _ in range(34):
        q, r = rng.uniform(0, 2 * np.pi), 17 * np.sqrt(rng.uniform(0, 1)); a.oval(30 + r * np.cos(q), 30 + r * np.sin(q), 3.1, 2.7, rng.choice(["#F4E8B4", "#DEC873", "#E9D78C"]), 0, "#C2AB57", .6)
    for x, y in ((30, 6.5), (53.5, 30), (30, 53.5), (6.5, 30)): a.oval(x, y, 3.3, 3.3, "#1D1712")
    a.save("cell_germ")


if __name__ == "__main__":
    for f in (mouse_supine, mouse_side, mouse_anatomy, tube_blood, syringe, skin_bare, skin_follicle, skin_hair, scaffold_patch, cell_germ):
        f()
    print("生成：", ", ".join(sorted(p.name for p in OUT.glob("*.svg"))))
