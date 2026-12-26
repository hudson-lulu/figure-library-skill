# figure-library：本地科研图库

读文献时收藏了很多好看的图，真要画的时候却想不起来，也不知道怎么画。

这是一个给 Claude 用的技能。它把你读过的论文图整理成一个存在自己电脑上的图库；想画图时，先从库里挑几种样式给你选，你确认了再用你的数据画。

*A Claude skill that turns figures from papers you read into a local, searchable library, then helps you pick a style and redraw it with your own data. Instructions are in Chinese.*

## 怎么用

1. **收图**：把论文 PDF 或图片放进图库的 `inbox/`，对 Claude 说「收图」。它会裁出每张图，逐张看完，写成一张卡片。
2. **选图**：说「画一个细胞通讯图」。它会挑出 4–6 种样式，注明出处和有没有代码。
3. **画图**：选一个，给出数据。先弄清这张图要回答什么问题，再用论文原代码、公共代码或已有模块，缺的部分才新写。

4. **每日收图**（可选）：说「每日收图」。它会从 Nature、Science、Cell 及子刊里找 5 篇开放获取论文，把全部主图入库，再用随机数据复刻 5 张。示意图、流程图和整页版式也收。想每天自动跑，可以让 Claude 设成定时任务。

看图的功夫都花在入库时。选图时只查文字索引，不重新看图，所以比较省 token。

## 安装

**Claude Code**

```
/plugin marketplace add hudson-lulu/figure-library-skill
/plugin install figure-library@figure-library-skill
```

**手动安装**：把 `skills/figure-library` 文件夹复制到 `~/.claude/skills/`。

第一次使用时，它会创建图库文件夹 `figure-library/`：

```
figure-library/
├── inbox/          待整理的 PDF 和图
├── entries/<id>/   每张图一个文件夹：原图、缩略图、卡片、代码
├── INDEX.csv       总索引
└── taste.md        你的选图偏好
```

设计手法速查见 [design-patterns.md](skills/figure-library/references/design-patterns.md)，里面的编号对应作者自己图库里的条目。每日收图和复刻需要 Python（matplotlib、numpy、pillow）。

通用画法在 [parts.py](skills/figure-library/scripts/parts.py)：每个模块都写明回答什么问题、要什么数据、为什么这样编码、什么时候别用。运行 `parts.py list` 查看，`parts.py demo 目录` 试画。

常见图型（生存曲线、柱图、生长曲线、点图、圆环热图）在 [charts.py](skills/figure-library/scripts/charts.py)：规则固定，画法用样式改，说明见 [charts.md](skills/figure-library/references/charts.md)。

自绘矢量插画（小鼠、采血管、注射器）在 [art/](skills/figure-library/scripts/art)，可直接拖进 PowerPoint，随仓库按 MIT 许可使用。

![小鼠剖视](skills/figure-library/scripts/art/mouse_anatomy.svg)

卡片写成什么样，见 [examples/card.md](examples/card.md)。

## 使用前请知道

- 仓库里**不含任何论文图或 PDF**，图库要用你自己读的文献来建。
- 论文图通常有版权。自己参考没问题，公开发布前请查清每篇论文的许可。
- 卡片里的配色、字体是 AI 目测的近似值。
- 目前实测过的是收图和选图（35 篇论文，217 张图），以及用随机数据复刻 15 张。用真实数据完整复现论文图还没有充分测试，欢迎反馈。

## 许可

[MIT](LICENSE)
