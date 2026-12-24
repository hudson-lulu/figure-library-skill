#!/usr/bin/env python3
"""每日收图工具。只用公开接口：Europe PMC 检索，PMC 开放数据（AWS）下载。

用法：
  daily.py find [--days 30] [--limit 20] [--topic "..."]   列出候选论文（已去重）
  daily.py fetch PMC123 作者年份   下载一篇，生成条目文件夹（未写卡片）
  daily.py add 卡片.json                        写卡片并更新索引（同编号会覆盖）
  daily.py check                               检查条目、卡片、索引是否对得上
  daily.py clean 作者年份 …                      这几篇全部用完后，删掉论文 PDF、复刻成品和对比图
"""
import argparse, csv, io, json, re, sys, time, urllib.parse, urllib.request
import xml.etree.ElementTree as ET
from datetime import date, timedelta
from pathlib import Path

from PIL import Image

LIB = Path(__file__).resolve().parent.parent
S3 = "https://pmc-oa-opendata.s3.amazonaws.com/"
EPMC = "https://www.ebi.ac.uk/europepmc/webservices/rest/search"
MAX_BYTES = 120_000_000

FAMILY = {
    "Nature": {
        "issn": ["0028-0836", "1476-4687"],
        "names": ["Nature medicine", "Nature immunology", "Nature genetics", "Nature biotechnology",
                  "Nature methods", "Nature cell biology", "Nature neuroscience", "Nature cancer",
                  "Nature aging", "Nature metabolism", "Nature microbiology", "Nature cardiovascular research",
                  "Nature biomedical engineering", "Nature structural & molecular biology",
                  "Nature chemical biology", "Nature communications"]},
    "Science": {
        "issn": ["0036-8075", "1095-9203"],
        "names": ["Science advances", "Science immunology", "Science translational medicine", "Science signaling"]},
    "Cell": {
        "issn": ["0092-8674", "1097-4172"],
        "names": ["Cancer cell", "Immunity", "Cell stem cell", "Molecular cell", "Developmental cell",
                  "Cell metabolism", "Cell systems", "Cell host & microbe", "Neuron", "Current biology",
                  "Cell genomics", "Cell reports. Medicine", "Cell reports methods", "Cell reports"]},
}
TOPIC = ('(TITLE_ABS:"single-cell" OR TITLE_ABS:"single-nucleus" OR TITLE_ABS:"spatial transcriptomics" '
         'OR TITLE_ABS:"spatial proteomics" OR TITLE_ABS:"cell atlas" OR TITLE_ABS:"radiotherapy" '
         'OR TITLE_ABS:"ionizing radiation" OR TITLE_ABS:"radiation-induced" OR TITLE_ABS:"wound healing" '
         'OR TITLE_ABS:"dermal" OR TITLE_ABS:"fibrosis" OR TITLE_ABS:"fibroblasts")')
# Cell 系进入开放数据库通常晚一两个月，检索范围放宽
EXTRA_DAYS = {"Cell": 60}


def get(url, tries=3, limit=MAX_BYTES):
    for i in range(tries):
        try:
            req = urllib.request.Request(url, headers={"User-Agent": "figure-library/1.1"})
            with urllib.request.urlopen(req, timeout=90) as r:
                data = r.read(limit + 1)
            if len(data) > limit:
                raise ValueError("文件过大")
            return data
        except (OSError, ValueError) as e:
            if i == tries - 1:
                raise
            time.sleep(3 * (i + 1))


def known_dois():
    out = set()
    for card in (LIB / "entries").glob("*/card.md"):
        out.update(d.rstrip(".;；，)").lower() for d in re.findall(r"10\.\d{4,9}/[^\s；，）]+", card.read_text("utf-8")))
    for meta in (LIB / "entries").glob("*/source.json"):
        out.add(json.loads(meta.read_text("utf-8")).get("doi", "").lower())
    return out


def find(a):
    end, seen = date.today(), known_dois()
    for fam, j in FAMILY.items():
        start = end - timedelta(days=a.days + EXTRA_DAYS.get(fam, 0))
        src = " OR ".join([f'ISSN:"{i}"' for i in j["issn"]] + [f'JOURNAL:"{n}"' for n in j["names"]])
        q = (f"({src}) AND {a.topic or TOPIC} AND OPEN_ACCESS:y AND HAS_FT:y AND SRC:MED "
             f"AND FIRST_PDATE:[{start} TO {end}]")
        cursor, shown, total = "*", 0, 0
        lines = []
        while shown < a.limit:
            res = json.loads(get(EPMC + "?" + urllib.parse.urlencode(
                {"query": q, "format": "json", "pageSize": 100, "resultType": "core",
                 "sort": "FIRST_PDATE_D desc", "cursorMark": cursor})))
            total, batch = res["hitCount"], res["resultList"]["result"]
            for r in batch:
                types = " ".join(r.get("pubTypeList", {}).get("pubType", [])).lower()
                title = re.sub(r"&lt;.*?&gt;|<.*?>", "", r["title"])
                if (not r.get("pmcid") or r.get("doi", "").lower() in seen or shown >= a.limit
                        or re.match(r"(addendum|correction|erratum|retraction|author correction)", title, re.I)
                        or any(w in types for w in ("review", "comment", "editorial", "correction", "erratum", "retract", "news"))):
                    continue
                shown += 1
                lines.append(" | ".join([r["pmcid"], r["firstPublicationDate"], r["journalInfo"]["journal"]["isoabbreviation"],
                                         r.get("license") or "许可未注明", (r.get("authorString") or "").split(" ")[0], title]))
            nxt = res.get("nextCursorMark")
            if len(batch) < 100 or not nxt or nxt == cursor:
                break
            cursor = nxt
        print(f"\n## {fam} 系（{start} 起共 {total} 篇，列出未收录的 {shown} 篇）")
        print("\n".join(lines))


def text(el):
    return re.sub(r"\s+", " ", "".join(el.itertext())).strip() if el is not None else ""


def fetch(a):
    if not re.fullmatch(r"PMC\d+", a.pmcid) or not re.fullmatch(r"[a-z]+\d{4}[a-z]?", a.key):
        sys.exit("编号应为 PMC+数字；作者年份应形如 zhang2026")
    ns = {"s": "http://s3.amazonaws.com/doc/2006-03-01/"}
    root = ET.fromstring(get(f"{S3}?list-type=2&prefix={a.pmcid}.&max-keys=1000"))
    keys = [k.text for k in root.findall(".//s:Key", ns)]
    if not keys:
        sys.exit("PMC 开放数据里没有这篇，换一篇")
    ver = max({k.split("/")[0] for k in keys}, key=lambda v: int(v.split(".")[1]))
    files = {k.split("/", 1)[1]: k for k in keys if k.startswith(ver + "/")}
    url = lambda name: S3 + urllib.parse.quote(files[name])

    art = ET.fromstring(get(url(f"{ver}.xml")))
    for el in art.iter():
        el.tag = el.tag.split("}")[-1]
    doi = next((e.text for e in art.iter("article-id") if e.get("pub-id-type") == "doi"), "")
    if doi.lower() in known_dois():
        sys.exit("这篇已经在库里")
    href = "{http://www.w3.org/1999/xlink}href"
    lic = next((e.get(href) or text(e)[:120] for e in art.iter("license")), "未找到")
    if lic == "未找到" or not lic.startswith("http"):
        lic = next((e.text.strip() for e in art.iter("license_ref") if e.text), lic)
    m = re.search(r"https?://creativecommons\.org/[^\s]*?/\d\.\d/?", lic)
    lic = m.group(0) if m else lic
    links = sorted({e.get(href) for e in art.iter("ext-link")
                    if re.search(r"github\.com|gitlab\.com|zenodo|codeocean|figshare", e.get(href) or "")})
    avail = [text(s) for s in list(art.iter("sec")) + list(art.iter("notes")) + list(art.iter("p"))
             if re.search(r"(code|data).{0,25}availab", text(s)[:80], re.I)]
    meta = {"title": text(next(art.iter("article-title"), None)), "journal": text(next(art.iter("journal-title"), None)),
            "doi": doi, "pmcid": a.pmcid, "license": lic, "repo_links_in_paper": links,
            "availability": max(avail, key=len, default="未找到")[:2500], "downloaded": str(date.today())}

    inbox = LIB / "inbox"
    if f"{ver}.pdf" in files:
        (inbox / f"{a.key}_{a.pmcid}.pdf").write_bytes(get(url(f"{ver}.pdf")))
    n = 0
    for fig in art.iter("fig"):
        label = text(fig.find("label")).rstrip(".")
        m = re.match(r"(?:Fig(?:ure)?\.?)\s*(\d+)\b", label, re.I)
        g = next(fig.iter("graphic"), None)
        if not m or g is None:
            continue
        stem = Path(g.get(href)).stem
        cand = [f for f in files if Path(f).stem == stem and f.lower().endswith((".webp", ".jpg", ".jpeg", ".png", ".tif", ".tiff"))]
        if not cand:
            print(f"缺图：{label} {stem}")
            continue
        cand.sort(key=lambda f: [".tif", ".tiff", ".png", ".webp", ".jpg", ".jpeg"].index(Path(f).suffix.lower()))
        d = LIB / "entries" / f"{a.key}-f{m.group(1)}"
        if d.exists():
            print(f"已存在，跳过：{d.name}")
            continue
        im = Image.open(io.BytesIO(get(url(cand[0])))).convert("RGB")
        d.mkdir()
        im.save(d / "figure.png")
        t = im.copy()
        t.thumbnail((600, 600))
        t.save(d / "thumb.png")
        (d / "source.json").write_text(json.dumps(
            {**meta, "figure": label, "size": im.size, "caption": text(fig.find("caption"))},
            ensure_ascii=False, indent=1), "utf-8")
        n += 1
        print(f"{d.name}\t{im.size[0]}x{im.size[1]}")
    print(f"{meta['journal']}｜{meta['title']}｜{doi}｜{lic}｜主图 {n} 张｜代码/数据链接 {links or '无'}")


FIELDS = [("图类型", "图类型"), ("用途", "用途"), ("数据结构", "数据结构"), ("逻辑", "绘图逻辑"), ("模块", "可用模块"), ("版面", "版面（位置和比例）"), ("设计", "设计手法"),
          ("配色", "配色"), ("字体线宽", "字体线宽"), ("难点", "复现难点")]


def add(a):
    """JSON: {"论文": {"作者年份": {"代码": "...", "有无代码": "有（链接）/无", "语言": "..."}}, "卡片": {"编号": {一句话, 图类型, ...}}}"""
    data = json.loads(Path(a.json).read_text("utf-8"))
    path = LIB / "INDEX.csv"
    with open(path, encoding="utf-8-sig", newline="") as f:
        r = csv.DictReader(f); head = r.fieldnames; rows = {x["id"]: x for x in r}
    for id_, c in data["卡片"].items():
        d = LIB / "entries" / id_
        src = json.loads((d / "source.json").read_text("utf-8"))
        miss = [k for k in ["一句话", "标签", *[f[0] for f in FIELDS]] if not c.get(k)]
        if miss:
            sys.exit(f"{id_} 缺少：{miss}")
        paper = data["论文"][id_.rsplit("-f", 1)[0]]
        status = c.get("复现状态", "未试")
        body = [f"# {id_}：{c['一句话']}",
                f"- 出处：{src['journal']} {src.get('year', id_.rsplit('-f', 1)[0][-4:])}，{src['figure']}；{src['title']}；DOI {src['doi']}；论文许可 {src['license']}"]
        body += [f"- {name}：{c[k]}" for k, name in FIELDS]
        body += [f"- 代码：{paper['代码']}", f"- 复现状态：{status}"]
        if c.get("复刻"):
            body.append(f"- 复刻：{c['复刻']}")
        (d / "card.md").write_text("\n".join(body) + "\n", "utf-8")
        rows[id_] = dict(zip(head, [id_, c["一句话"], c["图类型"], c["用途"], c["数据结构"], c["配色"], c["标签"],
                                    paper["语言"], paper["有无代码"], status]))
    tmp = path.with_suffix(".tmp")
    with open(tmp, "w", encoding="utf-8", newline="") as f:
        w = csv.DictWriter(f, head, quoting=csv.QUOTE_ALL); w.writeheader(); w.writerows(rows.values())
    tmp.replace(path)
    print(f"写入 {len(data['卡片'])} 张，索引共 {len(rows)} 条")


def check(a):
    dirs = {d.name for d in (LIB / "entries").iterdir() if d.is_dir()}
    with open(LIB / "INDEX.csv", encoding="utf-8-sig", newline="") as f:
        rows = list(csv.DictReader(f))
    ids = [r["id"] for r in rows]
    bad = [("无卡片", d) for d in sorted(dirs) if not (LIB / "entries" / d / "card.md").exists()]
    bad += [("缺图片", d) for d in sorted(dirs) for p in ("figure.png", "thumb.png") if not (LIB / "entries" / d / p).exists()]
    bad += [("未进索引", d) for d in sorted(dirs - set(ids))]
    bad += [("索引多余", i) for i in ids if i not in dirs]
    bad += [("索引重复", i) for i in sorted({i for i in ids if ids.count(i) > 1})]
    bad += [("索引列数不对", r["id"]) for r in rows if None in r or None in r.values()]
    print(f"条目 {len(dirs)}，索引 {len(ids)}，问题 {len(bad)}")
    for b in bad:
        print(*b)
    sys.exit(bool(bad))


def clean(a):
    """只删能重新得到的文件：本工具下载的 PDF、有 replica.py 的复刻成品和对比图、每日文件夹里的中间件。
    原图、缩略图、卡片、出处、复刻代码都保留；用户自己放进 inbox 的文件不碰。"""
    gone, size = [], 0
    for key in a.key:
        if not re.fullmatch(r"[a-z]+\d{4}[a-z]?", key):
            sys.exit(f"编号不对：{key}")
        es = [d for d in (LIB / "entries").glob(f"{key}-f*") if d.is_dir()]
        if not es or any(not (d / f).exists() for d in es for f in ("figure.png", "thumb.png", "card.md", "source.json")):
            sys.exit(f"{key} 还没有完整入库，什么都没删")
    for key in a.key:
        gone += [p for p in (LIB / "inbox").glob(f"{key}_PMC*.pdf") if re.fullmatch(rf"{key}_PMC\d+\.pdf", p.name)]
        for d in (LIB / "entries").glob(f"{key}-f*"):
            if (d / "code" / "replica.py").exists():
                gone += [d / f for f in ("replica.png", "replica.pdf", "compare.png") if (d / f).exists()]
    days = sorted(d for d in (LIB / "每日").glob("*") if re.fullmatch(r"\d{4}-\d\d-\d\d", d.name))
    for d in days:                                   # 只留最近一天的拼图，供汇报时查看
        for p in d.iterdir():
            if not p.is_file() or d == days[-1] and p.name == "复刻5张.png":
                continue
            if p.name == "cards.json":
                ids = json.loads(p.read_text("utf-8"))["卡片"]
                if any(not (LIB / "entries" / i / "card.md").exists() for i in ids):
                    print(f"{d.name} 的 cards.json 还有没入库的卡片，保留")
                    continue
            if p.suffix in (".png", ".json", ".jpg") or p.name == ".DS_Store":
                gone.append(p)
    for p in gone:
        size += p.stat().st_size
        p.unlink()
        print("已删", p.relative_to(LIB))
    for d in days[:-1]:
        if not any(d.iterdir()):
            d.rmdir()
    print(f"共删 {len(gone)} 个文件，腾出 {size / 1e6:.0f} MB")


p = argparse.ArgumentParser()
s = p.add_subparsers(required=True)
f = s.add_parser("find"); f.add_argument("--days", type=int, default=30); f.add_argument("--topic")
f.add_argument("--limit", type=int, default=20, help="每个系最多列几篇"); f.set_defaults(fn=find)
f = s.add_parser("fetch"); f.add_argument("pmcid"); f.add_argument("key"); f.set_defaults(fn=fetch)
f = s.add_parser("add"); f.add_argument("json"); f.set_defaults(fn=add)
f = s.add_parser("check"); f.set_defaults(fn=check)
f = s.add_parser("clean"); f.add_argument("key", nargs="+"); f.set_defaults(fn=clean)
a = p.parse_args()
a.fn(a)
