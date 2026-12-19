"""从提交目录的 Markdown 生成离线 HTML、A4 PDF 和核验记录。"""
import argparse
import base64
import hashlib
import json
import os
import re
from pathlib import Path

import mistune
import pymupdf
from bs4 import BeautifulSoup
from latex2mathml.converter import convert
from playwright.sync_api import sync_playwright

HERE = Path(__file__).resolve().parent


def render(source):
    equations = []

    def math_token(match):
        mode = "block" if match[1] else "inline"
        tex = (match[1] or match[2]).strip()
        # latex2mathml 将 aligned 的 & 输出为普通字符，改用两列数组。
        tex = tex.replace(r"\begin{aligned}", r"\begin{array}{rl}").replace(
            r"\end{aligned}", r"\end{array}")
        equations.append(convert(tex, display=mode))
        return f"FORMULA{len(equations)-1}END"

    marked = re.sub(r"\$\$(.+?)\$\$|\$([^$\n]+)\$", math_token, source, flags=re.S)
    md = mistune.create_markdown(plugins=["table"])
    soup = BeautifulSoup(md(marked), "html.parser")
    nav = soup.new_tag("nav", attrs={"aria-label": "章节导航"})
    for i, heading in enumerate(soup.select("h2"), 1):
        heading["id"] = f"chapter-{i}"
        link = soup.new_tag("a", href="#" + heading["id"])
        link.string = heading.get_text()
        nav.append(link)
    for i, img in enumerate(soup.select("img"), 1):
        svg = (HERE / img["src"]).read_bytes()
        img["src"] = "data:image/svg+xml;base64," + base64.b64encode(svg).decode()
        figure = img.parent
        figure.name = "figure"
        figure["id"] = f"fig-{i}"
        cap = figure.find_next_sibling()
        if not cap.get_text().startswith(f"图 {i}　"):
            raise ValueError(f"图 {i} 图注缺失或编号错误")
        cap.name = "figcaption"
        figure.append(cap.extract())
    for i, table in enumerate(soup.select("table"), 1):
        cap = table.find_previous_sibling()
        if not cap.get_text().startswith(f"表 {i}　"):
            raise ValueError(f"表 {i} 标题缺失或编号错误")
        cap.name = "caption"
        table.insert(0, cap.extract())
        table.wrap(soup.new_tag("div", attrs={"class": "group", "id": f"tab-{i}"}))
    for p in soup.select("p"):
        if re.fullmatch(r"FORMULA\d+END", p.get_text()):
            p["class"] = "equation"
    body = re.sub(r"FORMULA(\d+)END", lambda m: equations[int(m[1])], str(soup))
    if "$" in body or "FORMULA" in body:
        raise ValueError("未解析的数学公式")
    css = (HERE / "style.css").read_text(encoding="utf8")
    return f"""<!doctype html>
<html lang="zh-CN"><head><meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>{soup.h1.get_text()}</title><style>{css}</style></head>
<body>{nav}<article>{body}</article></body></html>"""


def print_report():
    with sync_playwright() as pw:
        browser = pw.chromium.launch()
        page = browser.new_page()
        page.goto((HERE / "report.html").as_uri())
        page.evaluate("""async () => {
            await document.fonts.ready;
            await Promise.all([...document.images].map(img => img.decode()));
        }""")
        stats = {k: page.locator(sel).count() for k, sel in
                 [("chapters", "h2"), ("figures", "figure"), ("tables", "table"),
                  ("display_math", "math[display=block]"), ("formulas", "math")]}
        if (stats["chapters"], stats["figures"], stats["tables"], stats["display_math"]) != (5, 3, 10, 0):
            raise ValueError(stats)
        for width in (390, 1280):
            page.set_viewport_size({"width": width, "height": 900})
            if page.evaluate("document.documentElement.scrollWidth > innerWidth"):
                raise ValueError(f"页面宽度溢出：{width}")
        page.emulate_media(media="print")
        overflow = page.evaluate("""() => [...document.querySelectorAll('article,.group,.equation')]
            .filter(x => x.scrollWidth > x.clientWidth + 1).map(x => x.id || x.tagName)""")
        if overflow:
            raise ValueError(("打印宽度溢出", overflow))
        footer = """<div style="display:flex;justify-content:space-between;width:100%;
          margin:0 16mm;color:#496577;font:10px Microsoft YaHei">
          <span>当代人工智能　 /　 实验二　 ·　 搜索算法</span>
          <span><span class="pageNumber"></span>　/　<span class="totalPages"></span></span></div>"""
        data = page.pdf(prefer_css_page_size=True, print_background=True, outline=True, tagged=True,
                        display_header_footer=True, header_template="<div></div>", footer_template=footer)
        browser.close()
    with pymupdf.open(stream=data, filetype="pdf") as doc:
        stats.update(pages=len(doc), bookmarks=len(doc.get_toc()))
        if len(doc) > 5:
            raise ValueError(f"报告超过五页，共 {len(doc)} 页")
        chapter_pages = [page for level, _, page in doc.get_toc() if level == 2]
        if chapter_pages != list(range(1, stats["chapters"] + 1)):
            raise ValueError("PDF 各章应依次从第 1 至 5 页开始")
        for p in doc:
            text = p.get_text().strip()
            if len(text) < 60 or "$" in text or "FORMULA" in text or "\ufffd" in text:
                raise ValueError((p.number + 1, text[:120]))
        doc.save(HERE / "report.pdf", garbage=4, deflate=True)
    return stats


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--export-root", type=Path, help="同步一份含相对图片路径的工作区副本")
    args = parser.parse_args()
    source = (HERE / "report.md").read_text(encoding="utf8")
    (HERE / "report.html").write_text(render(source), encoding="utf8")
    stats = print_report()
    inputs = ["report.md", "report.html", "report.pdf", "style.css", "build.py"]
    inputs.extend(sorted(p.relative_to(HERE).as_posix() for p in (HERE / "figures").glob("*.svg")))
    stats["sha256"] = {name: hashlib.sha256((HERE / name).read_bytes()).hexdigest() for name in inputs}
    (HERE / "build_check.json").write_text(json.dumps(stats, indent=2), encoding="utf8")
    if args.export_root:
        out = args.export_root.resolve()
        out.mkdir(parents=True, exist_ok=True)
        prefix = Path(os.path.relpath(HERE / "figures", out)).as_posix()
        (out / "report.md").write_text(source.replace("](figures/", f"]({prefix}/"), encoding="utf8")
        for ext in ("html", "pdf"):
            name = "report." + ext
            (out / name).write_bytes((HERE / name).read_bytes())
    print({k: v for k, v in stats.items() if k != "sha256"})


if __name__ == "__main__":
    main()
