#!/usr/bin/env python3
"""按页面生成「霞鹜 975 圆体」极小子集（每个页面只下载本页用到的字）。

原字体 400/700 两个整包合计约 536 KB；站内文章每页实际只用到 200~700 个字形，
逐页子集后可减少约一半到九成的字体流量，同时保留完整圆体字形（不再有缺字）。

产物（均需提交，供无 Python 的构建环境直接使用）：
  public/fonts/subsets/lxgw-<hash>-{400,700}.woff2   逐页字形子集
  src/styles/round-font-subsets.css                  每个 hash 的 @font-face
  src/data/font-subsets.json                         pathname -> family / 文件路径
完整整包字体仍由 src/styles/round-font.css 提供，作为极少数字符缺失时的回退。

用法（需要 fonttools + brotli，并在已执行过一次构建后运行）：
  pnpm build                       # 先生成 dist HTML
  pip install fonttools brotli
  python3 scripts/build-font-subsets.py
  pnpm build                       # 再带着逐页子集重新构建
"""
from __future__ import annotations

import hashlib
import html
import json
import re
import sys
from pathlib import Path

try:
    from fontTools.subset import Options, Subsetter
    from fontTools.ttLib import TTFont
except ImportError:  # pragma: no cover
    sys.exit("需要 fonttools 与 brotli：pip install fonttools brotli")

ROOT = Path(__file__).resolve().parent.parent
FONT_DIR = ROOT / "src" / "assets" / "fonts"
OUT_DIR = ROOT / "public" / "fonts" / "subsets"
CSS_OUT = ROOT / "src" / "styles" / "round-font-subsets.css"
MANIFEST_OUT = ROOT / "src" / "data" / "font-subsets.json"
WEIGHTS = (400, 700)

SCRIPT_STYLE_RE = re.compile(r"<(script|style)\b[^>]*>.*?</\1>", re.S | re.I)
TAG_RE = re.compile(r"<[^>]+>")
ATTR_RE = re.compile(r'(?:placeholder|aria-label|alt|title|value)="([^"]*)"')

# 运行时由 JS/筛选脚本注入、初始 HTML 之外的界面文案（搜索状态、复制提示、动效控制等）。
UI_COMMON_STRINGS = [
    "正在搜索…", "找到 篇相关文章", "未找到相关内容，试试更短的关键词", "搜索暂时不可用，请稍后重试",
    "全文搜索索引仅在生产构建时生成（使用 pnpm build）。", "按专题浏览全部文章",
    "无法播放动画", "无法播放", "暂停动画", "播放动画", "暂停", "播放",
    "已复制代码", "复制失败", "代码已复制到剪贴板", "复制失败，请手动选择代码", "复制代码",
    "标签：", "分类：", "未分类", "共 篇", "清除筛选", "没有找到符合条件的笔记。", "查看全部笔记", "、", "·", "…",
    "在读", "文章目录", "关闭目录", "文章章节", "目录", "左右滑动", "动态演示",
    "搜索", "站内搜索", "搜索结果", "搜索文章", "重置为默认",
    "RSS", "Sitemap", "访客数", "访问量", "阅读", "字", "分钟", "篇文章", "喜欢", "评论",
]


def dynamic_ui_chars() -> set[int]:
    chars: set[int] = set()
    for value in UI_COMMON_STRINGS:
        chars.update(ord(ch) for ch in value)
    # i18n 中文文案（词数、阅读时长、计数单位等）
    zh = ROOT / "src" / "i18n" / "languages" / "zh_CN.ts"
    if zh.exists():
        text = zh.read_text(encoding="utf-8", errors="ignore")
        for match in re.finditer(r'\[Key\.\w+\]:\s*"([^"]*)"', text):
            chars.update(ord(ch) for ch in match.group(1))
    return chars


def read_cmap(path: Path) -> set[int]:
    font = TTFont(str(path))
    try:
        cmap: set[int] = set()
        for table in font["cmap"].tables:
            cmap.update(table.cmap.keys())
        return cmap
    finally:
        font.close()


def route_for(html_file: Path) -> str:
    rel = html_file.relative_to(ROOT / "dist").as_posix()
    if rel == "index.html":
        return "/"
    if rel.endswith("/index.html"):
        return "/" + rel[: -len("index.html")]
    return "/" + rel


def page_chars(html_file: Path) -> set[int]:
    raw = html_file.read_text(encoding="utf-8", errors="ignore")
    if "<html" not in raw.lower():
        return set()
    visible = SCRIPT_STYLE_RE.sub(" ", raw)
    attrs = " ".join(ATTR_RE.findall(visible))
    visible = TAG_RE.sub(" ", visible)
    visible = html.unescape(visible + " " + attrs)
    return {ord(ch) for ch in visible if ord(ch) > 0x20}


def make_subset(src: Path, unicodes: list[int], out: Path) -> None:
    font = TTFont(str(src))
    try:
        options = Options()
        options.flavor = "woff2"
        options.layout_features = ["*"]
        options.name_IDs = ["*"]
        options.notdef_outline = True
        subsetter = Subsetter(options=options)
        subsetter.populate(unicodes=unicodes)
        subsetter.subset(font)
        font.flavor = "woff2"
        font.save(str(out))
    finally:
        font.close()


def main() -> None:
    dist = ROOT / "dist"
    if not dist.exists():
        sys.exit("缺少 dist/，请先执行 pnpm build")

    src_400 = FONT_DIR / "lxgw-975-yuan-400.woff2"
    src_700 = FONT_DIR / "lxgw-975-yuan-700.woff2"
    cmap = read_cmap(src_400) & read_cmap(src_700)
    ascii_cps = {cp for cp in cmap if 0x20 <= cp <= 0x7E}
    common = (ascii_cps | (dynamic_ui_chars() & cmap))

    # hash -> (sorted codepoints, route list)
    groups: dict[str, list[int]] = {}
    route_map: dict[str, str] = {}
    routes_by_hash: dict[str, list[str]] = {}
    for html_file in sorted(dist.rglob("*.html")):
        chars = page_chars(html_file)
        if not chars:
            continue
        route = route_for(html_file)
        cps = sorted((chars & cmap) | common)
        digest = hashlib.sha1(";".join(map(str, cps)).encode()).hexdigest()[:8]
        groups[digest] = cps
        route_map[route] = digest
        routes_by_hash.setdefault(digest, []).append(route)

    if not groups:
        sys.exit("没有从 dist 中解析到任何页面")

    OUT_DIR.mkdir(parents=True, exist_ok=True)
    for old in OUT_DIR.glob("*.woff2"):
        old.unlink()
    # 删除不再需要的旧子集文件不会影响构建：CSS 每次全量重写。

    css_lines = [
        "/* 霞鹜 975 圆体（LXGW 975 Yuan, OFL-1.1）逐页字形子集 —— 由 scripts/build-font-subsets.py 生成，请勿手改。",
        "   每个页面通过 --font-lxgw 指向自己的子集 family；未覆盖字符会回退到 round-font.css 的完整字族或系统圆体。 */",
    ]
    manifest: dict[str, dict[str, str]] = {}
    total_bytes = 0
    for digest, cps in sorted(groups.items()):
        family = f"LXGW 975 Yuan SC P{digest}"
        files: dict[int, str] = {}
        for weight in WEIGHTS:
            src = src_400 if weight == 400 else src_700
            tmp = OUT_DIR / f"_tmp-{digest}-{weight}.woff2"
            make_subset(src, cps, tmp)
            data = tmp.read_bytes()
            file_name = f"lxgw-{digest}-{weight}.woff2"
            tmp.rename(OUT_DIR / file_name)
            total_bytes += len(data)
            files[weight] = f"/fonts/subsets/{file_name}"
            css_lines.append(
                "@font-face {\n"
                f'\tfont-family: "{family}";\n'
                f"\tfont-weight: {weight};\n"
                "\tfont-style: normal;\n"
                "\tfont-display: swap;\n"
                f'\tsrc: url("{files[weight]}") format("woff2");\n'
                "}"
            )
        for route in sorted(routes_by_hash[digest]):
            manifest[route] = {
                "family": family,
                "file400": files[400],
                "file700": files[700],
            }

    CSS_OUT.write_text("\n\n".join(css_lines) + "\n", encoding="utf-8")
    MANIFEST_OUT.parent.mkdir(parents=True, exist_ok=True)
    MANIFEST_OUT.write_text(
        json.dumps(manifest, ensure_ascii=False, indent=1, sort_keys=True) + "\n",
        encoding="utf-8",
    )
    print(
        f"routes={len(route_map)} unique_sets={len(groups)} files={len(groups) * len(WEIGHTS)} "
        f"avg={(total_bytes / max(1, len(groups) * len(WEIGHTS))) / 1024:.1f} KB "
        f"total={total_bytes / 1024:.1f} KB"
    )


if __name__ == "__main__":
    main()
