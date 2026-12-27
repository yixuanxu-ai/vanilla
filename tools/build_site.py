#!/usr/bin/env python3
"""Build the website: https://yixuanxu-ai.github.io/vanilla/

    python tools/build_site.py [--index <checkout of the simple branch>] [--out _site]

The guide pages are the README's sections, the API pages are docs/*.md, the tutorials embed
examples/*.py: the site says what the repository says. With --index, the pip index (the
`simple` branch) is copied in under pyvanilla/, so `pip install --index-url <site>` keeps working,
and the releases page lists its files. Needs `markdown` and `pygments` (not vanilla itself).
"""

import argparse
import html
import json
import re
import shutil
import urllib.request
from pathlib import Path

import markdown
from pygments.formatters import HtmlFormatter

ROOT = Path(__file__).resolve().parent.parent
SITE = ROOT / "site"
REPO = "https://github.com/yixuanxu-ai/vanilla"
URL = "https://yixuanxu-ai.github.io/vanilla/"

# README section -> page
SECTIONS = {
    "Why vanilla": "why", "Install": "install", "Models": "models", "Data": "data", "Training": "training",
    "Quantization": "quantization", "Fine-tuning": "fine-tuning", "Benchmarking": "benchmarking", "Inference": "inference",
    "Saving, loading, ONNX": "files", "Errors that tell you the fix": "errors", "Full example: a pedestrian detector": "pedestrian-detector",
    "What is not here yet": "limitations",
}
TITLES = {"files": "Saving, loading and ONNX", "errors": "Errors", "pedestrian-detector": "A pedestrian detector", "why": "Why vanilla",
          "limitations": "What is not here yet", "reference": "API reference", "layers": "Layers", "quickstart": "Quickstart", "releases": "Releases", "basics": "Object detection, explained", "scoop": "Sharing blocks: scoop"}

TABS = [("Install", "install.html", "install"), ("Learn", "quickstart.html", "learn"), ("API", "reference.html", "api"), ("Resources", "releases.html", "resources")]
NAV = {
    "learn": [("Object detection, explained", "basics"), ("Quickstart", "quickstart"), ("Guide", [("Models", "models"), ("Data", "data"), ("Training", "training"), ("Quantization", "quantization"),
              ("Fine-tuning", "fine-tuning"), ("Benchmarking", "benchmarking"), ("Inference", "inference"), ("Saving, loading, ONNX", "files"), ("Errors", "errors"),
                                     ("Sharing blocks: scoop", "scoop")]),
              ("Tutorials", [("A pedestrian detector", "pedestrian-detector")]), ("About", [("Why vanilla", "why"), ("What is not here yet", "limitations")])],
    "install": [("Install", "install"), ("Releases", "releases")],
    "api": [("API reference", "reference"), ("Layers", "layers")],
    "resources": [("Releases", "releases"), ("Why vanilla", "why"), ("What is not here yet", "limitations")],
}
TAB_OF = {p: t for t, items in NAV.items() for it in items for p in ([it[1]] if isinstance(it[1], str) else [x[1] for x in it[1]])}
TAB_OF.update(install="install", releases="resources", why="learn", limitations="learn")


def slug(text):
    return re.sub(r"[^\w\- ]", "", text.lower()).strip().replace(" ", "-")


def readme_sections():
    text = (ROOT / "README.md").read_text(encoding="utf-8")
    parts = re.split(r"^## (.+)$", text, flags=re.M)
    out = {}
    for title, body in zip(parts[1::2], parts[2::2]):
        if title.strip() in SECTIONS:
            # one level down: the section is the page
            body = re.sub(r"^(#{3,6}) ", lambda m: m.group(1)[1:] + " ", body, flags=re.M)
            out[SECTIONS[title.strip()]] = (title.strip(), body)
    return out


def include(match):
    """{{include examples/x.py}}: a file of the repository as a code block."""
    path = match.group(1).strip()
    return f"```python\n{(ROOT / path).read_text(encoding='utf-8').rstrip()}\n```\n\n[{path} on GitHub]({REPO}/blob/main/{path})"


def sources():
    """{page: (title, markdown)}"""
    pages = {p: (TITLES.get(p, t), b) for p, (t, b) in readme_sections().items()}
    pages["pedestrian-detector"] = (TITLES["pedestrian-detector"], pages["pedestrian-detector"][1] + "\n## The whole file\n\n{{include examples/pedestrians.py}}\n")
    for f in ("reference", "layers"):
        text = (ROOT / "docs" / f"{f}.md").read_text(encoding="utf-8")
        pages[f] = (TITLES[f], re.sub(r"^# .+\n", "", text, count=1))
    for f in sorted((SITE / "pages").glob("*.md")):
        text = f.read_text(encoding="utf-8")
        title = re.match(r"# (.+)\n", text).group(1)
        pages[f.stem] = (title, text.split("\n", 1)[1])
    return pages


def rewrite_links(text, ids):
    """GitHub-relative links become site links."""
    text = re.sub(r"\{\{include ([^}]+)\}\}", include, text)
    text = re.sub(rf"\]\({re.escape(REPO)}/blob/main/docs/(\w+)\.md(#[\w-]+)?\)", lambda m: f"]({m.group(1)}.html{m.group(2) or ''})", text)
    text = re.sub(r"\]\((?:docs/)?(reference|layers)\.md(#[\w-]+)?\)", lambda m: f"]({m.group(1)}.html{m.group(2) or ''})", text)
    section_pages = {slug(t): p for t, p in SECTIONS.items()}

    def anchor(m):
        a = m.group(1)
        if a in section_pages:
            return f"]({section_pages[a]}.html)"
        if a in ids:
            return f"]({ids[a]}.html#{a})"
        return m.group(0)
    return re.sub(r"\]\(#([\w-]+)\)", anchor, text)


def render(text):
    md = markdown.Markdown(extensions=["tables", "fenced_code", "codehilite", "toc", "sane_lists", "attr_list"],
                           extension_configs={"codehilite": {"guess_lang": False, "css_class": "highlight"},
                                              "toc": {"permalink": "#", "permalink_class": "anchor", "toc_depth": "2-3"}})
    body = md.convert(text)
    return body, md.toc_tokens


def toc_html(tokens):
    if not tokens:
        return ""
    items = "".join(f'<li><a href="#{t["id"]}">{t["name"]}</a>{toc_html(t["children"])}</li>' for t in tokens)
    return f"<ul>{items}</ul>"


def nav_html(tab, page):
    rows = []
    for title, target in NAV[tab]:
        if isinstance(target, str):
            rows.append(f'<a class="item{" on" * (target == page)}" href="{target}.html">{title}</a>')
        else:
            rows.append(f'<div class="group">{title}</div>' + "".join(f'<a class="item sub{" on" * (p == page)}" href="{p}.html">{t}</a>' for t, p in target))
    return "\n".join(rows)


def order():
    seq = []
    for tab in ("learn", "api"):
        for _, target in NAV[tab]:
            for p in ([target] if isinstance(target, str) else [x[1] for x in target]):
                if p not in seq:
                    seq.append(p)
    return seq


def releases(index):
    """The releases page, from the files of the pip index."""
    files = sorted((Path(index) / "pyvanilla").glob("pyvanilla-*")) if index else []
    versions = {}
    for f in files:
        v = re.match(r"pyvanilla-([^-]+?)(?:-py3|\.tar\.gz)", f.name).group(1)
        versions.setdefault(v, []).append(f.name)
    try:
        with urllib.request.urlopen("https://pypi.org/pypi/pyvanilla/json", timeout=20) as r:
            on_pypi = set(json.load(r)["releases"])
    except OSError:
        on_pypi = set()
    def key(v):
        """0.1.0b1 < 0.1.0 < 0.2.0b1"""
        m = re.fullmatch(r"(\d+)\.(\d+)\.(\d+)(?:(a|b|rc)(\d+))?", v)
        if not m:
            return (0, 0, 0, -1, 0)
        stage = {"a": 0, "b": 1, "rc": 2, None: 3}[m.group(4)]
        return (int(m.group(1)), int(m.group(2)), int(m.group(3)), stage, int(m.group(5) or 0))
    out = ["Stable releases are on [PyPI](https://pypi.org/project/pyvanilla/); betas are on this site's own pip index, which also has the stable ones.\n",
           "The latest stable release:\n\n```bash\npip install pyvanilla\n```\n\nThe latest beta:\n\n"
           f"```bash\npip install --pre pyvanilla --index-url {URL}\n```\n"]
    for v in sorted(versions, key=key, reverse=True):
        beta = bool(re.search(r"(a|b|rc)\d+$", v))
        where = "on PyPI and this index" if v in on_pypi else "beta, on this index" if beta else "on this index"
        cmd = f"pip install pyvanilla=={v}" if v in on_pypi else f"pip install pyvanilla=={v} --index-url {URL}"
        out.append(f"## {v}\n\n{where[0].upper() + where[1:]}. `{cmd}`\n")
        out.append("".join(f"- [{n}](pyvanilla/{n})\n" for n in sorted(versions[v])) + "\n")
    if not versions:
        out.append("No index was given to the build.\n")
    return "\n".join(out)


def text_of(body):
    body = re.sub(r"<a class=\"anchor\"[^>]*>#</a>", "", body)
    body = re.sub(r"</?(p|li|h\d|pre|div|tr|td|th|br|ul|ol|table)\b[^>]*>", " ", body)      # blocks part words
    return re.sub(r"\s+", " ", html.unescape(re.sub(r"<[^>]+>", "", body))).strip()


def build(out, index):
    out = Path(out)
    if out.exists():
        shutil.rmtree(out)
    shutil.copytree(SITE / "assets", out / "assets")
    shutil.copy(ROOT / "assets" / "vanilla-banner.png", out / "assets" / "vanilla-banner.png")
    (out / "assets" / "code.css").write_text(HtmlFormatter(style="friendly").get_style_defs(".highlight").replace("background: #f0f0f0;", ""))
    if index:
        shutil.copytree(Path(index) / "pyvanilla", out / "pyvanilla")
    base = (SITE / "templates" / "base.html").read_text(encoding="utf-8")
    pages = sources()
    pages["releases"] = (TITLES["releases"], releases(index))
    from vanilla_version import version
    # where every heading lives, so that links to it can be rewritten
    ids = {}
    for p, (_, text) in pages.items():
        for h in re.findall(r"^#{2,4} (.+)$", text, re.M):
            ids.setdefault(slug(re.sub(r"`", "", h)), p)
    seq, search = order(), []

    def page(name, title, body, tab, left="", right="", extra=""):
        tabs = "".join(f'<a class="tab{" on" * (t == tab)}" href="{href}">{label}</a>' for label, href, t in TABS)
        doc = base
        for k, v in dict(title=html.escape(title), tabs=tabs, body=body, version=version, left=left, right=right, extra=extra,
                         layout="docs" if left else "wide", repo=REPO, url=URL, description=html.escape(DESCRIPTION)).items():
            doc = doc.replace("{{" + k + "}}", v)
        (out / f"{name}.html").write_text(doc, encoding="utf-8")

    for name, (title, text) in pages.items():
        body, toc = render(rewrite_links(text, ids))
        tab = TAB_OF.get(name, "learn")
        i = seq.index(name) if name in seq else None
        pager = ""
        if i is not None:
            prev = f'<a class="prev" href="{seq[i - 1]}.html"><span>Previous</span>{pages[seq[i - 1]][0]}</a>' if i > 0 else "<span></span>"
            nxt = f'<a class="next" href="{seq[i + 1]}.html"><span>Next</span>{pages[seq[i + 1]][0]}</a>' if i + 1 < len(seq) else "<span></span>"
            pager = f'<nav class="pager">{prev}{nxt}</nav>'
        tab_label = next(label for label, _, t in TABS if t == tab)
        content = (f'<div class="crumbs"><a href="index.html">vanilla</a> › <a href="{TABS[[t for _, _, t in TABS].index(tab)][1]}">{tab_label}</a></div>'
                   f'<h1>{html.escape(title)}</h1>{body}'
                   f'<div class="edit"><a href="{REPO}/blob/main/{edit_path(name)}">Edit this page on GitHub</a></div>{pager}')
        right = f'<div class="toc-title">On this page</div>{toc_html(toc)}' if toc else ""
        page(name, title + " · vanilla", content, tab, nav_html(tab, name), right)
        search.append({"t": title, "u": f"{name}.html", "s": [[t["name"], t["id"]] for t in flat(toc)], "x": text_of(body)[:4000]})

    landing = (SITE / "templates" / "landing.html").read_text(encoding="utf-8")
    for k, v in snippets().items():
        landing = landing.replace("{{" + k + "}}", v)
    page("index", "vanilla · object detectors, from scratch to shipped", landing, "", extra='<link rel="stylesheet" href="assets/landing.css">')
    page("404", "Not found · vanilla", '<div class="missing"><h1>Not found</h1><p>That page is not here. Try the <a href="index.html">home page</a> or the search.</p></div>', "")
    (out / "assets" / "search.json").write_text(json.dumps(search, separators=(",", ":")), encoding="utf-8")
    (out / ".nojekyll").write_text("")
    print(f"{len(pages) + 2} pages in {out}")


def flat(tokens):
    for t in tokens:
        yield t
        yield from flat(t["children"])


def edit_path(name):
    if name in ("reference", "layers"):
        return f"docs/{name}.md"
    if (SITE / "pages" / f"{name}.md").exists():
        return f"site/pages/{name}.md"
    return "README.md"


def highlight(code):
    from pygments import highlight as hl
    from pygments.lexers import get_lexer_by_name
    return hl(code, get_lexer_by_name("python"), HtmlFormatter(cssclass="highlight", nowrap=False))


def snippets():
    """Code for the landing page, cut from files that the tests run."""
    quick = (ROOT / "examples" / "quickstart.py").read_text(encoding="utf-8")
    steps = re.split(r"^# (\d)\. (.+)$", quick.split('"""', 2)[2], flags=re.M)
    out = {}
    for n, title, code in zip(steps[1::3], steps[2::3], steps[3::3]):
        code = code.strip("\n")
        if n == "1":
            code = "import vanilla\nimport vanilla.nn as nn\n\n" + code
        out[f"step{n}"] = highlight(code)
        out[f"step{n}title"] = html.escape(title.split(":")[0].rstrip("."))
    out["hero"] = highlight(quick.split('"""', 2)[2].strip())
    readme = (ROOT / "README.md").read_text(encoding="utf-8")
    block = lambda start: re.search(r"```python\n(" + re.escape(start) + r".*?)```", readme, re.S).group(1).strip()
    out["custom"] = highlight(block("class Refine(nn.Block):"))
    out["ship"] = highlight(block('model.save("model.vn", training=False)') + "\n\n" + block("detector = vanilla.load(\"model.vn\")"))
    return out


DESCRIPTION = "vanilla: build, train, fine-tune, measure and run convolutional object detectors in Python, on its own engine, with no dependencies."

if __name__ == "__main__":
    a = argparse.ArgumentParser()
    a.add_argument("--index", help="a checkout of the simple branch")
    a.add_argument("--out", default="_site")
    args = a.parse_args()
    import sys
    import types
    v = re.search(r'"(.+)"', (ROOT / "src" / "vanilla" / "_version.py").read_text()).group(1)
    sys.modules["vanilla_version"] = types.SimpleNamespace(version=v)
    build(args.out, args.index)
