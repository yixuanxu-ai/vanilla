"""The code in the documentation runs, and the reference names every option."""

import inspect
import os
import re

import pytest
import vanilla

ROOT = os.path.join(os.path.dirname(__file__), "..")
DOCS = os.path.join(ROOT, "docs")
pytestmark = pytest.mark.skipif(not os.path.isdir(DOCS), reason="only in the source tree")


def read(*p):
    with open(os.path.join(ROOT, *p), encoding="utf-8") as f:
        return f.read()


def test_layer_examples():
    scope = {}
    for code in re.findall(r"```python\n(.*?)```", read("docs", "layers.md"), re.S):
        exec(code, scope)
    from vanilla import nn
    text = read("docs", "layers.md")
    assert not [n for n in nn.__all__ if n not in text and n not in ("Model", "Block")]


def test_reference_is_complete():
    text = read("docs", "reference.md")
    for fn in (vanilla.Model.train, vanilla.Model.infer, vanilla.benchmark, vanilla.train, vanilla.data.load):
        for n in inspect.signature(fn).parameters:
            assert n == "self" or f"{n}" in text, (fn, n)


@pytest.mark.parametrize("doc", ["README.md", "site/pages/models.md"])
def test_readme_models(doc):
    """Every model class in the README and on the Models page builds."""
    scope = {}
    for code in re.findall(r"```python\n(.*?)```", read(*doc.split("/")), re.S):
        if "class " in code and "..." not in code and "data.load" not in code:
            code = re.sub(r"^model\.summary\(\)$", "", code, flags=re.M)
            exec("import vanilla\nimport vanilla.nn as nn\n" + code, scope)
            if "Detector" in scope:
                scope.pop("Detector")()


def test_readme_starts_with_the_banner():
    assert read("README.md").startswith('<p align="center">\n  <img src="https://raw.githubusercontent.com/yixuanxu-ai/vanilla/main/assets/vanilla-banner.png"')
    assert os.path.exists(os.path.join(ROOT, "assets", "vanilla-banner.png"))
    assert ".vnl" not in read("examples", "pedestrians.py")


def test_the_site_builds(tmp_path):
    pytest.importorskip("markdown")
    pytest.importorskip("pygments")
    import subprocess
    import sys
    index = tmp_path / "index" / "pyvanilla"
    index.mkdir(parents=True)
    for f in ("pyvanilla-0.1.0b1.tar.gz", "pyvanilla-0.1.0.tar.gz", "pyvanilla-0.2.0b1.tar.gz"):
        (index / f).write_bytes(b"")
    (index / "index.html").write_text("")
    out = tmp_path / "site"
    subprocess.run([sys.executable, os.path.join(ROOT, "tools", "build_site.py"), "--index", str(tmp_path / "index"), "--out", str(out)], check=True)
    pages = {p.name: p.read_text(encoding="utf-8") for p in out.glob("*.html")}
    assert {"index.html", "quickstart.html", "reference.html", "layers.html", "releases.html", "pedestrian-detector.html"} <= set(pages)
    for name, text in pages.items():
        for href, anchor in re.findall(r'href="([\w-]+\.html)(?:#([^"]*))?"', text):
            assert href in pages, (name, href)
            assert not anchor or f'id="{anchor}"' in pages[href], (name, href, anchor)
    assert "{{" not in "".join(pages.values())
    r = pages["releases.html"]
    assert r.index("0.2.0b1") < r.index('id="010"') < r.index("0.1.0b1")
    assert (out / "pyvanilla" / "index.html").exists()
    # the landing page shows the quickstart that test_quickstart runs
    assert "vn:shapes" in pages["index.html"] and "DetectionHead" in pages["index.html"]


def test_quickstart_runs(tmp_path, monkeypatch, shapes):
    """examples/quickstart.py as it is on the site, with fewer epochs."""
    code = read("examples", "quickstart.py").replace("epochs=30", "epochs=2")
    monkeypatch.chdir(tmp_path)
    exec(compile(code, "quickstart.py", "exec"), {"__name__": "__main__"})
    assert (tmp_path / "shapes.vn").exists() and len(os.listdir(tmp_path / "results" / "annotated")) == 4
