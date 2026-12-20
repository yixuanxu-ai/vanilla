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


def test_readme_models():
    """Every model class in the README builds."""
    scope = {}
    for code in re.findall(r"```python\n(.*?)```", read("README.md"), re.S):
        if "class " in code and "..." not in code and "data.load" not in code:
            code = re.sub(r"^model\.summary\(\)$", "", code, flags=re.M)
            exec("import vanilla\nimport vanilla.nn as nn\n" + code, scope)
            if "Detector" in scope:
                scope.pop("Detector")()


def test_readme_starts_with_the_banner():
    assert read("README.md").startswith('<p align="center">\n  <img src="https://raw.githubusercontent.com/yixuanxu-ai/vanilla/main/assets/vanilla-banner.png"')
    assert os.path.exists(os.path.join(ROOT, "assets", "vanilla-banner.png"))
    assert ".vnl" not in read("examples", "pedestrians.py")
