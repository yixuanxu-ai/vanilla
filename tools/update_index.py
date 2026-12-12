#!/usr/bin/env python3
"""Rebuild the package index (the `simple` branch) from the files in it.

    python tools/update_index.py <checkout of the simple branch> [new files...]

Copies the new wheels and source packages in, then writes the PEP 503 pages:
index.html, and pyvanilla/index.html with a SHA-256 for every file. A file that is already
there is never replaced by a different one: releases do not change.
"""

import hashlib
import html
import re
import shutil
import sys
import zipfile
from pathlib import Path

PROJECT = "pyvanilla"
PAGE = "<!DOCTYPE html>\n<html>\n<head><meta charset=\"utf-8\"><meta name=\"pypi:repository-version\" content=\"1.0\"><title>{t}</title></head>\n<body>\n<h1>{t}</h1>\n{b}</body>\n</html>\n"


def sha(p):
    return hashlib.sha256(p.read_bytes()).hexdigest()


def main(root, new):
    root = Path(root)
    folder = root / PROJECT
    folder.mkdir(exist_ok=True)
    for f in map(Path, new):
        if not re.fullmatch(rf"{PROJECT}-[\w.]+(-py3-none-[\w.]+\.whl|\.tar\.gz)", f.name):
            sys.exit(f"{f.name} is not a {PROJECT} wheel or source package")
        to = folder / f.name
        if to.exists() and sha(to) != sha(f):
            sys.exit(f"{f.name} is already published with other contents: raise the version")
        shutil.copyfile(f, to)
    rows = []
    for f in sorted(p for p in folder.iterdir() if p.name.endswith((".whl", ".tar.gz"))):
        needs = ">=3.9"
        if f.suffix == ".whl":
            with zipfile.ZipFile(f) as z:
                meta = next(n for n in z.namelist() if n.endswith(".dist-info/METADATA"))
                needs = re.search(r"^Requires-Python: (.+)$", z.read(meta).decode(), re.M).group(1).strip()
        rows.append(f'<a href="{f.name}#sha256={sha(f)}" data-requires-python="{html.escape(needs)}">{f.name}</a><br>\n')
    (folder / "index.html").write_text(PAGE.format(t=PROJECT, b="".join(rows)))
    (root / "index.html").write_text(PAGE.format(t="vanilla beta releases", b=f'<a href="{PROJECT}/">{PROJECT}</a>\n'))
    (root / ".nojekyll").write_text("")
    print(f"{len(rows)} files")


if __name__ == "__main__":
    if len(sys.argv) < 2:
        sys.exit(__doc__)
    main(sys.argv[1], sys.argv[2:])
