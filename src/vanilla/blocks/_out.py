"""What blocks prints. The feel of pip (Collecting, Downloading with a bar, Successfully installed), npm (the package report,
`ERR!`, a tree for list, a table for search, `+ name@version`) and Chocolatey (a version line first, a tally last).
Colour only on a terminal, and not with NO_COLOR; ASCII where the terminal cannot show more."""

import shutil
import sys
import time

import os

from .._ui import colour as _colour
from .._ui import tty, unicode_ok
from .._version import __version__

quiet = False                     # set by pull(quiet=True) and friends


def colour():
    """On a terminal without NO_COLOR, or with FORCE_COLOR (as npm and pip read it)."""
    if os.environ.get("FORCE_COLOR", "0") not in ("", "0"):
        return True
    return _colour()


def _c(code, s):
    return f"\033[{code}m{s}\033[0m" if colour() else s


def green(s):
    return _c("32", s)


def red(s):
    return _c("31", s)


def yellow(s):
    return _c("33", s)


def bold(s):
    return _c("1", s)


def dim(s):
    return _c("2", s)


def cyan(s):
    return _c("36", s)


def blue(s):
    return _c("34", s)


def badge(text, code):
    """npm's labels: ERR! white on red, WARN black on yellow."""
    return _c(code, f"{text}") if colour() else text


# the bar: vanilla's yellow while it runs, green when it is done
RUN, DONE = "38;5;214", "32"


def say(s="", err=False):
    if not quiet:
        print(s, file=sys.stderr if err else sys.stdout, flush=True)


def header():
    """Chocolatey's first line."""
    say(f"blocks v{__version__}")


def size(n):
    """pip's sizes: 812 bytes, 2.8 kB, 1.2 MB."""
    if n < 1000:
        return f"{n} bytes"
    return f"{n / 1000:.1f} kB" if n < 1_000_000 else f"{n / 1_000_000:.1f} MB"


def short(n):
    """npm's sizes in the contents list: 812B, 2.8kB."""
    return f"{n}B" if n < 1000 else f"{n / 1000:.1f}kB"


class Bar:
    """The same bar as vanilla's training, for bytes:  45%|█████████▏          | 1.3/2.8 kB [00:00<00:00, 25.3 kB/s]"""

    def __init__(self, total, indent="  "):
        self.total, self.indent, self.t0, self.n = total, indent, time.perf_counter(), 0
        self.live = tty() and not quiet

    def _line(self, final=False):
        w = 20
        n = self.total if final else self.n
        frac = n / max(self.total, 1)
        if unicode_ok():
            eighths = int(w * 8 * frac)
            cells = "█" * (eighths // 8) + ("▏▎▍▌▋▊▉"[eighths % 8 - 1] if eighths % 8 else "")
        else:
            cells = "#" * int(w * frac)
        cells = cells.ljust(w)
        t = max(time.perf_counter() - self.t0, 1e-6)
        rate = n / t
        left = (self.total - n) / rate if rate and not final else 0
        clock = lambda x: f"{int(x) // 60:02d}:{int(x) % 60:02d}"
        sz = f"{n / 1000:.1f}/{self.total / 1000:.1f} kB" if self.total >= 1000 else f"{n}/{self.total} B"
        speed = f"{size(int(rate))}/s".replace(" bytes/s", " B/s")
        bar = _c(DONE if final else RUN, cells)
        return f"{self.indent}{int(100 * frac):3d}%|{bar}| {sz} [{clock(t)}<{clock(left)}, {speed}]"

    def update(self, n):
        self.n = n
        if self.live:
            sys.stdout.write("\r" + self._line())
            sys.stdout.flush()

    def close(self):
        if quiet:
            return
        if self.live:
            sys.stdout.write("\r" + self._line(True) + "\n")
            sys.stdout.flush()
        else:
            say(self._line(True))


def _notice():
    return "blocks " + blue("notice")


def report(title, info, files, path, data_len, digest):
    """npm pack's report: the contents, then the details."""
    rule = "==="
    say(f"{_notice()} {title}")
    say(f"{_notice()} {rule} Package contents {rule}")
    for n, b in sorted(files.items()):
        say(f"{_notice()} {short(len(b)):>7}  {n}")
    say(f"{_notice()} {rule} Blocks {rule}")
    for b in info["blocks"]:
        say(f"{_notice()} blocks.{b['signature']}")
    say(f"{_notice()} {rule} Package details {rule}")
    rows = [("name", info["name"]), ("version", info["version"]), ("filename", path), ("package size", size(data_len)),
            ("sha256", digest), ("total files", str(len(files)))]
    for k, v in rows:
        say(f"{_notice()} {k + ':':<14}{v}")


def table(rows, headers):
    """npm search's table, cut to the terminal's width."""
    width = shutil.get_terminal_size((120, 24)).columns
    cols = [max([len(h)] + [len(r[i]) for r in rows]) for i, h in enumerate(headers)]
    floor = [max(len(h), 12) if h in ("DESCRIPTION", "BLOCKS") else c for h, c in zip(headers, cols)]
    while sum(cols) + 3 * (len(cols) - 1) > width:   # take a character at a time from the widest column that can shrink
        i = max((i for i in range(len(cols)) if cols[i] > floor[i]), key=lambda i: cols[i], default=None)
        if i is None:
            break
        cols[i] -= 1

    def fit(s, w):
        return s if len(s) <= w else s[: w - 1] + ("…" if unicode_ok() else "~")

    say(" | ".join(bold(h.ljust(w)) for h, w in zip(headers, cols)).rstrip())
    for r in rows:
        say(" | ".join(fit(v, w).ljust(w) for v, w in zip(r, cols)).rstrip())


def tree(root, rows):
    """npm ls: the folder, then one branch per package."""
    say(dim(root))
    mid, last = ("├── ", "└── ") if unicode_ok() else ("+-- ", "`-- ")
    for i, (name, note) in enumerate(rows):
        say(f"{last if i == len(rows) - 1 else mid}{name}" + (dim(f"  {note}") if note else ""))


def error(e):
    """npm's ERR! with vanilla's why and fix. The `at` line is left out: in a command it points into blocks itself."""
    p = "blocks " + badge("ERR!", "97;41")
    print(f"{p} {e.message}", file=sys.stderr)
    if e.why:
        print(f"{p} {dim('why')} {e.why}", file=sys.stderr)
    if e.fix:
        print(f"{p} {dim('fix')} {e.fix}", file=sys.stderr)
    sys.stderr.flush()


def warn(text):
    say("blocks " + badge("WARN", "30;43") + f" {text}")


def tally(verb, done, total, what="packages"):
    """Chocolatey's last line: blocks pulled 2/2 packages. Green when all of them worked, red when not."""
    line = f"blocks {verb} {done}/{total} {what}."
    say(green(line) if done == total else red(line))
