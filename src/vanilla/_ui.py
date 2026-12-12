"""Terminal output: progress bars, colour, the loss graph."""

import math
import os
import shutil
import sys
import time

DOTS = ((0x01, 0x08), (0x02, 0x10), (0x04, 0x20), (0x40, 0x80))


def tty():
    try:
        return sys.stdout.isatty()
    except (AttributeError, ValueError):
        return False


def colour():
    return tty() and "NO_COLOR" not in os.environ


def unicode_ok():
    try:
        "█⠿┤".encode(sys.stdout.encoding or "ascii")
        return True
    except (UnicodeEncodeError, LookupError):
        return False


def clock(s):
    s = int(s + 0.5)
    return f"{s // 3600}:{s // 60 % 60:02d}:{s % 60:02d}" if s >= 3600 else f"{s // 60:02d}:{s % 60:02d}"


class Bar:
    """A tqdm-style line: live on a terminal, printed once when it ends elsewhere."""

    def __init__(self, label, total, start=0):
        self.label, self.total, self.n, self.start = label, total, start, start
        self.t0, self.last, self.note, self.live = time.perf_counter(), 0.0, "", tty()

    def _line(self):
        t = time.perf_counter() - self.t0
        done = self.n / max(self.total, 1)
        rate = (self.n - self.start) / t if t > 0 else 0
        left = clock((self.total - self.n) / rate) if rate else "?"
        full, half = ("█", " ") if unicode_ok() else ("#", "-")
        k = int(20 * done)
        r = f"{rate:.2f}it/s" if rate >= 1 or not rate else f"{1 / rate:.2f}s/it"
        return f"{self.label}: {int(100 * done):3d}%|{full * k}{half * (20 - k)}| {self.n}/{self.total} [{clock(t)}<{left}, {r}{', ' + self.note if self.note else ''}]"

    def update(self, note=None, n=1):
        self.n += n
        self.note = self.note if note is None else note
        now = time.perf_counter()
        if self.live and now - self.last > 0.1:
            self.last = now
            w = shutil.get_terminal_size().columns
            sys.stdout.write("\r\x1b[2K" + self._line()[:w - 1])
            sys.stdout.flush()

    def close(self, note=None):
        self.note = self.note if note is None else note
        sys.stdout.write(("\r\x1b[2K" if self.live else "") + self._line() + "\n")
        sys.stdout.flush()


class Graph:
    """Train and validation loss in braille, under the epoch lines."""

    W, H = 66, 11

    def __init__(self):
        self.drawn = 0

    def text(self, history):
        tr = [h["loss"] for h in history]
        va = [h.get("val_loss") for h in history]
        good = [v for v in tr + va if v is not None and math.isfinite(v) and v > 0]
        if not good or not unicode_ok():
            return ""
        lo, hi = min(good), max(good)
        log = hi / lo > 4
        f = math.log if log else float
        a, b = f(lo), f(hi)
        b = b if b > a else a + 1e-9
        cells = {}

        def plot(vals, who):
            W2, H4, n = self.W * 2, self.H * 4, len(vals)
            last = None
            for x in range(W2):
                p = x * (n - 1) / (W2 - 1) if n > 1 else 0
                i = int(p)
                u, v = vals[i], vals[min(i + 1, n - 1)]
                if u is None or v is None or not (math.isfinite(u) and math.isfinite(v) and u > 0 and v > 0):
                    last = None
                    continue
                y = round((b - (f(u) + (f(v) - f(u)) * (p - i))) / (b - a) * (H4 - 1))
                if who == "val" and x % 3 == 2:
                    last = y
                    continue                 # dotted, so it reads without colour
                for yy in range(min(y, last if last is not None else y), max(y, last if last is not None else y) + 1):
                    c = cells.setdefault((yy // 4, x // 2), [0, who])
                    c[0] |= DOTS[yy % 4][x % 2]
                    c[1] = "val" if who == "val" else c[1]
                last = y

        plot(tr, "train")
        plot(va, "val")
        on, off = ("\x1b[38;5;208m", "\x1b[0m") if colour() else ("", "")
        head = f"loss    train loss {tr[-1]:.3f}"
        best = [(v, i + 1) for i, v in enumerate(va) if v is not None and math.isfinite(v)]
        if va[-1] is not None:
            head += f"  val loss {va[-1]:.3f}"
        if best:
            head += f"  |  best val loss {min(best)[0]:.3f} (epoch {min(best)[1]})"
        rows = [head + f"  |  {len(history)} epoch{'s' * (len(history) != 1)}"]
        for r in range(self.H):
            mark = ""
            if r in (0, self.H // 3, 2 * self.H // 3, self.H - 1):
                v = b - (r * 4 + 1.5) / (self.H * 4 - 1) * (b - a) if 0 < r < self.H - 1 else (b if r == 0 else a)
                mark = f"{math.exp(v) if log else v:.2f}"
            line = ""
            for x in range(self.W):
                c = cells.get((r, x))
                line += " " if c is None else (on + chr(0x2800 + c[0]) + off if c[1] == "val" else chr(0x2800 + c[0]))
            rows.append(f"{mark:>6} {'┤' if mark else '│'}{line.rstrip()}")
        n = str(history[-1]["epoch"])
        rows.append(" " * 7 + "└" + "─" * self.W)
        rows.append(" " * 8 + f"{history[0]['epoch']}" + "epoch".center(self.W - len(str(history[0]['epoch'])) - len(n)) + n)
        rows.append(" " * 8 + f"⠒⠒⠒ train loss   {on}⠒⠂⠒{off} val loss" + ("   (log scale)" if log else ""))
        return "\n".join(rows)

    def clear(self):
        if self.drawn:
            sys.stdout.write(f"\x1b[{self.drawn}A\x1b[J")
            self.drawn = 0

    def draw(self, history):
        t = self.text(history)
        if t:
            sys.stdout.write(t + "\n")
            sys.stdout.flush()
            self.drawn = t.count("\n") + 1
