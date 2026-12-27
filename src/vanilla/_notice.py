"""The notice printed once when vanilla is imported (to stderr, so it never mixes with a program's output)."""

import os
import sys

URL = "https://yixuan.bot.nu/blog/post/?vanillas-new-api"
TEXT = ("This version of Vanilla is going to be deprecated. A new API frontend will be made as a following update.",
        f"Read more at: {URL}")


def _color(stream):
    if os.environ.get("NO_COLOR"):
        return False
    if os.environ.get("FORCE_COLOR"):
        return True
    return hasattr(stream, "isatty") and stream.isatty() and os.environ.get("TERM") != "dumb"


def show(stream=None):
    """Print the notice. VANILLA_NO_NOTICE=1 turns it off (for CI logs)."""
    if os.environ.get("VANILLA_NO_NOTICE"):
        return
    stream = stream or sys.stderr
    if _color(stream):
        if os.name == "nt":
            os.system("")  # turns on ANSI colours in the Windows console
        head = "\033[1;33mWARNING\033[0m"
    else:
        head = "WARNING"
    pad = " " * len("WARNING ")
    try:
        stream.write(f"{head} {TEXT[0]}\n{pad}{TEXT[1]}\n")
        stream.flush()
    except (OSError, ValueError):
        pass  # no usable stderr (a GUI app, a closed pipe): never fail an import over a notice
