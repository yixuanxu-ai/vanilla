import io
import os
import subprocess
import sys

import vanilla
from vanilla import _notice

SRC = os.path.dirname(os.path.dirname(os.path.abspath(vanilla.__file__)))  # the source tree or the installed wheel


def run(env):
    e = {k: v for k, v in os.environ.items() if k not in ("NO_COLOR", "FORCE_COLOR", "VANILLA_NO_NOTICE")}
    e.update(env, PYTHONPATH=SRC)
    return subprocess.run([sys.executable, "-c", "import vanilla, vanilla.nn, vanilla.blocks; print('ok')"], env=e, capture_output=True, text=True)


def test_import_prints_the_notice_once_on_stderr():
    r = run({})
    assert r.stdout == "ok\n"
    assert r.stderr.count("WARNING") == 1
    assert "This version of Vanilla is going to be deprecated." in r.stderr
    assert "Read more at: https://yixuan.bot.nu/blog/post/?vanillas-new-api" in r.stderr
    assert "\033[" not in r.stderr  # not a terminal: no colour


def test_colour_and_off_switch():
    assert "\033[1;33mWARNING\033[0m" in run({"FORCE_COLOR": "1"}).stderr
    assert "\033[" not in run({"FORCE_COLOR": "1", "NO_COLOR": "1"}).stderr
    assert run({"VANILLA_NO_NOTICE": "1"}).stderr == ""


def test_a_broken_stream_never_fails():
    class Closed(io.StringIO):
        def write(self, s):
            raise OSError("closed")
    _notice.show(Closed())
