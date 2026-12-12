"""Builds the engine binding with cargo and puts it in the wheel.

The library is loaded with ctypes, so one wheel per platform serves every Python version:
its tag is py3-none-<platform>.
"""

import os
import shutil
import subprocess
import sys

from setuptools import Distribution, setup
from setuptools.command.bdist_wheel import bdist_wheel
from setuptools.command.build_py import build_py

ROOT = os.path.dirname(os.path.abspath(__file__))
LIB = {"win32": "vanilla_native.dll", "darwin": "libvanilla_native.dylib"}.get(sys.platform, "libvanilla_native.so")


def cargo():
    """The path of the freshly built library."""
    native, cmd = os.path.join(ROOT, "native"), ["cargo", "build", "--release", "--locked"]
    target = os.environ.get("VANILLA_CARGO_TARGET")
    if target:
        cmd += ["--target", target]
    try:
        subprocess.run(cmd, cwd=native, check=True)
    except FileNotFoundError:
        sys.exit("pyvanilla has no wheel for this platform, and building it needs Rust: https://rustup.rs")
    out = os.environ.get("CARGO_TARGET_DIR") or os.path.join(native, "target")
    return os.path.join(out, *([target] if target else []), "release", LIB)


class Build(build_py):
    def run(self):
        super().run()
        shutil.copy2(cargo(), os.path.join(ROOT, "src", "vanilla", LIB) if self.editable_mode else os.path.join(self.build_lib, "vanilla", LIB))


class Wheel(bdist_wheel):
    def get_tag(self):
        return "py3", "none", super().get_tag()[2]


class Binary(Distribution):
    def has_ext_modules(self):
        return True


setup(cmdclass={"build_py": Build, "bdist_wheel": Wheel}, distclass=Binary)
