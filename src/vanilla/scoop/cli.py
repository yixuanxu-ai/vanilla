"""The `scoop` command."""

import argparse
import os
import sys
import time

from .._version import __version__
from ..errors import VanillaError

HELP = """scoop: vanilla's package manager for blocks.

  scoop pull publisher/package[@version]   download a package; its blocks become scoop.<Block>
  scoop list                               the pulled packages
  scoop remove publisher/package[@version]
  scoop search [text]                      search the registry

  scoop init <name>                        start a package here (scoop.yml, blocks.py, README.md)
  scoop build [folder]                     check and pack it: build/ and dist/<name>-<version>.sop
  scoop upload [dist/]                     publish under your GitHub name
  scoop login [--key-stdin]                save a GitHub API key (forgotten after two weeks)
  scoop logout | scoop whoami

registry  https://yixuanxu-ai.github.io/scoop/
"""


def main(argv=None):
    from . import _net
    import vanilla.scoop as scoop
    p = argparse.ArgumentParser(prog="scoop", description=HELP, formatter_class=argparse.RawDescriptionHelpFormatter, usage="scoop <command> ...")
    p.add_argument("--version", action="version", version=f"scoop (vanilla {__version__})")
    sub = p.add_subparsers(dest="cmd", metavar="")
    a = sub.add_parser("pull"); a.add_argument("spec", nargs="+")
    sub.add_parser("list")
    a = sub.add_parser("remove"); a.add_argument("spec", nargs="+")
    a = sub.add_parser("search"); a.add_argument("text", nargs="?", default="")
    a = sub.add_parser("init"); a.add_argument("name"); a.add_argument("folder", nargs="?", default=".")
    a = sub.add_parser("build"); a.add_argument("folder", nargs="?", default=".")
    a = sub.add_parser("upload"); a.add_argument("dist", nargs="?", default="dist"); a.add_argument("--wait", type=int, default=300)
    a = sub.add_parser("login"); a.add_argument("--key-stdin", action="store_true", help="read the key from standard input")
    a.add_argument("--no-gh", action="store_true", help="do not offer the GitHub CLI's login")
    sub.add_parser("logout")
    sub.add_parser("whoami")
    args = p.parse_args(argv)
    from . import _out
    from ._out import say
    try:
        if args.cmd is None:
            print(HELP)
            return 0
        if args.cmd not in ("whoami",):
            _out.header()
        if args.cmd == "pull":
            done = 0
            for s in args.spec:
                try:
                    scoop.pull(s)
                    done += 1
                except VanillaError as e:
                    _out.error(e)
                say()
            _out.tally("pulled", done, len(args.spec))
            return 0 if done == len(args.spec) else 1
        if args.cmd == "list":
            rows = scoop.installed()
            branches = []
            for k, v in sorted(rows.items()):
                pub, name = k.split("/")
                info = scoop._store.info_of(pub, name, v) or {}
                branches.append((f"{k}@{v}", ", ".join(b["name"] for b in info.get("blocks", []))))
            _out.tree(scoop._store.home(), branches or [("(empty)", "scoop pull publisher/package")])
            say(f"{len(rows)} package{'s' if len(rows) != 1 else ''} pulled.")
        elif args.cmd == "remove":
            done = 0
            for s in args.spec:
                say(f"Uninstalling {s}:")
                try:
                    scoop.remove(s)
                    say(_out.green(f"  Successfully uninstalled {s}"))
                    done += 1
                except VanillaError as e:
                    _out.error(e)
            _out.tally("removed", done, len(args.spec))
            return 0 if done == len(args.spec) else 1
        elif args.cmd == "search":
            rows = scoop.search(args.text)
            _out.table([(f"{r['publisher']}/{r['name']}", r.get("description", ""), r.get("author", ""), r.get("updated", "")[:10],
                         r["latest"], ", ".join(r.get("blocks", []))) for r in rows],
                       ["NAME", "DESCRIPTION", "AUTHOR", "DATE", "VERSION", "BLOCKS"])
            say(f"{len(rows)} package{'s' if len(rows) != 1 else ''} found.")
        elif args.cmd == "init":
            made = scoop.init(args.name, args.folder)
            if not made:
                say("Nothing to write: scoop.yml, blocks.py and README.md are already here.")
            else:
                yml = os.path.abspath(os.path.join(args.folder, "scoop.yml"))
                if "scoop.yml" in made:
                    say(f"Wrote to {yml}:\n")
                    with open(yml) as f:
                        say(f.read())
                others = [m for m in made if m != "scoop.yml"]
                if others:
                    say(f"Also wrote {', '.join(others)}.")
                say(_out.dim("Next: write your blocks in blocks.py, then: scoop build"))
        elif args.cmd == "build":
            scoop.build(args.folder)
        elif args.cmd == "upload":
            res = scoop.upload(args.dist, wait=args.wait)
            say()
            _out.tally("published", sum(1 for r in res if r.get("ok")), len(res))
            return 0 if all(r.get("ok") for r in res) else 2
        elif args.cmd == "login":
            key = sys.stdin.readline().strip() if args.key_stdin else None
            scoop.login(key, use_gh=False if args.no_gh else None)
        elif args.cmd == "logout":
            say("Logged out: the saved key is deleted." if scoop.logout() else "Not logged in: there was no saved key.")
        elif args.cmd == "whoami":
            w = scoop.whoami()
            if not w:
                raise VanillaError("not logged in.", "no key is saved, or it was two weeks old.", "scoop login", at="")
            say(f"{w[0]} " + _out.dim(f"(key saved until {time.strftime('%Y-%m-%d', time.localtime(w[1]))})"))
    except VanillaError as e:
        _out.error(e)
        return 1
    except KeyboardInterrupt:
        return 130
    return 0


if __name__ == "__main__":
    sys.exit(main())
