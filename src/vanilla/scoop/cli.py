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
    try:
        if args.cmd is None:
            print(HELP)
        elif args.cmd == "pull":
            for s in args.spec:
                scoop.pull(s)
        elif args.cmd == "list":
            rows = scoop.installed()
            if not rows:
                print("nothing pulled yet: scoop pull publisher/package")
            for k, v in sorted(rows.items()):
                pub, name = k.split("/")
                info = scoop._store.info_of(pub, name, v) or {}
                print(f"{k}@{v:<12} " + ", ".join(b["name"] for b in info.get("blocks", [])))
        elif args.cmd == "remove":
            for s in args.spec:
                scoop.remove(s)
                print(f"removed  {s}")
        elif args.cmd == "search":
            rows = scoop.search(args.text)
            for r in rows:
                print(f"{r['publisher']}/{r['name']}@{r['latest']:<10} {r.get('description', '')}")
                print(f"{'':10}blocks: {', '.join(r.get('blocks', []))}")
            if not rows:
                print(f"no package matches {args.text!r}")
        elif args.cmd == "init":
            made = scoop.init(args.name, args.folder)
            print(f"made     {', '.join(made) or 'nothing (the files exist)'}\nnext     edit them, then: scoop build")
        elif args.cmd == "build":
            scoop.build(args.folder)
        elif args.cmd == "upload":
            res = scoop.upload(args.dist, wait=args.wait)
            return 0 if all(r.get("ok") for r in res) else 2
        elif args.cmd == "login":
            key = sys.stdin.readline().strip() if args.key_stdin else None
            scoop.login(key, use_gh=False if args.no_gh else None)
        elif args.cmd == "logout":
            print("logged out" if scoop.logout() else "not logged in")
        elif args.cmd == "whoami":
            w = scoop.whoami()
            print(f"{w[0]} (key saved until {time.strftime('%Y-%m-%d', time.localtime(w[1]))})" if w else "not logged in: scoop login")
    except VanillaError as e:
        print(e, file=sys.stderr)
        return 1
    except KeyboardInterrupt:
        return 130
    return 0


if __name__ == "__main__":
    sys.exit(main())
