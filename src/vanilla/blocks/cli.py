"""The `blocks` command."""

import argparse
import os
import sys
import time

from .._version import __version__
from ..errors import VanillaError

HELP = """blocks: vanilla's package manager for blocks.

  blocks pull publisher/package[@version]   download a package; its blocks become blocks.<Block>
  blocks list                               the pulled packages
  blocks update [publisher/package ...]     pull the newest version of pulled packages (--pre: pre-releases too)
  blocks outdated                           the pulled packages that have a newer version
  blocks remove publisher/package[@version]
  blocks search [text]                      search the registry
  blocks rate publisher/package <1-5> [-m review]   rate a package (one rating per account; 0 takes it back)

  blocks init <name>                        start a package here (blocks.yml, blocks.py, README.md)
  blocks build [folder]                     check and pack it: build/ and dist/<name>-<version>.blk
  blocks upload [dist/] [--org <org>]       publish under your name, or an organization you are a member of
                                            (a new version of a package you published: raise version, build, upload)
  blocks signup                             make an account on the registry (a name and a password)
  blocks login [--key-stdin]                log in: name and password, or an API key (forgotten after two weeks)
  blocks logout | blocks whoami

registry  https://blocks.yixuan.bot.nu/
"""


def main(argv=None):
    from . import _net
    import vanilla.blocks as blocks
    p = argparse.ArgumentParser(prog="blocks", description=HELP, formatter_class=argparse.RawDescriptionHelpFormatter, usage="blocks <command> ...")
    p.add_argument("--version", action="version", version=f"blocks (vanilla {__version__})")
    sub = p.add_subparsers(dest="cmd", metavar="")
    a = sub.add_parser("pull"); a.add_argument("spec", nargs="+")
    sub.add_parser("list")
    a = sub.add_parser("update"); a.add_argument("spec", nargs="*"); a.add_argument("--pre", action="store_true")
    sub.add_parser("outdated")
    a = sub.add_parser("remove"); a.add_argument("spec", nargs="+")
    a = sub.add_parser("rate"); a.add_argument("spec"); a.add_argument("stars", type=int); a.add_argument("-m", "--review", default="")
    a = sub.add_parser("search"); a.add_argument("text", nargs="?", default="")
    a = sub.add_parser("init"); a.add_argument("name"); a.add_argument("folder", nargs="?", default=".")
    a = sub.add_parser("build"); a.add_argument("folder", nargs="?", default=".")
    a = sub.add_parser("upload"); a.add_argument("dist", nargs="?", default="dist"); a.add_argument("--wait", type=int, default=300, help=argparse.SUPPRESS)   # vanilla 0.3; uploads answer at once now
    a.add_argument("--org", default=None, help="publish under this GitHub organization")
    a = sub.add_parser("login"); a.add_argument("--key-stdin", action="store_true", help="read the key from standard input")
    a.add_argument("--no-gh", action="store_true", help=argparse.SUPPRESS)   # vanilla 0.3
    sub.add_parser("signup")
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
                    blocks.pull(s)
                    done += 1
                except VanillaError as e:
                    _out.error(e)
                say()
            _out.tally("pulled", done, len(args.spec))
            return 0 if done == len(args.spec) else 1
        if args.cmd == "list":
            rows = blocks.installed()
            branches = []
            for k, v in sorted(rows.items()):
                pub, name = k.split("/")
                info = blocks._store.info_of(pub, name, v) or {}
                branches.append((f"{k}@{v}", ", ".join(b["name"] for b in info.get("blocks", []))))
            _out.tree(blocks._store.home(), branches or [("(empty)", "blocks pull publisher/package")])
            say(f"{len(rows)} package{'s' if len(rows) != 1 else ''} pulled.")
        elif args.cmd == "update":
            done = blocks.update(args.spec or None, pre=args.pre)
            if done:
                say()
                _out.tally("updated", len(done), len(done))
        elif args.cmd == "outdated":
            rows = blocks.outdated()
            _out.table([(k, old, new) for k, (old, new) in rows.items()], ["PACKAGE", "VERSION", "LATEST"])
            say(f"{len(rows)} package{'s' if len(rows) != 1 else ''} outdated.")
        elif args.cmd == "remove":
            done = 0
            for s in args.spec:
                say(f"Uninstalling {s}:")
                try:
                    blocks.remove(s)
                    say(_out.green(f"  Successfully uninstalled {s}"))
                    done += 1
                except VanillaError as e:
                    _out.error(e)
            _out.tally("removed", done, len(args.spec))
            return 0 if done == len(args.spec) else 1
        elif args.cmd == "rate":
            res = blocks.rate(args.spec, args.stars, args.review)
            return 0 if res.get("ok") else 2
        elif args.cmd == "search":
            rows = blocks.search(args.text)
            _out.table([(f"{r['publisher']}/{r['name']}", r.get("description", ""), r.get("author", ""), r.get("updated", "")[:10],
                         r["latest"], ", ".join(r.get("blocks", []))) for r in rows],
                       ["NAME", "DESCRIPTION", "AUTHOR", "DATE", "VERSION", "BLOCKS"])
            say(f"{len(rows)} package{'s' if len(rows) != 1 else ''} found.")
        elif args.cmd == "init":
            made = blocks.init(args.name, args.folder)
            if not made:
                say("Nothing to write: blocks.yml, blocks.py and README.md are already here.")
            else:
                yml = os.path.abspath(os.path.join(args.folder, "blocks.yml"))
                if "blocks.yml" in made:
                    say(f"Wrote to {yml}:\n")
                    with open(yml) as f:
                        say(f.read())
                others = [m for m in made if m != "blocks.yml"]
                if others:
                    say(f"Also wrote {', '.join(others)}.")
                say(_out.dim("Next: write your blocks in blocks.py, then: blocks build"))
        elif args.cmd == "build":
            blocks.build(args.folder)
        elif args.cmd == "upload":
            res = blocks.upload(args.dist, org=args.org)
            say()
            _out.tally("published", sum(1 for r in res if r.get("ok")), len(res))
            return 0 if all(r.get("ok") for r in res) else 2
        elif args.cmd == "login":
            key = sys.stdin.readline().strip() if args.key_stdin else None
            blocks.login(key)
        elif args.cmd == "signup":
            blocks.signup()
        elif args.cmd == "logout":
            say("Logged out: the saved key is deleted." if blocks.logout() else "Not logged in: there was no saved key.")
        elif args.cmd == "whoami":
            w = blocks.whoami()
            if not w:
                raise VanillaError("not logged in.", "no key is saved, or it was two weeks old.", "blocks login", at="")
            say(f"{w[0]} " + _out.dim(f"(key saved until {time.strftime('%Y-%m-%d', time.localtime(w[1]))})"))
    except VanillaError as e:
        _out.error(e)
        return 1
    except KeyboardInterrupt:
        return 130
    return 0


def old_main(argv=None):
    """`scoop`, the tool's name in vanilla 0.3: says so, then does the same."""
    sys.stderr.write("scoop is now called blocks: the same commands, as `blocks ...`; `scoop` still works for now.\n")
    return main(argv)


if __name__ == "__main__":
    sys.exit(main())
