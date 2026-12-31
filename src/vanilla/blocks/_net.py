"""HTTP to the registry (static files on GitHub Pages) and to GitHub's API (logins and uploads). Standard library only."""

import json
import os
import urllib.error
import urllib.request

from .._version import __version__
from ..errors import ConfigError

REGISTRY = "https://yixuanxu-ai.github.io/blocks/"
REPO = "yixuanxu-ai/blocks"
API = "https://api.github.com"
AGENT = f"vanilla-blocks/{__version__}"


def env(name, default=None):
    """BLOCKS_<name>, or SCOOP_<name> as the tool was called in vanilla 0.3."""
    return os.environ.get("BLOCKS_" + name) or os.environ.get("SCOOP_" + name) or default


def registry():
    r = env("REGISTRY", REGISTRY)
    return r if r.endswith("/") else r + "/"


def repo():
    return env("REPO", REPO)


def api():
    return env("GITHUB_API", API).rstrip("/")


class NetError(ConfigError):
    def __init__(self, message, why=None, fix=None, status=None):
        super().__init__(message, why, fix)
        self.status = status


def fetch(url, timeout=30, limit=8 << 20, progress=None):
    req = urllib.request.Request(url, headers={"User-Agent": AGENT})
    try:
        with urllib.request.urlopen(req, timeout=timeout) as r:
            parts, got = [], 0
            while got <= limit:
                chunk = r.read(16384)
                if not chunk:
                    break
                parts.append(chunk)
                got += len(chunk)
                if progress:
                    progress(got)
            data = b"".join(parts)
    except urllib.error.HTTPError as e:
        raise NetError(f"{url}: HTTP {e.code}.", status=e.code) from None
    except (urllib.error.URLError, OSError) as e:
        raise NetError(f"could not reach {url}: {getattr(e, 'reason', e)}.", "blocks pull needs the internet.") from None
    if len(data) > limit:
        raise NetError(f"{url} is larger than expected.")
    return data


def github(method, path, key, body=None, timeout=30):
    """GitHub's REST API with the user's key. Returns (json, headers)."""
    req = urllib.request.Request(api() + path, method=method, data=None if body is None else json.dumps(body).encode(),
                                 headers={"User-Agent": AGENT, "Accept": "application/vnd.github+json", "Authorization": f"Bearer {key}",
                                          "X-GitHub-Api-Version": "2022-11-28", "Content-Type": "application/json"})
    try:
        with urllib.request.urlopen(req, timeout=timeout) as r:
            raw = r.read()
            return (json.loads(raw) if raw else None), dict(r.headers)
    except urllib.error.HTTPError as e:
        try:
            msg = json.loads(e.read()).get("message", "")
        except ValueError:
            msg = ""
        if e.code == 401:
            raise NetError("GitHub refused the key.", "it is wrong, revoked or expired.", "blocks login", status=401) from None
        if e.code in (403, 404) and key:
            raise NetError(f"GitHub refused {method} {path}: {msg or e.code}.", "the key may lack a permission blocks needs: gist and public_repo.",
                           "make a key with those scopes, then: blocks login", status=e.code) from None
        raise NetError(f"GitHub: {method} {path}: HTTP {e.code} {msg}.", status=e.code) from None
    except (urllib.error.URLError, OSError) as e:
        raise NetError(f"could not reach GitHub: {getattr(e, 'reason', e)}.") from None
