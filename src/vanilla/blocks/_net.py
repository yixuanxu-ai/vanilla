"""HTTP to the blocks registry: its files, and its API for accounts, uploads and ratings. Standard library only."""

import json
import os
import urllib.error
import urllib.request

from .._version import __version__
from ..errors import ConfigError

REGISTRY = "https://blocks.yixuan.bot.nu/"
AGENT = f"vanilla-blocks/{__version__}"


def env(name, default=None):
    """BLOCKS_<name>, or SCOOP_<name> as the tool was called in vanilla 0.3."""
    return os.environ.get("BLOCKS_" + name) or os.environ.get("SCOOP_" + name) or default


def registry():
    r = env("REGISTRY", REGISTRY)
    return r if r.endswith("/") else r + "/"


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


def call(method, path, key=None, body=None, timeout=60):
    """The registry's API (registry()/api/...) with an API key. Returns the JSON answer; a refusal raises NetError with its reason."""
    headers = {"User-Agent": AGENT, "Accept": "application/json", "Content-Type": "application/json"}
    if key:
        headers["Authorization"] = f"Bearer {key}"
    req = urllib.request.Request(registry() + "api/" + path.lstrip("/"), method=method, headers=headers,
                                 data=None if body is None else json.dumps(body).encode())
    try:
        with urllib.request.urlopen(req, timeout=timeout) as r:
            raw = r.read(1 << 20)
            return json.loads(raw) if raw else {}
    except urllib.error.HTTPError as e:
        try:
            j = json.loads(e.read(1 << 16))
        except ValueError:
            j = {}
        if e.code == 401 and key and not j.get("error", "").startswith("wrong name"):
            raise NetError("the registry refused the key.", "it is wrong, revoked or expired (keys last two weeks).", "blocks login", status=401) from None
        raise NetError(j.get("error") or f"the registry answered HTTP {e.code}.", j.get("why"), j.get("fix"), status=e.code) from None
    except (urllib.error.URLError, OSError) as e:
        raise NetError(f"could not reach {registry()}: {getattr(e, 'reason', e)}.", "blocks needs the internet for this.") from None
