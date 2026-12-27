# Sharing blocks: scoop

**scoop** is vanilla's package manager. It shares **blocks**: layers that other people wrote, such as a convolution block or a
residual stage, ready to put in your own model. It comes with vanilla: there is nothing else to install.

The registry, where packages are found and published, is **<https://yixuanxu-ai.github.io/scoop/>**.

## Use someone's blocks

In a terminal, pull the package once:

```bash
scoop pull yixuanxu-ai/conv-blocks@0.1.0
```

Then its blocks are part of `scoop`, by name:

```python
import vanilla.nn as nn
import vanilla.scoop as scoop


class Detector(nn.Model):
    def __init__(self):
        super().__init__(name="shapes", input=[3, 128, 128])
        self.stem = scoop.ConvBlock(3, 16, stride=2)
        self.body = scoop.CSPBlock(16, 32)
        self.down = scoop.ConvBlock(32, 64, stride=2)
        self.head = nn.DetectionHead(in_ch=64)

    def forward(self, x):
        return self.head(self.down(self.body(self.stem(x))))
```

A saved model holds its layers, so a `.vn` file loads even where the package was never pulled.

## Make your own package

A package is one or more classes that subclass `scoop.nn.Block`. `scoop.nn` is `vanilla.nn` without `Model`: scoop shares
layers, not models.

```bash
scoop init my-blocks          # writes scoop.yml, blocks.py and README.md to edit
```

```python
import vanilla.scoop as scoop


class ConvBlock(scoop.nn.Block):
    """A 3x3 convolution, batch normalisation and SiLU."""

    def __init__(self, in_ch, out_ch, stride=1):
        super().__init__()
        self.conv = scoop.nn.Conv2D(in_ch, out_ch, kernel_size=3, stride=stride, bias=False)
        self.bn = scoop.nn.BatchNorm(out_ch)
        self.act = scoop.nn.SiLU()

    def forward(self, x):
        return self.act(self.bn(self.conv(x)))
```

`scoop.yml` describes the package:

```yaml
name: my-blocks
version: 0.1.0
description: A convolution, batch normalisation and SiLU in one block.
author: Your Name
source: blocks.py
license: MIT
repo: https://github.com/you/my-blocks
whitepaper: https://arxiv.org/abs/...
```

## Build and upload

```bash
scoop build            # checks it; writes build/ (the files) and dist/my-blocks-0.1.0.sop (the package)
scoop upload dist/     # publishes it as <your GitHub name>/my-blocks@0.1.0
```

Uploading needs a login. Accounts are GitHub accounts: `scoop login` uses the GitHub CLI's login if you have one, or asks for an API key
(a GitHub token with the `gist` and `public_repo` scopes). The key is saved for your user and forgotten after two weeks. In CI, set
`SCOOP_API_KEY` instead.

## In more detail

| Command | |
|---|---|
| `scoop pull publisher/package[@version]` | without a version, the latest release; `scoop pull dist/x.sop` installs a file you built, as `local/x` |
| `scoop list`, `scoop remove publisher/package` | what you pulled |
| `scoop search text` | search the registry |
| `scoop init name`, `scoop build`, `scoop upload dist/` | make and publish |
| `scoop login`, `scoop logout`, `scoop whoami` | the saved key |

- In Python: `scoop.pull(...)`, `scoop.get("publisher/package")` (when two packages have a block of the same name), `scoop.installed()`,
  `scoop.build()`, `scoop.upload()`. `python -m vanilla.scoop` is the same as `scoop`.
- A block's code may use `scoop.nn` and pure standard modules (`math`, `functools`, ...), not files, processes, the network or `eval`.
  `scoop build`, the registry and `scoop pull` all check it. It is a filter, not a sandbox: pull packages from people you trust.
- A published version never changes; pulls check each file's SHA-256 against the registry.
- Packages are kept in `~/.local/share/vanilla/scoop` (macOS: `~/Library/Application Support/vanilla/scoop`, Windows: `%LOCALAPPDATA%`);
  `VANILLA_SCOOP_HOME` moves them.
- The `scoop` command has the same name as the Windows package manager Scoop. If both are installed, the one first on `PATH` wins;
  `python -m vanilla.scoop` always means vanilla's.
