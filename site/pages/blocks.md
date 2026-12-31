# Sharing blocks: blocks

**blocks** is vanilla's package manager. It shares **blocks**: layers that other people wrote, such as a convolution block or a
residual stage, ready to put in your own model. It comes with vanilla: there is nothing else to install.

The registry, where packages are found and published, is **<https://blocks.yixuan.bot.nu/>**.

## Use someone's blocks

In a terminal, pull the package once:

```bash
blocks pull yixuanxu-ai/conv-blocks@0.1.0
```

Then its blocks are part of `blocks`, by name:

```python
import vanilla.nn as nn
import vanilla.blocks as blocks


class Detector(nn.Model):
    def __init__(self):
        super().__init__(name="shapes", input=[3, 128, 128])
        self.stem = blocks.ConvBlock(3, 16, stride=2)
        self.body = blocks.CSPBlock(16, 32)
        self.down = blocks.ConvBlock(32, 64, stride=2)
        self.head = nn.DetectionHead(in_ch=64)

    def forward(self, x):
        return self.head(self.down(self.body(self.stem(x))))
```

A saved model holds its layers, so a `.vn` file loads even where the package was never pulled.

## Make your own package

A package is one or more classes that subclass `blocks.nn.Block`. `blocks.nn` is `vanilla.nn` without `Model`: blocks shares
layers, not models.

```bash
blocks init my-blocks          # writes blocks.yml, blocks.py and README.md to edit
```

```python
import vanilla.blocks as blocks


class ConvBlock(blocks.nn.Block):
    """A 3x3 convolution, batch normalisation and SiLU."""

    def __init__(self, in_ch, out_ch, stride=1):
        super().__init__()
        self.conv = blocks.nn.Conv2D(in_ch, out_ch, kernel_size=3, stride=stride, bias=False)
        self.bn = blocks.nn.BatchNorm(out_ch)
        self.act = blocks.nn.SiLU()

    def forward(self, x):
        return self.act(self.bn(self.conv(x)))
```

`blocks.yml` describes the package:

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
blocks build            # checks it; writes build/ (the files) and dist/my-blocks-0.1.0.blk (the package)
blocks upload dist/     # publishes it as <your name>/my-blocks@0.1.0
```

Uploading needs a registry account: `blocks signup` (or sign up on the website) makes one, with a name and a password and no email.
`blocks login` saves a key for your user, forgotten after two weeks. In CI, set an API key from your account page as `BLOCKS_API_KEY`.
`blocks upload dist/ --org my-lab` publishes under an organization you are a member of.

## In more detail

| Command | |
|---|---|
| `blocks pull publisher/package[@version]` | without a version, the latest release; `blocks pull dist/x.blk` installs a file you built, as `local/x` |
| `blocks list`, `blocks remove publisher/package` | what you pulled |
| `blocks search text` | search the registry |
| `blocks init name`, `blocks build`, `blocks upload dist/` | make and publish |
| `blocks login`, `blocks logout`, `blocks whoami` | the saved key |

- In Python: `blocks.pull(...)`, `blocks.get("publisher/package")` (when two packages have a block of the same name), `blocks.installed()`,
  `blocks.build()`, `blocks.upload()`. `python -m vanilla.blocks` is the same as `blocks`.
- A block's code may use `blocks.nn` and pure standard modules (`math`, `functools`, ...), not files, processes, the network or `eval`.
  `blocks build`, the registry and `blocks pull` all check it. It is a filter, not a sandbox: pull packages from people you trust.
- A published version never changes; pulls check each file's SHA-256 against the registry.
- Packages are kept in `~/.local/share/vanilla/blocks` (macOS: `~/Library/Application Support/vanilla/blocks`, Windows: `%LOCALAPPDATA%`);
  `VANILLA_BLOCKS_HOME` moves them.
- The `blocks` command has the same name as the Windows package manager Blocks. If both are installed, the one first on `PATH` wins;
  `python -m vanilla.blocks` always means vanilla's.
