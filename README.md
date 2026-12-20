<p align="center">
  <img src="https://raw.githubusercontent.com/yixuanxu-ai/vanilla/main/assets/vanilla-banner.png" alt="vanilla" width="420">
</p>

# vanilla: beta releases

This branch is a pip index. Its files are served under <https://yixuanxu-ai.github.io/vanilla/pyvanilla/>, next to the
website, which is built from `main`; a push here rebuilds the site.

```bash
pip install --pre pyvanilla --index-url https://yixuanxu-ai.github.io/vanilla/
```

`--pre` allows beta versions. vanilla has no dependencies, so no other index is needed. Stable releases are on PyPI
(`pip install pyvanilla`); the code is on the [`main`](https://github.com/yixuanxu-ai/vanilla/tree/main) branch.

The pages are written by `tools/update_index.py` on `main`.
