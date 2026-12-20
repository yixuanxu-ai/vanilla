# Data

A detector learns from **examples**: pictures where someone has already marked every object with a box and a name. vanilla calls
a folder of such examples a **dataset**.

## Try a built-in dataset first

You don't need your own pictures to start. These download (or generate) themselves the first time you use them:

```python
import vanilla

data = vanilla.data.load("vn:shapes")      # 300 pictures of circles, squares and triangles
print(data)
print(data.classes)                        # ['circle', 'square', 'triangle']
```

| Name | What it is |
|---|---|
| `vn:shapes` | 300 generated pictures of three shapes. Nothing to download: start here |
| `vn:pennfudan` | 170 street photos with pedestrians (51 MB) |
| `vn:coco128` | 128 everyday photos with 80 kinds of objects (7 MB): good for checking that everything runs, too small to learn well from |

## Using your own pictures

Make a folder with two folders inside it. Every picture in `images/` needs a text file with **the same name** in `annotations/`:

```text
my-data/
├── images/
│   ├── cat1.jpg
│   └── cat2.jpg
└── annotations/
    ├── cat1.yml
    └── cat2.yml
```

Each annotation file lists the objects in its picture. For each one: what it is (`class`) and where it is (`box`):

```yaml
objects:
  - class: cat
    box: [120, 40, 260, 400]
  - class: dog
    box: [300, 60, 380, 410]
```

The four numbers of a box are the **left, top, right and bottom** edges, in pixels, counted from the top-left corner of the
picture. A picture with nothing in it gets `objects: []`.

Then:

```python
data = vanilla.data.load("my-data/")
```

vanilla finds the class names by itself (here `cat` and `dog`), so there is no list to keep up to date. If a picture has no
annotation, or the other way round, the error names the file.

`.png`, `.jpg` and `.jpeg` pictures work, of any size.

## The three parts of a dataset

vanilla splits every dataset into three parts, always the same way, so that runs can be compared:

```python
data.train      # 70%: the pictures it learns from
data.val        # 20%: checked after every epoch, to keep the best version
data.test       # 10%: kept back for a final, honest score
data.all        # everything
```

[Why three?](basics.html#why-the-examples-are-split-three-ways)

## Looking at one example

```python
sample = data.train[0]
sample["image"]       # the picture (numpy.asarray(sample["image"]) makes it an array)
sample["labels"]      # ['circle', 'square']
sample["boxes"]       # [(class, x1, y1, x2, y2), ...] with coordinates from 0 to 1
```

## In more detail

- `vanilla.data.load(path, split=(0.8, 0.1, 0.1), seed=1)` changes the shares and the shuffle.
- `vanilla.data.datasets()` lists the built-in sets and which are already downloaded; `vanilla.data.fetch("vn:pennfudan")` downloads
  one ahead of time.
- Built-in sets are kept in `~/.cache/vanilla/datasets`; set `VANILLA_DATASETS` to keep them elsewhere. Downloads are checked against
  a SHA-256 checksum and continue where they stopped.
- Annotation files may have comments, quoted names (`class: "traffic light"`), the short form `- {class: cat, box: [1, 2, 30, 40]}`,
  and other keys, which are ignored. Anything else is an error that names the file and line.
