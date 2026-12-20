# Fine-tuning

Training from scratch needs many pictures. **Fine-tuning** starts from a model that is already trained and teaches it something
new, such as your own kind of street photos or a new class. It needs fewer pictures and less time.

## Start from a trained model

```python
base = vanilla.load("runs/main/best.vn")
mine = vanilla.data.load("data/my-street/")

base.fineTune(mine.train, validation=mine.val, epochs=30)
```

It works like [training](training.html), with gentler settings: the learning rate is kept low (at most 0.001) so that what the model
already knows is refined, not overwritten.

## Freezing parts of the model

The early layers of a detector find general things (edges, textures) that are useful for any picture. You can **freeze** them, so
that only the later layers learn. That is faster and helps when you have few pictures:

```python
base.fineTune(mine.train, validation=mine.val, epochs=30, freeze=["backbone"])
```

The names are the ones `model.summary()` prints (`backbone`, `backbone.0`, `neck`, `head`...). Frozen layers stay exactly the same.

## New classes

If your data has different classes, the model adapts: classes it already knows keep what they learnt, and new ones start from
zero.

## In more detail

`fineTune` takes every option of `train`, plus `freeze=`. It starts a new history; its default is 30 epochs.
