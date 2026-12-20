# Errors

When something is wrong, vanilla stops at once and tells you four things:

```text
error   Conv2D has no option 'kernel_szie'.
why     its options are in_ch, out_ch, kernel_size, stride, dilation, padding, bias.
fix     did you mean 'kernel_size'?
at      model.py:12
```

- **error**: what went wrong,
- **why**: the rule that was broken,
- **fix**: what to change,
- **at**: the line of *your* code that caused it.

## Common ones

**Channels that don't match.** A layer expects a different number of channels than it receives:

```text
error   Conv2D(16, 32): in_ch is 16, but the input has 3 channels.
why     the layer's in_ch must equal the channels of the tensor it receives.
fix     use nn.Conv2D(3, 32, ...), or change the layer before it to output 16 channels.
```

**A flat layer on a picture.** `Dense` works on a list of numbers, not a grid:

```text
error   Dense(32, 10) (fc): Dense needs a flat input, got (1, 32, 64, 64).
why     Dense multiplies a vector by a matrix.
fix     put nn.Flatten() or nn.GlobalAvgPool2D() before it.
```

**A missing annotation.** Every picture needs its `.yml` file:

```text
error   cat7.jpg has no annotation.
why     every image needs annotations/<name>.yml.
fix     create my-data/annotations/cat7.yml; with nothing in the picture: objects: []
```

**Typos in names** get a suggestion: `nn.Conv2d` → *did you mean nn.Conv2D?*

## Why mistakes show up early

When you create a model, vanilla runs it once on an empty picture of the declared `input` size. So a shape mistake appears when the
model is made, not hours into training.

## In more detail

- All errors are `vanilla.VanillaError`, more precisely one of `ShapeError`, `ConfigError`, `DataError`, `FormatError` or
  `EngineError`. Each has `.message`, `.why`, `.fix` and `.at`.
- Set `VANILLA_TRACEBACK=1` to see Python's full traceback as well.
