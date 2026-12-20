# Training

**Training** is how a detector learns: it looks at the training pictures, compares its answers with the right ones, and adjusts
itself a little. One pass over all the pictures is an **epoch**. See [Object detection, explained](basics.html) if these words are new.

## One line

```python
model.train(data.train, validation=data.val, epochs=30)
```

That's all you need. vanilla chooses the settings that usually matter (how big each adjustment is, how to vary the pictures, when to
stop) and prints its progress:

```text
lr      auto 0.0016 (range test 1e-05 -> 1 over 100 steps: learning starts at 0.00052, lowest loss at 0.031)
train   210 images, val 60 | cpu (x86_64, avx, 2 threads) | batch 16 | adamw lr 0.0016 | 98,440 trainable params
Epoch 1/30: 100%|████████████████████| 14/14 [00:01<00:00, 9.54it/s, train_loss=7.076, val_loss=7.164, mAP50=0.0254, mAP50-95=0.007309]
...
Epoch 30/30: 100%|████████████████████| 14/14 [00:01<00:00, 9.90it/s, train_loss=3.314, val_loss=2.901, mAP50=0.8194, mAP50-95=0.619]
best    epoch 29: val_loss=2.908, mAP50=0.8195, mAP50-95=0.6219 (the model has these weights)
```

## Reading the output

- **`train_loss`** is how wrong it is on the training pictures. It should go down.
- **`val_loss`** is the same on the validation pictures, which it does not learn from. If it stops going down while `train_loss` keeps
  falling, the model is starting to memorise instead of learn.
- **`mAP50`** is the score on the validation pictures, from 0 (useless) to 1 (perfect).
- **`best`**: at the end, the model keeps the weights of its best epoch, not just the last one.

Want a picture of the losses? Add `graph=True` and the curves are drawn in the terminal.

## How many epochs?

Start with 30 to 100. More epochs help until the validation score stops improving. You don't have to guess exactly: with validation
pictures, training stops by itself when the score has not improved for 30 epochs, and keeps the best version anyway.

## Saving progress while it trains

Long runs should keep checkpoints:

```python
model.train(data.train, validation=data.val, epochs=120, checkpoints="runs/main")
```

`runs/main/last.vn` is updated every epoch (and every ten minutes), and `best.vn` whenever the score improves. If training is
interrupted (Ctrl+C, a crash, a closed laptop), **run the same script again** and it continues where it stopped, with exactly the same
result as if it had never stopped. Or continue in one line:

```python
vanilla.train("runs/main/last.vn", data)
```

## In more detail

### What vanilla does for you

- **The learning rate** (how big each adjustment is) comes from a short *range test* before the first epoch: it tries rates from
  tiny to huge and picks one where learning is fast but stable. Later the rate warms up, follows a cosine curve down, and is halved
  whenever the validation loss stalls.
- **Augmentation**: every picture is randomly flipped, scaled, moved and recoloured a little each time, so the model sees more
  variety than the dataset has.
- **Averaged weights (EMA)**: the weights that are checked and saved are a running average, which is steadier than the latest step.
- **Early stopping**: no better score or loss for 30 epochs ends the run.

### Changing the settings

Every setting has a name. Change any of them:

```python
model.train(data.train, validation=data.val, epochs=50,
            batchSize=32, learningRate=2e-3, optimizer="sgd",
            augment={"flip": 0},             # e.g. digits must not be mirrored
            patience=50,                     # early stopping; None turns it off
            graph=True)                      # draw the loss curves in the terminal
```

| Setting | Default | |
|---|---|---|
| `batch_size` | 16 | pictures per step |
| `learning_rate` | `"auto"` | a number turns the range test off |
| `optimizer` | `"adamw"` | or `"sgd"` |
| `augment` | `True` | `False`, or a dict that changes `flip`, `scale`, `translate`, `brightness`, `contrast`, `saturation` |
| `patience` | 30 | epochs without improvement before stopping |
| `qat` | `None` | train for smaller weights: see [Quantization](quantization.html) |

Both snake_case (`batch_size`) and camelCase (`batchSize`) work. Every option is in the [reference](reference.html#modeltraintrain-validationnone).

### Memory

Pictures are decoded once and kept in memory when they fit in half of it; otherwise a shuffled part at a time (`mode="chunk"`).
The batches are the same either way.
