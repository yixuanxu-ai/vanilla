# Object detection, explained

New to machine learning? This page explains the ideas behind vanilla in plain words. No maths needed.

## What an object detector does

You give it a picture. It gives back a list of the things it found, each with:

- a **box**: a rectangle around the thing, written as four numbers `x1, y1, x2, y2` (the top-left and bottom-right corners, in pixels),
- a **class**: what the thing is, such as `person` or `dog`,
- a **score**: how sure it is, from 0 to 1.

```text
photo.jpg  ->  person 0.91 at (120, 40, 260, 400)
               person 0.84 at (300, 60, 380, 410)
```

That is all a detector is. vanilla helps you make one, teach it, check how good it is, and use it.

## Where a detector's knowledge comes from

A new detector knows nothing: its answers are random. It learns from **examples**: pictures where a person has already drawn
the boxes and written the classes. A folder of such examples is a **dataset**.

**Training** means showing the detector those examples again and again. Each time, it compares its own answer with the right one
and nudges itself to be a little less wrong. One pass over all the examples is an **epoch**. Training usually takes tens to hundreds
of epochs.

The number that says "how wrong" is the **loss**. During training you watch it go down.

## Why the examples are split three ways

If you only ever test a detector on the pictures it learned from, it can look perfect while having just memorised them. So
vanilla splits a dataset into three parts:

| Part | Share | Used for |
|---|---|---|
| **train** | 70% | learning |
| **val** (validation) | 20% | checking progress after every epoch, and keeping the best version |
| **test** | 10% | a final, honest score on pictures it never saw |

## How good is it? mAP

A found box counts as **right** when it has the right class and covers the real object well: the overlap between the two boxes
must be at least half of their combined area (an **IoU** of 0.5).

- **Precision**: of the boxes it found, how many were right.
- **Recall**: of the real objects, how many it found.
- **mAP50** combines both into one number from 0 to 1. 0 is useless, 1 is perfect. The quickstart's detector gets about 0.8.
- **mAP50-95** is stricter: the boxes must also be tight.

## What a model is made of

A detector is a **model**: a chain of **layers**, each turning the picture into something more useful.

- A **convolution** (`nn.Conv2D`) slides small filters over the picture to find patterns: edges first, then shapes, then whole objects.
- A picture is three grids of numbers (red, green, blue): three **channels**. Layers produce more channels, each one a different pattern.
- A **stride** of 2 halves the width and height, so later layers see the bigger picture.
- The **detection head** (`nn.DetectionHead`) turns the patterns into boxes, classes and scores.

In vanilla you write a model as a Python class: the layers in `__init__`, the order they run in `forward()`. The
[Models](models.html) page shows how.

## The words in one table

| Word | Meaning |
|---|---|
| box | a rectangle around an object |
| class | what the object is |
| dataset | pictures with their boxes and classes |
| model | the detector: layers that turn a picture into boxes |
| training | learning from examples |
| epoch | one pass over the training pictures |
| batch | the few pictures (16 by default) it looks at in one step |
| loss | how wrong it is; goes down while it learns |
| learning rate | how big each nudge is; vanilla picks it for you |
| validation | checking on pictures it does not learn from |
| mAP | the score: 0 useless, 1 perfect |
| inference | using a trained detector on new pictures |
| checkpoint | a saved copy during training, so you can stop and continue |

Ready? The [Quickstart](quickstart.html) builds and trains a detector in about a minute.
