"""Recording what forward() does.

A model is run once on its declared input when it is created. The trace (which layer or
operation read which values) is what is saved in a .vnl file, exported to ONNX and compiled to
an inference plan, so none of those need your Python class.

Nodes are plain dicts: {"op", "in": [refs], "out": id, ...attributes}. A ref is a value id
(int), {"scalar": x}, {"param": path} or {"const": index}.
"""

_active = None


class Tracer:
    def __init__(self):
        self.nodes, self.count, self.consts, self.paused = [], 0, [], 0

    def new(self, t):
        self.count += 1
        t._ref = (self, self.count)
        return self.count

    def ref(self, v):
        if isinstance(v, float):
            return {"scalar": v}
        if v._ref is not None and v._ref[0] is self:
            return v._ref[1]
        if v._owner is not None:
            return {"param": v}          # resolved to a path when the trace is finished
        self.consts.append(v)
        return {"const": len(self.consts) - 1}

    def __enter__(self):
        global _active
        self._before, _active = _active, self
        return self

    def __exit__(self, *_):
        global _active
        _active = self._before


def op(name, inputs, out, **attrs):
    t = _active
    if t is not None and not t.paused:
        t.nodes.append({"op": name, "in": [t.ref(x) for x in inputs], "out": t.new(out), **attrs})


def layer(block, run, x):
    """Run a primitive layer, recording it as one node."""
    t = _active
    if t is None or t.paused:
        return run(x)
    ref = t.ref(x)
    t.paused += 1
    try:
        y = run(x)
    finally:
        t.paused -= 1
    t.nodes.append({"op": "layer", "layer": block, "in": [ref], "out": t.new(y)})
    return y
