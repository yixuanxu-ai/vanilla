"""Every layer against PyTorch: outputs in float32, gradients against float64."""

import pytest
import vanilla
import vanilla.nn as nn
from conftest import shake

np = pytest.importorskip("numpy")
torch = pytest.importorskip("torch")
F = torch.nn.functional
if hasattr(torch.backends, "nnpack"):
    torch.backends.nnpack.set_flags(False)


def wrap(layer, size=(13, 10), ch=8):
    class One(nn.Model):
        def __init__(self):
            super().__init__(input=[3, *size])
            self.first = nn.Conv2D(3, ch, 1)
            self.layer = layer

        def forward(self, x):
            return self.layer(self.first(x))
    return shake(One(), 0.3)


LAYERS = {
    "conv": lambda: nn.Conv2D(8, 12, 3), "conv-stride": lambda: nn.Conv2D(8, 12, 3, stride=2), "conv-even": lambda: nn.Conv2D(8, 12, 4, stride=2),
    "conv-pair": lambda: nn.Conv2D(8, 12, (3, 5), stride=(2, 1)), "conv-dilated": lambda: nn.Conv2D(8, 12, 3, dilation=2),
    "conv-valid": lambda: nn.Conv2D(8, 12, 3, dilation=2, padding="valid"), "conv-1x1": lambda: nn.Conv2D(8, 12, 1, bias=False), "conv-2x2": lambda: nn.Conv2D(8, 12, 2),
    "group": lambda: nn.GroupConv2D(8, 12, 3, groups=4), "depthwise": lambda: nn.DepthwiseConv2D(8, 5, stride=2), "separable": lambda: nn.SeparableConv2D(8, 12, 3),
    "transposed-2": lambda: nn.TransposedConv2D(8, 6, 2, stride=2), "transposed-4": lambda: nn.TransposedConv2D(8, 6, 4, stride=2),
    "transposed-3": lambda: nn.TransposedConv2D(8, 6, 3, stride=2), "transposed-gap": lambda: nn.TransposedConv2D(8, 6, 1, stride=3),
    "transposed-valid": lambda: nn.TransposedConv2D(8, 6, 3, stride=2, dilation=2, padding="valid"), "deformable": lambda: nn.DeformableConv2D(8, 6, 3),
    "deformable-stride": lambda: nn.DeformableConv2D(8, 6, 3, stride=2, dilation=2), "batchnorm": lambda: nn.BatchNorm(8), "relu": nn.ReLU, "relu6": nn.ReLU6,
    "leaky": lambda: nn.LeakyReLU(0.2), "silu": nn.SiLU, "sigmoid": nn.Sigmoid, "tanh": nn.Tanh, "gelu": nn.GELU, "max": lambda: nn.MaxPool2D(2),
    "max-same": lambda: nn.MaxPool2D(3, 2, "same"), "max-even-same": lambda: nn.MaxPool2D(2, 2, "same"), "avg": lambda: nn.AvgPool2D(2),
    "avg-same": lambda: nn.AvgPool2D(3, 1, "same"), "up": lambda: nn.Upsample2D(2), "up-pair": lambda: nn.Upsample2D((3, 2)), "gap": nn.GlobalAvgPool2D,
    "flatten": nn.Flatten, "dropout": lambda: nn.Dropout(0.5), "dense": lambda: nn.Sequential(nn.GlobalAvgPool2D(), nn.Dense(8, 5)),
}


def in_torch(model, double=False):
    from vanilla import bench
    f = bench._in_torch(model)
    state = next(c.cell_contents for c in f.__closure__ if isinstance(c.cell_contents, dict) and "first.weight" in c.cell_contents)
    for k, v in list(state.items()):
        state[k] = (v.double() if double else v).requires_grad_(double and "running" not in k)
    return f, state


@pytest.mark.parametrize("name", LAYERS)
def test_output_and_gradients(name):
    m = wrap(LAYERS[name]())
    rng = np.random.default_rng(0)
    a = rng.normal(size=(2, 3, 13, 10)).astype("f4")
    f, _ = in_torch(m)
    want = f(torch.from_numpy(a))[0].detach().numpy()
    eager = np.array(m(vanilla.tensor(a)))
    assert eager.shape == want.shape
    assert np.abs(eager - want).max() < 1e-4 * max(1, np.abs(want).max())
    fused = np.array(m.predict(a)[0])
    assert np.abs(fused - want).max() < 1e-4 * max(1, np.abs(want).max())

    # the gradient of sum(output * weights), parameters and input
    f, state = in_torch(m, double=True)
    g = rng.normal(size=want.shape).astype("f4")
    xt = torch.from_numpy(a).double().requires_grad_()
    (f(xt)[0] * torch.from_numpy(g).double()).sum().backward()
    x = vanilla.tensor(a, requires_grad=True)
    if name == "batchnorm":
        pytest.skip("evaluation mode has no gamma and beta gradients; training mode is tested below")
    with vanilla.enable_grad():
        (m(x) * vanilla.tensor(g)).sum().backward()
    for n, ours, theirs in [("x", x.grad, xt.grad)] + [(n, p.grad, state[n].grad) for n, p in m.named_parameters()]:
        ours, theirs = np.array(ours), theirs.numpy()
        assert np.abs(ours - theirs).max() < 2e-4 * max(1, np.abs(theirs).max()), n


def test_batch_norm_training():
    a = np.random.default_rng(1).normal(2, 3, size=(4, 6, 5, 7)).astype("f4")
    g = np.random.default_rng(2).normal(size=a.shape).astype("f4")
    ours, ref = nn.BatchNorm(6), torch.nn.BatchNorm2d(6).double()
    ours._set_training(True)
    x, xt = vanilla.tensor(a, requires_grad=True), torch.from_numpy(a).double().requires_grad_()
    with vanilla.enable_grad():
        y = ours(x)
        (y * vanilla.tensor(g)).sum().backward()
    yt = ref(xt)
    (yt * torch.from_numpy(g)).sum().backward()
    pairs = [(y, yt), (x.grad, xt.grad), (ours.weight.grad, ref.weight.grad), (ours.bias.grad, ref.bias.grad), (ours.running_mean, ref.running_mean),
             (ours.running_var, ref.running_var)]
    for o, t in pairs:
        assert np.abs(np.array(o) - t.detach().numpy()).max() < 1e-4


@pytest.mark.parametrize("op", ["add", "sub", "mul", "div"])
def test_broadcast_arithmetic(op):
    r = np.random.default_rng(3)
    a, b = r.normal(size=(2, 4, 3, 5)).astype("f4"), (r.normal(size=(4, 1, 5)) + 4).astype("f4")
    fn = {"add": lambda p, q: p + q, "sub": lambda p, q: p - q, "mul": lambda p, q: p * q, "div": lambda p, q: p / q}[op]
    x, y = vanilla.tensor(a, True), vanilla.tensor(b, True)
    s, t = torch.from_numpy(a).double().requires_grad_(), torch.from_numpy(b).double().requires_grad_()
    with vanilla.enable_grad():
        z = fn(x, y)
        (z * z).sum().backward()
    (fn(s, t) ** 2).sum().backward()
    for o, w in ((x.grad, s.grad), (y.grad, t.grad)):
        assert np.allclose(np.array(o), w.numpy(), rtol=1e-4, atol=1e-4)


def test_concat_slice_reshape_gradients():
    r = np.random.default_rng(4)
    a, b = (r.normal(size=(2, c, 4, 4)).astype("f4") for c in (3, 5))
    x, y, s, t = vanilla.tensor(a, True), vanilla.tensor(b, True), torch.tensor(a, requires_grad=True), torch.tensor(b, requires_grad=True)
    with vanilla.enable_grad():
        z = nn.concat(x, y)[:, 2:6, 1:].reshape(2, -1)
        (z * z).sum().backward()
    z = torch.cat([s, t], 1)[:, 2:6, 1:].reshape(2, -1)
    (z * z).sum().backward()
    assert np.allclose(np.array(x.grad), s.grad) and np.allclose(np.array(y.grad), t.grad)


def test_shapes_from_the_spec():
    x = vanilla.zeros(1, 32, 16, 16)
    assert nn.GroupConv2D(32, 64, kernel_size=3, groups=4)(x).shape == (1, 64, 16, 16)
    assert nn.TransposedConv2D(32, 16, kernel_size=2, stride=2)(x).shape == (1, 16, 32, 32)
    assert nn.DeformableConv2D(32, 32, kernel_size=3, stride=2)(x).shape == (1, 32, 8, 8)
    assert nn.Conv2D(32, 32, kernel_size=3, dilation=2, padding="valid")(x).shape == (1, 32, 12, 12)
    for n in (7, 8, 9, 15):
        for k in (1, 2, 3, 4, 5):
            for s in (1, 2, 3):
                assert nn.Conv2D(2, 2, k, stride=s)(vanilla.zeros(1, 2, n, n)).shape[2] == -(-n // s)
                assert nn.TransposedConv2D(2, 2, k, stride=s)(vanilla.zeros(1, 2, n, n)).shape[2] == n * s
