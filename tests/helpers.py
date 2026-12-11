"""Helpers shared by the tests: deterministic data, toy networks, losses."""

import random

from recompute import Layer, Network
from recompute.dtype import BF16, FP16


def make_batches(seed, num_microbatches, tokens, dim, scale=1.0):
    rng = random.Random(seed)
    return [
        [rng.uniform(-scale, scale) for _ in range(tokens * dim)]
        for _ in range(num_microbatches)
    ]


def make_layers(num_layers, dim, seed=0, dropout_p=0.1, drop_path_p=0.05,
                norm_every=2, monitor=True, mixed_dtypes=True):
    rng = random.Random(seed)
    layers = []
    for i in range(num_layers):
        dtype = BF16
        if mixed_dtypes:
            dtype = BF16 if i % norm_every else FP16
        layers.append(Layer(
            i, dim=dim, dtype=dtype,
            dropout_p=dropout_p, drop_path_p=drop_path_p,
            use_norm=(i % norm_every == 0),
            use_monitor=monitor and (i % 3 != 2),
        ))
        # vary the parameters a little so layers are not identical
        layers[-1].w = [1.0 + 0.01 * rng.random() for _ in range(dim)]
        layers[-1].gamma = [1.0 + 0.01 * rng.random() for _ in range(dim)]
        layers[-1].beta = [0.001 * rng.random() for _ in range(dim)]
        layers[-1].b = 0.001 * rng.random()
    return layers


def mean_loss(out, mb_index):
    n = len(out)
    total = 0.0
    for v in out:
        total += v
    return total / n, [1.0 / n] * n


def make_net(num_layers=12, dim=8, seed=0, task_seed=7, **kw):
    return Network(make_layers(num_layers, dim, seed=seed, **kw),
                   rng_task_seed=task_seed)


def run_steps(net, batches, steps, **step_kw):
    reports = []
    for _ in range(steps):
        reports.append(net.step(batches, loss=mean_loss, **step_kw))
    return reports


def trace(net):
    """Everything that must match bit for bit between modes."""
    return {
        "layers": [layer.state_dict() for layer in net.layers],
        "step": net._step_number,
    }
