"""One block of the network, with every stochastic / stateful feature the
checkpointing scheme has to keep stable.

A layer computes, in this order:

1. cast the input to the layer's compute dtype (mixed precision per layer),
2. affine transform ``w * x + b``,
3. normalisation with running statistics, if the layer has them,
4. dropout, if enabled,
5. stochastic depth: with probability ``drop_path`` the whole layer is
   skipped and the input passes through,
6. cast the output to the compute dtype,
7. the activation norm monitor hook, if enabled.

Steps 3, 4 and 7 have side effects.  ``side_effects=False`` performs the
same arithmetic but updates nothing and fires no hook; the recomputation
pass uses exactly that flag, which is what makes a replayed segment produce
the identical numbers while leaving the running statistics and monitor
counts updated exactly once per microbatch.

The random choices come from generators handed in by the caller.  They are
counter based (see :mod:`recompute.rng`), so handing a recomputed layer the
same ``(step, microbatch, layer, purpose)`` key reproduces the first pass
even though the generator object is brand new.
"""

from . import dtype as _dt
from .rng import PURPOSE_DROPOUT, PURPOSE_STOCHASTIC_DEPTH
from .tensor import l2_norm

NORM_MOMENTUM = 0.1
NORM_EPS = 1e-5


class Layer:
    def __init__(self, index, dim, dtype="bf16", dropout_p=0.0,
                 drop_path_p=0.0, use_norm=False, use_monitor=False,
                 momentum=NORM_MOMENTUM, eps=NORM_EPS):
        self.index = index
        self.dim = dim
        self.dtype = dtype
        self.dropout_p = float(dropout_p)
        self.drop_path_p = float(drop_path_p)
        self.use_norm = bool(use_norm)
        self.use_monitor = bool(use_monitor)
        self.momentum = momentum
        self.eps = eps

        # parameters (fp32 master copies, as mixed precision training keeps)
        self.w = [1.0] * dim
        self.b = 0.0
        self.gamma = [1.0] * dim
        self.beta = [0.0] * dim

        # running statistics (buffers, not parameters)
        self.running_mean = [0.0] * dim
        self.running_var = [1.0] * dim
        self.stats_updates = 0

        # monitor hook state
        self.monitor_calls = 0
        self.monitor_norm_sum = 0.0

    # ------------------------------------------------------------------
    # forward
    # ------------------------------------------------------------------
    def forward(self, x, tokens, rng_dropout, rng_depth, side_effects):
        """Return ``(y, ctx)``; ``x`` and ``y`` are fp32 flat lists.

        ``ctx`` holds everything :meth:`backward` needs.  When
        ``side_effects`` is false neither the running statistics nor the
        monitor counters change.
        """
        dim = self.dim
        n = tokens * dim

        # stochastic depth is decided first: a skipped layer does not touch
        # its other random draws, and both passes make the same decision.
        skipped = self.drop_path_p > 0.0 and rng_depth.bernoulli(self.drop_path_p)

        if skipped:
            ctx = {"skipped": True}
            return list(x), ctx

        # 1. mixed precision input cast
        xin = _dt.cast_vector(x, self.dtype)

        # 2. affine
        pre = [0.0] * n
        for t in range(tokens):
            base = t * dim
            for c in range(dim):
                pre[base + c] = xin[base + c] * self.w[c] + self.b

        # 3. normalisation
        yhat = None
        var = None
        if self.use_norm:
            yhat, mu, var = self._normalise_stats(pre, tokens)
            pre = [0.0] * n
            for t in range(tokens):
                base = t * dim
                for c in range(dim):
                    pre[base + c] = yhat[base + c] * self.gamma[c] + self.beta[c]
            if side_effects:
                self._update_running(mu, var)

        # 4. dropout
        mask = None
        if self.dropout_p > 0.0:
            scale = 1.0 / (1.0 - self.dropout_p)
            mask = [0.0] * n
            for i in range(n):
                if rng_dropout.random() >= self.dropout_p:
                    mask[i] = scale
                pre[i] *= mask[i]

        # 6. output cast
        y = _dt.cast_vector(pre, self.dtype)

        # 7. monitor hook (fires once per layer per microbatch)
        if self.use_monitor and side_effects:
            self.monitor_calls += 1
            self.monitor_norm_sum += l2_norm(y)

        ctx = {
            "skipped": False,
            "xin": xin,
            "yhat": yhat,
            "var": var,
            "mask": mask,
            "tokens": tokens,
        }
        return y, ctx

    def _normalise_stats(self, pre, tokens):
        dim = self.dim
        yhat = [0.0] * (tokens * dim)
        mu = [0.0] * dim
        var = [0.0] * dim
        for c in range(dim):
            s = 0.0
            for t in range(tokens):
                s += pre[t * dim + c]
            m = s / tokens
            ss = 0.0
            for t in range(tokens):
                d = pre[t * dim + c] - m
                ss += d * d
            v = ss / tokens
            mu[c] = m
            var[c] = v
            inv = 1.0 / ((v + self.eps) ** 0.5)
            for t in range(tokens):
                yhat[t * dim + c] = (pre[t * dim + c] - m) * inv
        return yhat, mu, var

    def _update_running(self, mu, var):
        m = self.momentum
        for c in range(self.dim):
            self.running_mean[c] = (1.0 - m) * self.running_mean[c] + m * mu[c]
            self.running_var[c] = (1.0 - m) * self.running_var[c] + m * var[c]
        self.stats_updates += 1

    # ------------------------------------------------------------------
    # backward
    # ------------------------------------------------------------------
    def backward(self, grad_y, ctx, grads):
        """Accumulate parameter gradients into ``grads``; return grad_x.

        ``grads`` is a dict with keys ``w`` (list), ``b``, ``gamma`` (list),
        ``beta``.  Statistics are treated as constants, so the backward
        pass has no side effects beyond the gradient accumulators.
        """
        dim = self.dim
        if ctx.get("skipped"):
            return list(grad_y)

        tokens = ctx["tokens"]
        n = tokens * dim
        g = list(grad_y)  # cast is straight-through

        # dropout: y = pre * mask
        if ctx["mask"] is not None:
            mask = ctx["mask"]
            for i in range(n):
                g[i] *= mask[i]

        # normalisation + affine:  y = gamma * yhat + beta
        g_affine = g
        if self.use_norm:
            yhat = ctx["yhat"]
            var = ctx["var"]
            gw = grads["gamma"]
            gb = grads["beta"]
            g_affine = [0.0] * n
            for c in range(dim):
                inv = 1.0 / ((var[c] + self.eps) ** 0.5)
                gamma = self.gamma[c]
                sum_g = 0.0
                sum_gy = 0.0
                for t in range(tokens):
                    i = t * dim + c
                    gi = g[i]
                    gw[c] += gi * yhat[i]
                    gb[c] += gi
                    gh = gi * gamma
                    sum_g += gh
                    sum_gy += gh * yhat[i]
                mean_g = sum_g / tokens
                mean_gy = sum_gy / tokens
                for t in range(tokens):
                    i = t * dim + c
                    gh = g[i] * gamma
                    g_affine[i] = inv * (gh - mean_g - yhat[i] * mean_gy)

        # linear: pre = xin * w + b
        xin = ctx["xin"]
        gw = grads["w"]
        gb_scalar = 0.0
        gx = [0.0] * n
        for t in range(tokens):
            base = t * dim
            for c in range(dim):
                i = base + c
                gi = g_affine[i]
                gw[c] += gi * xin[i]
                gb_scalar += gi
                gx[i] = gi * self.w[c]
        grads["b"] += gb_scalar
        return gx

    # ------------------------------------------------------------------
    def zero_grads(self):
        return {
            "w": [0.0] * self.dim,
            "b": 0.0,
            "gamma": [0.0] * self.dim,
            "beta": [0.0] * self.dim,
        }

    def apply_grads(self, grads, lr):
        for c in range(self.dim):
            self.w[c] -= lr * grads["w"][c]
            self.gamma[c] -= lr * grads["gamma"][c]
            self.beta[c] -= lr * grads["beta"][c]
        self.b -= lr * grads["b"]

    # ------------------------------------------------------------------
    # checkpointing
    # ------------------------------------------------------------------
    def state_dict(self):
        return {
            "w": list(self.w),
            "b": self.b,
            "gamma": list(self.gamma),
            "beta": list(self.beta),
            "running_mean": list(self.running_mean),
            "running_var": list(self.running_var),
            "stats_updates": self.stats_updates,
            "monitor_calls": self.monitor_calls,
            "monitor_norm_sum": self.monitor_norm_sum,
        }

    def load_state_dict(self, st):
        self.w = list(st["w"])
        self.b = st["b"]
        self.gamma = list(st["gamma"])
        self.beta = list(st["beta"])
        self.running_mean = list(st["running_mean"])
        self.running_var = list(st["running_var"])
        self.stats_updates = st["stats_updates"]
        self.monitor_calls = st["monitor_calls"]
        self.monitor_norm_sum = st["monitor_norm_sum"]


def build_layer_rngs(streams, layer_index):
    return (
        streams.rng_for(layer_index, PURPOSE_DROPOUT),
        streams.rng_for(layer_index, PURPOSE_STOCHASTIC_DEPTH),
    )
