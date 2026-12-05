"""JAX models: light 1D-CNN and heavy dilated 1D-CNN (TCN) over packet prefixes.

Inputs are RAW physical tensors (dirs, sizes in bytes, iats in ms); the feature
map is applied inside forward(), so attack gradients reach bytes and ms.
Feature channels per packet: [dir, size/MTU, standardized log1p(iat)].
Params are plain pytrees (dicts of jnp arrays).
"""
from __future__ import annotations

import jax
import jax.numpy as jnp
from jax import lax
import numpy as np

MTU = 1500.0


def features(dirs, sizes, iats, mask, log_mean, log_std):
    size_f = sizes / MTU
    iat_f = (jnp.log1p(jnp.clip(iats, 0)) - log_mean) / log_std
    x = jnp.stack([dirs, size_f, iat_f], axis=1)          # (B, 3, L)
    return x * mask[:, None, :]


def _conv(x, w, b, dilation=1):
    # x: (B, Cin, L), w: (Cout, Cin, K)
    y = lax.conv_general_dilated(
        x, w, window_strides=(1,), padding="SAME",
        rhs_dilation=(dilation,), dimension_numbers=("NCH", "OIH", "NCH"))
    return y + b[None, :, None]


def _init_conv(key, cout, cin, k):
    import jax.random as jr
    w = jr.normal(key, (cout, cin, k)) * np.sqrt(2.0 / (cin * k))
    b = jnp.zeros(cout)
    return dict(w=w, b=b)


def init_light(key, n_classes, channels=64):
    import jax.random as jr
    ks = jr.split(key, 4)
    return dict(kind="light",
                c1=_init_conv(ks[0], channels, 3, 5),
                c2=_init_conv(ks[1], channels, channels, 3),
                c3=_init_conv(ks[2], channels, channels, 3),
                head=dict(w=jr.normal(ks[3], (channels, n_classes)) * 0.1, b=jnp.zeros(n_classes)))


def init_heavy(key, n_classes, channels=96):
    import jax.random as jr
    ks = jr.split(key, 6)
    return dict(kind="heavy", dilations=(1, 2, 4, 8),
                c1=_init_conv(ks[0], channels, 3, 3),
                c2=_init_conv(ks[1], channels, channels, 3),
                c3=_init_conv(ks[2], channels, channels, 3),
                c4=_init_conv(ks[3], channels, channels, 3),
                head=dict(w=jr.normal(ks[4], (channels, n_classes)) * 0.1, b=jnp.zeros(n_classes)))


def forward(params, dirs, sizes, iats, mask, N, log_mean, log_std):
    dirs, sizes, iats, mask = (t[:, :N] for t in (dirs, sizes, iats, mask))
    x = features(dirs, sizes, iats, mask, log_mean, log_std)
    if params["kind"] == "light":
        h = jax.nn.relu(_conv(x, **params["c1"]))
        h = jax.nn.relu(_conv(h, **params["c2"]))
        h = jax.nn.relu(_conv(h, **params["c3"]))
    else:
        d = params["dilations"]
        h = jax.nn.relu(_conv(x, **params["c1"], dilation=d[0]))
        h = jax.nn.relu(_conv(h, **params["c2"], dilation=d[1]))
        h = jax.nn.relu(_conv(h, **params["c3"], dilation=d[2]))
        h = jax.nn.relu(_conv(h, **params["c4"], dilation=d[3]))
    m = mask[:, None, :]
    pooled = (h * m).sum(-1) / jnp.clip(m.sum(-1), 1)      # (B, C)
    return pooled @ params["head"]["w"] + params["head"]["b"]


def flops(params, N):
    """Rough multiply-add count per flow."""
    def conv_flops(p):
        cout, cin, k = p["w"].shape
        return N * cout * cin * k
    tot = conv_flops(params["c1"]) + conv_flops(params["c2"]) + conv_flops(params["c3"])
    if params["kind"] == "heavy":
        tot += conv_flops(params["c4"])
    c = params["head"]["w"].shape[0]
    tot += c * params["head"]["w"].shape[1]
    return float(tot)
