"""Training (hand-rolled Adam), cascade threshold, cost and metrics — JAX."""
from __future__ import annotations

import functools

import jax
import jax.numpy as jnp
import numpy as np
from sklearn.metrics import f1_score

import jmodels as JM


def ce_loss(params, batch, N, lm, ls):
    logits = JM.forward(params, batch["dirs"], batch["sizes"], batch["iats"], batch["mask"], N, lm, ls)
    logp = jax.nn.log_softmax(logits)
    return -jnp.take_along_axis(logp, batch["y"][:, None], axis=1).mean()


def _adam_init(params):
    return (jax.tree_util.tree_map(jnp.zeros_like, params),
            jax.tree_util.tree_map(jnp.zeros_like, params), 0)


def _adam_step(params, grads, state, lr=1e-3, b1=0.9, b2=0.999, eps=1e-8):
    m, v, t = state; t += 1
    m = jax.tree_util.tree_map(lambda mm, g: b1 * mm + (1 - b1) * g, m, grads)
    v = jax.tree_util.tree_map(lambda vv, g: b2 * vv + (1 - b2) * g * g, v, grads)
    mh = jax.tree_util.tree_map(lambda mm: mm / (1 - b1 ** t), m)
    vh = jax.tree_util.tree_map(lambda vv: vv / (1 - b2 ** t), v)
    params = jax.tree_util.tree_map(lambda p, mm, vv: p - lr * mm / (jnp.sqrt(vv) + eps), params, mh, vh)
    return params, (m, v, t)


def train(params, tr, va, N, lm, ls, epochs=12, bs=256, lr=1e-3, tag=""):
    # keep non-array fields (kind, dilations) out of differentiation
    static = {k: params[k] for k in params if not isinstance(params[k], dict)}
    arr = {k: v for k, v in params.items() if isinstance(v, dict)}

    def loss_on_arr(arr, batch):
        full = {**static, **arr}
        return ce_loss(full, batch, N, lm, ls)

    gfun = jax.jit(jax.value_and_grad(loss_on_arr))
    state = _adam_init(arr)
    n = len(tr["y"]); best, best_arr = -1.0, arr
    rng = np.random.default_rng(0)
    for ep in range(epochs):
        perm = rng.permutation(n)
        for i in range(0, n, bs):
            idx = perm[i:i + bs]
            batch = {k: tr[k][idx] for k in tr}
            _, grads = gfun(arr, batch)
            arr, state = _adam_step(arr, grads, state, lr=lr)
        va_acc = accuracy({**static, **arr}, va, N, lm, ls)
        if va_acc > best:
            best, best_arr = va_acc, jax.tree_util.tree_map(lambda x: x, arr)
        print(f"[train {tag}] epoch {ep+1}/{epochs} val_acc={va_acc:.3f}")
    return {**static, **best_arr}


def logits_batched(params, batch, N, lm, ls, bs=2048):
    outs = []
    n = len(batch["y"])
    for i in range(0, n, bs):
        sl = slice(i, i + bs)
        outs.append(np.asarray(JM.forward(params, batch["dirs"][sl], batch["sizes"][sl],
                                          batch["iats"][sl], batch["mask"][sl], N, lm, ls)))
    return np.concatenate(outs)


def accuracy(params, batch, N, lm, ls):
    return float((logits_batched(params, batch, N, lm, ls).argmax(1) == np.asarray(batch["y"])).mean())


def softmax_np(z):
    z = z - z.max(1, keepdims=True)
    e = np.exp(z); return e / e.sum(1, keepdims=True)


def choose_threshold(light, va, N, lm, ls, target=0.10):
    conf = softmax_np(logits_batched(light, va, N, lm, ls)).max(1)
    return float(np.quantile(conf, target))


def cascade_metrics(light, heavy, batch, tau, Nl, Nh, lm, ls, never_escalate=False):
    ll = logits_batched(light, batch, Nl, lm, ls)
    conf = softmax_np(ll).max(1); pred = ll.argmax(1)
    escalate = np.zeros_like(conf, bool) if never_escalate else (conf < tau)
    if escalate.any():
        idx = np.where(escalate)[0]
        sub = {k: batch[k][idx] for k in ("dirs", "sizes", "iats", "mask", "y")}
        pred[idx] = logits_batched(heavy, sub, Nh, lm, ls).argmax(1)
    y = np.asarray(batch["y"])
    er = float(escalate.mean())
    return dict(acc=float((pred == y).mean()), f1=float(f1_score(y, pred, average="macro")),
                escalation=er, cost_mflops=(JM.flops(light, Nl) + er * JM.flops(heavy, Nh)) / 1e6)
