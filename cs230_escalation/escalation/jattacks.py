"""Escalation perturbations against the light model — JAX gradients.

Threat model (realizable): only initiator packets (dir=+1) change; each may be
padded (delta_size>=0, capped at MTU) or delayed (delta_iat>=0 ms); never shrunk,
dropped, reordered or injected. Budgets: total padding <= eps_s * initiator bytes,
total delay <= eps_t ms. Objective: lower the light model's top-2 logit margin
below the escalation gate so the flow is sent to the heavy path. Labels unchanged.
"""
from __future__ import annotations

import functools

import jax
import jax.numpy as jnp
import numpy as np

import jmodels as JM

MTU = 1500.0


def _margin(logits):
    top2 = jax.lax.top_k(logits, 2)[0]
    return top2[:, 0] - top2[:, 1]


def _project(ds, dt, sizes, dirs, mask, eps_s, eps_t):
    own = (dirs > 0).astype(ds.dtype) * mask
    ds = jnp.clip(ds, 0) * own
    ds = jnp.minimum(ds, jnp.clip(MTU - sizes, 0))
    dt = jnp.clip(dt, 0) * own
    cap_s = eps_s * (sizes * own).sum(1, keepdims=True)
    tot_s = ds.sum(1, keepdims=True)
    ds = ds * jnp.where(tot_s > cap_s, cap_s / jnp.clip(tot_s, 1e-6), 1.0)
    tot_t = dt.sum(1, keepdims=True)
    dt = dt * jnp.where(tot_t > eps_t, eps_t / jnp.clip(tot_t, 1e-6), 1.0)
    return ds, dt


def constrained_pgd(light, batch, tau, Nl, lm, ls, eps_s=0.1, eps_t=50.0,
                    steps=30, alpha_s=30.0, alpha_t=10.0, kappa=0.0):
    dirs, sizes, iats, mask = (jnp.asarray(batch[k]) for k in ("dirs", "sizes", "iats", "mask"))

    def loss(ds, dt):
        logits = JM.forward(light, dirs, sizes + ds, iats + dt, mask, Nl, lm, ls)
        return jnp.clip(_margin(logits) - kappa, 0).sum()

    gfun = jax.jit(jax.grad(loss, argnums=(0, 1)))
    ds = jnp.zeros_like(sizes); dt = jnp.zeros_like(iats)
    for _ in range(steps):
        gds, gdt = gfun(ds, dt)
        ds = ds - alpha_s * jnp.sign(gds)
        dt = dt - alpha_t * jnp.sign(gdt)
        ds, dt = _project(ds, dt, sizes, dirs, mask, eps_s, eps_t)
    # integer bytes; re-evaluate on rounded flow. Lower bound is the original size
    # (a fixed 40-byte floor silently padded the few real packets below 40 bytes).
    s_adv = jnp.clip(jnp.round(sizes + ds), sizes, MTU)
    t_adv = iats + dt
    return dict(dirs=np.asarray(dirs), sizes=np.asarray(s_adv), iats=np.asarray(t_adv),
                mask=np.asarray(mask), y=batch["y"])


def random_pad_jitter(light, batch, tau, Nl, lm, ls, eps_s=0.1, eps_t=50.0, seed=0):
    rng = np.random.default_rng(seed)
    dirs = jnp.asarray(batch["dirs"]); sizes = jnp.asarray(batch["sizes"])
    iats = jnp.asarray(batch["iats"]); mask = jnp.asarray(batch["mask"])
    ds = jnp.asarray(rng.random(sizes.shape)) * jnp.clip(MTU - sizes, 0)
    dt = jnp.asarray(rng.random(iats.shape)) * eps_t
    ds, dt = _project(ds, dt, sizes, dirs, mask, eps_s, eps_t)
    s_adv = jnp.clip(jnp.round(sizes + ds), sizes, MTU)
    return dict(dirs=np.asarray(dirs), sizes=np.asarray(s_adv), iats=np.asarray(iats + dt),
                mask=np.asarray(mask), y=batch["y"])


def unconstrained_pgd(light, batch, tau, Nl, lm, ls, eps=0.3, steps=30, alpha=0.03):
    """Upper bound: L-inf on normalized size features, any packet, any sign.
    Not realizable on a network; bounds how far escalation can be pushed."""
    dirs = jnp.asarray(batch["dirs"]); s0 = jnp.asarray(batch["sizes"])
    iats = jnp.asarray(batch["iats"]); mask = jnp.asarray(batch["mask"])

    def loss(d):
        logits = JM.forward(light, dirs, s0 + d * MTU, iats, mask, Nl, lm, ls)
        return jnp.clip(_margin(logits), 0).sum()

    gfun = jax.jit(jax.grad(loss))
    d = jnp.zeros_like(s0)
    for _ in range(steps):
        d = jnp.clip(d - alpha * jnp.sign(gfun(d)), -eps, eps)
    s_adv = jnp.clip(s0 + d * MTU, 1, MTU) * mask
    return dict(dirs=np.asarray(dirs), sizes=np.asarray(s_adv), iats=np.asarray(iats),
                mask=np.asarray(mask), y=batch["y"])
