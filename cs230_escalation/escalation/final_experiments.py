"""Experiments for the final report. One JSON per seed in <out>/seed<k>.json.

  python final_experiments.py --h5 VNAT_Dataframe_release_1.h5 --out final/results --seeds 0 1 2 3 4 5

Per seed: clean models, cascade, all attacks at the default budget, channel
ablation (padding only / delay only), budget sweeps, tau operating points,
PGD step settings, per-class escalation, per-position perturbation profile,
black-box transfer from a surrogate, adversarial fine-tuning as a defense, and
(for --hyper-seeds) light-model N / width variants.
"""
from __future__ import annotations

import argparse, json, os, pickle, time, warnings

warnings.filterwarnings("ignore")

import numpy as np
import jax
import jax.numpy as jnp
import jax.random as jr
from jax import lax
from sklearn.metrics import f1_score

import data as D
import jmodels as JM
import jtrain as T
import jattacks as A
import jrun

MTU = 1500.0
NH = 32
EPS_S, EPS_T = 0.1, 50.0
PGD_TUNED = dict(steps=100, alpha_s=5.0, alpha_t=1.0)
PGD_DEFAULT = dict(steps=30, alpha_s=30.0, alpha_t=10.0)
KEYS = ("dirs", "sizes", "iats", "mask", "y")
K = len(D.CLASSES)


def to_np(p):
    return jax.tree_util.tree_map(lambda x: np.asarray(x) if hasattr(x, "shape") else x, p)


def cached(path, fn):
    if os.path.exists(path):
        with open(path, "rb") as f:
            return pickle.load(f)
    obj = to_np(fn())
    with open(path, "wb") as f:
        pickle.dump(obj, f)
    return obj


def npb(b):
    return {k: np.asarray(b[k]) for k in KEYS}


# ---------------------------------------------------------------- evaluation
def cascade_pred(light, heavy, b, tau, N, lm, ls):
    ll = T.logits_batched(light, b, N, lm, ls)
    conf = T.softmax_np(ll).max(1)
    lp = ll.argmax(1)
    pred = lp.copy()
    esc = conf < tau
    if esc.any():
        idx = np.where(esc)[0]
        sub = {k: np.asarray(b[k])[idx] for k in KEYS}
        pred[idx] = T.logits_batched(heavy, sub, NH, lm, ls).argmax(1)
    return pred, lp, esc


def summarize(pred, esc, y, cl, ch):
    er = float(esc.mean())
    return dict(acc=float((pred == y).mean()), f1=float(f1_score(y, pred, average="macro")),
                escalation=er, cost_mflops=(cl + er * ch) / 1e6)


class Evaluator:
    """Evaluates perturbed versions of one fixed batch against one cascade."""

    def __init__(self, light, heavy, batch, tau, N, lm, ls):
        self.light, self.heavy, self.batch, self.tau, self.N, self.lm, self.ls = light, heavy, batch, tau, N, lm, ls
        self.y = np.asarray(batch["y"])
        self.cl, self.ch = JM.flops(light, N), JM.flops(heavy, NH)
        self.pred0, self.lp0, self.esc0 = cascade_pred(light, heavy, batch, tau, N, lm, ls)
        self.clean = summarize(self.pred0, self.esc0, self.y, self.cl, self.ch)

    def __call__(self, adv, tau=None):
        pred, lp, esc = cascade_pred(self.light, self.heavy, adv, self.tau if tau is None else tau,
                                     self.N, self.lm, self.ls)
        m = summarize(pred, esc, self.y, self.cl, self.ch)
        m["light_flip"] = float((lp != self.lp0).mean())
        m["final_change"] = float((pred != self.pred0).mean())
        return m, esc


# ------------------------------------------------------------------- attacks
def cpgd(light, batch, N, lm, ls, eps_s=EPS_S, eps_t=EPS_T, **kw):
    cfg = dict(PGD_TUNED); cfg.update(kw)
    return A.constrained_pgd(light, batch, None, N, lm, ls, eps_s=eps_s, eps_t=eps_t, **cfg)


def random_first_n(batch, N, eps_s=EPS_S, eps_t=EPS_T, seed=0):
    """Informed random baseline: same budgets as constrained PGD, but all of the
    padding / delay is spent on the initiator packets the light model actually reads."""
    rng = np.random.default_rng(seed)
    b = npb(batch)
    dirs, sizes, iats, mask = b["dirs"], b["sizes"], b["iats"], b["mask"]
    own = (dirs > 0) * mask
    own_n = own.copy(); own_n[:, N:] = 0
    ds = rng.random(sizes.shape) * np.clip(MTU - sizes, 0, None) * own_n
    dt = rng.random(iats.shape) * own_n
    cap_s = eps_s * (sizes * own).sum(1, keepdims=True)          # identical cap to constrained PGD
    tot = ds.sum(1, keepdims=True)
    ds = ds * np.where(tot > cap_s, cap_s / np.maximum(tot, 1e-6), 1.0)
    tot = dt.sum(1, keepdims=True)
    dt = dt * (eps_t / np.maximum(tot, 1e-6)) * (tot > 0)        # spend the whole delay budget
    s_adv = np.clip(np.round(sizes + ds), sizes, MTU)
    return dict(dirs=dirs, sizes=s_adv.astype(np.float32), iats=(iats + dt).astype(np.float32), mask=mask, y=b["y"])


def unconstrained_full(light, batch, N, lm, ls, eps=0.1, steps=50):
    """Reference that ignores realizability: any packet, any sign, L-inf ball of radius
    eps on BOTH normalized features (size/MTU and standardized log inter-arrival time)."""
    b = npb(batch)
    dirs, s0, t0, mask = (jnp.asarray(b[k]) for k in ("dirs", "sizes", "iats", "mask"))
    lt0 = jnp.log1p(jnp.clip(t0, 0))

    def apply(d, e):
        return jnp.clip(s0 + d * MTU, 1, MTU) * mask, jnp.expm1(jnp.clip(lt0 + e * ls, 0)) * mask

    def loss(d, e):
        s, t = apply(d, e)
        return jnp.clip(A._margin(JM.forward(light, dirs, s, t, mask, N, lm, ls)), 0).sum()

    g = jax.jit(jax.grad(loss, argnums=(0, 1)))
    d = jnp.zeros_like(s0); e = jnp.zeros_like(t0); alpha = 2.5 * eps / steps
    for _ in range(steps):
        gd, ge = g(d, e)
        d = jnp.clip(d - alpha * jnp.sign(gd), -eps, eps)
        e = jnp.clip(e - alpha * jnp.sign(ge), -eps, eps)
    s, t = apply(d, e)
    return dict(dirs=b["dirs"], sizes=np.asarray(s), iats=np.asarray(t), mask=b["mask"], y=b["y"])


# -------------------------------------------------------------------- defense
def adversarial_finetune(light, tr, N, lm, ls, eps_s=EPS_S, eps_t=EPS_T, epochs=8, bs=256, lr=1e-3,
                         k=10, a_s=20.0, a_t=5.0, seed=0):
    """Fine-tune the light model on a 50/50 mix of clean flows and flows perturbed by a
    k-step escalation attack computed against the current weights (cross-entropy on both)."""
    static = {kk: light[kk] for kk in light if not isinstance(light[kk], dict)}
    arr = {kk: jax.tree_util.tree_map(jnp.asarray, v) for kk, v in light.items() if isinstance(v, dict)}

    def margin_loss(ds, dt, arr, dirs, sizes, iats, mask):
        logits = JM.forward({**static, **arr}, dirs, sizes + ds, iats + dt, mask, N, lm, ls)
        return jnp.clip(A._margin(logits), 0).sum()

    g = jax.grad(margin_loss, argnums=(0, 1))

    def loss(arr, batch):
        dirs, sizes, iats, mask = batch["dirs"], batch["sizes"], batch["iats"], batch["mask"]

        def body(_, c):
            gs, gt = g(c[0], c[1], arr, dirs, sizes, iats, mask)
            return A._project(c[0] - a_s * jnp.sign(gs), c[1] - a_t * jnp.sign(gt), sizes, dirs, mask, eps_s, eps_t)

        ds, dt = lax.fori_loop(0, k, body, (jnp.zeros_like(sizes), jnp.zeros_like(iats)))
        ds, dt = lax.stop_gradient(ds), lax.stop_gradient(dt)
        full = {**static, **arr}
        adv = dict(batch); adv["sizes"] = sizes + ds; adv["iats"] = iats + dt
        return 0.5 * (T.ce_loss(full, batch, N, lm, ls) + T.ce_loss(full, adv, N, lm, ls))

    gfun = jax.jit(jax.value_and_grad(loss))
    state = T._adam_init(arr)
    n = len(tr["y"]); rng = np.random.default_rng(seed)
    for ep in range(epochs):
        perm = rng.permutation(n)
        for i in range(0, n - bs + 1, bs):                     # fixed batch size: one compilation
            idx = perm[i:i + bs]
            _, grads = gfun(arr, {kk: tr[kk][idx] for kk in tr})
            arr, state = T._adam_step(arr, grads, state, lr=lr)
    return to_np({**static, **arr})


# ------------------------------------------------------------------- per seed
def run_seed(pf, seed, out, cache, do_hyper):
    t0 = time.time()
    split = D.capture_level_split(pf["file"], pf["y"], seed=seed)
    norm = D.Normalizer.fit(pf["iats"][split == 0], pf["mask"][split == 0])
    lm, ls = norm.log_iat_mean, norm.log_iat_std
    tr, va, te = (jrun.tensors(pf, split == s) for s in (0, 1, 2))
    tr_files = pf["file"][split == 0]
    key = jr.PRNGKey(seed)
    R = dict(seed=seed, n=dict(train=len(tr["y"]), val=len(va["y"]), test=len(te["y"])),
             files={s: int(len(np.unique(pf["file"][split == i]))) for i, s in enumerate(("train", "val", "test"))},
             class_split={c: [int(((pf["y"] == k) & (split == s)).sum()) for s in (0, 1, 2)]
                          for k, c in enumerate(D.CLASSES)})

    def light_model(N, ch, tag):
        return cached(f"{cache}/light_s{seed}_N{N}_c{ch}.pkl",
                      lambda: T.train(JM.init_light(key, K, channels=ch), tr, va, N, lm, ls, epochs=15, tag=tag))

    light = light_model(8, 64, "light")
    heavy = cached(f"{cache}/heavy_s{seed}.pkl",
                   lambda: T.train(JM.init_heavy(jr.fold_in(key, 1), K), tr, va, NH, lm, ls, epochs=15, tag="heavy"))
    N = 8
    tau = T.choose_threshold(light, va, N, lm, ls, 0.10)
    R["tau"] = tau
    R["flops"] = dict(light=JM.flops(light, N), heavy=JM.flops(heavy, NH))

    # ---- clean, full test split
    yte = np.asarray(te["y"])
    lo = T.cascade_metrics(light, heavy, te, tau, N, NH, lm, ls, never_escalate=True)
    hp = T.logits_batched(heavy, te, NH, lm, ls).argmax(1)
    R["light_only"] = lo
    R["heavy_only"] = dict(acc=float((hp == yte).mean()), f1=float(f1_score(yte, hp, average="macro")))
    R["cascade"] = T.cascade_metrics(light, heavy, te, tau, N, NH, lm, ls)
    R["val"] = dict(light_acc=T.accuracy(light, va, N, lm, ls), heavy_acc=T.accuracy(heavy, va, NH, lm, ls))

    # ---- attacks on a fixed test subsample
    atk = npb(jrun.subsample(te, 1500, seed=seed))
    y = atk["y"]
    ev = Evaluator(light, heavy, atk, tau, N, lm, ls)
    R["n_attack"] = int(len(y))
    R["clean_attack"] = ev.clean

    adv_c = cpgd(light, atk, N, lm, ls)
    adv_r = random_first_n(atk, N, seed=seed)
    main = {}
    main["constrained_pgd"], esc_c = ev(adv_c)
    main["random_first_n"], _ = ev(adv_r)
    main["random_all"], _ = ev(A.random_pad_jitter(light, atk, tau, N, lm, ls, eps_s=EPS_S, eps_t=EPS_T, seed=seed))
    main["unconstrained_size"], _ = ev(A.unconstrained_pgd(light, atk, tau, N, lm, ls, eps=0.1))
    main["unconstrained_full"], _ = ev(unconstrained_full(light, atk, N, lm, ls, eps=0.1))
    main["unconstrained_full_0p3"], _ = ev(unconstrained_full(light, atk, N, lm, ls, eps=0.3))
    main["zero_budget_check"], _ = ev(cpgd(light, atk, N, lm, ls, eps_s=0.0, eps_t=0.0, steps=2))
    R["main"] = main
    print(f"[s{seed}] clean ER {ev.clean['escalation']:.3f} | cpgd {main['constrained_pgd']['escalation']:.3f} "
          f"rand_n {main['random_first_n']['escalation']:.3f} rand_all {main['random_all']['escalation']:.3f} "
          f"unc_size {main['unconstrained_size']['escalation']:.3f} unc_full {main['unconstrained_full']['escalation']:.3f}",
          flush=True)

    # ---- which channel does the work
    R["channel"] = dict(
        cpgd_pad_only=ev(cpgd(light, atk, N, lm, ls, eps_t=0.0))[0],
        cpgd_delay_only=ev(cpgd(light, atk, N, lm, ls, eps_s=0.0))[0],
        rand_pad_only=ev(random_first_n(atk, N, eps_t=0.0, seed=seed))[0],
        rand_delay_only=ev(random_first_n(atk, N, eps_s=0.0, seed=seed))[0])

    # ---- budget sweeps
    sw = dict(eps_s=[0.0, 0.05, 0.1, 0.2, 0.5], eps_t=[0.0, 5.0, 10.0, 25.0, 50.0, 100.0, 200.0],
              cpgd_s=[], rand_s=[], cpgd_t=[], rand_t=[])
    for e in sw["eps_s"]:
        sw["cpgd_s"].append(ev(cpgd(light, atk, N, lm, ls, eps_s=e))[0])
        sw["rand_s"].append(ev(random_first_n(atk, N, eps_s=e, seed=seed))[0])
    for e in sw["eps_t"]:
        sw["cpgd_t"].append(ev(cpgd(light, atk, N, lm, ls, eps_t=e))[0])
        sw["rand_t"].append(ev(random_first_n(atk, N, eps_t=e, seed=seed))[0])
    R["sweep"] = sw

    # ---- operating point: the attack does not depend on tau, so re-score the same flows
    R["tau_targets"] = {}
    for tgt in (0.05, 0.10, 0.20):
        tt = T.choose_threshold(light, va, N, lm, ls, tgt)
        p0, _, e0 = cascade_pred(light, heavy, atk, tt, N, lm, ls)
        R["tau_targets"][str(tgt)] = dict(tau=tt, clean=summarize(p0, e0, y, ev.cl, ev.ch),
                                          cpgd=ev(adv_c, tau=tt)[0], rand=ev(adv_r, tau=tt)[0])

    # ---- PGD step settings
    R["pgd_cfg"] = dict(default_30_30_10=ev(cpgd(light, atk, N, lm, ls, **PGD_DEFAULT))[0],
                        tuned_100_5_1=main["constrained_pgd"],
                        long_300_2_0p5=ev(cpgd(light, atk, N, lm, ls, steps=300, alpha_s=2.0, alpha_t=0.5))[0])

    # ---- per class
    R["per_class"] = {c: dict(n=int((y == k).sum()), clean_esc=int(ev.esc0[y == k].sum()),
                              cpgd_esc=int(esc_c[y == k].sum()),
                              light_correct=int((ev.lp0[y == k] == k).sum()))
                      for k, c in enumerate(D.CLASSES)}

    # ---- where the perturbation goes (first N positions)
    own = (atk["dirs"] > 0) * atk["mask"]
    R["profile"] = dict(dt=(adv_c["iats"] - atk["iats"])[:, :N].mean(0).tolist(),
                        ds=(adv_c["sizes"] - atk["sizes"])[:, :N].mean(0).tolist(),
                        own=own[:, :N].mean(0).tolist(),
                        used_delay=float((adv_c["iats"] - atk["iats"]).sum(1).mean()),
                        used_pad_frac=float(((adv_c["sizes"] - atk["sizes"]).sum(1)
                                             / np.maximum((atk["sizes"] * own).sum(1), 1)).mean()))

    # ---- black-box transfer: narrower surrogate, different init, half of the training captures
    rng = np.random.default_rng(seed + 100)
    keep = np.zeros(len(tr_files), bool)
    ytr = np.asarray(tr["y"])
    for k in range(K):
        fk = np.unique(tr_files[ytr == k]); rng.shuffle(fk)
        keep |= np.isin(tr_files, fk[: max(1, len(fk) // 2)])
    idx = np.where(keep)[0]
    tr_sub = {kk: tr[kk][idx] for kk in tr}
    sur = cached(f"{cache}/surrogate_s{seed}.pkl",
                 lambda: T.train(JM.init_light(jr.PRNGKey(seed + 100), K, channels=32), tr_sub, va, N, lm, ls,
                                 epochs=15, tag="surrogate"))
    R["transfer"] = dict(n_train=int(len(idx)), surrogate_test_acc=T.accuracy(sur, te, N, lm, ls),
                         victim=ev(cpgd(sur, atk, N, lm, ls))[0])

    # ---- defense: adversarial fine-tuning, tau re-calibrated on clean validation data
    rob = cached(f"{cache}/robust_s{seed}.pkl", lambda: adversarial_finetune(light, tr, N, lm, ls, seed=seed))
    tau_r = T.choose_threshold(rob, va, N, lm, ls, 0.10)
    ev_r = Evaluator(rob, heavy, atk, tau_r, N, lm, ls)
    R["defense"] = dict(tau=tau_r, light_only=T.cascade_metrics(rob, heavy, te, tau_r, N, NH, lm, ls, never_escalate=True),
                        cascade=T.cascade_metrics(rob, heavy, te, tau_r, N, NH, lm, ls), clean_attack=ev_r.clean,
                        cpgd=ev_r(cpgd(rob, atk, N, lm, ls))[0],
                        cpgd_2x_delay=ev_r(cpgd(rob, atk, N, lm, ls, eps_t=2 * EPS_T))[0],
                        rand=ev_r(random_first_n(atk, N, seed=seed))[0])
    print(f"[s{seed}] transfer {R['transfer']['victim']['escalation']:.3f} | defended clean "
          f"{ev_r.clean['escalation']:.3f} cpgd {R['defense']['cpgd']['escalation']:.3f}", flush=True)

    # ---- architecture / prefix-length variants of the light model
    if do_hyper:
        R["hyper"] = {}
        for Nv, ch in ((4, 64), (8, 32), (8, 64), (16, 64)):
            lv = light if (Nv, ch) == (8, 64) else light_model(Nv, ch, f"light N={Nv} c={ch}")
            tv = T.choose_threshold(lv, va, Nv, lm, ls, 0.10)
            e2 = Evaluator(lv, heavy, atk, tv, Nv, lm, ls)
            R["hyper"][f"N{Nv}_c{ch}"] = dict(
                flops=JM.flops(lv, Nv), tau=tv, val_acc=T.accuracy(lv, va, Nv, lm, ls),
                light_only=T.cascade_metrics(lv, heavy, te, tv, Nv, NH, lm, ls, never_escalate=True),
                cascade=T.cascade_metrics(lv, heavy, te, tv, Nv, NH, lm, ls), clean_attack=e2.clean,
                cpgd=e2(cpgd(lv, atk, Nv, lm, ls))[0], rand=e2(random_first_n(atk, Nv, seed=seed))[0])

    R["seconds"] = time.time() - t0
    with open(f"{out}/seed{seed}.json", "w") as f:
        json.dump(R, f, indent=1)
    print(f"[s{seed}] done in {R['seconds']:.0f}s", flush=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--h5", required=True)
    ap.add_argument("--out", default="final/results")
    ap.add_argument("--seeds", type=int, nargs="+", default=[0, 1, 2, 3, 4, 5])
    ap.add_argument("--hyper-seeds", type=int, nargs="*", default=None, help="default: all seeds")
    ap.add_argument("--force", action="store_true")
    args = ap.parse_args()
    cache = os.path.join(args.out, "cache")
    os.makedirs(cache, exist_ok=True)
    pf = D.build_prefixes(D.load_vnat_dataframe(args.h5), L=NH)
    hyper = set(args.seeds if args.hyper_seeds is None else args.hyper_seeds)
    for s in args.seeds:
        if os.path.exists(f"{args.out}/seed{s}.json") and not args.force:
            print(f"[s{s}] exists, skipping"); continue
        run_seed(pf, s, args.out, cache, s in hyper)


if __name__ == "__main__":
    main()
