"""End-to-end: VNAT -> light+heavy 1D-CNN -> cascade -> attacks -> LaTeX + figure.

  python jrun.py --h5 VNAT_Dataframe_release_1.h5 --out results
  python jrun.py --synthetic --out results_smoke --epochs 3
"""
from __future__ import annotations

import argparse, json, os
import numpy as np
import jax.numpy as jnp
import jax.random as jr

import data as D
import jmodels as JM
import jtrain as T
import jattacks as A
import report

CLASSES = D.CLASSES


def tensors(pf, m):
    idx = np.where(m)[0]
    return {k: jnp.asarray(pf[k][idx]) if k in ("dirs", "sizes", "iats", "mask") else np.asarray(pf[k][idx])
            for k in ("dirs", "sizes", "iats", "mask", "y")}


def subsample(b, n, seed=0):
    if len(b["y"]) <= n:
        return b
    idx = np.random.default_rng(seed).choice(len(b["y"]), n, replace=False)
    return {k: b[k][idx] for k in b}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--h5"); ap.add_argument("--synthetic", action="store_true")
    ap.add_argument("--out", default="results")
    ap.add_argument("--N", type=int, default=8); ap.add_argument("--Nheavy", type=int, default=32)
    ap.add_argument("--epochs", type=int, default=12)
    ap.add_argument("--target-escalation", type=float, default=0.10)
    ap.add_argument("--attack-n", type=int, default=1500)
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()
    os.makedirs(args.out, exist_ok=True)

    df = D.synthetic_vnat(seed=args.seed) if args.synthetic else D.load_vnat_dataframe(args.h5)
    pf = D.build_prefixes(df, L=args.Nheavy)
    split = D.capture_level_split(pf["file"], pf["y"], seed=args.seed)
    norm = D.Normalizer.fit(pf["iats"][split == 0], pf["mask"][split == 0])
    lm, ls = norm.log_iat_mean, norm.log_iat_std
    tr, va, te = (tensors(pf, split == s) for s in (0, 1, 2))
    counts = {c: int((pf["y"] == k).sum()) for k, c in enumerate(CLASSES)}
    print(f"[run] flows train/val/test = {len(tr['y'])}/{len(va['y'])}/{len(te['y'])}; counts {counts}")

    k = jr.PRNGKey(args.seed)
    light = JM.init_light(k, len(CLASSES)); heavy = JM.init_heavy(jr.fold_in(k, 1), len(CLASSES))
    light = T.train(light, tr, va, args.N, lm, ls, epochs=args.epochs, tag="light")
    heavy = T.train(heavy, tr, va, args.Nheavy, lm, ls, epochs=args.epochs, tag="heavy")

    tau = T.choose_threshold(light, va, args.N, lm, ls, args.target_escalation)
    light_only = T.cascade_metrics(light, heavy, te, tau, args.N, args.Nheavy, lm, ls, never_escalate=True)
    heavy_only_acc = T.accuracy(heavy, te, args.Nheavy, lm, ls)
    heavy_only_f1 = None
    casc = T.cascade_metrics(light, heavy, te, tau, args.N, args.Nheavy, lm, ls)
    print(f"[run] tau={tau:.4f} cascade={ {k:round(v,3) for k,v in casc.items()} }")

    atk = subsample(te, args.attack_n, seed=args.seed)
    clean = T.cascade_metrics(light, heavy, atk, tau, args.N, args.Nheavy, lm, ls)
    budgets = [0.05, 0.1, 0.2, 0.5]
    sweep = {"budgets": budgets, "constrained_pgd": [], "random": [], "unconstrained": []}
    for eps in budgets:
        for name, fn, kw in [("constrained_pgd", A.constrained_pgd, dict(eps_s=eps, eps_t=50.0,
                                                                         # tuned on real VNAT: the defaults (30 steps,
                                                                         # alpha_t=10 ms) overshoot the gate and oscillate
                                                                         steps=100, alpha_s=5.0, alpha_t=1.0)),
                             ("random", A.random_pad_jitter, dict(eps_s=eps, eps_t=50.0, seed=args.seed)),
                             ("unconstrained", A.unconstrained_pgd, dict(eps=eps))]:
            adv = fn(light, atk, tau, args.N, lm, ls, **kw)
            m = T.cascade_metrics(light, heavy, adv, tau, args.N, args.Nheavy, lm, ls)
            sweep[name].append(m)
        print(f"[attack] eps={eps} ER cpgd={sweep['constrained_pgd'][-1]['escalation']:.3f} "
              f"rand={sweep['random'][-1]['escalation']:.3f} unc={sweep['unconstrained'][-1]['escalation']:.3f}")

    results = dict(tau=tau, class_counts=counts,
                   n=dict(train=len(tr["y"]), val=len(va["y"]), test=len(te["y"])),
                   light_flops=JM.flops(light, args.N), heavy_flops=JM.flops(heavy, args.Nheavy),
                   light_only=light_only, heavy_only=dict(acc=heavy_only_acc, f1=heavy_only_f1),
                   cascade=casc, clean_attack=clean, sweep=sweep,
                   N=args.N, Nheavy=args.Nheavy, target_escalation=args.target_escalation)
    with open(os.path.join(args.out, "results.json"), "w") as f:
        json.dump(results, f, indent=2)
    report.write_all(results, args.out)
    print(f"[run] wrote {args.out}/results.json + clean_table.tex, attack_table.tex, budget_curve.pdf, numbers.tex")


if __name__ == "__main__":
    main()
