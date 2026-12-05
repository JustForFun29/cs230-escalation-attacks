"""Turn results.json into LaTeX table rows and the budget-vs-cost figure."""
from __future__ import annotations

import os

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt


def write_all(r, out):
    _clean_table(r, os.path.join(out, "clean_table.tex"))
    _attack_table(r, os.path.join(out, "attack_table.tex"))
    _budget_curve(r, os.path.join(out, "budget_curve.pdf"))
    _snippets(r, os.path.join(out, "numbers.tex"))


def _clean_table(r, path):
    lf, hf = r["light_flops"] / 1e6, r["heavy_flops"] / 1e6
    c = r["cascade"]
    rows = [
        f"Light $f_\\theta$ only  & {r['light_only']['acc']:.3f} & {r['light_only']['f1']:.3f} & 0.00 & {lf:.2f} \\\\",
        f"Heavy $g_\\phi$ only    & {r['heavy_only']['acc']:.3f} & -- & 1.00 & {hf:.2f} \\\\",
        f"Cascade ($\\tau={r['tau']:.3f}$) & {c['acc']:.3f} & {c['f1']:.3f} & {c['escalation']:.3f} & {c['cost_mflops']:.2f} \\\\",
    ]
    _wrap(path, "lcccc",
          "Model & Accuracy & Macro-F1 & Escalation rate & Cost / flow (MFLOPs) \\\\",
          rows, "Clean performance on the VNAT test split.", "tab:clean")


def _attack_table(r, path, eps_idx=1):
    s = r["sweep"]
    eps = s["budgets"][eps_idx]
    cl = r["clean_attack"]
    cp = s["constrained_pgd"][eps_idx]; rd = s["random"][eps_idx]; un = s["unconstrained"][eps_idx]
    rows = [
        f"None (clean)            & {cl['escalation']:.3f} & {cl['cost_mflops']:.2f} & {cl['acc']:.3f} \\\\",
        f"Random pad + jitter     & {rd['escalation']:.3f} & {rd['cost_mflops']:.2f} & {rd['acc']:.3f} \\\\",
        f"Constrained PGD (ours)  & {cp['escalation']:.3f} & {cp['cost_mflops']:.2f} & {cp['acc']:.3f} \\\\",
        f"Unconstrained PGD       & {un['escalation']:.3f} & {un['cost_mflops']:.2f} & {un['acc']:.3f} \\\\",
    ]
    _wrap(path, "lccc",
          "Attack ($\\epsilon_s = " + f"{eps}" + "$) & Escalation rate & Cost / flow & Cascade accuracy \\\\",
          rows, f"Attack results on the test split at budget $\\epsilon_s={eps}$.", "tab:attack")


def _wrap(path, colspec, header, rows, caption, label):
    body = "\n    ".join(rows)
    tex = (f"\\begin{{table}}[h]\n  \\centering\n  \\small\n  \\begin{{tabular}}{{{colspec}}}\n"
           f"    \\toprule\n    {header}\n    \\midrule\n    {body}\n    \\bottomrule\n"
           f"  \\end{{tabular}}\n  \\caption{{{caption}}}\n  \\label{{{label}}}\n\\end{{table}}\n")
    with open(path, "w") as f:
        f.write(tex)


def _budget_curve(r, path):
    s = r["sweep"]; b = s["budgets"]
    plt.figure(figsize=(5, 3.2))
    for key, lab, mk in [("constrained_pgd", "Constrained PGD (ours)", "o-"),
                         ("random", "Random pad+jitter", "s--"),
                         ("unconstrained", "Unconstrained PGD", "^:")]:
        plt.plot(b, [p["cost_mflops"] for p in s[key]], mk, label=lab)
    plt.axhline(r["clean_attack"]["cost_mflops"], color="gray", ls=":", lw=1, label="Clean")
    plt.xlabel("Size budget $\\epsilon_s$"); plt.ylabel("Mean cost / flow (MFLOPs)")
    plt.legend(fontsize=7); plt.tight_layout()
    plt.savefig(path); plt.close()


def _snippets(r, path):
    c = r["cascade"]
    cost_ratio = r["heavy_only"].get("acc") and (r["heavy_flops"] / (r["light_flops"] + 1e-9))
    with open(path, "w") as f:
        f.write(f"% auto-generated numbers\n")
        f.write(f"\\newcommand{{\\Ntrain}}{{{r['n']['train']}}}\n")
        f.write(f"\\newcommand{{\\Nval}}{{{r['n']['val']}}}\n")
        f.write(f"\\newcommand{{\\Ntest}}{{{r['n']['test']}}}\n")
        f.write(f"\\newcommand{{\\tauval}}{{{r['tau']:.3f}}}\n")
        f.write(f"\\newcommand{{\\cascadeacc}}{{{c['acc']:.3f}}}\n")
        f.write(f"\\newcommand{{\\cascadeesc}}{{{c['escalation']:.3f}}}\n")
        f.write(f"\\newcommand{{\\costratio}}{{{cost_ratio:.1f}}}\n")
        # how much cheaper the cascade is than always running the heavy model
        f.write(f"\\newcommand{{\\cascadesaving}}{{{r['heavy_flops'] / 1e6 / c['cost_mflops']:.1f}}}\n")
