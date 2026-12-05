"""Aggregate final/results/seed*.json into LaTeX tables, figures and a text summary.

  python final_report.py --results final/results --out final/report/results
"""
from __future__ import annotations

import argparse, glob, json, os

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

CLASSES = ["streaming", "voip", "chat", "c2", "file_transfer"]
CLASS_LABEL = ["Streaming", "VoIP", "Chat", "C2", "File transfer"]


def ms(vals, d=3):
    v = np.asarray(vals, float)
    return f"{v.mean():.2f}{{\\scriptsize$\\,\\pm\\,${v.std():.2f}}}"


def col(runs, *path):
    out = []
    for r in runs:
        x = r
        for p in path:
            x = x[p]
        out.append(x)
    return np.asarray(out, float)


def table(path, colspec, header, rows, caption, label):
    body = "\n    ".join(rows)
    with open(path, "w") as f:
        f.write(f"\\begin{{table}}[!htb]\n  \\centering\n  \\small\n  \\caption{{{caption}}}\n  \\label{{{label}}}\n"
                f"  \\begin{{tabular}}{{{colspec}}}\n    \\toprule\n    {header}\n    \\midrule\n    {body}\n"
                f"    \\bottomrule\n  \\end{{tabular}}\n\\end{{table}}\n")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--results", default="final/results")
    ap.add_argument("--out", default="final/report/results")
    args = ap.parse_args()
    os.makedirs(args.out, exist_ok=True)
    runs = [json.load(open(p)) for p in sorted(glob.glob(os.path.join(args.results, "seed*.json")))]
    S = len(runs)
    L = []  # text summary

    def say(*a):
        L.append(" ".join(str(x) for x in a))

    say(f"seeds: {[r['seed'] for r in runs]}")
    for r in runs:
        m = r["main"]
        say(f"  s{r['seed']}: n={r['n']} tau={r['tau']:.3f} light {r['light_only']['acc']:.3f}/{r['light_only']['f1']:.3f} "
            f"heavy {r['heavy_only']['acc']:.3f}/{r['heavy_only']['f1']:.3f} casc {r['cascade']['acc']:.3f}/{r['cascade']['f1']:.3f} "
            f"ER clean {r['clean_attack']['escalation']:.3f} rand_all {m['random_all']['escalation']:.3f} "
            f"rand_n {m['random_first_n']['escalation']:.3f} cpgd {m['constrained_pgd']['escalation']:.3f} "
            f"transfer {r['transfer']['victim']['escalation']:.3f} def_clean {r['defense']['clean_attack']['escalation']:.3f} "
            f"def_cpgd {r['defense']['cpgd']['escalation']:.3f}")

    lf, hf = runs[0]["flops"]["light"] / 1e6, runs[0]["flops"]["heavy"] / 1e6

    # ---------------- Table: clean
    rows = [
        f"Light $f_\\theta$ only & {ms(col(runs,'light_only','acc'))} & {ms(col(runs,'light_only','f1'))} & 0 & {lf:.2f} \\\\",
        f"Heavy $g_\\phi$ only & {ms(col(runs,'heavy_only','acc'))} & {ms(col(runs,'heavy_only','f1'))} & 1 & {hf:.2f} \\\\",
        f"Cascade & {ms(col(runs,'cascade','acc'))} & {ms(col(runs,'cascade','f1'))} & {ms(col(runs,'cascade','escalation'))} & {ms(col(runs,'cascade','cost_mflops'),2)} \\\\",
    ]
    table(os.path.join(args.out, "clean_table.tex"), "lcccc",
          "Model & Accuracy & Macro-F1 & Escalation rate & Cost (MFLOPs)\\\\", rows,
          f"Clean performance on the test split (mean $\\pm$ std over {S} capture-level splits).", "tab:clean")

    # ---------------- Table: attacks
    def arow(name, getter):
        ch = "0" if name.startswith("None") else ms(getter("final_change"))
        return (f"{name} & {ms(getter('escalation'))} & {ms(getter('cost_mflops'),2)} & {ms(getter('acc'))} & {ch} \\\\")

    rows = [
        arow("None (clean)", lambda k: col(runs, "clean_attack", k)),
        arow("Random, all packets", lambda k: col(runs, "main", "random_all", k)),
        arow("Random, first $N$ packets", lambda k: col(runs, "main", "random_first_n", k)),
        "\\midrule",
        arow("Constrained PGD, padding only", lambda k: col(runs, "channel", "cpgd_pad_only", k)),
        arow("Constrained PGD, delay only", lambda k: col(runs, "channel", "cpgd_delay_only", k)),
        arow("\\textbf{Constrained PGD, both (mine)}", lambda k: col(runs, "main", "constrained_pgd", k)),
        arow("Constrained PGD, transferred", lambda k: col(runs, "transfer", "victim", k)),
        "\\midrule",
        arow("Unconstrained, sizes ($\\ell_\\infty{=}0.1$)", lambda k: col(runs, "main", "unconstrained_size", k)),
        arow("Unconstrained, sizes+timing ($0.1$)", lambda k: col(runs, "main", "unconstrained_full", k)),
        arow("Unconstrained, sizes+timing ($0.3$)", lambda k: col(runs, "main", "unconstrained_full_0p3", k)),
    ]
    table(os.path.join(args.out, "attack_table.tex"), "lcccc",
          "Perturbation & Escalation rate & Cost (MFLOPs) & Cascade acc. & Label changed \\\\", rows,
          f"Attacks at $\\epsilon_s=0.1$, $\\epsilon_t=50$\\,ms (mean $\\pm$ std over {S} splits).", "tab:attack")

    # ---------------- Table: hyperparameters of the light model
    hy = [r for r in runs if "hyper" in r]
    rows = []
    for key, name in (("N4_c64", "$N{=}4$, 64 ch."), ("N8_c32", "$N{=}8$, 32 ch."),
                      ("N8_c64", "$N{=}8$, 64 ch. (used)"), ("N16_c64", "$N{=}16$, 64 ch.")):
        rows.append(f"{name} & {hy[0]['hyper'][key]['flops']/1e6:.2f} & {ms(col(hy,'hyper',key,'light_only','acc'))} & "
                    f"{ms(col(hy,'hyper',key,'cascade','acc'))} & {ms(col(hy,'hyper',key,'clean_attack','escalation'))} & "
                    f"{ms(col(hy,'hyper',key,'rand','escalation'))} & {ms(col(hy,'hyper',key,'cpgd','escalation'))} \\\\")
    table(os.path.join(args.out, "hyper_table.tex"), "lcccccc",
          "Light model & $C_f$ & Light acc. & Cascade acc. & ER clean & ER random & ER PGD \\\\", rows,
          f"Light-model variants ({len(hy)} splits). $C_f$ in MFLOPs; ER = escalation rate.", "tab:hyper")

    # ---------------- Table: operating point and PGD settings
    rows = []
    for t in ("0.05", "0.1", "0.2"):
        rows.append(f"Target ER {float(t):.2f} & {ms(col(runs,'tau_targets',t,'clean','escalation'))} & "
                    f"{ms(col(runs,'tau_targets',t,'rand','escalation'))} & {ms(col(runs,'tau_targets',t,'cpgd','escalation'))} \\\\")
    rows.append("\\midrule")
    for key, name in (("default_30_30_10", "PGD 30 steps, $\\alpha_t{=}10$\\,ms"),
                      ("tuned_100_5_1", "PGD 100 steps, $\\alpha_t{=}1$\\,ms (used)"),
                      ("long_300_2_0p5", "PGD 300 steps, $\\alpha_t{=}0.5$\\,ms")):
        rows.append(f"{name} & -- & -- & {ms(col(runs,'pgd_cfg',key,'escalation'))} \\\\")
    table(os.path.join(args.out, "tau_pgd_table.tex"), "lccc",
          "Setting & ER clean & ER random & ER PGD \\\\", rows,
          "Threshold operating point (top) and PGD step settings (bottom).", "tab:taupgd")

    # ---------------- Table: defense
    rows = [
        f"Standard $f_\\theta$ & {ms(col(runs,'light_only','acc'))} & {ms(col(runs,'cascade','acc'))} & "
        f"{ms(col(runs,'clean_attack','escalation'))} & {ms(col(runs,'main','random_first_n','escalation'))} & "
        f"{ms(col(runs,'main','constrained_pgd','escalation'))} \\\\",
        f"Adversarially fine-tuned & {ms(col(runs,'defense','light_only','acc'))} & {ms(col(runs,'defense','cascade','acc'))} & "
        f"{ms(col(runs,'defense','clean_attack','escalation'))} & {ms(col(runs,'defense','rand','escalation'))} & "
        f"{ms(col(runs,'defense','cpgd','escalation'))} \\\\",
    ]
    table(os.path.join(args.out, "defense_table.tex"), "lccccc",
          "Light model & Light acc. & Cascade acc. & ER clean & ER random & ER PGD \\\\", rows,
          "Adversarial fine-tuning of the light model; PGD is re-run white-box against each model.", "tab:defense")

    # ---------------- Figure: budget sweeps
    sw = runs[0]["sweep"]
    fig, ax = plt.subplots(1, 2, figsize=(7.0, 2.5), sharey=True)
    for a, xs, kc, kr, xl in ((ax[0], sw["eps_s"], "cpgd_s", "rand_s", "Padding budget $\\epsilon_s$ ($\\epsilon_t$ = 50 ms)"),
                              (ax[1], sw["eps_t"], "cpgd_t", "rand_t", "Delay budget $\\epsilon_t$ in ms ($\\epsilon_s$ = 0.1)")):
        for key, lab, c, mk in ((kc, "Constrained PGD", "C0", "o-"), (kr, "Random, first $N$", "C1", "s--")):
            Y = np.array([[p["cost_mflops"] for p in r["sweep"][key]] for r in runs])
            m, s = Y.mean(0), Y.std(0) / np.sqrt(S)
            a.plot(xs, m, mk, color=c, label=lab, ms=4)
            a.fill_between(xs, m - s, m + s, color=c, alpha=0.2, lw=0)
        cl = col(runs, "clean_attack", "cost_mflops").mean()
        a.axhline(cl, color="gray", ls=":", lw=1, label="Clean")
        a.axhline(hf + lf, color="k", ls="-.", lw=0.8, label="Always escalate")
        a.set_xlabel(xl, fontsize=8); a.tick_params(labelsize=7); a.grid(alpha=0.3)
    ax[0].set_ylabel("Mean cost / flow (MFLOPs)", fontsize=8)
    ax[0].legend(fontsize=6.5, loc="center right", bbox_to_anchor=(1.0, 0.7))
    plt.tight_layout(); plt.savefig(os.path.join(args.out, "budget_curves.pdf")); plt.close()

    # ---------------- numbers used inline in the report
    tot = {c: sum(runs[0]["class_split"][c]) for c in CLASSES}
    with open(os.path.join(args.out, "numbers.tex"), "w") as f:
        f.write("% auto-generated by final_report.py\n")
        f.write(f"\\newcommand{{\\NSEEDS}}{{{S}}}\n")
        f.write(f"\\newcommand{{\\NFLOWS}}{{{sum(tot.values()):,}}}\n".replace(",", "{,}"))
        f.write("\\newcommand{\\CLASSCOUNTS}{" + ", ".join(
            f"{tot[c]:,} {l.lower() if l not in ('VoIP', 'C2') else l}".replace(",", "{,}", 1) if tot[c] >= 1000
            else f"{tot[c]} {l.lower() if l not in ('VoIP', 'C2') else l}" for c, l in zip(CLASSES, CLASS_LABEL)) + "}\n")
        f.write("\\newcommand{\\SPLITSIZES}{" + "/".join(
            f"{int(round(col(runs, 'n', k).mean()))}" for k in ("train", "val", "test")) + "}\n")
        f.write(f"\\newcommand{{\\CF}}{{{lf:.2f}}}\n\\newcommand{{\\CG}}{{{hf:.2f}}}\n")
        f.write(f"\\newcommand{{\\CRATIO}}{{{hf / lf:.1f}$\\times$}}\n")

    # ---------------- Figure: per split + per class + per position
    fig, ax = plt.subplots(1, 3, figsize=(7.2, 2.25), gridspec_kw=dict(width_ratios=[1.0, 1.25, 1.0]))
    ax = [ax[1], ax[2], ax[0]]
    names = ["Clean", "Random\nfirst $N$", "PGD", "PGD vs.\ndefended"]
    Y = np.stack([col(runs, "clean_attack", "escalation"), col(runs, "main", "random_first_n", "escalation"),
                  col(runs, "main", "constrained_pgd", "escalation"), col(runs, "defense", "cpgd", "escalation")], 1)
    for row in Y:
        ax[2].plot(range(4), row, "-", color="gray", lw=0.6, alpha=0.7)
        ax[2].plot(range(4), row, "o", color="C0", ms=2.5)
    ax[2].plot(range(4), np.median(Y, 0), "k_", ms=14, mew=2)
    ax[2].set_xticks(range(4)); ax[2].set_xticklabels(names, fontsize=6.5); ax[2].set_xlim(-0.4, 3.4)
    ax[2].set_ylabel("Escalation rate (one line per split)", fontsize=7); ax[2].tick_params(axis="y", labelsize=7)
    n = np.array([sum(r["per_class"][c]["n"] for r in runs) for c in CLASSES], float)
    ce = np.array([sum(r["per_class"][c]["clean_esc"] for r in runs) for c in CLASSES]) / np.maximum(n, 1)
    pe = np.array([sum(r["per_class"][c]["cpgd_esc"] for r in runs) for c in CLASSES]) / np.maximum(n, 1)
    x = np.arange(len(CLASSES))
    ax[0].bar(x - 0.2, ce, 0.4, label="Clean", color="gray")
    ax[0].bar(x + 0.2, pe, 0.4, label="Constrained PGD", color="C0")
    ax[0].set_xticks(x); ax[0].set_xticklabels([f"{l}\n{int(k)}" for l, k in zip(["Stream.", "VoIP", "Chat", "C2", "File tr."], n)], fontsize=6)
    ax[0].set_ylabel("Escalation rate", fontsize=8); ax[0].legend(fontsize=6, loc="upper right"); ax[0].set_ylim(0, 1.15); ax[0].tick_params(axis="y", labelsize=7)
    dt = np.array([r["profile"]["dt"] for r in runs]); own = np.array([r["profile"]["own"] for r in runs])
    pos = np.arange(1, dt.shape[1] + 1)
    ax[1].bar(pos, dt.mean(0), color="C0")
    ax[1].set_xlabel("Packet position in the flow", fontsize=8); ax[1].set_ylabel("Mean added delay (ms)", fontsize=8)
    ax[1].tick_params(labelsize=7)
    a2 = ax[1].twinx(); a2.plot(pos, own.mean(0), "k.--", lw=0.8, ms=4); a2.set_ylim(0, 1)
    a2.set_ylabel("Share of initiator packets", fontsize=7); a2.tick_params(labelsize=7)
    plt.tight_layout(); plt.savefig(os.path.join(args.out, "class_position.pdf")); plt.close()

    # ---------------- text summary for writing
    def line(name, v, d=3):
        v = np.asarray(v, float)
        say(f"{name:46s} mean {v.mean():.{d}f} std {v.std():.{d}f} median {np.median(v):.{d}f} min {v.min():.{d}f} max {v.max():.{d}f}")

    say("\n== clean (full test split)")
    for k in ("light_only", "heavy_only", "cascade"):
        line(k + " acc", col(runs, k, "acc")); line(k + " f1", col(runs, k, "f1"))
    line("cascade ER", col(runs, "cascade", "escalation")); line("cascade cost", col(runs, "cascade", "cost_mflops"))
    say(f"flops light {lf:.3f} heavy {hf:.3f} ratio {hf/lf:.1f}")
    say("\n== attacks (attack subsample)")
    line("clean ER", col(runs, "clean_attack", "escalation")); line("clean cost", col(runs, "clean_attack", "cost_mflops"))
    line("clean acc", col(runs, "clean_attack", "acc"))
    for k in runs[0]["main"]:
        for q in ("escalation", "cost_mflops", "acc", "light_flip", "final_change"):
            line(f"{k} {q}", col(runs, "main", k, q))
    for k in runs[0]["channel"]:
        line(f"channel {k} ER", col(runs, "channel", k, "escalation"))
    c, rn = col(runs, "main", "constrained_pgd", "escalation"), col(runs, "main", "random_first_n", "escalation")
    say(f"cpgd > random_first_n in {(c > rn).sum()}/{S} seeds; cpgd > random_all in "
        f"{(c > col(runs,'main','random_all','escalation')).sum()}/{S}")
    cc, c0 = col(runs, "main", "constrained_pgd", "cost_mflops"), col(runs, "clean_attack", "cost_mflops")
    line("cost ratio cpgd/clean", cc / c0, 2); line("cost ratio cpgd/random_first_n", cc / col(runs, "main", "random_first_n", "cost_mflops"), 2)
    say("\n== sweeps (mean ER / mean cost)")
    for key, xs in (("cpgd_s", sw["eps_s"]), ("rand_s", sw["eps_s"]), ("cpgd_t", sw["eps_t"]), ("rand_t", sw["eps_t"])):
        E = np.array([[p["escalation"] for p in r["sweep"][key]] for r in runs]).mean(0)
        C = np.array([[p["cost_mflops"] for p in r["sweep"][key]] for r in runs]).mean(0)
        say(f"{key}: " + "  ".join(f"{x:g}:{e:.3f}/{cst:.2f}" for x, e, cst in zip(xs, E, C)))
    say("\n== tau targets")
    for t in ("0.05", "0.1", "0.2"):
        for k in ("clean", "rand", "cpgd"):
            line(f"target {t} {k} ER", col(runs, "tau_targets", t, k, "escalation"))
        line(f"target {t} clean acc", col(runs, "tau_targets", t, "clean", "acc"))
    say("\n== pgd cfg")
    for k in runs[0]["pgd_cfg"]:
        line(k, col(runs, "pgd_cfg", k, "escalation"))
    say("\n== per class pooled (n, clean ER, cpgd ER, light acc)")
    for i, cname in enumerate(CLASSES):
        lc = sum(r["per_class"][cname]["light_correct"] for r in runs)
        say(f"  {cname:14s} n={int(n[i])} clean {ce[i]:.3f} cpgd {pe[i]:.3f} light_acc {lc/max(n[i],1):.3f}")
    say("\n== profile"); say("dt per pos", np.round(dt.mean(0), 2).tolist()); say("own per pos", np.round(own.mean(0), 2).tolist())
    say("ds per pos", np.round(np.array([r['profile']['ds'] for r in runs]).mean(0), 1).tolist())
    line("used delay ms", col(runs, "profile", "used_delay"), 1); line("used pad frac", col(runs, "profile", "used_pad_frac"))
    say("\n== transfer"); line("surrogate test acc", col(runs, "transfer", "surrogate_test_acc"))
    line("transfer ER", col(runs, "transfer", "victim", "escalation")); line("transfer cost", col(runs, "transfer", "victim", "cost_mflops"), 2)
    say("\n== defense")
    for k in ("clean_attack", "cpgd", "cpgd_2x_delay", "rand"):
        line(f"def {k} ER", col(runs, "defense", k, "escalation")); line(f"def {k} cost", col(runs, "defense", k, "cost_mflops"), 2)
    line("def light acc", col(runs, "defense", "light_only", "acc")); line("def light f1", col(runs, "defense", "light_only", "f1"))
    line("def cascade acc", col(runs, "defense", "cascade", "acc")); line("def cascade ER (test)", col(runs, "defense", "cascade", "escalation"))
    say("\n== hyper")
    for key in hy[0]["hyper"]:
        say(f" {key} flops {hy[0]['hyper'][key]['flops']/1e6:.3f}")
        for a, b in (("light_only", "acc"), ("light_only", "f1"), ("cascade", "acc"), ("clean_attack", "escalation"),
                     ("rand", "escalation"), ("cpgd", "escalation"), ("cpgd", "cost_mflops")):
            line(f"   {a} {b}", col(hy, "hyper", key, a, b))
    say("\n== split sizes")
    for k in ("train", "val", "test"):
        line(f"n {k}", col(runs, "n", k), 0)
    with open(os.path.join(args.out, "summary.txt"), "w") as f:
        f.write("\n".join(L) + "\n")
    print("\n".join(L))


if __name__ == "__main__":
    main()
