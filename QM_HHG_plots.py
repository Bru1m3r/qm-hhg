#!/usr/bin/env python3
"""
QM_HHG_plots.py -- table and figure of the quantum cutoff study

  python3 QM_HHG_plots.py           run the 11 cases, write the table, draw the figure
  python3 QM_HHG_plots.py --reuse   redraw from QM_HHG_figures/cutoffs.json (seconds)

Keep it in the same folder as QM_HHG.py.
"""
import argparse
import json
import os

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from QM_HHG import CLASSICAL, F, IP_EV, classical, quantum, sweeps

OUT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "QM_HHG_figures")


def table(rI, rL):
    lines = [f"Argon, I_p = {IP_EV} eV. Cutoffs in eV.",
             "1e-1, 1e-2: yield falls to this fraction of the median plateau.", "",
             f"{'I (W/cm2)':>10}{'nm':>6}{'Up':>8}{'gamma':>7}{'F':>7}{'classical':>11}{'Lewenstein':>12}"
             f"{'SFA 1e-1':>10}{'SFA 1e-2':>10}{'TDSE 1e-1':>11}{'TDSE 1e-2':>11}{'ground pop':>12}"]
    for r in rI + rL[1:]:
        U = r["Up_eV"]; f = F(IP_EV / U)
        lines.append(f"{r['I']:10.2e}{r['lam_nm']:6.0f}{U:8.2f}{r['gamma']:7.2f}{f:7.3f}"
                     f"{IP_EV + CLASSICAL * U:11.1f}{CLASSICAL * U + f * IP_EV:12.1f}"
                     f"{r['cut']['SFA'][0]:10.1f}{r['cut']['SFA'][1]:10.1f}"
                     f"{r['cut']['TDSE'][0]:11.1f}{r['cut']['TDSE'][1]:11.1f}{r['pop_end']:12.3f}")
    lines += ["", "Checks of F against the paper:",
              f"  I_p << U_p: F(0.05) = {F(0.05):.3f}   (paper, Eq. 47: 1.32 in the limit)",
              f"  Fig. 6, I_p = 30, U_p = 20 and 10: {CLASSICAL * 20 + F(1.5) * 30:.1f} and "
              f"{CLASSICAL * 10 + F(3.0) * 30:.1f}   (paper: 101 and 69)"]
    return "\n".join(lines) + "\n"


BLUE, VIOLET, AQUA = "#257de0", "#7a3fb0", "#00967a"     # blue as in Lucas's figures
INK, INK_2, GRID = "#191919", "#666666", "#e6e6e6"


def set_style():
    plt.rcParams.update({
        "font.family": "serif", "mathtext.fontset": "cm", "font.size": 9,
        "axes.labelsize": 9, "axes.titlesize": 9, "legend.fontsize": 7.5,
        "xtick.labelsize": 8, "ytick.labelsize": 8,
        "axes.edgecolor": INK_2, "axes.labelcolor": INK,
        "xtick.color": INK_2, "ytick.color": INK_2, "text.color": INK,
        "axes.spines.top": False, "axes.spines.right": False,
        "axes.grid": True, "grid.color": GRID, "grid.linewidth": 0.6,
        "lines.linewidth": 1.6, "lines.markersize": 5, "legend.frameon": False,
        "savefig.bbox": "tight", "savefig.dpi": 300, "pdf.fonttype": 42,
    })


def bars(ax, x, rows, ref, name, marker, colour, dx):
    lo, hi = (np.array([r["cut"][name][k] for r in rows]) - ref for k in (0, 1))
    ax.vlines(x + dx, lo, hi, color=colour, lw=1.3, zorder=3)
    ax.plot(x + dx, lo, marker, color=colour, ms=4.6, zorder=4, label=name)
    ax.plot(x + dx, hi, marker, mfc="white", mec=colour, mew=1.1, ms=4.6, zorder=4)
    return lo, hi


def figure(rI, rL):
    I = np.array([r["I"] for r in rI]) / 1e14
    lam = np.array([r["lam_nm"] for r in rL]) / 1e3
    UI, UL = (np.array([r["Up_eV"] for r in rs]) for rs in (rI, rL))
    set_style()
    fig, (a, b) = plt.subplots(1, 2, figsize=(5.25, 2.45))

    x = np.linspace(0.85, 2.15, 27)
    u = UI[0] / I[0] * x
    i_gamma = IP_EV / 2 / (UI[0] / I[0])
    a.axvspan(0.85, i_gamma, color=GRID, zorder=0)
    a.text(0.88, 0.97, r"$\gamma>1$", transform=a.get_xaxis_transform(), va="top", fontsize=7.5, color=INK_2)
    a.plot(x, classical(u), color=BLUE, label=r"$I_p+3.17\,U_p$")
    a.plot(x, quantum(u), "--", color=INK, label="Lewenstein")
    bars(a, I, rI, 0, "SFA", "^", AQUA, -0.02)
    bars(a, I, rI, 0, "TDSE", "D", VIOLET, 0.02)
    a.set(xlim=(0.85, 2.15), ylim=(28, 70), xlabel="Intensity ($10^{14}$ W cm$^{-2}$)",
          ylabel="Cutoff photon energy (eV)")
    a.set_title("(a) 800 nm", loc="left")
    a.plot(2.0, classical(UI[-1]), "s", ms=9, mfc="none", mec=INK, mew=1.1, zorder=5)
    a.legend(loc="lower right", fontsize=6.8, handlelength=1.8, labelspacing=0.25)

    x = np.linspace(0.72, 2.08, 35)
    u = UL[0] / lam[0] ** 2 * x ** 2
    b.axhline(0, color=BLUE)
    b.plot(x, quantum(u) - classical(u), "--", color=INK)
    bars(b, lam, rL, classical(UL), "SFA", "^", AQUA, -0.02)
    bars(b, lam, rL, classical(UL), "TDSE", "D", VIOLET, 0.02)
    b.set(xlim=(0.72, 2.08), ylim=(-11, 13), xlabel="Wavelength (µm)",
          ylabel=r"Shift from $I_p+3.17\,U_p$ (eV)")
    b.plot(0.8, 0, "s", ms=9, mfc="none", mec=INK, mew=1.1, zorder=5, clip_on=False)
    b.set_title(r"(b) $2\cdot10^{14}$ W cm$^{-2}$", loc="left")
    fig.tight_layout(w_pad=1.5)
    for ext in ("pdf", "png"):
        fig.savefig(os.path.join(OUT, f"fig1_quantum_cutoff.{ext}"))
    plt.close(fig)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--reuse", action="store_true", help="redraw from the saved cutoffs")
    args = ap.parse_args()
    os.makedirs(OUT, exist_ok=True)
    path = os.path.join(OUT, "cutoffs.json")
    if args.reuse:
        with open(path) as f:
            d = json.load(f)
        rI, rL = d["intensity"], d["wavelength"]
    else:
        rI, rL = sweeps()
        with open(path, "w") as f:
            json.dump(dict(intensity=rI, wavelength=rL), f, indent=1)
    text = table(rI, rL)
    with open(os.path.join(OUT, "cutoffs.txt"), "w") as f:
        f.write(text)
    print(text)
    figure(rI, rL)


if __name__ == "__main__":
    main()
