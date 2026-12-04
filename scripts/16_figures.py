"""Figures 1-3 of the revised paper, drawn from the csv files written by scripts 07, 12, 14, 15.

    python 16_figures.py --data DATA_DIR --outdir FIG_DIR

Inputs (all in DATA_DIR)
  pt_double_well_sweep.csv, pt_double_well_threshold.csv      (script 12)
  wadati_sweep.csv, hopf_collisions.csv                       (scripts 15 and 07)
  slaved_mu_sweep.csv, slaved_base.csv, slaved_eigenvalue.csv (script 14)
Outputs (in FIG_DIR)
  fig1_pt_double_well.pdf, fig2_wadati_branch.pdf, fig3_slaved_states.pdf

Nothing is computed here beyond reading the tables; the only derived curve is
C*kappa in Fig. 1(b), with C taken from pt_double_well_threshold.csv.
"""
from __future__ import annotations

import argparse
import csv
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

WIDTH = 6.4           # inches: text width of the single-column preprint layout
C_KAPPA = "#1f4e9c"   # kappa (focal quantity) everywhere
C_P = "#8a8a8a"       # dP/domega
C_Q = "#c9a227"       # dQ/domega
C_UNST = "#b3402e"    # growth rates / instability
C_REF = "#555555"


def set_style() -> None:
    plt.rcParams.update({
        "font.size": 9, "axes.titlesize": 9, "axes.labelsize": 9,
        "legend.fontsize": 8, "xtick.labelsize": 7, "ytick.labelsize": 7,
        "axes.spines.top": False, "axes.spines.right": False,
        "xtick.direction": "out", "ytick.direction": "out",
        "legend.frameon": False, "axes.titleweight": "normal", "axes.titlelocation": "left",
        "savefig.dpi": 400, "savefig.bbox": "tight", "pdf.fonttype": 42, "ps.fonttype": 42,
        "mathtext.fontset": "dejavusans",
    })


def read(path: Path) -> dict[str, np.ndarray]:
    with open(path, newline="") as fh:
        rows = list(csv.DictReader(fh))
    return {k: np.array([float(r[k]) for r in rows]) for k in rows[0]}


def letter(ax, s, dx=-0.16):
    ax.text(dx, 1.03, s, transform=ax.transAxes, fontsize=10, fontweight="bold",
            va="bottom", ha="left")


# ----------------------------------------------------------------------------- Fig. 1
def fig_pt(data: Path, gamma: float = 0.10, grid=(30.0, 480)):
    sw = read(data / "pt_double_well_sweep.csv")
    th = read(data / "pt_double_well_threshold.csv")
    sel = (np.abs(th["gamma"] - gamma) < 1e-12) & (th["Lx"] == grid[0]) & (th["N"] == grid[1])
    om_k = float(th["omega_kappa"][sel][0])
    C = float(th["C_pred"][sel][0])
    om = sw["omega"]

    fig, (a, b) = plt.subplots(1, 2, figsize=(1.115*WIDTH, 2.75), gridspec_kw={"wspace": 0.40})
    a.axhline(0, color=C_REF, lw=0.5)
    a.plot(om, sw["P_prime"], color=C_P, lw=1.2)
    a.plot(om, sw["kappa"], color=C_KAPPA, lw=1.8)
    a.axvline(om_k, color=C_REF, lw=0.6, ls=":")
    a.set_xlabel(r"frequency $\omega$")
    a.set_ylabel(r"$\kappa$,  $dP/d\omega$")
    a.set_title(r"$\kappa$ changes sign; $dP/d\omega$ does not")
    a.text(-1.565, 4.75, r"$\kappa$", color=C_KAPPA, ha="left", va="bottom")
    a.text(-1.565, -4.55, r"$dP/d\omega$", color=C_P, ha="left", va="bottom")
    a.text(om_k + 0.006, 0.97, r"$\omega_\kappa$", color=C_REF, transform=a.get_xaxis_transform(),
           ha="left", va="top", fontsize=8)
    a.margins(x=0.02, y=0.12)
    letter(a, "a")

    b.axhline(0, color=C_REF, lw=0.5)
    b.plot(om, C * sw["kappa"], color=C_KAPPA, lw=1.2, ls="--", label=r"$\mathcal{C}\,\kappa(\omega)$")
    b.plot(om, sw["nu_pair"], ls="none", marker="o", ms=2.6, mfc="none", mec=C_UNST, mew=0.7,
           label=r"computed $\lambda_\pm^2$")
    b.axvline(om_k, color=C_REF, lw=0.6, ls=":")
    b.set_xlabel(r"frequency $\omega$")
    b.set_ylabel(r"$\lambda_\pm^2$ of the critical pair")
    b.set_title(r"The pair follows $\lambda_\pm^2=\mathcal{C}\kappa$ near $\omega_\kappa$")
    b.legend(loc="upper left", handlelength=2.2)
    b.margins(x=0.02, y=0.08)
    letter(b, "b")
    return fig


# ----------------------------------------------------------------------------- Fig. 2
def fig_wadati(data: Path):
    sw = read(data / "wadati_sweep.csv")
    hh = read_hopf(data / "hopf_collisions.csv")
    om = sw["omega"]
    k = sw["kappa"]
    i = int(np.where(np.sign(k[:-1]) != np.sign(k[1:]))[0][0])
    om_k = om[i] - k[i]*(om[i+1] - om[i])/(k[i+1] - k[i])
    lo, hi = min(hh), max(hh)

    fig, (a, b) = plt.subplots(2, 1, figsize=(1.12*WIDTH, 4.9), sharex=True,
                               gridspec_kw={"hspace": 0.14, "height_ratios": [1.5, 1.0]})
    for ax in (a, b):
        ax.axvspan(lo, hi, color=C_UNST, alpha=0.08, lw=0)
        ax.axvspan(om_k, om[-1], color=C_UNST, alpha=0.08, lw=0)
        ax.axvline(om_k, color=C_REF, lw=0.6, ls=":")
    a.axhline(0, color=C_REF, lw=0.5)
    a.plot(om, sw["P_prime"], color=C_P, lw=1.2)
    a.plot(om, sw["Q_prime"], color=C_Q, lw=1.2)
    a.plot(om, k, color=C_KAPPA, lw=1.8)
    a.set_ylim(-7.4, 2.9)
    a.set_ylabel(r"$\kappa$,  $dP/d\omega$,  $dQ/d\omega$")
    a.set_title(r"Only $\kappa$ vanishes where an eigenvalue pair reaches the origin")
    a.text(-1.45, 1.55, r"$\kappa$", color=C_KAPPA, va="bottom")
    a.text(-1.45, -1.25, r"$dP/d\omega$", color=C_P, va="bottom")
    a.text(-1.45, 0.42, r"$dQ/d\omega$", color=C_Q, va="top")
    letter(a, "a", dx=-0.085)

    b.plot(om, np.maximum(sw["max_Im_lambda"], 0.0), color=C_UNST, lw=1.5)
    b.set_xlabel(r"frequency $\omega$")
    b.set_ylabel("largest growth rate\n" + r"$\max\,\mathrm{Im}\,\lambda$")
    b.set_ylim(-0.02, None)
    b.text(0.5*(lo + hi), 0.93, "quartet", transform=b.get_xaxis_transform(), ha="center",
           va="top", fontsize=8, color=C_UNST)
    b.text(om_k - 0.012, 0.93, r"$\omega_\kappa$", transform=b.get_xaxis_transform(), ha="right",
           va="top", fontsize=8, color=C_REF)
    b.set_xlim(om[0] - 0.02, om[-1] + 0.02)
    letter(b, "b", dx=-0.085)
    return fig


def read_hopf(path: Path) -> list[float]:
    with open(path, newline="") as fh:
        return [float(r["omega"]) for r in csv.DictReader(fh)]


# ----------------------------------------------------------------------------- Fig. 3
def fig_slaved(data: Path, grid=(40.0, 512)):
    mu = read(data / "slaved_mu_sweep.csv")
    base = read(data / "slaved_base.csv")
    ev = read(data / "slaved_eigenvalue.csv")
    sel = (base["Lx"] == grid[0]) & (base["N"] == grid[1])
    om_bar = float(base["omega_bar"][sel][0])
    slope = float(base["mu_prime_over_kappa"][sel][0])
    gam_old = float(base["old_bracket_over_kappa"][sel][0])
    e = ev["eps"][(ev["Lx"] == grid[0]) & (ev["N"] == grid[1])]
    lam = ev["Im_lambda1"][(ev["Lx"] == grid[0]) & (ev["N"] == grid[1])]

    fig, (a, b) = plt.subplots(1, 2, figsize=(WIDTH, 2.6), gridspec_kw={"wspace": 0.40})
    a.axhline(0, color=C_REF, lw=0.5)
    a.plot(mu["omega"], mu["mu"], color=C_KAPPA, lw=1.6)
    a.plot([om_bar], [0.0], marker="o", ms=4.5, mfc="white", mec=C_KAPPA, mew=1.1, ls="none")
    a.annotate(r"$\bar\omega$", (om_bar, 0.0), xytext=(6, 6), textcoords="offset points", fontsize=9)
    a.set_xlabel(r"frequency $\omega$ of the base family")
    a.set_ylabel(r"solvability function $\mu(\omega)$")
    a.set_title(r"States persist only at the zero of $\mu$")
    a.margins(x=0.03, y=0.08)
    letter(a, "a")

    ee = np.logspace(-3.15, -0.9, 50)
    b.plot(ee, slope*ee, color=C_KAPPA, lw=1.4)
    b.plot(ee, np.sqrt(abs(gam_old)*ee), color=C_P, lw=1.0, ls="--")
    b.plot(e[e > 0], np.abs(lam[e > 0]), ls="none", marker="o", ms=4, mfc=C_UNST, mec=C_UNST,
           label=r"$\varepsilon>0$")
    b.plot(-e[e < 0], np.abs(lam[e < 0]), ls="none", marker="s", ms=5.5, mfc="none", mec=C_UNST,
           mew=0.9, label=r"$\varepsilon<0$")
    b.set_xscale("log")
    b.set_yscale("log")
    b.set_xlabel(r"perturbation strength $|\varepsilon|$")
    b.set_ylabel(r"$|\lambda_1|$")
    b.set_title(r"One eigenvalue leaves the origin, linearly in $\varepsilon$")
    b.text(3.2e-2, 1.35e-2, r"$|\varepsilon\mu'(\bar\omega)/\kappa(\bar\omega)|$", color=C_KAPPA,
           fontsize=8, ha="left", va="top")
    b.text(7.5e-4, 1.45e-1, r"explicit term only, $\propto|\varepsilon|^{1/2}$", color=C_P, fontsize=8,
           ha="left", va="bottom")
    b.set_ylim(4.5e-4, 4.5e-1)
    b.legend(loc="lower right", title="computed", title_fontsize=8, handletextpad=0.3)
    letter(b, "b")
    return fig


FIGURES = {"fig1_pt_double_well": fig_pt, "fig2_wadati_branch": fig_wadati,
           "fig3_slaved_states": fig_slaved}

if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default="data")
    ap.add_argument("--outdir", default="figures")
    args = ap.parse_args()
    out = Path(args.outdir)
    out.mkdir(parents=True, exist_ok=True)
    set_style()
    for name, fn in FIGURES.items():
        f = fn(Path(args.data))
        f.savefig(out / f"{name}.pdf")
        plt.close(f)
        print("wrote", out / f"{name}.pdf")
