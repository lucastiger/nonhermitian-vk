"""Crossing through the origin without conjugation symmetry (cubic-quintic Wadati branch).

Branch: g = x exp(-x^2/2), V = -g^2, G = g' (not PT-symmetric), N(s) = -s + beta s^2.
For beta != 0 the spectrum is no longer invariant under lambda -> conj(lambda), so
only the reflection lambda -> -conj(lambda) is available.  At the zero omega_kappa
of kappa the second chain scalar kappa_2 is real and nonzero, the algebraic
multiplicity of lambda = 0 is three, and a single eigenvalue crosses the origin
along the imaginary axis with

        lambda_1(omega) = -i kappa(omega)/kappa_2(omega_kappa) (1 + o(1)).

The script locates omega_kappa, evaluates kappa_2 and the chain residuals, compares
lambda_1 with the prediction on a ladder of offsets, and tabulates the unstable
count n_u and the parity product (-1)^{n_u} sign(kappa) on both sides.

Outputs (in --outdir): cq_crossing_summary.csv, cq_crossing_ladder.csv, cq_crossing_parity.csv
"""
from __future__ import annotations

import os
os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("MKL_NUM_THREADS", "1")

import argparse
import csv
import sys
import time
from pathlib import Path

import numpy as np

sys.path.insert(0, os.environ.get("NHVK_SRC", str(Path(__file__).resolve().parents[1] / "src")))
from nhvk.core import make_grid
from nhvk.kappa import (Branch, build_wadati, chi0_at, enclosed_modes, jordan_chain,
                        kappa_at, n_unstable, secant, sym_defect)
from nhvk.profiles import wadati_gaussian

BETAS = (0.05, 0.10)
GRIDS = ((22.0, 320), (26.0, 384))
LADDER = (-8e-5, -4e-5, -2e-5, -1e-5, 1e-5, 2e-5, 4e-5, 8e-5)
PARITY_OFFSETS = (-0.03, -0.02, -0.01, -0.004, 0.004, 0.01, 0.02, 0.03)


def small_eigs(Lm, radius=0.2):
    ev = np.linalg.eigvals(Lm)
    s = ev[np.abs(ev) < radius]
    return s[np.argsort(np.abs(s))]


def run(outdir: Path) -> None:
    t0 = time.time()
    summ, ladder, parity = [], [], []
    for (Lx, N) in GRIDS:
        x, D2, dx = make_grid(Lx, N)
        for beta in BETAS:
            M, phi = build_wadati(wadati_gaussian, 1.0, -0.5, x, D2, dx, -1.0, beta=beta,
                                  report=False)
            br = Branch(M, phi, -0.5, dx, dom=0.01)
            om_k, k_res = secant(lambda o: br.kappa(o)[0], -0.30, -0.24, tol=1e-13)
            ph = br.at(om_k)
            chi, Q, s1, s2, _, Lm = chi0_at(M, ph, om_k, dx)
            kap, k2, k3, res = jordan_chain(M, ph, om_k, dx, chi)
            sm = small_eigs(Lm)
            tau = sm[3]                       # the eigenvalue that is not part of the triple zero
            P = float(np.sum(np.abs(ph)**2)*dx)
            Pp = kappa_at(M, ph, om_k, dx, chi)[1]
            _, in_disk = enclosed_modes(Lm, om_k, x, Lx)
            summ.append((Lx, N, beta, om_k, k_res, P, Pp, k2.real, abs(k2.imag), res[0], res[1],
                         res[2], tau.real, tau.imag, float(np.max(np.abs(sm[:3]))), s1, s2,
                         sym_defect(in_disk, "A"), sym_defect(in_disk, "B")))
            print(f"(Lx,N)=({Lx:g},{N}) beta={beta}: omega_kappa = {om_k:.10f}  kappa_2 = {k2.real:+.6f} "
                  f"(Im {abs(k2.imag):.1e})  chain residuals {res[0]:.1e} {res[1]:.1e} {res[2]:.1e}  "
                  f"tau = {tau.imag:+.6f}i  triple-zero cluster radius {np.max(np.abs(sm[:3])):.1e}  "
                  f"P' = {Pp:.4f}  [{time.time()-t0:.0f}s]")
            for d in LADDER:
                om = om_k + d
                ph = br.at(om)
                chi_d, _, _, _, _, Lmd = chi0_at(M, ph, om, dx, chi_prev=chi)
                kd = kappa_at(M, ph, om, dx, chi_d)[0].real
                sm = small_eigs(Lmd)
                lam1, lam2 = sm[2], sm[3]
                pred = -kd/k2.real
                # product formula with the factor frozen at omega_kappa (contour enclosing tau):
                # lambda_1 lambda_2 = -i kappa tau/kappa_2, a real number
                prod_meas = (lam1*lam2).real
                prod_pred = kd*tau.imag/k2.real
                ladder.append((Lx, N, beta, d, kd, lam1.real, lam1.imag, pred, lam1.imag/pred,
                               lam2.imag, prod_meas, prod_pred))
                print(f"     d = {d:+.0e}  kappa = {kd:+.6e}  lambda_1 = {lam1.real:+.1e}{lam1.imag:+.6e}i  "
                      f"-kappa/kappa_2 = {pred:+.6e}  ratio = {lam1.imag/pred:.4f}")
            for d in PARITY_OFFSETS:
                om = om_k + d
                ph = br.at(om)
                chi_d, _, _, _, _, Lmd = chi0_at(M, ph, om, dx, chi_prev=chi)
                kd = kappa_at(M, ph, om, dx, chi_d)[0].real
                enc, in_disk = enclosed_modes(Lmd, om, x, Lx)
                nu_ = n_unstable(enc, 1e-4)
                sm = small_eigs(Lmd)[2:4]
                parity.append((Lx, N, beta, om, kd, nu_, int(((-1)**nu_)*np.sign(kd)),
                               sm[0].real, sm[0].imag, sm[1].real, sm[1].imag,
                               sym_defect(in_disk, "A"), sym_defect(in_disk, "B")))
                print(f"     omega = {om:.6f}  kappa = {kd:+.5f}  n_u = {nu_}  parity product = "
                      f"{((-1)**nu_)*np.sign(kd):+.0f}  small eigenvalues {np.array2string(sm, precision=5)}")
    for name, header, rows in (
        ("cq_crossing_summary.csv",
         ["Lx", "N", "beta", "omega_kappa", "kappa_at_root", "P", "P_prime", "kappa2", "abs_Im_kappa2",
          "chain_res1", "chain_res2", "chain_res3", "Re_tau", "Im_tau", "triple_zero_radius",
          "s_last", "s_prev", "reflection_defect", "conjugation_defect"], summ),
        ("cq_crossing_ladder.csv",
         ["Lx", "N", "beta", "offset", "kappa", "Re_lambda1", "Im_lambda1", "minus_kappa_over_kappa2",
          "ratio", "Im_lambda2", "lambda1_lambda2_measured", "lambda1_lambda2_predicted"], ladder),
        ("cq_crossing_parity.csv",
         ["Lx", "N", "beta", "omega", "kappa", "n_unstable", "parity_product", "Re_ev1", "Im_ev1",
          "Re_ev2", "Im_ev2", "reflection_defect", "conjugation_defect"], parity)):
        with open(outdir/name, "w", newline="") as fh:
            w = csv.writer(fh)
            w.writerow(header)
            w.writerows(rows)
    print(f"wrote 3 csv files to {outdir}  [{time.time()-t0:.0f}s]")
    print("OK")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--outdir", default="data")
    a = ap.parse_args()
    out = Path(a.outdir)
    out.mkdir(parents=True, exist_ok=True)
    run(out)
