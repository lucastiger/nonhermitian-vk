"""PT-symmetric double well: the symmetry-breaking threshold is a zero of kappa.

Model:  i psi_t = -psi_xx + V psi - |psi|^2 psi + i G psi,
        V(x) = -V0 [sech^2(x-d) + sech^2(x+d)]            (even)
        G(x) = gamma [sech^2(x-d) - sech^2(x+d)]          (odd)   -> PT-symmetric

At gamma = 0 the symmetric state loses stability at a pitchfork bifurcation,
where the second eigenvalue of L_+ crosses zero and ker L becomes two-dimensional.
For gamma != 0 the PT-symmetric branch continues smoothly through the threshold
with a one-dimensional kernel, P'(omega) has no zero there, and the exchange of
stability takes place at a zero of kappa (Theorems 1-2 of the revised paper).

For each gamma and each grid the script computes
  * omega_kappa : zero of kappa, by secant on kappa alone (no eigenvalue solve);
  * omega_c     : zero of nu = lambda^2 of the critical pair, by secant on
                  nu = (1/2) tr(L_Gamma^2) from a contour projection;
  * the chain scalars kappa_2, kappa_3 at omega_kappa, C = -i/kappa_3, and the
    measured nu'/kappa';
  * P, P', and the second singular value of L^dagger at omega_kappa.
It also writes a fine omega-sweep at gamma = GAMMA_FIG for the figure.

Outputs (in --outdir):
  pt_double_well_threshold.csv, pt_double_well_sweep.csv, pt_double_well_hermitian.csv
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
from numpy.linalg import eigh, eigvalsh

sys.path.insert(0, os.environ.get("NHVK_SRC", str(Path(__file__).resolve().parents[1] / "src")))
from nhvk.core import ip, make_grid, pt_gauge
from nhvk.kappa import (Lplus, QuinticModel, chi0_at, contour_block, jordan_chain,
                        kappa_at, move_omega, newton_robust, nu_from_block, secant)

V0, DWELL, SIGMA = 2.0, 1.5, -1.0
GAMMAS = (0.05, 0.10, 0.20)
GRIDS = ((24.0, 384), (30.0, 480), (36.0, 576))
GAMMA_FIG, GRID_FIG = 0.10, (30.0, 480)
OM_START = -1.30


def profiles(x):
    V = -V0*(1/np.cosh(x - DWELL)**2 + 1/np.cosh(x + DWELL)**2)
    g = 1/np.cosh(x - DWELL)**2 - 1/np.cosh(x + DWELL)**2
    return V, g


def hermitian_branch(Lx, N):
    """Symmetric Hermitian state at OM_START and the pitchfork frequency."""
    x, D2, dx = make_grid(Lx, N)
    V, g = profiles(x)
    E, U = eigh(-D2 + np.diag(V))
    u0 = U[:, 0]/np.sqrt(np.sum(U[:, 0]**2)*dx)
    u0 *= np.sign(u0[N//2])
    M = QuinticModel(V, g, SIGMA, x, D2, dx, 0.0)
    om = E[0] - 0.02
    ph = newton_robust(M, np.sqrt(0.02/np.sum(u0**4*dx))*u0 + 0j, om, 0.0)
    if ph is None:
        raise RuntimeError("Hermitian seed failed")
    state = {"ph": ph, "om": om}

    def at(o):
        p, oo = move_omega(M, state["ph"], state["om"], o, dom=0.01, eps=0.0)
        if p is None:
            raise RuntimeError(f"Hermitian continuation failed at {o}")
        p = p*np.exp(-1j*np.angle(p[np.argmax(np.abs(p))]))
        state["ph"], state["om"] = p, oo
        return p

    def second_Lplus(o):
        return eigvalsh(Lplus(M, at(o).real, o))[1]

    om_pf, _ = secant(second_Lplus, -1.40, -1.46, tol=1e-12)
    P_pf = float(np.sum(np.abs(at(om_pf))**2)*dx)
    Pp = (np.sum(np.abs(at(om_pf + 1e-3))**2) - np.sum(np.abs(at(om_pf - 1e-3))**2))*dx/2e-3
    ph0 = at(OM_START).copy()
    return x, D2, dx, V, g, E[:2], om_pf, P_pf, float(Pp), ph0


class PTBranch:
    """PT-symmetric branch at fixed gamma; chi_0 is transported by continuity."""

    def __init__(self, M, ph, om, dx, dom=0.01):
        self.M, self.ph, self.om, self.dx, self.dom = M, ph.copy(), om, dx, dom
        self.chi = chi0_at(M, ph, om, dx)[0]

    def at(self, om):
        # steps smaller than 1e-12 are below the resolution of move_omega; the final
        # Newton solve puts the state exactly at the requested frequency
        while abs(om - self.om) > 1e-12:
            st = np.sign(om - self.om)*min(self.dom, abs(om - self.om))
            p, o = move_omega(self.M, self.ph, self.om, self.om + st, dom=self.dom)
            if p is None:
                raise RuntimeError(f"continuation failed near omega = {self.om}")
            self.ph, self.om = pt_gauge(p, self.dx), o
            self.chi = chi0_at(self.M, self.ph, self.om, self.dx, chi_prev=self.chi)[0]
        if om != self.om:
            p = newton_robust(self.M, self.ph, om, 1.0)
            if p is None:
                raise RuntimeError(f"Newton failed at omega = {om}")
            self.ph, self.om = pt_gauge(p, self.dx), om
        return self.ph

    def scalars(self, om):
        ph = self.at(om)
        chi, Q, s1, s2, _, Lm = chi0_at(self.M, ph, om, self.dx, chi_prev=self.chi)
        kap, Pp, _ = kappa_at(self.M, ph, om, self.dx, chi)
        P = float(np.sum(np.abs(ph)**2)*self.dx)
        return dict(kappa=float(kap.real), imkappa=float(kap.imag), Pp=float(Pp),
                    P=P, Q=float(Q.real), s1=float(s1), s2=float(s2), L=Lm, chi=chi)

    def kappa(self, om):
        return self.scalars(om)["kappa"]

    def nu(self, om, r=0.12):
        ph = self.at(om)
        _, Lc, _ = contour_block(self.M.Lop(ph, om, 1.0), r=r, seed=0)
        if Lc is None or Lc.shape[0] != 4:
            return float("nan")
        return nu_from_block(Lc)


def pt_branch(x, D2, dx, V, g, ph0, gamma):
    M = QuinticModel(V, gamma*g, SIGMA, x, D2, dx, 0.0)
    ph = ph0.copy()
    for e in np.linspace(0, 1, 21)[1:]:
        ph = newton_robust(M, ph, OM_START, e)
        if ph is None:
            raise RuntimeError("gain-loss continuation failed")
    return PTBranch(M, pt_gauge(ph, dx), OM_START, dx)


def bracket_kappa(br, lo=-1.30, hi=-1.50, step=0.01):
    prev_o, prev_k = lo, br.kappa(lo)
    o = lo
    while o > hi + 1e-12:
        o = round(o - step, 10)
        k = br.kappa(o)
        if prev_k*k < 0:
            return prev_o, o
        prev_o, prev_k = o, k
    raise RuntimeError("no sign change of kappa found")


def run(outdir: Path) -> None:
    t0 = time.time()
    thr_rows, herm_rows, sweep_rows = [], [], []
    for (Lx, N) in GRIDS:
        x, D2, dx, V, g, E, om_pf, P_pf, Pp_pf, ph0 = hermitian_branch(Lx, N)
        herm_rows.append((Lx, N, E[0], E[1], om_pf, P_pf, Pp_pf))
        print(f"(Lx, N) = ({Lx:g}, {N}): linear levels {E[0]:.6f}, {E[1]:.6f}; "
              f"Hermitian pitchfork omega_pf = {om_pf:.10f}, P = {P_pf:.6f}, P' = {Pp_pf:.5f}")
        for gamma in GAMMAS:
            br = pt_branch(x, D2, dx, V, g, ph0, gamma)
            a, b = bracket_kappa(br)
            om_k, k_res = secant(br.kappa, a, b, tol=1e-13)
            sc = br.scalars(om_k)
            ph = br.at(om_k)
            kap, k2, k3, res = jordan_chain(br.M, ph, om_k, dx, sc["chi"])
            om_c, nu_res = secant(br.nu, om_k - 2e-3, om_k + 2e-3, tol=1e-13)
            h = 2e-3
            nup = (br.nu(om_k + h) - br.nu(om_k - h))/(2*h)
            kp = (br.kappa(om_k + h) - br.kappa(om_k - h))/(2*h)
            C = (-1j/k3).real
            thr_rows.append((Lx, N, gamma, om_k, om_c, om_c - om_k, sc["P"], sc["Pp"],
                             abs(k2), k3.imag, abs(k3.real), C, nup/kp, sc["s1"], sc["s2"],
                             res[0], res[1], res[2]))
            print(f"   gamma = {gamma:4.2f}: omega_kappa = {om_k:.12f}  omega_c = {om_c:.12f} "
                  f"(diff {om_c - om_k:+.1e});  P' = {sc['Pp']:.5f};  |kappa_2| = {abs(k2):.1e};  "
                  f"kappa_3 = {k3.imag:+.5f}i;  C = {C:.6f};  nu'/kappa' = {nup/kp:.6f};  "
                  f"s_prev = {sc['s2']:.3e}   [{time.time()-t0:.0f}s]")
            if gamma == GAMMA_FIG and (Lx, N) == GRID_FIG:
                br2 = pt_branch(x, D2, dx, V, g, ph0, gamma)
                for o in np.round(np.arange(-1.30, -1.6001, -0.005), 4):
                    s = br2.scalars(o)
                    ev = np.linalg.eigvals(s["L"])
                    ev = ev[np.argsort(np.abs(ev))]
                    pair = ev[2:4]
                    nu = float(np.real(-pair[0]*pair[1]))
                    gap = ev[np.abs(ev) < 0.999*abs(o)]
                    sweep_rows.append((o, s["P"], s["Pp"], s["kappa"], s["Q"], nu,
                                       float(np.max(gap.imag)), s["s2"]))
    with open(outdir/"pt_double_well_threshold.csv", "w", newline="") as fh:
        w = csv.writer(fh)
        w.writerow(["Lx", "N", "gamma", "omega_kappa", "omega_c", "omega_c_minus_omega_kappa",
                    "P", "P_prime", "abs_kappa2", "Im_kappa3", "abs_Re_kappa3", "C_pred",
                    "nu_prime_over_kappa_prime", "s_last", "s_prev", "chain_res1",
                    "chain_res2", "chain_res3"])
        w.writerows(thr_rows)
    with open(outdir/"pt_double_well_hermitian.csv", "w", newline="") as fh:
        w = csv.writer(fh)
        w.writerow(["Lx", "N", "E0", "E1", "omega_pf", "P_pf", "P_prime_pf"])
        w.writerows(herm_rows)
    with open(outdir/"pt_double_well_sweep.csv", "w", newline="") as fh:
        w = csv.writer(fh)
        w.writerow(["omega", "P", "P_prime", "kappa", "Q", "nu_pair", "max_Im_lambda_gap", "s_prev"])
        w.writerows(sweep_rows)
    print(f"wrote 3 csv files to {outdir}  [{time.time()-t0:.0f}s]")
    print("OK")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--outdir", default="data")
    a = ap.parse_args()
    out = Path(a.outdir)
    out.mkdir(parents=True, exist_ok=True)
    run(out)
