# Code and data for the revised manuscript (PHYSD-D-26-01781)

"The Vakhitov–Kolokolov criterion beyond Hermiticity: zero-mode Jordan chains
and a parity index for solitons with gain and loss"

This folder holds the scripts that were added for the revision, the data they
produced, and the figures of the revised paper. The scripts import the package
`nhvk` (`src/nhvk`, branch `st-yau-2026` of the repository); copy them into
`scripts/` of that branch, or set the environment variable `NHVK_SRC` to the
path of its `src` directory.

## Which script produces what

| Item in the revised paper | Script | Output files (in `data/`) |
|---|---|---|
| Table 1, Fig. 1, first block of Table B.1 (PT-symmetric double well) | `12_pt_double_well.py` | `pt_double_well_threshold.csv`, `pt_double_well_sweep.csv`, `pt_double_well_hermitian.csv` |
| Table 2, collisions quoted in Sec. 5.3 (Wadati branch) | `07_kappa_branch.py` (already in the repository) | `kappa_branch.csv`, `hopf_collisions.csv` |
| Zero of kappa on the Wadati branch (Sec. 5.3), second block of Table B.1, Hermitian check of App. B | `08_kappa_local_bifurcation.py` (already in the repository) | `kappa_local_bifurcation.csv`, `kappa_hermitian_limit.csv` |
| Fig. 2 and the ranges quoted in Sec. 5.3 | `15_wadati_sweep.py` | `wadati_sweep.csv`, `wadati_sweep_summary.csv` |
| Table 3, Sec. 5.4, third and fourth blocks of Table B.1 (cubic–quintic branch) | `13_cubic_quintic_crossing.py` | `cq_crossing_summary.csv`, `cq_crossing_ladder.csv`, `cq_crossing_parity.csv` |
| Table 4, Fig. 3, Sec. 6.3, last block of Table B.1 (isolated states) | `14_slaved_states.py` | `slaved_base.csv`, `slaved_mu_sweep.csv`, `slaved_eigenvalue.csv` |
| Figures 1–3 | `16_figures.py` | `figures/fig1_pt_double_well.pdf`, `figures/fig2_wadati_branch.pdf`, `figures/fig3_slaved_states.pdf` |
| LaTeX tables of the manuscript | `manuscript_build/make_tables.py` | reads the csv files, writes the tables into the assembled `.tex` |

Scripts 01–06 and 09–11 of the repository are not used for any number in the
revised manuscript; most of them belong to material that has been removed (the
conditioning factor, the biorthogonal power Q as a criterion, the intertwiner
test).

## How to run

```
export NHVK_SRC=/path/to/nonhermitian-vk/src        # branch st-yau-2026
python 12_pt_double_well.py        --outdir data     # about 15 min on one core
python 13_cubic_quintic_crossing.py --outdir data    # about 2 min
python 14_slaved_states.py         --outdir data     # about 5 min
python 15_wadati_sweep.py          --outdir data     # about 2 min
python 16_figures.py --data data --outdir figures
```

`07_kappa_branch.py` and `08_kappa_local_bifurcation.py` are run as in the
repository; their csv output must be in the same `data/` directory before
`16_figures.py` and `make_tables.py` are run.

Python 3 with numpy, scipy and matplotlib. The data here were produced with
Python 3.13.18, numpy 2.5.3 and scipy 1.18.1.

## What the numbers are

Every script prints the quantities it computes and writes them to csv; nothing
in the tables of the paper is typed by hand. Grids are given as (X, n_x): the
periodic interval [-X, X) with n_x Fourier points. The convention for counting
unstable eigenvalues on a truncated domain, and its limitation, are described
in Appendix B of the paper.
