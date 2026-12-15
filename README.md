# README
<a href="https://github.com/psf/black"><img alt="Code style: black" src="https://img.shields.io/badge/code%20style-black-000000.svg"></a>

This repository contains everything needed to reproduce the analysis of [Smith et al. (2026)](https://doi.org/10.31223/X5S432). A brief overview follows:
- plot_NAO_paper_figs.py contains the code for generating Supplemental Figures 1-7 and Table 1 in the main text
- plot_dmd_anim.py contains the code for generating Figure 1
- spectra.ipynb contains the code for generating Figure 2
- dmd_comp.py contains the code for Figure 3
- am_noise.ipynb contains the code for Figure 4
- dmd.ipynb contains the code for Supplemental Figure 8
- calc_EOF.py, proj_EOF.py, regress_EOF.py, and calc_nao_budget.py contain the code performing the EOF analysis supporting plot_NAO_paper_figs.py
- fetch_nao_merra.py can be used in conjunction with a text file containing the raw URLs from NASA GESDISC to download and pre-process the data (not provided, but easily obtainable from GESDISC)
- the utils sub-directory contains useful functions shared across scripts
- dmd_env.yml contains the environment configuration file
