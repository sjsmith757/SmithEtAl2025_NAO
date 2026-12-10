#!/usr/bin/env python
# coding: utf-8
from argparse import ArgumentParser
import xarray as xr
from pathlib import Path
from typing import Optional
import numpy as np
import matplotlib.pyplot as plt
from matplotlib.transforms import blended_transform_factory
from cartopy.mpl.gridliner import LATITUDE_FORMATTER
from dask.diagnostics import ProgressBar
from utils.calc_emfc import match_grid
from utils.dmd_funcs import xr_dmd
from calc_EOF import comp_anoms
from utils.plot_utils import label_panels

plt.Figure.label_panels = label_panels

CODEDIR = Path(__file__).parent
ROOT = CODEDIR.parent / "data/6hrly"
pcnc = (
    "MERRA2_100.inst6_3d_ana_Np.UNAO_1D.ann_DJF_MAM_JJA_SON_ONDJFM.19800101_20231231.nc"
)
with xr.open_dataset((ROOT / "EOFs") / pcnc) as ds:
    EOFs = ds["EOF"].sel(season="ann")
EOFs /= EOFs.reduce(np.linalg.norm, "lat")
Z1 = EOFs.sel(pcrank=0) + 1.0j * EOFs.sel(pcrank=1)
Z2 = 1.0j * Z1.conj()


def projmag(X: np.ndarray, e: np.ndarray) -> np.ndarray:
    return np.abs(X @ e) / np.linalg.norm(e) / np.linalg.norm(X, axis=-1)


def check12(X: xr.DataArray) -> xr.DataArray:
    return (
        xr.concat(
            [
                xr.apply_ufunc(
                    projmag,
                    X.sel(lat=Z1.lat),
                    iZ,
                    input_core_dims=[["lat"], ["lat"]],
                    keep_attrs=True,
                ).expand_dims(z=[i])
                for i, iZ in enumerate([Z1, Z2])
            ],
            "z",
        )
        .max("z")
        .squeeze()
    )


def eigsort(eig: xr.DataArray, opt: Optional[xr.DataArray] = None) -> xr.DataArray:
    if opt is None:
        sortarr = eig
    else:
        sortarr = opt
    return (
        sortarr.sortby(eig.imag)
        .sortby(eig.real, ascending=False)
        .assign_coords(mode=np.arange(0, eig.mode.size))
    )


def collapse_mode_with_mask(arr: xr.DataArray, mask2d: xr.DataArray) -> xr.DataArray:
    keepdim = [d for d in mask2d.dims if d != "mode"][0]
    return (
        arr.where(mask2d)
        .stack(stacked=mask2d.dims)
        .dropna("stacked")
        .set_index(stacked=keepdim)
        .rename(stacked=keepdim)
    )


def annotate_ax(ax: plt.Axes, lag: float = 12):
    ax.axvline(lag, c="tab:red", ls="--")
    ax.text(
        *(lag, 1.01, "selected lag"),
        ha="center",
        c="tab:red",
        va="bottom",
        fontsize=9,
        transform=blended_transform_factory(ax.transData, ax.transAxes),
    )


parser = ArgumentParser(description="check DMD across lags")
parser.add_argument(
    "-d", "--diagnostic", action="store_true", help="show diagnostic figure"
)
SHOW_DIAGNOSTIC = parser.parse_args().diagnostic

unc = ROOT / "MERRA2_100.inst6_3d_ana_Np.U_NABAR_VINT.19800101_20231231.nc"
u = xr.open_dataset(unc, chunks={})["U"]
with ProgressBar():
    u.load()
u_dmd = match_grid(comp_anoms(u), ["lat"], roll_lon=False).sel(lat=slice(15, 75))
if SHOW_DIAGNOSTIC:
    eigs, Z = xr_dmd(u_dmd, lag=12 * 4, n=0.95)[:2]

    ncols = 4
    nrows = Z.mode.size // ncols + (1 if Z.mode.size % ncols != 0 else 0)
    fig, axs = plt.subplots(nrows, ncols, sharex=True, figsize=(3 * ncols, nrows * 2.0))
    ax: plt.Axes
    for ax, eig, mode in zip(axs.flatten(), eigs, Z.transpose("mode", ...)):
        mode.real.plot(
            ax=ax,
            _labels=False,
            label=rf"$\lambda_R$={1/eig.real:.1f} days",
            xlim=mode.lat[[0, -1]],
        )
        if eig.imag:
            mode.imag.plot(
                ax=ax, _labels=False, label=rf"$\lambda_I$={2*np.pi/eig.imag:.1f} days"
            )
        ax.xaxis.set_major_formatter(LATITUDE_FORMATTER)
        ax.axvline(45.0, c="k", lw=0.75)
        ax.axhline(0.0, c="k", lw=0.75)
        ax.legend(fontsize=8, loc="upper right")
        ax.set_title(f"{check12(mode).values.item()*100:.1f}%")
    extra_axs = Z.shape[1] % ncols
    if extra_axs != 0:
        for ax in axs[-1, -(ncols - extra_axs) :]:
            ax.remove()
    plt.tight_layout()
    plt.show()

eigs_list = []
Z_list = []
lags = np.arange(4.0, 16.1, 0.25)
for lag in lags:
    if lag % 1 == 0:
        print("day ", int(lag))
    eigl, Zl = xr_dmd(u_dmd, int(4 * lag), n=8)[:2]
    eigs_list.append(eigl)
    Z_list.append(Zl)

sorted_lag_eigs = xr.concat(
    [eigsort(e).expand_dims(lag=[lag]) for lag, e in zip(lags, eigs_list)], "lag"
)
Z_arr = xr.concat(
    [
        eigsort(eig, z).expand_dims(lag=[lag])
        for lag, eig, z in zip(lags, eigs_list, Z_list)
    ],
    "lag",
)

constant_eig_mag = (
    np.abs(np.abs(sorted_lag_eigs).sel(mode=slice(2)).diff("mode")) < 1e-13
)
dmd_eigs = collapse_mode_with_mask(sorted_lag_eigs.sel(mode=slice(2)), constant_eig_mag)
dmd_eigs.lag.attrs["units"] = "days"
dmd_Z = collapse_mode_with_mask(Z_arr.sel(mode=slice(2)), constant_eig_mag)
dmd_Z.lag.attrs["units"] = "days"

# plot
c1, c2 = ("tab:blue", "tab:orange")
ax1: plt.Axes
ax2: plt.Axes
fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(6.5, 3.5), sharex=True, dpi=100)
ax1b = ax1.twinx()
ax1.set_xlim(*lags[[0, -1]])
ax1.xaxis.set_major_locator(plt.MultipleLocator(3, 1))

annotate_ax(ax1)
(-1 / dmd_eigs.real).plot(ax=ax1, c=c1)
ax1.tick_params("y", labelcolor=c1, color=c1)
ax1.set_ylabel(r"$1/\lambda_R$ [days]", color=c1)
ax1.grid(axis="x", c="darkgray", ls=":")
# ax1.grid(axis='y',c=c1, ls=":")
ax1.set_title("")

(-2 * np.pi / dmd_eigs.imag).plot(ax=ax1b, c=c2, _labels=False)
ax1b.tick_params("y", labelcolor=c2, color=c2)
ax1b.set_ylabel(r"$2\pi/\lambda_I$ [days]", color=c2, rotation=-90, va="bottom")
ax1b.locator_params("y", nbins=5)
# we have to manually add the gridlines for ax1b onto ax1 so they are in the background
ax1.hlines(
    ax1b.get_yticks(),
    *ax1.get_xlim(),
    colors=c2,
    linestyles=":",
    zorder=0,
    linewidths=plt.rcParams.get("grid.linewidth", 0.75),
    transform=ax1b.transData,
)

annotate_ax(ax2)
check12(dmd_Z).plot(ax=ax2)
ax2.yaxis.tick_right()
ax2.yaxis.set_label_position("right")
ax2.set_ylabel("pattern correlation w/ EOF1+$i$EOF2", rotation=-90, labelpad=15)
ax2.grid(c="darkgray", ls=":")
ax2.set_title("")
lbls = fig.label_panels()
lbls[-1].remove()
fig.tight_layout()
od = CODEDIR.parent / "results/supp_NAO_figs"
od.mkdir(exist_ok=True)
fig.savefig(od / "MERRA2.DMD_1D.leading_mode_lag.png")
