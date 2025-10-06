#!/usr/bin/env python
# coding: utf-8
from typing import Any
import xarray as xr
from pathlib import Path
import numpy as np
import matplotlib.pyplot as plt
from matplotlib.ticker import NullLocator
from cartopy.mpl.gridliner import LATITUDE_FORMATTER
from scipy.stats import f
from scipy.optimize import curve_fit
import cmocean
from dask.diagnostics import ProgressBar
from utils.xr_tools import xspec
from calc_EOF import comp_anoms


def rednoise_spectrum(freq, a, continuous=False):
    def cont_spec(fs):
        return 2 * a / ((a * fs) ** 2 + 1)

    def disc_spec(fs):
        return (1 - a**2) / (1 - 2 * a * np.cos(2 * np.pi * fs) + a**2)

    spec_func = cont_spec if continuous else disc_spec
    return spec_func(freq) / np.trapz(spec_func(freq), freq)


def sig_peaks(Pxx: xr.DataArray, dof: float, alpha: float = 0.9):
    if Pxx.ndim > 1:
        Pxx_flat = Pxx.stack(loop=[d for d in Pxx.dims if d != "freq"])
    else:
        Pxx_flat = Pxx.expand_dims("loop")
    Pxx_flat = Pxx_flat.transpose("loop", "freq")
    sig_arr = xr.zeros_like(Pxx_flat, "bool")
    for i, iPxx in enumerate(Pxx_flat):
        rho = curve_fit(rednoise_spectrum, iPxx.freq.values, iPxx.values, [0.8])[0]
        redspec = rednoise_spectrum(iPxx.freq, rho)
        thresh = f.ppf(alpha, dof, 1000)
        sig_arr[i] = iPxx > thresh * redspec
    if Pxx.ndim > 1:
        sig_arr = sig_arr.unstack("loop")
    else:
        sig_arr = sig_arr.squeeze(drop=True)
    return sig_arr


codedir = Path(__file__).parent
root = codedir.parent / "data"
unc = root / "6hrly/MERRA2_100.inst6_3d_ana_Np.U_NABAR_VINT.19800101_20231231.nc"
slpnc = root / "daily/MERRA2.instD_3d_ana_Np.SLP_NABAR.198001_202312.nc"

u = xr.open_dataset(unc, chunks={})["U"]
slp = xr.open_dataset(slpnc, chunks={})["SLP"]
with ProgressBar():
    u.load()
    slp.load()
slp = slp.assign_coords(time=slp["time"].values.astype("<M8[D]").astype("<M8[ns]"))

u_detrend = comp_anoms(u)
slp_detrend = comp_anoms(slp)
up = u_detrend.sel(lat=slice(30, 70))
pp = slp_detrend.sel(lat=slice(30, 70)) / 100

spec_kwargs: dict[str, Any] = {"normed": True, "boundary": "even", "average": None}
Upower_samps = xspec(up, nperseg=8192 * 2, fs=4, **spec_kwargs)
Upower = Upower_samps.mean("window").sel(freq=slice(0, 1 / 2))
Ppower_samps = xspec(pp, nperseg=8192 // 2, fs=1, **spec_kwargs)
Ppower = Ppower_samps.mean("window")
powerds = xr.Dataset(
    {"a) Zonal wind": Upower, "b) SLP": xr.align(Upower, Ppower, join="override")[1]}
)
peaks = sig_peaks(powerds.to_array(), 2 * Upower_samps.window.size * 1.2)
bandds = powerds.sel(freq=slice(1 / 370, 1 / 29.7))

with plt.rc_context({"figure.dpi": 100}):
    grid = bandds.to_array().plot.imshow(
        row="variable",
        figsize=(6.5, 6),
        sharex=True,
        sharey=True,
        xscale="log",
        cmap=cmocean.cm.thermal,
        cbar_kwargs={
            "aspect": 30,
            "label": "normalized power of North-Atlantic-mean anomalies",
        },
    )
grid.set_titles("{value}", x=0.0, ha="left", weight="bold")
grid.set_ylabels("")

plt.locator_params("x", subs=[0.2, 1 / 3, 0.5, 2 / 3, 1 / 7.5, 1])
plt.tick_params("x", which="minor", labelbottom=False)
plt.tick_params("both", which="major", width=1)
axs: list[plt.Axes] = grid.axs.flatten().tolist()
for ax, coords in zip(axs, grid.name_dicts.flatten()):
    for sp in ax.spines.values():
        sp.set_linewidth(1.0)
    ax.xaxis.set_minor_locator(NullLocator())
    ax.xaxis.set_major_formatter(lambda x, _pos: f"1/{1/x:.0f}" if x != 1 else "1")
    ax.yaxis.set_major_formatter(LATITUDE_FORMATTER)
    ax.axvline(1 / 143.6, color="red", lw=2, ls="--")
    cs = (
        peaks.sel(coords)
        .sel(freq=slice(1 / 420, 1 / 29.7))
        .astype("float")
        .plot.contourf(
            x="freq",
            y="lat",
            ax=ax,
            levels=[0, 0.5, 2],
            hatches=["xx", ""],
            colors="none",
            add_colorbar=False,
            add_labels=False,
            xlim=plt.xlim(),
        )
    )
    cs.set_edgecolors(["k", "none"])
    cs.set_linewidth(0)
axs[1].set_xlabel("Frequency (days$^{-1}$)")
axs[0].text(1 / 143.6, 28.5, "predicted\nperiod", c="red", ha="center", va="top")

cbar = grid.cbar
if cbar is not None:
    for t in cbar.ax.yaxis.get_ticklines():
        t.set_linewidth(1.0)
    for sp in cbar.ax.spines.values():
        sp.set_linewidth(1.0)

od = codedir.parent / "results/paper_NAO_figs"
od.mkdir(exist_ok=True)
plt.savefig(od / "MERRA2_u_slp_spectra.png")
