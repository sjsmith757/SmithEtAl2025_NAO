#!/usr/bin/env python
# coding: utf-8
from typing import Literal, Optional, TypeVar
import xarray as xr
from pathlib import Path
import numpy as np
import matplotlib.pyplot as plt
from matplotlib.ticker import NullLocator
from scipy.stats import f
from scipy.optimize import curve_fit
from utils.xr_tools import xspec
from calc_EOF import comp_anoms
from utils.plot_utils import tufte_range

A = TypeVar("A", np.ndarray, xr.DataArray)
ROOT = Path(__file__).parent.parent
PERIOD = 150


def rednoise_spectrum(freq: A, a: float, continuous: bool = False) -> A:
    def cont_spec(fs: A) -> A:
        return 2 * a / ((a * fs) ** 2 + 1)

    def disc_spec(fs: A) -> A:
        return (1 - a**2) / (1 - 2 * a * np.cos(2 * np.pi * fs) + a**2)

    spec_func = cont_spec if continuous else disc_spec
    return spec_func(freq) / np.trapz(spec_func(freq), freq)


def sig_thresh(Pxx: xr.DataArray, dof: float, alpha: float = 0.9) -> xr.DataArray:
    if Pxx.ndim > 1:
        Pxx_flat = Pxx.stack(loop=[d for d in Pxx.dims if d != "freq"])
    else:
        Pxx_flat = Pxx.expand_dims("loop")
    Pxx_flat = Pxx_flat.transpose("loop", "freq")
    thresh_arr = xr.zeros_like(Pxx_flat)
    iPxx: xr.DataArray
    for i, iPxx in enumerate(Pxx_flat):
        rho = curve_fit(rednoise_spectrum, iPxx["freq"].values, iPxx.values, [0.8])[0]
        redspec = rednoise_spectrum(iPxx["freq"], rho)
        thresh_arr[i] = f.ppf(alpha, dof, 1000) * redspec
    if Pxx.ndim > 1:
        thresh_arr = thresh_arr.unstack("loop")
    else:
        thresh_arr = thresh_arr.squeeze(drop=True)
    return thresh_arr


def lat_ave(arr: xr.DataArray) -> xr.DataArray:
    return arr.weighted(np.cos(arr["lat"] * np.pi / 180)).mean("lat")


def plot_spectra(
    bandds: xr.Dataset,
    threshs: xr.DataArray,
    colors: Optional[tuple[str, str]] = None,
    desc: str = "North-Atlantic-mean anomalies",
    save: bool = False,
):
    if colors is None:
        colors = ("#FBB33D", "#B6617F")
    if save:
        plt.switch_backend("Agg")
    _fig, np_axs = plt.subplots(
        2, 1, sharex=True, figsize=(6.5, 6), dpi=300 if save else 100
    )
    axs: list[plt.Axes] = np_axs.squeeze().tolist()
    for ax, d in zip(axs, bandds["dataset"].values):
        band_arr = bandds.to_array()
        iband = band_arr.sel(dataset=d)
        argmax = iband.argmax(iband.dims)
        argmin = iband.argmin(iband.dims)
        damax = np.round(iband.isel(argmax).item(), 1)
        damin = np.round(iband.isel(argmin).item(), 1)
        plt_kwargs = {"ax": ax, "xscale": "log", "add_legend": False, "_labels": False}

        hs = []
        for var, h, c in zip(bandds.data_vars, r"/\ ", colors):
            coords = {"variable": var, "dataset": d}
            plt_kwargs["c"] = c
            hs.append(*band_arr.sel(coords).plot(lw=2.5, zorder=102, **plt_kwargs))
            threshs.sel(coords).plot(lw=1, zorder=101, **plt_kwargs)
            ax.fill_between(
                *(threshs.freq, damin, threshs.sel(coords)),
                fc="none",
                hatch=h,
                ec=c,
                lw=0,
                zorder=101,
            )
        hs.append(ax.fill_between((0, 1e-3), 0, 1e-3, hatch="///", ec="k", fc="none"))

        xticks = [
            bandds["freq"].min().item(),
            *(1.0 / np.array([240, PERIOD, 120, 90, 60, 45, 30])),
        ]
        plainticks = [
            t
            for t in (np.arange(damin // 5, damax // 5) + 1) * 5
            if not np.isclose(t, [damin, damax], atol=1.5).any()
        ]
        yticks = [damin, *plainticks, damax]
        plt.tick_params("x", which="minor", labelbottom=False)
        plt.tick_params("both", which="major", width=1)
        tufte_range(xticks, yticks, ax, aspect=0.5 * 30 / (damax - damin))

        ax.set_title(d, loc="left")
        ax.xaxis.set_minor_locator(NullLocator())
        ax.xaxis.set_major_formatter(
            lambda x, _pos: f"1/{np.round(1/x,0):.0f}" if x != 1 else "1"
        )
        for i, lab in enumerate(ax.get_yticklabels()):
            if i == 0:
                lab.set_weight("bold")
                lab.set_color(colors[argmin["variable"].item()])
            elif i == len(ax.get_yticks()) - 1:
                lab.set_color(colors[argmax["variable"].item()])
                lab.set_weight("bold")
        for lab in ax.get_xticklabels():
            if lab.get_text() == f"1/{PERIOD}":
                lab.set_weight("bold")
                lab.set_color("red")
        yticklabels = ax.get_yticklabels()
        ax.set_yticklabels(
            [
                yticklabels[0],
                *[t.get_text()[:-2] for t in yticklabels[1:-1]],
                yticklabels[-1],
            ]
        )
        ax.vlines(1 / PERIOD, damin, damax, color="red", lw=2, ls="--", zorder=103)

    axs[0].set_xlabel("")
    axs[0].set_ylabel(f"normalized power of {desc}", y=-0.1)
    axs[1].set_xlabel("frequency (days$^{-1}$)")
    axs[0].text(
        *(1 / PERIOD, damin - damax * 0.12, "predicted\nperiod"),
        c="red",
        ha="center",
        va="top",
    )
    plt.figlegend(
        labels=[*bandds.data_vars, "red noise (90%)"],
        handles=hs,
        loc="lower center",
        ncol=3,
    )
    plt.subplots_adjust(bottom=0.15, top=0.95, left=0.1, right=0.97)
    if save:
        plt.savefig(od / f"combined_{'_'.join(bandds.data_vars).lower()}_spectra.png")
    else:
        plt.show()


def trunctime(arr: xr.DataArray) -> xr.DataArray:
    return arr.assign_coords(time=arr["time"].values.astype("M8[D]").astype("M8[ns]"))


def load_timeseries(
    mode: Literal["U-SLP", "U-PC", "SLP-PC"], do_era: bool = False
) -> tuple[xr.DataArray, xr.DataArray]:
    data_dir = ROOT / "data" / ("ERA5" if do_era else "MERRA2")
    if mode == "U-SLP":
        if do_era:
            unc = data_dir / (
                "6hrly/e5.oper.an.pl.128_u_nabar_vint.ll025uv.1980010100_2023123118.nc"
            )
            slpnc = data_dir / (
                "daily/e5.oper.an.sfc.128_151_msl_nabar.ll025sc.1979010100_2023123100.nc"
            )
            slpvar = "MSL"
        else:
            unc = (
                data_dir
                / "6hrly/MERRA2_100.inst6_3d_ana_Np.U_NABAR_VINT.19800101_20231231.nc"
            )
            slpnc = data_dir / "daily/MERRA2.instD_3d_ana_Np.SLP_NABAR.198001_202312.nc"
            slpvar = "SLP"

        u = xr.open_dataset(unc)["U"].sel(lat=slice(30, 70))
        slp = trunctime(xr.open_dataset(slpnc)[slpvar]).sel(
            time=slice("1980-01-01", "2023-12-31"), lat=slice(30, 70)
        )
        ts1 = comp_anoms(u, grouper="date", rolling_nday=7)
        ts2 = comp_anoms(slp, grouper="date", rolling_nday=7) / 100
    else:
        mode_ssn = "NAO_1D.ann_DJF_MAM_JJA_SON_ONDJFM"
        if mode == "U-PC":
            freq = "6hrly"
            if do_era:
                pcnc = (
                    f"e5.oper.an.pl.128_u_nabar_vint.U{mode_ssn}."
                    "1980010100_2023123118.nc"
                )
            else:
                pcnc = f"MERRA2_100.inst6_3d_ana_Np.U{mode_ssn}.19800101_20231231.nc"
        elif mode == "SLP-PC":
            freq = "daily"
            if do_era:
                pcnc = (
                    f"e5.oper.an.sfc.128_151_msl_nabar.{mode_ssn}."
                    "1979010100_2023123100.nc"
                )
            else:
                pcnc = f"MERRA2.instD_3d_ana_Np.{mode_ssn}.198001_202312.nc"
        else:
            raise ValueError("mode must be U-SLP, U-PC, or SLP-PC")
        pcs = (
            xr.open_dataset(data_dir / f"{freq}/EOFs/{pcnc}")["PC"]
            .sel(season="ann", pcrank=[0, 1])
            .transpose("pcrank", ...)
        )
        if mode == "SLP-PC":
            pcs = trunctime(pcs)
        ts1, ts2 = pcs
    return ts1, ts2


def get_freq_mult(arr: xr.DataArray) -> int:
    if arr["time"].size > 1:
        return int(
            np.timedelta64(1, "D")
            / (arr["time"][1] - arr["time"][0]).values.astype("m8[h]")
        )
    return 0


if __name__ == "__main__":
    from sys import argv

    save = False
    od = ROOT / "results/paper_NAO_figs"
    od.mkdir(exist_ok=True)

    if len(argv) > 1:
        mode = argv[1]
    else:
        mode = "U-SLP"
    if mode == "U-SLP":
        variables = mode.split("-")
        colors = ("#FBB33D", "#B6617F")
        desc = "North-Atlantic-mean anomalies"
    else:
        if mode == "U-PC":
            variables = ["UNAO1", "UNAO2"]
            colors = ("#A54D6C", "#E69AB5")
            desc = "U-based NAO indices"
        else:
            variables = ["NAO1", "NAO2"]
            colors = ("#FBC267", "#AC6F0C")
            desc = "SLP-based NAO indices"

    powers = []
    for lab, dset in zip("ab", ["ERA5", "MERRA2"]):
        do_era = dset == "ERA5"
        for v, ts in zip(variables, load_timeseries(mode, do_era)):
            nperday = get_freq_mult(ts)
            power_samps = xspec(
                ts,
                nperseg=4096 * nperday,
                fs=nperday,
                normed=True,
                boundary="even",
                average=None,
            )
            if "lat" in power_samps.dims:
                power_samps = lat_ave(power_samps)
            powers.append(
                power_samps.mean("window")
                .sel(freq=slice(0, 1 / 2))
                .expand_dims({"dataset": [f"{lab}) " + dset], "variable": [v]})
            )
    powerds = xr.combine_by_coords(powers, join="left").to_dataset("variable")
    threshs = sig_thresh(powerds.to_array(), 2 * power_samps.window.size * 1.2).sel(
        freq=slice(1 / 380, 1 / 29.7)
    )
    bandds = powerds.sel(freq=slice(1 / 380, 1 / 29.7))

    plot_spectra(bandds, threshs, colors=colors, desc=desc, save=save)
