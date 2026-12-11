#!/usr/bin/env python
# coding: utf-8
from argparse import ArgumentParser, Namespace
from functools import lru_cache
from pathlib import Path
from typing import Optional
import xarray as xr
from numpy.typing import ArrayLike
import numpy as np
import dask.array as da
from dask.diagnostics import ProgressBar
import matplotlib.pyplot as plt
from matplotlib.transforms import blended_transform_factory
from cartopy.mpl.gridliner import LATITUDE_FORMATTER
from calc_EOF import comp_anoms
from utils.calc_emfc import match_grid
from utils.dmd_funcs import xr_dmd
from utils.plot_utils import label_panels
from utils.dask_tools import xr_using_dask

plt.Figure.label_panels = label_panels

CODEDIR = Path(__file__).parent
ROOT = CODEDIR.parent / "data"


@lru_cache
def get_z1z2(
    era: bool = False, do_2d: bool = False
) -> tuple[xr.DataArray, xr.DataArray]:
    ssns = "ann_DJF_MAM_JJA_SON_ONDJFM"
    if era:
        pcnc = (
            "ERA5/6hrly/EOFs/e5.oper.an.pl.128_u_nabar_vint.UNAO_1D."
            f"{ssns}.1980010100_2023123118.nc"
        )
    else:
        pcnc = (
            "MERRA2/6hrly/EOFs/MERRA2_100.inst6_3d_ana_Np.UNAO_1D."
            f"{ssns}.19800101_20231231.nc"
        )
    if do_2d:
        pcnc = pcnc.replace(ssns, "ann").replace("_1D", "_2D").replace("_vint", "")
    with xr.open_dataset(ROOT / pcnc) as ds:
        EOFs = ds["EOF"].sel(season="ann")
    EOFs /= EOFs.reduce(np.linalg.norm, [d for d in EOFs.dims if d != "pcrank"])
    Z1 = EOFs.sel(pcrank=0) + 1.0j * EOFs.sel(pcrank=1)
    Z2 = 1.0j * Z1.conj()
    return Z1, Z2


def projmag(X: ArrayLike, e: np.ndarray) -> ArrayLike:
    if isinstance(X, da.Array):
        matmul = da.matmul
        linalg = da.linalg
    else:
        matmul = np.matmul
        linalg = np.linalg
    return np.abs(matmul(X, e)) / linalg.norm(e) / linalg.norm(X, axis=-1)


def check12(X: xr.DataArray, era: bool = False) -> xr.DataArray:
    Zs = get_z1z2(era=era, do_2d="lev" in X.dims)
    Xa, *Zsa = xr.align(X, *Zs, copy=False)
    return (
        xr.concat(
            [
                xr.apply_ufunc(
                    projmag,
                    Xa.stack(grid=iZ.dims),
                    iZ.stack(grid=iZ.dims),
                    input_core_dims=[["grid"], ["grid"]],
                    keep_attrs=True,
                    dask="allowed",
                ).expand_dims(z=[i])
                for i, iZ in enumerate(Zsa)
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


def build_CLI() -> Namespace:
    parser = ArgumentParser(description="check DMD across lags")
    parser.add_argument(
        "-d", "--diagnostic", action="store_true", help="show diagnostic figure"
    )
    parser.add_argument(
        "--era", action="store_true", help="compute for ERA5 instead of MERRA2"
    )
    parser.add_argument(
        "-s", "--show", action="store_true", help="show figure instead of saving"
    )
    parser.add_argument(
        "--twod",
        action="store_true",
        help="check lags for 2D DMD rather than vertically-integrated",
    )
    return parser.parse_args()


def plot_diagnostic(do_era: bool = False, do_2d: bool = False):
    if do_2d:
        lag = 40
        vrnce = 0.9
    else:
        lag = 48
        vrnce = 0.95
    eigs, Z, ts = xr_dmd(u_dmd, lag=lag, n=vrnce)
    Z = Z * ts.std("time") * xr.where(np.abs(eigs.imag) > 1e-13, 2.0, 1.0)
    Z.attrs["units"] = "m/s"
    if xr_using_dask(Z):
        with ProgressBar():
            eigs.load()
            Z.load()
    ncols = 4
    nrows = Z.mode.size // ncols + (1 if Z.mode.size % ncols != 0 else 0)
    axs = plt.subplots(nrows, ncols, sharex=True, figsize=(3 * ncols, nrows * 2.0))[1]
    ax: plt.Axes
    for ax, eig, mode in zip(axs.flatten(), eigs, Z.transpose("mode", ...)):
        decay_label = rf"$\lambda_R$={1/eig.real.values.item():.1f} days"
        title_parts = [f"r={check12(mode, do_era).values.item()*100:.1f}%"]
        plt_kwargs = {"ax": ax, "xlim": mode.lat[[0, -1]].values}
        if do_2d:
            plt_kwargs.update(
                {
                    "x": "lat",
                    "yscale": "log",
                    "add_labels": False,
                    "yincrease": False,
                    "cbar_kwargs": {"label": Z.attrs["units"]},
                }
            )
            title_parts.append(decay_label)
        else:
            plt_kwargs.update({"_labels": False, "label": decay_label})
        mode.real.plot(**plt_kwargs)
        if eig.imag:
            period_label = rf"$\lambda_I$={2*np.pi/eig.imag.values.item():.1f} days"
            plt_accessor = mode.imag.plot
            if do_2d:
                title_parts.append("\n" + period_label)
                plt_accessor.contour(colors="k", **plt_kwargs)
            else:
                plt_kwargs["label"] = period_label
                plt_accessor.line(**plt_kwargs)
        ax.xaxis.set_major_formatter(LATITUDE_FORMATTER)
        ax.axvline(45.0, c="k", lw=0.75)
        if do_2d:
            ax.yaxis.set_major_formatter(plt.ScalarFormatter())
            ax.locator_params(axis="y", subs=(1, 2, 3, 5, 7.5))
            ax.yaxis.set_minor_locator(plt.NullLocator())
            ax.set_ylabel("hPa")
        else:
            ax.set_ylabel("m/s")
            ax.axhline(0.0, c="k", lw=0.75)
            ax.legend(fontsize=8, loc="upper right")
        ax.set_title("; ".join(title_parts), fontsize=9)
    extra_axs = Z.mode.size % ncols
    if extra_axs != 0:
        for ax in axs[-1, -(ncols - extra_axs) :]:
            ax.remove()
    plt.tight_layout()
    plt.show()


def plot_eigs_by_lag(
    eigs: xr.DataArray,
    Z: xr.DataArray,
    do_era: bool = False,
    save: bool = False,
):
    do_2d = "lev" in Z.dims
    c1, c2 = ("tab:blue", "tab:orange")
    ax1: plt.Axes
    ax2: plt.Axes
    if save:
        plt.switch_backend("Agg")
    fig, (ax1, ax2) = plt.subplots(
        1, 2, figsize=(6.5, 3.5), sharex=True, dpi=300 if save else 100
    )
    ax1b = ax1.twinx()
    ax1.set_xlim(Z["lag"].values[[0, -1]])
    ax1.xaxis.set_major_locator(plt.MultipleLocator(*((2, 0) if do_2d else (3, 1))))

    eigs["lag"].attrs["units"] = "days"
    Z["lag"].attrs["units"] = "days"
    annotate_ax(ax1, lag=10 if do_2d else 12)
    (-1 / eigs.real).plot(ax=ax1, c=c1)
    ax1.tick_params("y", labelcolor=c1, color=c1)
    ax1.set_ylabel(r"$1/\lambda_R$ [days]", color=c1)
    ax1.grid(axis="x", c="darkgray", ls=":")
    ax1.set_title("")

    (-2 * np.pi / eigs.imag).plot(ax=ax1b, c=c2, _labels=False)
    ax1b.tick_params("y", labelcolor=c2, color=c2)
    ax1b.set_ylabel(r"$2\pi/\lambda_I$ [days]", color=c2, rotation=-90, va="bottom")
    ax1b.locator_params("y", nbins=7 if do_2d else 5)
    # we have to manually add the gridlines for ax1b onto ax1 so they are in
    # the background
    ax1.hlines(
        ax1b.get_yticks(),
        *ax1.get_xlim(),
        colors=c2,
        linestyles=":",
        zorder=0,
        linewidths=plt.rcParams.get("grid.linewidth", 0.75),
        transform=ax1b.transData,
    )

    annotate_ax(ax2, lag=10 if do_2d else 12)
    check12(Z, do_era).plot(ax=ax2)
    ax2.yaxis.tick_right()
    ax2.yaxis.set_label_position("right")
    ax2.set_ylabel("pattern correlation w/ EOF1+$i$EOF2", rotation=-90, labelpad=15)
    ax2.grid(c="darkgray", ls=":")
    ax2.set_title("")
    lbls = fig.label_panels()
    lbls[-1].remove()
    fig.tight_layout()
    if save:
        od = CODEDIR.parent / f"results/supp{'_ERA' if do_era else ''}_NAO_figs"
        od.mkdir(exist_ok=True)
        fig.savefig(
            od / f"{'ERA5' if do_era else 'MERRA2'}.DMD_{Z.ndim-1}D."
            "leading_mode_lag.png"
        )
    else:
        plt.show()


def get_leading_mode_across_lags(
    u_dmd: xr.DataArray, lags: np.ndarray, do_2d: bool = False
) -> tuple[xr.DataArray, xr.DataArray]:
    lag_eZ_list: list[tuple[float, xr.DataArray, xr.DataArray]] = []
    for lag in lags:
        if lag % 1 == 0:
            print("day ", int(lag))
        lag_eZ_list.append(
            (lag,) + xr_dmd(u_dmd, int(4 * lag), n=11 if do_2d else 8)[:2]
        )
    sorted_lag_eigs = xr.concat(
        [eigsort(e).expand_dims(lag=[lag]) for lag, e, _z in lag_eZ_list], "lag"
    )
    Z_arr = xr.concat(
        [eigsort(eig, z).expand_dims(lag=[lag]) for lag, eig, z in lag_eZ_list],
        "lag",
    )

    constant_eig_mag = (
        np.abs(np.abs(sorted_lag_eigs).sel(mode=slice(2)).diff("mode")) < 1e-13
    )
    dmd_eigs = collapse_mode_with_mask(
        sorted_lag_eigs.sel(mode=slice(2)), constant_eig_mag
    )
    dmd_Z = collapse_mode_with_mask(Z_arr.sel(mode=slice(2)), constant_eig_mag)
    if xr_using_dask(dmd_Z):
        with ProgressBar():
            print("loading all lags")
            dmd_eigs.load()
            dmd_Z.load()
    return dmd_eigs, dmd_Z


if __name__ == "__main__":
    args = build_CLI()
    SHOW_DIAGNOSTIC = args.diagnostic
    DO_ERA = args.era
    SAVE = not args.show
    DO_2D = args.twod
    LAGS = np.arange(4.0, 14.1 if DO_2D else 16.1, 0.25)

    if DO_ERA:
        unc = (
            ROOT / "ERA5/6hrly"
        ) / "e5.oper.an.pl.128_u_nabar_vint.ll025uv.1980010100_2023123118.nc"
        match_case = str.lower
    else:
        unc = (
            ROOT / "MERRA2/6hrly"
        ) / "MERRA2_100.inst6_3d_ana_Np.U_NABAR_VINT.19800101_20231231.nc"
        match_case = str.upper
    if DO_2D:
        unc = unc.parent / unc.name.replace(match_case("_vint"), "")
    field = [p for p in unc.name.split(".") if "u_nabar" in p.lower()][0]
    anomnc = unc.parent / unc.name.replace(field, field + match_case("_anom"))
    if anomnc.exists():
        u_dmd = xr.open_dataarray(anomnc, chunks={} if DO_2D else None)
    else:
        u = xr.open_dataset(unc)["U"]
        u_dmd = match_grid(
            comp_anoms(u, grouper="date", rolling_nday=7), ["lat"], roll_lon=False
        ).sel(lat=slice(15, 75))
    if SHOW_DIAGNOSTIC:
        plot_diagnostic(DO_ERA, DO_2D)

    modenc = unc.parent / unc.name.replace(*map(match_case, (field, field + "_mode1")))
    if modenc.exists():
        ds = xr.open_dataset(modenc, auto_complex=True)
        dmd_eigs = ds["eigs"]
        dmd_Z = ds["Z"]
    else:
        dmd_eigs, dmd_Z = get_leading_mode_across_lags(u_dmd, LAGS, DO_2D)
        xr.Dataset({"eigs": dmd_eigs, "Z": dmd_Z}).to_netcdf(modenc, auto_complex=True)

    # plot
    plot_eigs_by_lag(dmd_eigs, dmd_Z, DO_ERA, SAVE)
