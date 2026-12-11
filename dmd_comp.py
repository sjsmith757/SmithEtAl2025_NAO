#!/usr/bin/env python
# coding: utf-8
import sys
from typing import Any, Literal, Optional, Sequence, overload
import matplotlib as mpl
import xarray as xr
import numpy as np
import matplotlib.pyplot as plt
from pathlib import Path
import warnings
from metpy.calc import smooth_n_point
from cartopy.mpl.gridliner import LATITUDE_FORMATTER
from fractions import Fraction
from utils.constants import RHO_WATER
from utils.dmd_funcs import xr_dmd
from utils.lanczos_filter import lanczos_low_pass
from utils.plot_utils import label_panels
from calc_EOF import comp_anoms

CODEDIR = Path(__file__).parent
ROOT = CODEDIR.parent / "data"
MEINC = ROOT / "meiv2.nc"

warnings.filterwarnings(action="ignore", category=FutureWarning)
plt.Figure.label_panels = label_panels


@overload
def phase_comp(
    arr: xr.DataArray,
    u_ts: xr.DataArray,
    dtheta: float = ...,
    return_bins: Literal[False] = ...,
    offset: int = ...,
    filt: float = ...,
) -> tuple[xr.DataArray, xr.DataArray]: ...


@overload
def phase_comp(
    arr: xr.DataArray, u_ts: xr.DataArray, dtheta: float, return_bins: Literal[True]
) -> tuple[xr.DataArray, xr.DataArray, list[int], list[xr.DataArray]]: ...


@overload
def phase_comp(
    arr: xr.DataArray, u_ts: xr.DataArray, *, return_bins: Literal[True]
) -> tuple[xr.DataArray, xr.DataArray, list[int], list[xr.DataArray]]: ...


@overload
def phase_comp(
    arr: xr.DataArray, u_ts: xr.DataArray, *, return_bins: bool
) -> (
    tuple[xr.DataArray, xr.DataArray]
    | tuple[xr.DataArray, xr.DataArray, list[int], list[xr.DataArray]]
): ...


def phase_comp(
    arr: xr.DataArray,
    u_ts: xr.DataArray,
    dtheta: float = 5,
    return_bins: bool = False,
    offset: int = 0,
    filt: float = 1 / 40,
) -> (
    tuple[xr.DataArray, xr.DataArray]
    | tuple[xr.DataArray, xr.DataArray, list[int], list[xr.DataArray]]
):
    def dist_contains_zero(ndarr: np.ndarray, axis: int) -> np.ndarray:
        pos_cnt = (ndarr > 0).sum(axis)
        neg_cnt = (ndarr < 0).sum(axis)
        return np.max(np.stack([pos_cnt, neg_cnt], -1), -1) > 2 / 3 * ndarr.shape[axis]

    def tile(arr: xr.DataArray) -> xr.DataArray:
        extra_phase = arr.phase.size // 2
        return xr.concat(
            [
                arr,
                arr.isel(phase=slice(extra_phase)).assign_coords(
                    {"phase": arr.phase.isel(phase=slice(extra_phase)) + 360}
                ),
                arr.isel(phase=extra_phase).assign_coords(
                    phase=arr.phase[extra_phase] + 360
                ),
            ],
            "phase",
        )

    arr_anoms = lanczos_low_pass(
        comp_anoms(arr, grouper="date", rolling_nday=7), filt, 1201, nsymm_years=2
    )
    arr_anoms = sel_season(arr_anoms, [1, 2, 3, 10, 11, 12])
    phase = xr.apply_ufunc(np.angle, u_ts, kwargs={"deg": True})
    phase = phase.where(phase > 0, phase + 360).sel(time=arr_anoms.time)
    binned_phase: xr.DataArray = (
        np.round(phase / dtheta, 0).astype("int") * dtheta % 360
    )
    binned_phase.name = "phase"
    binned_phase = binned_phase.shift(time=offset)
    arr_anoms_grouped = arr_anoms.groupby(binned_phase)
    arr_comp = arr_anoms_grouped.mean()
    comp_is_sig = arr_anoms_grouped.reduce(dist_contains_zero)
    arr_comp = tile(arr_comp)
    arr_comp.attrs = arr.attrs
    comp_is_sig = tile(comp_is_sig)
    if return_bins:
        phase_grps = arr_anoms["time"].groupby(binned_phase)
        bins: list[int]
        times: list[xr.DataArray]
        bins, times = map(list, zip(*[(key, arr) for key, arr in phase_grps]))
        return arr_comp, comp_is_sig, bins, times
    else:
        return arr_comp, comp_is_sig


def plot_dmd(eigs: xr.DataArray, zarr: xr.DataArray):
    def proj(x: xr.DataArray, y: xr.DataArray) -> float:
        weight: xr.DataArray = np.sqrt(np.cos(np.pi / 180 * x["lat"]))
        wx = x * weight
        wy = y * weight
        return (
            (wx * wy).sum() / wx.reduce(np.linalg.norm) / wy.reduce(np.linalg.norm)
        ).values.item()

    rmode = zarr.isel(mode=0).real
    imode = zarr.isel(mode=0).imag
    rmode.plot(figsize=(5, 4))
    imode.plot()
    theta: float = np.arccos(proj(rmode, imode)) * 180 / np.pi
    plt.title(
        rf"$\sigma=-1/{1/-eigs[0].real:.1f}\; \text{{days}}^{{-1}}$;"
        rf" $\omega=1/{2*np.pi/eigs[0].imag:.1f}\; \text{{days}}^{{-1}}$;"
        f" $\\theta={theta:.1f}$\u00b0"
    )
    plt.axhline(0, lw=0.75, c="k")
    plt.axvline(45, lw=0.75, c="k")
    plt.gca().xaxis.set_major_formatter(LATITUDE_FORMATTER)
    plt.xlabel("")
    plt.xlim(zarr.lat[0], zarr.lat[-1])


def sel_season(
    arr: xr.DataArray, months: Optional[Sequence[int]] = None
) -> xr.DataArray:
    if months is None:
        months = list(range(1, 13))
    return arr.where(xr.apply_ufunc(np.isin, arr.time.dt.month, months), drop=True)


def rad_formatter(rad: float) -> str:
    pi_rads = Fraction(rad / np.pi).limit_denominator(100)
    top = rf"{pi_rads.numerator if pi_rads.numerator > 1 else ''}\pi"
    bot = rf"\,/{pi_rads.denominator}" if pi_rads.denominator > 1 else ""
    return f"${top}{bot}$" if not np.isclose(rad, 0) else "0"


if __name__ == "__main__":
    dtheta = 5
    show_diagnostics = False
    save = True
    polar_format = True
    do_era = False
    if len(sys.argv) > 1:
        do_era = sys.argv[1].upper()[:3] == "ERA"

    if do_era:
        ncs_by_var = {
            "SLP": "e5.oper.an.sfc.128_151_msl_nabar.ll025sc.1979010100_2023123100.nc",
            "TLML": (
                "e5.oper.an.sfc.128_167_2t_nabar.ll025sc.1979010100_2023123100.nc"
            ),
            "PRECTOT": (
                "e5.oper.fc.sfc.meanflux.235_055_mtpr_nabar.ll025sc.1979010100_2023123100.nc"
            ),
            "sst": (
                "e5.oper.an.sfc.128_034_sstk_nabar.ll025sc.1979010100_2023123100.nc"
            ),
        }
        unc = (
            "ERA5/6hrly/e5.oper.an.pl.128_u_nabar_vint.ll025uv.1980010100_2023123118.nc"
        )
    else:
        ncs_by_var = {
            "SLP": "MERRA2.instD_3d_ana_Np.SLP_NABAR.198001_202312.nc",
            "TLML": ("MERRA2_100.tavg1_2d_flx_Nx.TLML_NABAR.19800101_20231231.nc"),
            "PRECTOT": ("MERRA2_100.tavgD_2d_flx_Nx.PRECTOT_NABAR.198001_202312.nc"),
            "sst": ("630138.sst_nabar.oisst-avhrr-v02r01.19820101_20231231.nc"),
        }
        unc = (
            "MERRA2/6hrly/MERRA2_100.inst6_3d_ana_Np.U_NABAR_VINT.19800101_20231231.nc"
        )
    dmdnc = ROOT / unc.replace("NABAR_VINT", "DMD").replace("nabar_vint", "dmd")
    attrs_by_var = {
        "SLP": {"units": "hPa", "long_name": "sea-level pressure"},
        "PRECTOT": {"units": "mm/day", "long_name": "precipitation"},
        "sst": {"units": "K", "long_name": "SST"},  # lag added later
        "TLML": {"units": "K", "long_name": "surface temperature"},
    }
    u = (
        xr.open_dataset(ROOT / unc)["U"]
        .sel(lat=slice(10, 80))
        .coarsen(time=4, coord_func="min")
        .mean()
    )
    if dmdnc.exists():
        dmdds = xr.open_dataset(dmdnc, auto_complex=True)
        eigs = dmdds["DyEvals"]
        zarr = dmdds["DyModes"]
        u_ts = dmdds["DySeries"].coarsen(time=4, coord_func="min").mean()
    else:
        u_anom = comp_anoms(u.sel(lat=slice(15, 75)), grouper="date", rolling_nday=7)
        eigs, zarr, u_ts = xr_dmd(u_anom, lag=12, n=0.95)
        print(f"{u_ts.mode.size} modes found")
        print(f"decay timescale: {1 / eigs[0].real.values:.2f} days")
        print(f"period: {2 * np.pi / eigs[0].imag.values:.1f} days")
    if "lev" in zarr.dims:
        signZ = -np.sign(
            zarr.sel(lat=37.5, lev=250, method="nearest").reset_coords(drop=True)
        )
        zarr = zarr * signZ
        u_ts = u_ts * signZ
    u_ts1 = u_ts.sel(mode=0)
    u_ts1 = lanczos_low_pass(u_ts1, 1 / 15, 1201, nsymm_years=2)
    u_ts1 = sel_season(u_ts1, [1, 2, 3, 10, 11, 12])
    u_comp, u_sig, bins, times = phase_comp(u, u_ts1, dtheta=dtheta, return_bins=True)
    u_cos_lat = np.cos(np.pi / 180 * u_comp.lat)

    if save:
        show_diagnostics = False
        mpl.use("Agg")

    if show_diagnostics:
        plot_dmd(eigs, zarr)

        plt.figure(figsize=(8, 4))
        sizes = [tm.size for tm in times]
        plt.bar(np.array(bins, "float"), sizes, width=dtheta * 0.9)
        plt.xlim(0 - dtheta / 2.0, 360 - dtheta / 2.0)
        ticks = plt.xticks(np.arange(0, 360, 45))

        u_comp.where(u_sig).plot(x="phase", figsize=(8, 4))
        z0 = zarr.isel(mode=0)
        cos_theta = np.cos(u_comp.phase / 180 * np.pi)
        sin_theta = np.sin(u_comp.phase / 180 * np.pi)
        (2 * (z0.real * cos_theta - z0.imag * sin_theta)).plot.contour(colors="k")
        plt.show()

    cmaps = [plt.cm.RdBu_r, plt.cm.RdBu_r, plt.cm.BrBG, plt.cm.RdBu_r]
    comps: list[xr.DataArray] = []
    comp_sigs: list[xr.DataArray] = []
    for var, file in ncs_by_var.items():
        ds = xr.open_dataset(
            ROOT / f"{'ERA5' if do_era else 'MERRA2'}/daily" / file
        ).sel(time=slice("1980-01-01", "2023-12-31"))
        if do_era:
            era_name_by_merra = {
                "PRECTOT": "MTPR",
                "TLML": "VAR_2T",
                "SLP": "MSL",
                "sst": "SSTK",
            }
            arr = ds.rename({era_name_by_merra[var]: var})[var].squeeze()
        else:
            arr = ds[var].squeeze()
        arr = arr.assign_coords(time=arr.time.values.astype("<M8[D]").astype("<M8[ns]"))
        offset: int = 0
        if var == "PRECTOT":
            arr = arr * 1000 / RHO_WATER * 3600 * 24
        elif var == "SLP":
            arr = arr / 100
        elif var == "sst":
            arr += 273.15
            offset = 14

        comp, comp_sig = phase_comp(
            arr, u_ts1, dtheta=dtheta, offset=offset, filt=1 / 15
        )
        # pint is picky about units
        if "units" in comp.attrs:
            comp.attrs["units"] = comp.attrs["units"].lower()
        smooth_comp: xr.DataArray = smooth_n_point(
            comp, n=9, passes=3
        ).metpy.dequantify()

        varattrs = attrs_by_var[var]
        if offset > 0:
            varattrs["long_name"] = (
                f"{offset}-day-lagged {varattrs.get('long_name',var)}"
            )
        smooth_comp.attrs.update(varattrs)

        comps.append(smooth_comp.sel(lat=slice(10, 80)))
        comp_sigs.append(comp_sig.sel(lat=slice(10, 80)))

    plot_rads = 2 * np.pi if polar_format else None
    u_smooth: xr.DataArray = (
        smooth_n_point(u_comp, n=9, passes=3)
        .metpy.dequantify()
        .assign_coords(phase=u_comp.phase * np.pi / 180)
        .sel(phase=slice(plot_rads))
    )

    e0 = eigs[0].imag.values
    fig, axs = plt.subplots(
        *(2, 2),
        figsize=(6.5, 8),
        sharex=False,
        sharey=True,
        dpi=300 if save else 100,
        subplot_kw={"projection": "polar"} if polar_format else {},
    )
    plot_kwargs: dict[str, Any] = {
        "x": "phase",
        "yincrease": False if polar_format else True,
    }
    ax: plt.Axes
    for ax, comp, comp_sig, cmap in zip(axs.flatten(), comps, comp_sigs, cmaps):
        pcomp = comp.assign_coords(phase=comp.phase * np.pi / 180).sel(
            phase=slice(plot_rads)
        )
        pcomp_not_sig = ~comp_sig.assign_coords(phase=comp_sig.phase * np.pi / 180).sel(
            phase=slice(plot_rads)
        )
        plot_kwargs.update({"ax": ax})
        cs = pcomp.plot(cmap=cmap, robust=True, add_colorbar=False, **plot_kwargs)
        with mpl.rc_context({"hatch.color": "gray", "hatch.linewidth": 0.6}):
            pcomp_not_sig.astype("float").plot.contourf(
                add_colorbar=False,
                add_labels=False,
                colors="none",
                hatches=["", 3 * "."],
                levels=[0, 0.9, 2],
                **plot_kwargs,
            )
        cbar = plt.colorbar(
            cs, ax=ax, orientation="horizontal", extend="both", aspect=25  # , pad=0.22
        )
        cbar.ax.locator_params(axis="x", nbins=6)
        cbar.ax.set_xlabel(
            f"{comp.attrs['long_name']} [{comp.attrs['units']}]", size=10
        )
        u_smooth.plot.contour(
            levels=np.arange(-4, 4.1, 2), colors="k", linewidths=1.25, **plot_kwargs
        )
        u_smooth.plot.contour(
            levels=[-100, 0, 100], colors="k", linewidths=2, **plot_kwargs
        )

        ax.set_xlabel("")
        ax.set_ylabel("")
        if polar_format:
            ax.xaxis.set_major_formatter(
                lambda x, _pos: (
                    f"day {np.round(x/e0):.0f}\n{rad_formatter(x)}"
                    if not np.isclose(0, x)
                    else "0"
                )
            )
            ax.set_xlim(0, 2 * np.pi)
            ax.set_ylim(90, pcomp["lat"][0].item())
            ax.text(
                *(np.pi / 8, 20, "20\u00b0N"),
                ha="left",
                va="center",
                size=8,
                bbox={"fc": "white", "ec": "none", "alpha": 0.8, "zorder": 100},
            )
            ax.set_yticks([])
            ax.text(
                *(0, 90, "90\u00b0N"),
                ha="center",
                va="center",
                size=8,
                bbox={"fc": "white", "ec": "none", "alpha": 0.8, "zorder": 100},
            )
            ax.tick_params(axis="x", labelsize=8, pad=7)
        else:
            ax.yaxis.set_major_formatter(LATITUDE_FORMATTER)
            ax.xaxis.set_major_formatter(lambda x, _pos: rad_formatter(x))
            ax.set_xticks(np.arange(0, 3.01 * np.pi, np.pi / 2))
            ax2 = ax.secondary_xaxis(
                "top", functions=(lambda x: x / e0, lambda x: x * e0)
            )
            ax2.set_xlabel("days")
            ax2.locator_params(axis="x", nbins=7)
            ax.tick_params("x", rotation=30)

    lbls = fig.label_panels(
        wpad=0.05 if polar_format else 0.05, hpad=0 if polar_format else 0.05
    )
    for lbl in lbls[4:]:
        lbl.remove()  # don't label colorbars
    fig.tight_layout()
    if not polar_format:
        plt.subplots_adjust(hspace=0.28)
    if save:
        formatstr = "polar" if polar_format else "rect"
        od = CODEDIR.parent / "results/paper_NAO_figs"
        od.mkdir(exist_ok=True)
        plt.savefig(
            od / f"{'ERA5' if do_era else 'MERRA2'}.DMD_phase_comp_{formatstr}.png"
        )
    else:
        plt.show()
