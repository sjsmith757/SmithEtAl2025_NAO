import matplotlib as mpl
import xarray as xr
import numpy as np
import matplotlib.pyplot as plt
from scipy.signal import detrend
import sys
import os
from pathlib import Path
import warnings
from metpy.calc import smooth_n_point
from cartopy.mpl.gridliner import LATITUDE_FORMATTER
from fractions import Fraction

sys.path.append(os.environ["tools"])
from constants import RHO_WATER
from dmd_funcs import jian_dmd, xr_dmd

from lanczos_filter import lanczos_low_pass

# from xr_tools import area_ave
# from scipy.stats import t

ROOT = Path(os.environ["merra2"])
MEINC = ROOT / "meiv2.nc"
UNC = ROOT / "6hrly/MERRA2_100.inst6_3d_ana_Np.U_NABAR_VINT.19800101_20231231.nc"

warnings.filterwarnings(action="ignore", category=FutureWarning)


def remove_enso(arr: xr.DataArray) -> xr.DataArray:
    with xr.open_dataset(MEINC) as ds:
        mei = ds.MEI

    def regress_enso():
        arr_monthly = arr.resample(time="MS").mean()
        arr_mbi = arr_monthly.rolling(time=2, min_periods=1).mean()
        return xr.apply_ufunc(
            lambda x, y: (
                np.linalg.pinv(np.stack([x, np.ones_like(x)], axis=-1)) @ y.T
            )[0],
            mei.sel(time=arr_mbi.time),
            arr_mbi,
            input_core_dims=[["time"], ["time"]],
            output_core_dims=[[]],
        )

    return arr - (
        regress_enso() * mei.resample(time=xr.infer_freq(arr.time[:10])).ffill()
    )


def comp_anoms(arr: xr.DataArray, keep_enso: bool = False) -> xr.DataArray:
    arr_anom = arr.groupby("time.month") - arr.groupby("time.month").mean()
    if not keep_enso:
        arr_anom = remove_enso(arr_anom)

    return (
        xr.apply_ufunc(detrend, arr_anom.transpose(..., "time"))
        .drop_vars("month")
        .transpose("time", ...)
    )


def remap_lon(arr: xr.DataArray):
    if (arr.lon > 0).all():
        nshift = np.abs(arr["lon"] - 180).argmin().values * (
            -1 if arr.lon[0] < 180 else 1
        )
        return arr.assign_coords(lon=arr.lon.where(arr.lon < 180, arr.lon - 360)).roll(
            lon=nshift, roll_coords=True
        )
    else:
        return arr


def compute_dmd(u, lag=12, n=0.95):
    u_anom = comp_anoms(u).sel(lat=slice(15, 75))
    u_cos_lat = np.cos(u_anom.lat * np.pi / 180)
    eigs, Z = jian_dmd(
        (u_anom * np.sqrt(u_cos_lat)).transpose("lat", "time").values, lag, n=n
    )
    Z /= np.sqrt(u_cos_lat).values[:, None]
    zarr = xr.DataArray(
        Z,
        dims=["lat", "mode"],
        coords={"lat": u_anom.lat, "mode": np.arange(1, eigs.size + 1)},
    )
    zarr.name = "DyModes"
    zarr.attrs = {"long_name": "DMD modes", "units": "none"}
    eig_arr = xr.DataArray(
        eigs, dims=["mode"], coords={"mode": np.arange(1, eigs.size + 1)}
    )
    eig_arr.name = "DyEvals"
    eig_arr.attrs = {"long_name": "DMD eigenvalues", "units": "day-1"}

    Q = Z @ np.linalg.inv(Z.conj().T @ Z).conj().T
    qarr = xr.DataArray(
        Q,
        dims=["lat", "mode"],
        coords={"lat": u_anom.lat, "mode": np.arange(1, eigs.size + 1)},
    )

    def get_dmd_ts(arr) -> xr.DataArray:
        return xr.apply_ufunc(
            lambda x, e: (e.conj().T @ x.T).squeeze().T,
            arr,
            qarr,
            input_core_dims=[["lat"], ["lat", "mode"]],
            output_core_dims=[["mode"]],
        )

    u_ts = get_dmd_ts(u_anom * np.sqrt(u_cos_lat))
    u_ts.name = "DySeries"
    u_ts.attrs = {"long_name": "DMD timeseries", "units": "m/s"}
    return eig_arr, zarr, u_ts


def phase_comp(arr, u_ts, dtheta=5, return_bins=False, offset=0, filt=1 / 40):
    def dist_contains_zero(ndarr: np.ndarray, axis: int):
        # loc = ndarr.mean(axis)
        # scale = ndarr.std(axis)
        # lbound, ubound = np.vectorize(
        #     t.interval,
        #     ["float", "float"],
        #     signature="(),(),(n),(n)->(n),(n)",
        # )(0.9, ndarr[axis].size - 2, loc, scale)
        # lbound = loc - scale
        # ubound = loc + scale
        # return (lbound > 0) | (ubound < 0)
        pos_cnt = (ndarr > 0).sum(axis)
        neg_cnt = (ndarr < 0).sum(axis)
        return np.max(np.stack([pos_cnt, neg_cnt], -1), -1) > 2 / 3 * ndarr.shape[axis]

    def tile(arr: xr.DataArray):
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

    arr_anoms = comp_anoms(arr)
    arr_anoms = lanczos_low_pass(comp_anoms(arr), filt, 1201, nsymm_years=2)
    arr_anoms = sel_season(arr_anoms, [1, 2, 3, 10, 11, 12])
    phase = xr.apply_ufunc(np.angle, u_ts, kwargs={"deg": True})
    phase = phase.where(phase > 0, phase + 360).sel(time=arr_anoms.time)
    binned_phase = np.round(phase / dtheta, 0).astype("int") * dtheta % 360
    binned_phase.name = "phase"
    binned_phase = binned_phase.shift(time=offset)
    arr_anoms_grouped = arr_anoms.groupby(binned_phase)
    arr_comp = arr_anoms_grouped.mean()
    comp_is_sig = arr_anoms_grouped.reduce(dist_contains_zero)
    arr_comp = tile(arr_comp)
    arr_comp.attrs = arr.attrs
    comp_is_sig = tile(comp_is_sig)
    if return_bins:
        phase_grps = arr_anoms.time.groupby(binned_phase)
        bins, times = map(list, zip(*[(key, arr) for key, arr in phase_grps]))
        return arr_comp, comp_is_sig, bins, times
    else:
        return arr_comp, comp_is_sig


def plot_dmd(eigs, zarr):
    def proj(x: xr.DataArray, y: xr.DataArray):
        weight = np.sqrt(np.cos(np.pi / 180 * x.lat))
        wx = x * weight
        wy = y * weight
        return (wx * wy).sum() / wx.reduce(np.linalg.norm) / wy.reduce(np.linalg.norm)

    rmode = zarr.isel(mode=0).real
    imode = zarr.isel(mode=0).imag
    rmode.plot(figsize=(5, 4))
    imode.plot()
    theta = np.arccos(proj(rmode, imode)) * 180 / np.pi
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


def sel_season(arr, months=None):
    if months is None:
        months = list(range(1, 13))
    return arr.where(xr.apply_ufunc(np.isin, arr.time.dt.month, months), drop=True)


dtheta = 5
show_diagnostics = False
save = True

ncs = {
    "SLP": ROOT / "daily/MERRA2.instD_3d_ana_Np.SLP_NABAR.198001_202312.nc",
    "TLML": ROOT / "daily/MERRA2_100.tavg1_2d_flx_Nx.TLML_NABAR.19800101_20231231.nc",
    "PRECTOT": ROOT / "daily/MERRA2_100.tavgD_2d_flx_Nx.PRECTOT_NABAR.198001_202312.nc",
    "sst": ROOT / "daily/630138.sst_nabar.oisst-avhrr-v02r01.19820101_20231231.nc",
}

u = (
    xr.open_dataset(UNC)["U"]
    .sel(lat=slice(10, 80))
    .coarsen(time=4, coord_func="min")
    .mean()
)
eigs, zarr, u_ts = xr_dmd(comp_anoms(u.sel(lat=slice(15, 75))), lag=12, n=0.95)
# eigs, zarr, u_ts = compute_dmd(u)
print(u_ts.mode.size)
print(1 / eigs[0].real.values, 2 * np.pi / eigs[0].imag.values)
u_ts1 = u_ts.sel(mode=0)
# u_ts1 = u_ts.sel(mode=1)
u_ts1 = lanczos_low_pass(u_ts1, 1 / 15, 1201, nsymm_years=2)
u_ts1 = sel_season(u_ts1, [1, 2, 3, 10, 11, 12])
u_comp, u_sig, bins, times = phase_comp(u, u_ts1, dtheta=dtheta, return_bins=True)
# u_comp = u_comp.assign_coords(phase=u_comp.phase / 180 * np.pi / eigs[0].imag).rename(
#     phase="days"
# )
# u_sig = u_sig.rename(phase="days").assign_coords(days=u_comp.days)
u_cos_lat = np.cos(np.pi / 180 * u_comp.lat)

if save:
    show_diagnostics = False
    mpl.use("Agg")

if show_diagnostics:
    plot_dmd(eigs, zarr)
    sizes = [tm.size for tm in times]
    # plt.figure(figsize=(8, 4))
    # plt.bar(np.array(bins, "float"), sizes, width=dtheta * 0.9)
    # plt.xlim(0 - dtheta / 2.0, 360 - dtheta / 2.0)
    # ticks = plt.xticks(np.arange(0, 360, 45))
    u_comp.where(u_sig).plot(x="phase", figsize=(8, 4))
    z0 = zarr.isel(mode=0)
    cos_theta = np.cos(u_comp.phase / 180 * np.pi)
    sin_theta = np.sin(u_comp.phase / 180 * np.pi)
    (2 * (z0.real * cos_theta - z0.imag * sin_theta)).plot.contour(colors="k")
    plt.show()


cmaps = [plt.cm.RdBu_r, plt.cm.RdBu_r, plt.cm.BrBG, plt.cm.RdBu_r]
comps: list[xr.DataArray] = []
comp_sigs: list[xr.DataArray] = []
for var in ncs:
    # arr2d = remap_lon(xr.open_dataset(ncs[var])[var].squeeze()).sel(
    #     lon=slice(-100, 30),
    # )
    # if var == "sst":
    #     pmask = (arr2d.lon < -85) & (arr2d.lat < 17)
    #     mmask = (arr2d.lon > -5) & (np.abs(arr2d.lat - 38) < 8)
    #     glmask = (arr2d.lon < -75) & (np.abs(arr2d.lat - 45) < 5)
    #     arr2d = arr2d.where(~(pmask | mmask | glmask))
    # arr = area_ave(arr2d, "lon", keep_attrs=True)
    arr = xr.open_dataset(ncs[var])[var].squeeze()
    arr = arr.assign_coords(time=arr.time.values.astype("<M8[D]").astype("<M8[ns]"))
    offset = 0
    if var == "PRECTOT":
        arr = arr * 1000 / RHO_WATER * 3600 * 24
        # cos_lat = xr.ones_like(arr.lat)
        # elif var == "TLML":
        # cos_lat = np.cos(arr.lat * np.pi / 180)
    elif var == "SLP":
        arr = arr / 100
        # cos_lat = np.cos(arr.lat * np.pi / 180)
    elif var == "sst":
        # cos_lat = xr.ones_like(arr.lat)
        arr += 273.15
        offset = 14
        arr.attrs["units"] = "K"

    comp, comp_sig = phase_comp(arr, u_ts1, dtheta=dtheta, offset=offset, filt=1 / 15)
    smooth_comp = smooth_n_point(comp, n=9, passes=3).metpy.dequantify()
    if var == "SLP":
        smooth_comp.attrs["units"] = "hPa"
        smooth_comp.attrs["long_name"] = "sea-level pressure"
    elif var == "PRECTOT":
        smooth_comp.attrs["units"] = "mm/day"
        smooth_comp.attrs["long_name"] = "precipitation"
    elif var == "sst" or var == "TLML":
        smooth_comp.attrs["units"] = "K"
        if var == "sst":
            smooth_comp.attrs["long_name"] = f"{offset}-day-lagged SST"
        else:
            smooth_comp.attrs["long_name"] = "surface temperature"

    comps.append(smooth_comp.sel(lat=slice(10, 80)))
    comp_sigs.append(comp_sig.sel(lat=slice(10, 80)))
    # comp = comp.rename(phase="days").assign_coords(days=u_comp.days)
    # comp_sig = comp_sig.rename(phase="days").assign_coords(days=u_comp.days)
# else:
#     comp = u_comp
#     comp_sig = u_sig
#     cos_lat = u_cos_lat


def rad_formatter(rad):
    pi_rads = Fraction(rad / np.pi).limit_denominator(100)
    top = f"{pi_rads.numerator if pi_rads.numerator > 1 else ''}\pi"
    bot = rf"\,/{pi_rads.denominator}" if pi_rads.denominator > 1 else ""
    return rf"${top}{bot}$" if not np.isclose(rad, 0) else "0"


# print(comp_sig.sum().values)
e0 = eigs[0].imag.values
fig, axs = plt.subplots(
    2,
    2,
    figsize=(6.5, 8),
    sharex=False,
    sharey=True,
    dpi=300 if save else 100,
    subplot_kw={"projection": "polar"},
)
ax: plt.Axes
for i, (ax, comp, _comp_sig, cmap) in enumerate(
    zip(axs.flatten(), comps, comp_sigs, cmaps)
):
    pcomp = comp.assign_coords(phase=comp.phase * np.pi / 180).sel(
        phase=slice(2 * np.pi)
    )
    p_comp_sig = _comp_sig.assign_coords(phase=_comp_sig.phase * np.pi / 180).sel(
        phase=slice(2 * np.pi)
    )
    cs = (pcomp).plot(
        ax=ax,
        x="phase",
        cmap=cmap,
        robust=True,
        add_colorbar=False,
        yincrease=False,
    )
    with mpl.rc_context({"hatch.color": "gray", "hatch.linewidth": 0.6}):
        cs2 = (
            (~p_comp_sig)
            .astype("float")
            .plot.contourf(
                ax=ax,
                x="phase",
                add_colorbar=False,
                add_labels=False,
                yincrease=False,
                colors="none",
                hatches=["", 3 * "."],
                levels=[0, 0.9, 2],
            )
        )
    cbar = plt.colorbar(
        cs,
        ax=ax,
        orientation="horizontal",
        extend="both",
        aspect=25,
        # pad=0.22,
        # label=f"{comp.attrs['long_name']} [{comp.attrs['units']}]",
    )
    # if i < 3:
    cbar.ax.locator_params(axis="x", nbins=6)
    cbar.ax.set_xlabel(f"{comp.attrs['long_name']} [{comp.attrs['units']}]", size=10)
    u_smooth = (
        smooth_n_point(u_comp, n=9, passes=3)
        .metpy.dequantify()
        .assign_coords(phase=u_comp.phase * np.pi / 180)
        .sel(phase=slice(2 * np.pi))
    )
    (u_smooth).plot.contour(
        x="phase",
        ax=ax,
        levels=np.arange(-4, 4.1, 2),
        colors="k",
        linewidths=1.25,
        yincrease=False,
    )
    (u_smooth).plot.contour(
        x="phase",
        ax=ax,
        levels=[-100, 0, 100],
        colors="k",
        linewidths=2,
        yincrease=False,
    )

    ax.text(-0.1, 1.12, "abcd"[i], transform=ax.transAxes, weight="bold")
    # ax.yaxis.set_major_formatter(LATITUDE_FORMATTER)
    # ax.xaxis.set_major_formatter(lambda x, _pos: f"{x:.0f}\u00b0")
    ax.xaxis.set_major_formatter(
        lambda x, _pos: (
            f"day {np.round(x/e0):.0f}\n{rad_formatter(x)}"
            if not np.isclose(0, x)
            else "0"
        )
    )
    # ax.locator_params(axis="x", steps=[1, 9], nbins=11)
    ax.set_xlabel("")
    ax.set_ylabel("")
    ax.set_xlim(0, 2 * np.pi)
    ax.set_ylim(90, pcomp.lat[0].values)
    ax.text(
        np.pi / 8,
        20,
        "20\u00b0N",
        ha="left",
        va="center",
        size=8,
        bbox={"fc": "white", "ec": "none", "alpha": 0.8, "zorder": 100},
    )
    ax.set_yticks([])
    ax.text(
        0,
        90,
        "90\u00b0N",
        ha="center",
        va="center",
        size=8,
        bbox={"fc": "white", "ec": "none", "alpha": 0.8, "zorder": 100},
    )
    ax.tick_params(axis="x", labelsize=8, pad=7)
    # ax2 = ax.secondary_xaxis(
    #     "top",
    #     functions=(lambda x: x / 180 * np.pi / e0, lambda x: x * 180 / np.pi * e0),
    # )
    # ax2.set_xlabel("days")
    # ax2.locator_params(axis="x", nbins=7)
    # ax.tick_params("x", rotation=30)

plt.tight_layout()
# plt.subplots_adjust(hspace=0.35)
if save:
    plt.savefig("MERRA2_figs/nice_NAO_figs/MERRA2.DMD_phase_comp_polar.png")
else:
    plt.show()
