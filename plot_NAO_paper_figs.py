from typing import (
    Iterable,
    List,
    Sequence,
    Tuple,
    TypedDict,
    Union,
    Optional,
    Dict,
    Literal,
)
from matplotlib.transforms import blended_transform_factory, offset_copy
import xarray as xr
import numpy as np
import matplotlib.pyplot as plt
import matplotlib as mpl
import matplotlib.path as mpath
from matplotlib.collections import LineCollection
from matplotlib.cm import ScalarMappable
from matplotlib.gridspec import GridSpec
from matplotlib.patches import Rectangle
from pathlib import Path
import os
import sys
from cycler import cycler
from string import ascii_lowercase as alphabet
from scipy.signal import detrend, stft
from scipy.stats import gaussian_kde
from scipy.optimize import curve_fit
import cartopy.crs as ccrs
import cartopy.feature as cfeature
from cartopy.mpl.gridliner import LATITUDE_FORMATTER
from cartopy.mpl.geoaxes import GeoAxes
from metpy.calc import smooth_n_point
import warnings
from shapely.errors import ShapelyDeprecationWarning
from inspect import signature
from copy import copy
import cmocean

sys.path.extend([os.environ["tools"], os.environ["fawa"]])
from xr_tools import Bootstrapper
from constants import RHO_WATER
from xr_qgpv import match_qgpv_grid
from plot_ann_budgets import llregress
from lanczos_filter import lanczos_low_pass

Num = float | int

root = Path(os.environ["merra2"])
regdir = root / "daily/EOFs/regs/UNAO/"
projdir = root / "6hrly/EOFs/projs/NAO/"
oprojdir = root / "6hrly/EOFs/projs_old/NAO/"
PCNC = root / "6hrly/EOFs/MERRA2_100.inst6_3d_ana_Np.UNAO_1D.1980_2023.nc"
PCOANC = root / "6hrly/EOFs/MERRA2_100.inst6_3d_ana_Np.UNAO_1D.ONDJFMA.1980_2023.nc"
ATMNC = regdir / "MERRA2_100.tavgD_2d_flx_Nx.UNAO_1D_PRECTOT_ann.1980_2023.nc"
OCNNC = regdir / "630138.sst.UNAO_1D_SST_ann.1982_2023.nc"
PHINC = root / "MERRA2_101.const_2d_asm_Nx.PHIS.nc"
SSTNC = root / "daily/SST/630138.sst.oisst-avhrr-v02r01.19820101.nc"
UNC = root / "6hrly/MERRA2_100.inst6_3d_ana_Np.U_NABAR_VINT.19800101_20231231.nc"
UPROJNC = (
    projdir.parent / "MERRA2_100.inst6_3d_ana_Np.U_NABAR_VINT_UNAO_1D.1980_2023.nc"
)
EPNC = (
    projdir.parent
    / "MERRA2_100.inst6_3d_ana_Np.MOM_FLX_NABAR_VINT_UP_UNAO_1D.1980_2023.nc"
)
FULLPROJNCS = sorted(projdir.glob("*.U_NABAR_VINT_UNAO_1D_PC?PC?.1980_2023.nc"))
PROJNCS = sorted(oprojdir.glob("LVINT_UP_NABAR_UNAO_1D_PC?PC?.1980_2020.nc"))
FDBKNCS = sorted(oprojdir.glob("LVINT_UP_NABAR_UNAO_1D_PC?PC?_fdbk.1980_2020.nc"))
# BCNCS = sorted(projdir.glob("EP_GEO_NABAR_VINT_UP_UNAO_1D_PC?PC?.2005_2019.nc"))
MEINC = root / "meiv2.nc"

ODIR = Path(os.environ["HOME"]) / "projects/CLD_LWA/MERRA2_figs/nice_NAO_figs"

MOMVARS = [
    "EMFC_vint",
    "dAedt_vint",
    "diffQ_vint",
    "EHFC_vint",
    "diab",
    "ageo_adj",
    "bound_corr",
]
MOMCLRS = [
    "k",
    "tab:blue",
    "tab:pink",
    "tab:red",
    "tab:orange",
    "tab:brown",
    "tab:green",
]

oldsavefig = copy(plt.Figure.savefig)


def svg_savefig(self, *args, **kwargs):
    savepath = args[0]
    args = args[1:] if len(args) > 1 else tuple()
    kwargs.pop("format", None)
    if isinstance(savepath, Path):
        savepath = savepath.parent / f"svgs/{savepath.stem}.svg"
    with plt.rc_context({"svg.fonttype": "none"}):
        oldsavefig(self, savepath, *args, format="svg", **kwargs)


# plt.Figure.savefig = svg_savefig


def label_panels(self: plt.Figure, hpad: float = 0.0, wpad: float = 0.0, **kwargs):
    kwargs.setdefault("fontsize", 9)
    kwargs.pop("transform", None)
    kwargs.setdefault("weight", "bold")
    kwargs.setdefault("ha", "right")
    kwargs.setdefault("va", "bottom")
    labs = []
    for lab, ax in zip(alphabet, self.axes):
        labs.append(
            ax.text(
                -0.01 - wpad, 1.02 + hpad, lab + ")", transform=ax.transAxes, **kwargs
            )
        )
    return labs


plt.Figure.label_panels = label_panels


def mask_outliers(arr: np.ndarray) -> np.ndarray:
    def zscore(arr: np.ndarray, axis: int = 0) -> np.ndarray:
        return (arr - arr.mean(axis=axis)) / arr.std(axis=axis)

    zimag = zscore(arr.imag)
    zreal = zscore(arr.real)
    valid = (np.abs(zimag) < 5) & (np.abs(zreal) < 5)
    return np.where(valid, arr, np.nan)


def compute_tau(
    z: np.ndarray,
    m: np.ndarray,
    hcut: float = 1 / 30,
    nperseg: int = 4096 * 2,
    daily=False,
) -> Tuple[float, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    def lowfreq_transfer(z: np.ndarray, m: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
        stft_kwargs = {"fs": 1 if daily else 4, "boundary": None, "padded": False}
        freqs, _, Z = stft(z, nperseg=nperseg * (1 if daily else 4), **stft_kwargs)
        M = stft(m, nperseg=nperseg * (1 if daily else 4), **stft_kwargs)[-1]
        MZ_trans = M * Z.conj() / (Z * Z.conj()).real
        return (freqs, MZ_trans)

    def nanregress_no_intcpt(x: np.ndarray, y: np.ndarray) -> np.ndarray:
        return np.nansum(x[:, None] * y, axis=0) / np.dot(x, x)

    freqs, trans = lowfreq_transfer(z, m)
    highcutoff_idx = np.abs(freqs - hcut).argmin().tolist()
    valid_trans = mask_outliers(trans[:highcutoff_idx])
    beta = nanregress_no_intcpt(freqs[:highcutoff_idx], valid_trans.imag)
    alpha = np.nanmean(valid_trans.real, axis=0)
    tau = (beta.mean() / np.abs(alpha).mean()).squeeze().tolist() / 2 / np.pi
    return (
        tau,
        freqs,
        trans,
        beta,
        alpha,
    )


def compute_autocorr(
    PC: xr.DataArray, ssns: Iterable[str] = ("ann",), ndays: int = 60
) -> xr.Dataset:
    def xllregress(x, y):
        return xr.apply_ufunc(
            llregress,
            x,
            y,
            4 * ndays,
            input_core_dims=[["time"], ["time"], []],
            output_core_dims=[["lag"]],
        ).assign_coords(lag=np.arange(-ndays, ndays + 0.25, 0.25))

    def exp_reg(da):
        def decay(x, tau):
            return np.exp(-x / tau)

        return xr.apply_ufunc(
            lambda lag, arr: curve_fit(decay, lag, arr, 10)[0].squeeze(),
            da.lag,
            da,
            input_core_dims=[["lag"], ["lag"]],
            output_core_dims=[[]],
        )

    EOFs = get_PC_EOF(ssn=list(ssns))["EOF"].sel(pcrank=[0, 1])
    EOFs = EOFs.expand_dims(lag=[0.0])
    EOFsigns = get_EOF_signs(EOFs.sel(season=ssns))  # [s for s in ssns if s != "JJA"]))
    # JJA is NOT reversed
    # if "JJA" in ssns:
    #     EOFsignJJA = get_EOF_signs(EOFs.sel(season="JJA"), reversed=True)
    #     EOFsigns = xr.concat([EOFsigns, EOFsignJJA], dim="season")
    PCs = PC * EOFsigns.drop_vars("lag")

    slope_list = []
    for ssn in ssns:
        PC1 = PCs.sel(pcrank=0, season=ssn).fillna(0.0)
        PC2 = PCs.sel(pcrank=1, season=ssn).fillna(0.0)
        slope11 = xllregress(PC1, PC1).assign_coords(pcrank="EOF1")
        slope12 = xllregress(PC1, PC2.assign_coords(pcrank=0)).assign_coords(
            pcrank="2 leads/lags 1"
        )
        slope21 = xllregress(PC2, PC1.assign_coords(pcrank=1)).assign_coords(
            pcrank="1 leads/lags 2"
        )
        slope22 = xllregress(PC2, PC2).assign_coords(pcrank="EOF2")
        slope_list.append(xr.concat([slope11, slope12, slope21, slope22], "pcrank"))
    slopes = xr.concat(slope_list, "season")
    pcrank = slopes.pcrank
    slopes.lag.attrs["units"] = "days"
    slopes.name = "slope"

    tau_list = []
    for ssn in ssns:
        slope1 = slopes.sel(pcrank="EOF1", season=ssn, lag=slice(0.0, None))
        slope2 = slopes.sel(pcrank="EOF2", season=ssn, lag=slice(0.0, None))
        tau_list.append(xr.concat([exp_reg(slope1), exp_reg(slope2)], "pcrank"))
    tau = xr.concat(tau_list, "season")
    tau.name = "tau"
    slopeds = xr.merge([slopes, tau]).sortby(
        xr.DataArray(np.arange(4), dims=("pcrank",), coords={"pcrank": pcrank})
    )
    return slopeds


def intlabs(y: int, x: int) -> str:
    return rf"EOF {y} $\rightarrow$ EOF {x}"


def get_PC_EOF(ssn: Union[str, List[str]] = "ann") -> xr.Dataset:
    ds1 = xr.open_dataset(PCNC)
    with xr.open_dataset(PCOANC) as ds:
        subds = xr.concat([ds1, ds], "season").sel(season=ssn)
    ds1.close()
    return subds


def get_EOF_signs(emfc_arr: xr.DataArray, reversed: bool = False) -> xr.DataArray:
    class Params(TypedDict, total=False):
        method: str
        drop: bool
        lev: float

    point_kwargs: Params = {"method": "nearest", "drop": True}
    if "lev" in emfc_arr.dims:
        if emfc_arr.lev.size > 1:
            point_kwargs.update({"lev": 300.0})
    # e1lat, e2lat = 35.0, 45.0
    e1lat, e2lat = 47.0, 47.0
    if reversed:
        e1lat, e2lat = e2lat, e1lat
    EOF1sign: xr.DataArray = np.sign(  # type: ignore
        emfc_arr.sel(pcrank=0, lag=0.0).sel(lat=e1lat, **point_kwargs)
    )
    EOF2sign: xr.DataArray = np.sign(  # type: ignore
        emfc_arr.sel(pcrank=1, lag=0.0).sel(lat=e2lat, **point_kwargs)
    )
    return xr.concat([EOF1sign, EOF2sign], "pcrank").squeeze(drop=True)


def setup_regs() -> Tuple[xr.Dataset, xr.Dataset]:
    atmds = xr.open_dataset(ATMNC).sel(season="ann")
    ocnds = xr.open_dataset(OCNNC).sel(season="ann")
    EOF = get_PC_EOF().EOF.expand_dims({"lag": [0]})
    EOFsigns = get_EOF_signs(EOF)
    landmask = xr.open_dataset(SSTNC).sst.squeeze(drop=True).notnull()
    newlon = landmask.lon.where(landmask.lon < 180, landmask.lon - 360)
    landmask = landmask.assign_coords(lon=newlon.values)
    atmds *= EOFsigns
    ocnds *= EOFsigns
    atmds["PRECTOT"] *= 1000 / RHO_WATER * 3600 * 24
    atmds.PRECTOT.attrs["units"] = "mm/day"
    atmds["SLP"] /= 100
    atmds.SLP.attrs["units"] = "hPa"
    atmds.TLML.attrs["units"] = "K"
    ocnds["sst"] = ocnds.sst.where(landmask)
    ocnds.sst.attrs["units"] = "K"
    atmds = atmds.sel(lag=0).squeeze()
    ocnds = ocnds.sel(lag=14).squeeze()

    return atmds, ocnds


def add_pcrank(ds: xr.Dataset):
    pcrank_str = ds.encoding["source"].split(".")[2].split("_")[-1]
    return ds.drop_vars("pcrank", errors="ignore").expand_dims(pcrank=[pcrank_str])


def setup_proj_budg_arr(plotvars: List[str], titles: List[str]):
    # compute_tau
    mzds = get_mz_series()
    t1 = compute_tau(mzds["U"].sel(pcrank=0).values, mzds["EMFC"].sel(pcrank=0).values)[
        0
    ]
    t2 = compute_tau(mzds["U"].sel(pcrank=1).values, mzds["EMFC"].sel(pcrank=1).values)[
        0
    ]
    with xr.open_mfdataset(
        FULLPROJNCS,
        preprocess=add_pcrank,
        concat_dim="pcrank",
        decode_times=False,
        combine="nested",
    ) as outds:
        outds.load()
        tau = xr.DataArray(
            [t1, (t1 + t2) / 2, (t1 + t2) / 2, t2],
            coords={"pcrank": outds.pcrank},
            dims=["pcrank"],
        )
        outds["fric"] = -outds["U"] / tau
        outds["EMFC"] *= 4 / 9
        plot_arr = outds[plotvars].to_array("variable").assign_coords(variable=titles)
    return plot_arr


def setup_proj_mom_budg_arr(
    plotvars: List[str], titles: List[str], scale_m: bool = False
) -> xr.DataArray:
    outds: xr.Dataset = xr.open_mfdataset(
        PROJNCS,
        preprocess=add_pcrank,
        concat_dim="pcrank",
        decode_times=False,
        combine="nested",
    )

    # outds["reconst"] += outds.ageo_adj

    plot_arr = outds[plotvars].to_array("variable").assign_coords(variable=titles)
    return plot_arr


def setup_u_prop_comp(lag_width: int = 150, toldays: int = 80) -> xr.DataArray:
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

    def get_comp_times(arr, t, width=lag_width):
        lags = np.arange(-width, width + 0.25, 0.25)
        dt = np.timedelta64(width, "D")
        return (
            arr.sel(time=slice(np.datetime64(t) - dt, np.datetime64(t) + dt))
            .assign_coords(time=lags)
            .rename(time="lag")
            .expand_dims(ctime=[t.astype("<M8[ns]")])
        )

    with xr.open_dataset(UNC) as ds:
        u = ds["U"]
    u_anom = u.groupby("time.month") - u.groupby("time.month").mean()
    u_anom = remove_enso(u_anom)
    u_detrend: xr.DataArray = xr.apply_ufunc(detrend, u_anom.transpose(..., "time"))
    u_anomNH = u_detrend.transpose("time", ...).sel(lat=slice(10, 80))
    u_anom_lp = lanczos_low_pass(u_anomNH, 1 / 40, 1001)
    eof1 = get_PC_EOF()["EOF"].sel(pcrank=0)
    eof1max = eof1[eof1.argmax()]["lat"].values
    up = u_anom_lp.isel(time=slice(4 * lag_width, -4 * lag_width)).sel(
        lat=eof1max, method="nearest"
    )
    ssup = up.where(
        # up > up.quantile(0.75),
        up > u_anomNH.sel(lat=eof1max, method="nearest").std(),
        drop=True,
    )
    ssup_list: List[xr.DataArray] = np.split(  # type: ignore
        ssup,
        np.where(ssup["time"].diff("time").values > np.timedelta64(50, "D"))[0] + 1,
    )
    allptimes: List[np.datetime64] = [
        # subssup.time.values[subssup.argmax()].astype("<M8[h]")
        subssup.time.values[subssup.size // 2].astype("<M8[h]")
        for subssup in ssup_list
        if subssup.time[-1] - subssup.time[0] > np.timedelta64(3, "D")
    ]

    filt_times: List[np.datetime64] = [allptimes[0].astype("<M8[h]")]
    for t in allptimes[1:]:
        # if (
        #     up.sel(time=t)
        #     >= up.sel(
        #         time=slice(
        #             t - np.timedelta64(toldays, "D"), t + np.timedelta64(toldays, "D")
        #         )
        #     )
        # ).all():
        if t - filt_times[-1] > np.timedelta64(toldays, "D"):
            filt_times.append(t.astype("<M8[h]"))
        # else:
        # if up.sel(time=t) > up.sel(time=filt_times[-1]):
        #     filt_times[-1] = t.astype("<M8[h]")
    # filt_times = allptimes
    print(np.diff(np.array(filt_times)).astype("timedelta64[D]").max())
    print(np.diff(np.array(filt_times)).astype("timedelta64[D]").min())
    u_comp = xr.concat([get_comp_times(u_anom_lp, t) for t in filt_times], dim="ctime")
    u_comp.lag.attrs["units"] = "days"
    u_comp.attrs["units"] = "m.s-1"
    print(f"{u_comp.ctime.size} composite times")

    return u_comp


def setup_complex_trajs(lfreq: float = 1 / 160) -> List[np.ndarray]:
    pcds = get_PC_EOF()
    EOFsign = get_EOF_signs(pcds.EOF.expand_dims({"lag": [0]}))
    PCs: xr.DataArray = (pcds.PC / pcds.PC.std("time")).sel(pcrank=[0, 1]) * EOFsign

    cpc = PCs.sel(pcrank=1) + 1.0j * PCs.sel(pcrank=0)
    cpc /= cpc.std()
    smooth_cpc: xr.DataArray = lanczos_low_pass(-cpc, lfreq, window=801)

    phase: xr.DataArray = xr.apply_ufunc(np.angle, smooth_cpc, kwargs={"deg": True})
    spr = phase + 360 * (phase < 0)
    # split_inds = np.arange(spr.size)[(np.abs(spr - 10) < 1) | (np.abs(spr - 350) < 1)]
    split_inds = np.arange(spr.size - 1)[np.abs(spr.diff("time")) > 320] + 1
    cycles: List[xr.DataArray] = np.split(spr, split_inds)  # type: ignore
    cycles = [c for c in cycles if len(c) > 200]
    pole_cycs = [c for c in cycles if c[-1] > c[0] + 180]
    trajs = [
        smooth_cpc.sel(time=slice(c.time[0], c.time[-1])).values for c in pole_cycs
    ]
    print(len(trajs))
    return trajs


def get_mz_series() -> xr.Dataset:
    with xr.open_dataset(UPROJNC) as ds:
        z = ds.U.sel(season="ann")  # .resample(time="1D").mean()
    with xr.open_dataset(EPNC) as ds:
        m = ds.EMFC.sel(season="ann") * 4 / 8.5 * 24 * 3600
    return xr.merge([z, m])


def plot_proj_budg(save: bool = False, mask_insig: bool = False):
    plotvars = ["du_dt", "FULL_EMFC", "resid", "fric"]
    titles = ["dz/dt", "m", "X", r"$-$z/$\tau$"]
    colors = ["k", "#B6617F", "#FBB33D", "#FBB33D"]
    lss = ["-", "-", "-", "--"]
    # plotvars = ["du_dt", "EMFC", "FULL_EMFC", "resid", "fric"]
    # titles = ["dz/dt", r"m$_{up}$", "m", "X", r"-z/$\tau$"]
    # colors = ["tab:blue", "k", "k", "maroon", "maroon"]
    # lss = ["-", "--", "-", "-", "--"]
    lws = len(colors) * [3.0]
    mpl.rcParams.update({"axes.prop_cycle": cycler(color=colors, lw=lws, ls=lss)})
    if save:
        mpl.use("Agg")

    plot_arr = setup_proj_budg_arr(plotvars, titles)
    line_arr = plot_arr.sel(season="ann", pcrank=["PC1PC1", "PC2PC2"]).assign_coords(
        pcrank=["EOF 1", "EOF 2"]
    )
    if mask_insig:
        rng_arr = setup_proj_budg_arr([v + "_rng" for v in plotvars[:-1]], titles[:-1])
        rline_arr = rng_arr.sel(
            season="ann", pcrank=["PC1PC1", "PC2PC2"]
        ).assign_coords(pcrank=["EOF 1", "EOF 2"])

        mask = (rline_arr.sel(bsq=0.95) > 0) & (rline_arr.sel(bsq=0.05) < 0)
        mask = xr.concat(
            [mask, xr.zeros_like(line_arr.isel(variable=-1))], dim="variable"
        ).astype("bool")
    else:
        mask = xr.zeros_like(line_arr).astype("bool")

    ymin, ymax = line_arr.quantile([0, 1]).values
    fig, axs = plt.subplots(
        1, line_arr.pcrank.size, figsize=(6.5, 3.75), dpi=300 if save else 100
    )
    axs[0].set_ylabel("[m/s/day]")
    ax: plt.Axes
    for ax, coords in zip(axs.flatten(), [{"pcrank": "EOF 1"}, {"pcrank": "EOF 2"}]):
        dzmin, dzmax = line_arr.sel(variable="dz/dt", **coords).quantile([0, 1]).values
        xxmin = line_arr.sel(variable="X", **coords).min().values.tolist()
        mmin = line_arr.sel(variable="m", **coords).min().values.tolist()
        mmax = line_arr.sel(variable="m", **coords).max().values.tolist()
        mpmax = (
            line_arr.sel(variable="m", lag=slice(1, None), **coords)
            .max()
            .values.tolist()
        )
        data_ticks = {
            dzmin: colors[0],
            xxmin: colors[2],
            mmin: colors[1],
            mpmax: colors[1],
            mmax: colors[1],
            dzmax: colors[0],
        }
        yticks = [ymin, 0, ymax]
        for tick in data_ticks:
            if not np.isclose(tick, yticks, atol=0.3).any():
                yticks.append(tick)
        if coords["pcrank"][-1] == "2":
            yticks.append(mmax)

        yticks.sort()
        tufte_range(list(range(-30, 31, 10)), yticks, ax=ax, grid=True)
        ax.yaxis.set_major_formatter(lambda x, _pos: f"{np.round(x,1):0.1f}")
        for label in ax.get_yticklabels():
            labelval = float(label.get_text())
            rounded_ticks = {np.round(tick, 1): c for tick, c in data_ticks.items()}
            label.set_color(rounded_ticks.get(labelval, "k"))
            if coords["pcrank"][-1] == "2":
                if labelval in np.round([ymin, 0, ymax], 1):
                    label.set_visible(False)

        handles = (
            line_arr.where(~mask)
            .sel(**coords)
            .plot(
                ax=ax,
                x="lag",
                hue="variable",
                _labels=False,
                add_legend=False,
                zorder=100,
            )
        )
        ax.set_title(coords["pcrank"])
        ax.set_xlabel("lag [days]")
        ax.axhline(0.0, c="k", lw=0.75)
        # ax.grid(ls=":")
        if mask_insig:
            for t, lw, ls in zip(titles[:-1], lws, lss):
                if ls == "--":
                    mask_line_arr = line_arr.where(mask)
                else:
                    mask_line_arr = line_arr
                mask_line_arr.sel(variable=t, **coords).plot(
                    ax=ax,
                    x="lag",
                    add_legend=False,
                    _labels=False,
                    lw=lw / 3.0,
                )
    fig.legend(
        handles=handles,
        labels=titles,
        loc="lower center",
        ncol=5,
    )
    fig.label_panels(hpad=0.05)
    fig.tight_layout()
    plt.subplots_adjust(bottom=0.17)
    if save:
        fig.savefig(ODIR / "UNAO_projs_1D_budg.png")
    else:
        return


def plot_proj_mom_budg(save: bool = False, mask_insig: bool = False):
    plotvars = MOMVARS + ["reconst"]
    titles = [f"m$_{{{s}}}$" for s in ["up", "A", "bt", "bc", "db", "ag", "zc"]] + [
        r"$\Sigma$m"
    ]
    colors = MOMCLRS + ["k"]
    lss = ["-", "--", "-", "-", "-", "-", "-", "--"]
    lws = [4.0] + len(colors[1:]) * [3.0]
    mpl.rcParams.update({"axes.prop_cycle": cycler(color=colors, lw=lws, ls=lss)})
    if save:
        mpl.use("Agg")
        mpl.rcParams.update({"figure.dpi": 300.0})

    plot_arr = setup_proj_mom_budg_arr(plotvars, titles)
    line_arr = plot_arr.sel(season="ann", pcrank=["PC1PC1", "PC2PC2"]).assign_coords(
        pcrank=["EOF 1", "EOF 2"]
    )
    if mask_insig:
        rng_arr = setup_proj_mom_budg_arr(
            [v + "_rng" for v in plotvars[:-1]], titles[:-1]
        )
        rline_arr = rng_arr.sel(
            season="ann", pcrank=["PC1PC1", "PC2PC2"]
        ).assign_coords(pcrank=["EOF 1", "EOF 2"])

        mask = (rline_arr.sel(bsq=0.95) > 0) & (rline_arr.sel(bsq=0.05) < 0)
        mask = xr.concat(
            [mask, xr.zeros_like(line_arr.isel(variable=-1))], dim="variable"
        ).astype("bool")
    else:
        mask = xr.zeros_like(line_arr).astype("bool")

    grid = line_arr.where(~mask).plot(
        x="lag",
        hue="variable",
        col="pcrank",
        xlim=(-30.0, 30.0),
        figsize=(6.5, 4),
        add_legend=False,
        zorder=100,
    )
    grid.fig.legend(
        handles=grid._mappables[-1],
        labels=grid._hue_var.values.tolist(),
        loc="lower center",
        ncol=4,
    )
    grid.set_titles(r"{value}")
    grid.set_ylabels("m/s/day")
    grid.set_xlabels("lag (days)")
    axs = grid.axs if int(xr.__version__.split(".")[0]) > 0 else grid.axes
    for ax, coords, lab in zip(axs.flatten(), grid.name_dicts.flatten(), alphabet):
        ax.text(-0.05, 1.02, f"{lab})", transform=ax.transAxes)
        ax.axhline(0.0, c="k", lw=0.75)
        ax.grid(ls=":")
        if mask_insig:
            for t, lw in zip(titles[:-1], lws):
                line_arr.where(mask).sel(variable=t, **coords).plot(
                    ax=ax,
                    x="lag",
                    xlim=(-30.0, 30.0),
                    add_legend=False,
                    _labels=False,
                    lw=lw / 3.0,
                )
    grid.fig.tight_layout()
    plt.subplots_adjust(bottom=0.28)
    if save:
        grid.fig.savefig(ODIR / "UNAO_projs_1D_mom_budg.png")
    else:
        return


def plot_proj_cross_mom_budg(
    quadday: float = 35,
    save: bool = False,
    mask_insig: bool = False,
    ndays: float = 75,
):
    plotvars = MOMVARS + ["reconst"]
    titles = [f"m$_{{{s}}}$" for s in ["up", "A", "bt", "bc", "db", "ag", "zc"]] + [
        r"$\Sigma$m"
    ]
    colors = MOMCLRS + ["k"]
    lss = ["-", "--", "-", "-", "-", "-", "-", "--"]
    lws = [4.0] + len(colors[1:]) * [3.0]
    mpl.rcParams.update({"axes.prop_cycle": cycler(color=colors, lw=lws, ls=lss)})
    if save:
        mpl.use("Agg")
        mpl.rcParams.update({"figure.dpi": 300.0})

    plot_arr = setup_proj_mom_budg_arr(plotvars, titles)
    line_arr = plot_arr.sel(season="ann", pcrank=["PC1PC2", "PC2PC1"]).assign_coords(
        pcrank=[intlabs(2, 1), intlabs(1, 2)]
    )
    if mask_insig:
        rng_arr = setup_proj_mom_budg_arr(
            [v + "_rng" for v in plotvars[:-1]], titles[:-1]
        )
        rline_arr = rng_arr.sel(
            season="ann", pcrank=["PC1PC2", "PC2PC1"]
        ).assign_coords(pcrank=[intlabs(2, 1), intlabs(1, 2)])

        mask = (rline_arr.sel(bsq=0.95) > 0) & (rline_arr.sel(bsq=0.05) < 0)
        mask = xr.concat(
            [mask, xr.zeros_like(line_arr.isel(variable=-1))], dim="variable"
        ).astype("bool")
    else:
        mask = xr.zeros_like(line_arr).astype("bool")

    grid = line_arr.where(~mask).plot(
        x="lag",
        hue="variable",
        row="pcrank",
        xlim=(-ndays, ndays),
        ylim=(-3.5, 3.5),
        figsize=(6.5, 8.5),
        add_legend=False,
        zorder=100,
    )
    grid.fig.legend(
        handles=grid._mappables[-1],
        labels=grid._hue_var.values.tolist(),
        loc="lower center",
        ncol=(len(MOMVARS) + 1) // 2 + (len(MOMVARS) + 1) % 2,
    )
    grid.set_titles(r"{value}")
    grid.set_ylabels("m/s/day")
    grid.set_xlabels("lag (days)")
    # xarray switched to date-based convention when deprecating name axes
    axs = grid.axs if int(xr.__version__.split(".")[0]) > 0 else grid.axes
    for ax, coords, lab in zip(axs.flatten(), grid.name_dicts.flatten(), alphabet):
        ax.text(-0.07, 1.03, f"{lab})", transform=ax.transAxes)
        ax.axhline(0.0, c="k", lw=0.75)
        ax.grid(ls=":")
        ymin, ymax = ax.get_ylim()
        pclab = coords["pcrank"]
        rhs = np.array([ndays, quadday, quadday, ndays])
        bot = [0.0, 0.0, ymin, ymin]
        top = [0.0, 0.0, ymax, ymax]
        ax.fill(
            -1.0 * rhs,
            bot if pclab == intlabs(2, 1) else top,
            rhs,
            bot if pclab == intlabs(2, 1) else top,
            [-quadday, quadday, quadday, -quadday],
            top if pclab == intlabs(2, 1) else bot,
            color="grey",
            alpha=0.3,
            ec=None,
        )
        ax.text(
            0.55,
            0.98,
            f"{pclab[-5:].replace(' ','')} leads",
            transform=ax.transAxes,
            ha="left",
            va="top",
        )
        ax.axvline(0.0, c="k", lw=0.75)
        ax.set_ylim(ymin, ymax)
        if mask_insig:
            for t, lw in zip(titles[:-1], lws):
                line_arr.where(mask).sel(variable=t, **coords).plot(
                    ax=ax,
                    x="lag",
                    xlim=(-ndays, ndays),
                    ylim=(-3.5, 3.5),
                    add_legend=False,
                    _labels=False,
                    lw=lw / 3.0,
                )

    # axs[0, 0].locator_params("x", nbins=7)
    axs[0, 0].set_xticks(np.arange(-2 * quadday, 2 * quadday + 1, quadday))
    plt.subplots_adjust(left=0.09, bottom=0.13, right=0.97)
    if save:
        grid.fig.savefig(ODIR / "UNAO_projs_1D_mom_budg_cross.png")
    else:
        return


def plot_proj_diab_budg(
    save: bool = False,
    mode: Literal["normal", "cross_EOF", "all"] = "normal",
    mask_insig: bool = False,
):
    basevars = ["QMST_Ae_vint", "QRL_CRE_Ae_vint", "QRL_CLR_Ae_vint"]
    basetitles = [r"$\mathrm{m}_{LH}$", r"$\mathrm{m}_{LWCRE}$", r"$\mathrm{m}_{LWCS}$"]

    if mode != "normal":
        plotvars = ["diab"] + basevars + ["QRS_CRE_Ae_vint", "QRS_CLR_Ae_vint"]
        titles = (
            [r"$\mathrm{m}_{db}$"]
            + basetitles
            + [r"$\mathrm{m}_{SWCRE}$", r"$\mathrm{m}_{SWCS}$"]
        )
        colors = [
            "tab:orange",
            "tab:cyan",
            "tab:grey",
            "tab:purple",
            "tab:olive",
            "tab:green",
        ]
        lss = 6 * ["-"]
        lws = 6 * [4.0]
        ndays = 30
        if mode == "cross_EOF":
            plotvars = plotvars[:-2]
            titles = titles[:-2]
            colors = colors[:-2]
            lss = lss[:-2]
            lws = lws[:-2]
            ndays = 75
    else:
        plotvars = ["diab"] + [
            v
            for bv in basevars
            for v in [bv, bv.replace("Ae", "AeLp"), bv.replace("Ae", "AeLm")]
        ]
        titles = ["m$_{db}$"] + [
            t for bt in basetitles for t in [bt, bt[:-1] + "^{S}$", bt[:-1] + "^{N}$"]
        ]
        colors = (
            ["tab:orange"] + 3 * ["tab:cyan"] + 3 * ["tab:grey"] + 3 * ["tab:purple"]
        )
        lss = ["-"] + 3 * ["-", "--", ":"]
        lws = [4.0] + 3 * [4.0, 3.0, 3.0]
        ndays = 30
    mpl.rcParams.update({"axes.prop_cycle": cycler(color=colors, lw=lws, ls=lss)})
    if save:
        mpl.use("Agg")
        mpl.rcParams.update({"figure.dpi": 300.0})

    plot_arr = setup_proj_mom_budg_arr(plotvars, titles)
    plotpcs = ["PC1PC2", "PC2PC1"] if mode == "cross_EOF" else ["PC1PC1", "PC2PC2"]
    pclabs = (
        [intlabs(2, 1), intlabs(1, 2)] if mode == "cross_EOF" else ["EOF 1", "EOF 2"]
    )
    line_arr = plot_arr.sel(season="ann", pcrank=plotpcs).assign_coords(pcrank=pclabs)

    if mask_insig:
        rng_arr = setup_proj_mom_budg_arr([v + "_rng" for v in plotvars], titles)
        rline_arr = rng_arr.sel(season="ann", pcrank=plotpcs).assign_coords(
            pcrank=pclabs
        )
        mask = (rline_arr.sel(bsq=0.95) > 0) & (rline_arr.sel(bsq=0.05) < 0)
    else:
        mask = xr.zeros_like(line_arr).astype("bool")

    grid = line_arr.where(~mask).plot(
        x="lag",
        hue="variable",
        xlim=(-ndays, ndays),
        figsize=(6.5, 7.25 if mode == "cross_EOF" else 4.25),
        add_legend=False,
        zorder=100,
        **{"row" if mode == "cross_EOF" else "col": "pcrank"},  # type: ignore
    )
    grid.fig.legend(
        handles=grid._mappables[-1],
        labels=grid._hue_var.values.tolist(),
        loc="lower center",
        ncol=5 if mode == "normal" else len(plotvars),
    )
    grid.set_titles(r"{value}")
    grid.set_ylabels("m/s/day")
    grid.set_xlabels("lag (days)")
    axs = grid.axs if int(xr.__version__.split(".")[0]) > 0 else grid.axes
    for ax, coords, lab in zip(axs.flatten(), grid.name_dicts.flatten(), alphabet):
        ax.text(-0.05, 1.02, f"{lab})", transform=ax.transAxes)
        ax.axhline(0.0, c="k", lw=0.75)
        ax.grid(ls=":")
        if mode == "cross_EOF":
            quadday = 35
            ymin, ymax = ax.get_ylim()
            pclab = coords["pcrank"]
            rhs = np.array([ndays, quadday, quadday, ndays])
            bot = [0.0, 0.0, ymin, ymin]
            top = [0.0, 0.0, ymax, ymax]
            ax.fill(
                -1.0 * rhs,
                bot if pclab == intlabs(2, 1) else top,
                rhs,
                bot if pclab == intlabs(2, 1) else top,
                [-quadday, quadday, quadday, -quadday],
                top if pclab == intlabs(2, 1) else bot,
                color="grey",
                alpha=0.3,
                ec=None,
            )
            ax.text(
                0.52,
                0.98,
                f"{pclab[-5:]} leads",
                transform=ax.transAxes,
                ha="left",
                va="top",
                zorder=101,
            )
            ax.set_ylim(ymin, ymax)
            ax.set_xticks(np.arange(-2 * quadday, 2 * quadday + 1, quadday))
        else:
            ax.locator_params("x", nbins=6)
        if mask_insig:
            for t, ls, lw in zip(titles, lss, lws):
                if ls == "-":
                    mask_arr = line_arr
                else:
                    mask_arr = line_arr.where(mask)
                mask_arr.sel(variable=t, **coords).plot(
                    ax=ax,
                    x="lag",
                    xlim=(-ndays, ndays),
                    add_legend=False,
                    _labels=False,
                    lw=lw / 3.0,
                )
    grid.fig.tight_layout()
    plt.subplots_adjust(bottom=0.12 if mode == "cross_EOF" else 0.28)
    if save:
        grid.fig.savefig(ODIR / f"UNAO_projs_1D_diab_budg_{mode}.png")
    else:
        return


def plot_regs(save: bool = False, mask_insig: bool = False):

    def pad_zero(arr: np.ndarray) -> np.ndarray:
        darr = arr[1] - arr[0]
        return np.concatenate(
            [
                arr[: arr.size // 2],
                np.array([-darr * 0.2, darr * 0.2]),
                arr[arr.size // 2 + 1 :],
            ],
        )

    atmds, ocnds = setup_regs()

    if save:
        mpl.use("Agg")

    plt_kwargs = {"x": "lon", "y": "lat", "transform": ccrs.PlateCarree()}
    titles = {
        "TLML": "surface air temperature",
        "SLP": "sea-level pressure",
        "PRECTOT": "precipitation",
        "sst": "sea-surface temperature, 14-day lag",
    }
    levels = {
        "TLML": np.linspace(-1.5, 1.5, 7),
        "SLP": np.linspace(-7.5, 7.5, 7),
        "PRECTOT": np.linspace(-1.2, 1.2, 7),
        "sst": np.linspace(-0.24, 0.24, 7),
    }

    warnings.simplefilter("ignore", ShapelyDeprecationWarning)
    mpl.rcParams.update({"font.size": 8})
    lonmin, lonmax = atmds.lon.values.min(), atmds.lon.values.max()
    latmin, latmax = atmds.lat.values.min(), atmds.lat.values.max()
    proj = ccrs.LambertConformal(0.5 * (lonmin + lonmax), 0.5 * (latmin + latmax))
    proj._threshold /= 100

    corners = [(n, m) for n in [lonmin, lonmax] for m in [latmin, latmax]]
    corners[2], corners[3] = corners[3], corners[2]
    bord_poly = mpath.Path(corners)

    cbar_kwargs = {
        "location": "bottom",
        "pad": 0.06,
        "fraction": 0.06,
        "aspect": 30,
        "spacing": "proportional",
    }

    fig, axs = plt.subplots(
        nrows=2,
        ncols=2,
        subplot_kw={"projection": proj},
        figsize=(9, 6.25),
        dpi=300 if save else 100,
    )
    vars = ["TLML", "SLP", "PRECTOT", "sst"]
    ax: GeoAxes
    for ax, var, lab in zip(axs.flatten(), vars, alphabet):
        subds = atmds if var != "sst" else ocnds
        if var == "sst":
            ax.add_feature(cfeature.LAND, fc="gray", ec="none")
        else:
            ax.coastlines(lw=0.75, color="gray")
        cmap = plt.cm.BrBG if var == "PRECTOT" else plt.cm.RdBu_r
        if mask_insig:
            sigpts = (subds[var + "_rng"].sel(bsq=0.975) < 0) | (
                subds[var + "_rng"].sel(bsq=0.025) > 0
            )
        else:
            sigpts = xr.ones_like(subds[var], "bool")
        cbar_kwargs.update({"label": subds[var].attrs["units"]})

        cs = (
            subds[var]
            .where(sigpts)
            .sel(pcrank=1)
            .plot.contourf(
                ax=ax,
                cmap=cmap,
                add_colorbar=False,
                levels=pad_zero(levels[var]),
                extend="both",
                **plt_kwargs,
            )
        )
        cbar = plt.colorbar(cs, **cbar_kwargs)  # type: ignore
        cbar.ax.set_xticks(levels[var])
        cbar.set_ticks([], minor=True)
        cont_var = (subds[var]).sel(pcrank=0)
        if var in ["PRECTOT", "sst"]:
            cont_var = (
                smooth_n_point(
                    cont_var.fillna(0.0),
                    n=9,
                    passes=3,
                )
                .metpy.dequantify()
                .where(cont_var.notnull())
            )
        cont_var.plot.contour(
            ax=ax,
            colors="k",
            add_labels=False,
            levels=levels[var],
            linewidths=0.75,
            **plt_kwargs,
        )
        cont_var.plot.contour(
            ax=ax,
            colors="k",
            add_labels=False,
            levels=[-100, 0, 100],
            linewidths=1.5,
            **plt_kwargs,
        )
        ax.set_boundary(bord_poly, transform=ccrs.PlateCarree())
        ax.spines["geo"].set_linewidth(1)
        ax.set_title(titles[var])
        ax.text(
            0.01, 0.98, f"{lab})", transform=ax.transAxes, fontsize=9, weight="bold"
        )
        ax.set_extent([lonmin, lonmax, latmin, latmax], crs=ccrs.PlateCarree())

    fig.tight_layout()
    if saving:
        fig.savefig(ODIR / "UNAO_regs_2D.png")
    else:
        return


def colorscatter(self: plt.Axes, x: np.ndarray, y: np.ndarray, **kwargs):
    xy = np.vstack([x, y])
    zz = gaussian_kde(xy)(xy)
    idx = zz.argsort()
    kwargs.setdefault("s", 10)
    return self.scatter(x[idx], y[idx], c=zz[idx], **kwargs)


def plot_tau(pltcut: float = 1 / 5, save: bool = False):

    plt.Axes.colorscatter = colorscatter

    mzds = get_mz_series()
    z1 = mzds.U.sel(pcrank=0)
    z2 = mzds.U.sel(pcrank=1)
    m1 = mzds.EMFC.sel(pcrank=0)
    m2 = mzds.EMFC.sel(pcrank=1)

    rcdict = {"font.size": 8}
    if save:
        mpl.use("Agg")
        rcdict.update({"figure.dpi": 300})
    mpl.rcParams.update(rcdict)

    figs: List[plt.Figure] = []
    for i, (m, z) in enumerate([(m1, z1), (m2, z2)]):
        tau, all_freqs, trans, beta, alpha = compute_tau(z.values, m.values)
        hcut = signature(compute_tau).parameters["hcut"].default
        pltcut_idx = np.abs(all_freqs - pltcut).argmin()
        freqs = all_freqs[:pltcut_idx]
        valid_trans = mask_outliers(trans[:pltcut_idx])
        print(tau)
        fig, axs = plt.subplots(
            3, beta.shape[0], sharex=True, sharey="row", figsize=(6.5, 6.5)
        )

        cmap = cmocean.cm.thermal
        ax: list[plt.Axes]
        for ax, samp_trans, b, a in zip(axs.T, valid_trans.T, beta, alpha):
            trans_valid = samp_trans[np.isfinite(samp_trans)]
            freqs_valid = freqs[np.isfinite(samp_trans)]
            ax[0].fill_between(
                np.linspace(0, hcut),
                0,
                1,
                fc="gray",
                ec="none",
                alpha=0.3,
                transform=blended_transform_factory(ax[0].transData, ax[0].transAxes),
            )
            ax[1].fill_between(
                np.linspace(0, hcut),
                0,
                1,
                fc="gray",
                ec="none",
                alpha=0.3,
                transform=blended_transform_factory(ax[1].transData, ax[1].transAxes),
            )
            ax[0].set_xlim(0, freqs_valid.max())
            ax[0].xaxis.set_major_formatter(
                lambda x, _: (f"1/{np.round(1/x):.0f}" if x > 0 else f"{x:.0f}")
            )

            ax[0].colorscatter(freqs_valid, trans_valid.imag, cmap=cmap)
            ax[0].plot(np.linspace(0, pltcut), np.linspace(0, pltcut) * b, c="k")
            ax[0].set_title(rf"$\beta$={b/2/np.pi:.2f}")
            ax[1].colorscatter(freqs_valid, trans_valid.real, cmap=cmap)
            ax[1].axhline(a, c="k")
            ax[1].set_title(rf"$\alpha$={np.abs(a):.2f}")
            ax[2].colorscatter(freqs_valid, np.angle(trans_valid, deg=True), cmap=cmap)
            ax[2].plot(
                freqs, np.degrees(np.arctan(b / np.abs(a) * freqs)), c="k", ls="--"
            )
            ax[2].set_xlabel(r"days$^{-1}$")
            ax[2].set_title(rf"$\beta$/$\alpha$={b/np.abs(a)/2/np.pi:.1f}")
            ax[2].yaxis.set_major_formatter(lambda x, _: f"{x:.0f}\u00b0")
            ax[2].set_ylim(-180, 180)
            ax[2].set_yticks(np.arange(-180, 181, 90))
        fig.label_panels()
        fig.suptitle(f"EOF {i+1}", fontsize=10)
        fig.tight_layout()
        figs.append(fig)

    if save:
        for i, fig in enumerate(figs):
            fig.savefig(ODIR / f"UNAO_1D_tau{i+1}_validation.png")
    else:
        return


def compute_omega_sigma(B: xr.Dataset) -> xr.Dataset:
    B["omega"] = (
        4
        * np.pi
        / np.sqrt(
            np.abs(
                4 * B["b12"] * B["b21"]
                + (1 / B["tau1"] - 1 / B["tau2"] - B["b11"] + B["b22"]) ** 2
            )
        )
    )
    B["sigma"] = 2 / (1 / B["tau1"] + 1 / B["tau2"] - B["b11"] - B["b22"])
    B.omega.attrs["units"] = "days"
    B.sigma.attrs["units"] = "days"
    return B


def compute_cross_EOF_params(
    pc1: xr.DataArray,
    pc2: xr.DataArray,
    z1: xr.DataArray,
    z2: xr.DataArray,
    m1: xr.DataArray,
    m2: xr.DataArray,
    t0: int,
    tend: int,
    return_mean: bool = True,
    daily: bool = False,
    cross_fdbk=True,
) -> xr.Dataset:
    def compute_feedbacks(lag: int) -> xr.Dataset:
        def reg(x: xr.DataArray, y: xr.DataArray, dim: str = "time") -> np.ndarray:
            valid = slice(-lag, None) if lag <= 0 else slice(None, -lag)
            xsub = x.isel({dim: valid})
            ysub = y.shift({dim: -lag}).isel({dim: valid})
            slope = (
                np.corrcoef(xsub.values, ysub.values)[0, 1]
                * ysub.std(dim)
                / xsub.std(dim)
            )
            return slope.values

        A = np.array(
            [
                [reg(pc1, z1), reg(pc1, z2) if cross_fdbk else 0.0],
                [reg(pc2, z1) if cross_fdbk else 0.0, reg(pc2, z2)],
            ]
        )
        B = np.array(
            [
                [reg(pc1, m1), reg(pc1, m2) if cross_fdbk else 0.0],
                [reg(pc2, m1) if cross_fdbk else 0.0, reg(pc2, m2)],
            ]
        )
        b_list = (np.linalg.inv(A) @ B).T.flatten()
        bds = xr.merge(
            [
                xr.DataArray(
                    b,
                    name=f"b{1+i//2}{1+i%2}",
                    dims=["lag"],
                    coords={"lag": [lag / (1.0 if daily else 4.0)]},
                )
                for i, b in enumerate(b_list)
            ]
        )
        bds.lag.attrs["units"] = "days"
        return bds

    tau1 = compute_tau(z1.values, m1.values, daily=daily)[0]
    tau2 = compute_tau(z2.values, m2.values, daily=daily)[0]
    B_all = xr.concat([compute_feedbacks(lag) for lag in range(t0, tend)], dim="lag")
    B_all["tau1"] = xr.DataArray(tau1)
    B_all["tau2"] = xr.DataArray(tau2)
    B_all.tau1.attrs["units"] = "days"
    B_all.tau2.attrs["units"] = "days"
    if return_mean:
        B_all = B_all.mean("lag")
    B_all = compute_omega_sigma(B_all)
    return B_all


def compute_cross_EOF(
    t0=7,
    tend=22,
    make_figs: bool = False,
    return_range: bool = False,
    daily: bool = False,
    cross_fdbk=True,
):
    def printB(B: xr.Dataset, B_span: Optional[xr.Dataset] = None):
        is_prop = (B["b11"] - B["b22"]) ** 2 < -4 * B["b12"] * B["b21"]
        Bvars = sorted([str(v) for v in B.data_vars])
        prefixes = {v: v if "tau" not in v else f"\u03c4{v[-1]}" for v in Bvars}
        prefixes.update({"omega": "\u03c9", "sigma": "\u03c3"})
        print(f"prop is {is_prop.values.tolist()}")
        for var in prefixes:
            format = ".3e" if var[0] == "b" else ".2f"
            line = f"{prefixes[var]}={B[var].values:{format}}"
            if B_span is not None:
                line += f"\u00b1{B_span[var].values:{format}}"
            print(line)
        return

    pcds = get_PC_EOF().sel(pcrank=[0, 1])
    EOFsign = get_EOF_signs(pcds.EOF.expand_dims({"lag": [0.0]}))
    PCs = pcds["PC"] * EOFsign.drop_vars("lag")
    PCs /= PCs.std("time")
    # PCs = PCs.sel(time=slice("1985-01-01", "2010-01-01"))

    mzds = get_mz_series().sel(time=PCs.time)
    pc1 = PCs.sel(pcrank=0)
    pc2 = PCs.sel(pcrank=1)
    z1 = mzds["U"].sel(pcrank=0)
    z2 = mzds["U"].sel(pcrank=1)
    m1 = mzds["EMFC"].sel(pcrank=0)
    m2 = mzds["EMFC"].sel(pcrank=1)
    if daily:
        pc1 = pc1.coarsen(time=4).mean()  # type:ignore
        pc2 = pc2.coarsen(time=4).mean()  # type:ignore
        z1 = z1.coarsen(time=4).mean()  # type:ignore
        z2 = z2.coarsen(time=4).mean()  # type:ignore
        m1 = m1.coarsen(time=4).mean()  # type:ignore
        m2 = m2.coarsen(time=4).mean()  # type:ignore
    else:
        t0 *= 4
        tend *= 4

    B_all = compute_cross_EOF_params(
        pc1,
        pc2,
        z1,
        z2,
        m1,
        m2,
        t0,
        tend,
        return_mean=False,
        daily=daily,
        cross_fdbk=cross_fdbk,
    )
    B = B_all.mean("lag")
    B = compute_omega_sigma(B)
    if return_range:
        warnings.simplefilter("ignore", UserWarning)
        boot_cross_EOF = Bootstrapper(
            compute_cross_EOF_params,
            series_size=30 * (1 if daily else 4) * 365,
            nprocs=20,
        )
        B_rng: xr.Dataset = boot_cross_EOF(  # type: ignore
            (pc1, pc2, z1, z2, m1, m2),
            t0=t0,
            tend=tend,
            daily=daily,
            cross_fdbk=cross_fdbk,
        )
        B_span = (B_rng.sel(bsq=0.75) - B_rng.sel(bsq=0.25)) / 2.0
    else:
        B_span = None

    if make_figs or return_range:
        printB(B, B_span)

    if make_figs:
        B_all["omega"].name = "\u03c9"
        B_all["1/\u03c41"] = 1 / B_all["tau1"]
        B_all["1/\u03c42"] = 1 / B_all["tau2"]
        plot_B = B_all[["b11", "b12", "b21", "b22", "1/\u03c41", "1/\u03c42"]]

        plt.figure()
        B_all["omega"].plot()

        plt.figure()
        plot_B.to_array().plot(hue="variable")
        plt.axhline(0, c="k", lw=0.75)
        plt.ylabel("days$^{-1}$")

        plt.show()
    return B


def tufte_range(
    xticks: Sequence[Num],
    yticks: Sequence[Num],
    ax: Optional[plt.Axes] = None,
    x_up: bool = False,
    axpad: Num = 6,
    aspect: float = 1.0,
    grid: bool = False,
):
    if ax is None:
        ax = plt.gca()
    fig = ax.get_figure(root=True)
    if fig is None:
        fig = plt.gcf()
    figw, figh = fig.get_size_inches()

    xmin, xmax = xticks[:: len(xticks) - 1]
    ymin, ymax = yticks[:: len(yticks) - 1]
    ax.set_xlim(xmin, xmax)
    ax.set_ylim(ymin, ymax)
    width = xmax - xmin
    height = ymax - ymin
    if ax.get_yscale() == "log":
        height = np.log10(ymax) - np.log10(ymin)
    if ax.get_xscale() == "log":
        width = np.log10(ymax) - np.log10(ymin)
    ax.set_aspect(width / height * aspect)

    def shift_transform(x: Num, y: Num, dx: Num, dy: Num) -> tuple[float, float]:
        if aspect < 1.0:
            dy /= aspect
        else:
            dx *= aspect
        if figh > figw:
            dy *= figh / figw
        else:
            dx *= figw / figh
        shift_dxdy = (
            offset_copy(ax.transData, fig, dx, dy, units="points")
            + ax.transData.inverted()
        )
        return shift_dxdy.transform((x, y)).tolist()

    left, bot = shift_transform(xmin, ymin, -axpad, -(2 if x_up else axpad))
    right, top = shift_transform(xmax, ymax, 2, (axpad if x_up else 2))

    ax.set_xlim(left, right)
    ax.set_ylim(bot, top)

    patch_left, patch_bot = shift_transform(xmin, ymin, -1, -1)
    patch_right, patch_top = shift_transform(xmax, ymax, 1, 1)
    ax.add_patch(
        Rectangle(
            (patch_left, patch_bot),
            patch_right - patch_left,
            patch_top - patch_bot,
            ec="none",
            fc="gray",
            alpha=0.07,
            transform=ax.transData,
        )
    )
    tick_params = {"direction": "inout", "length": 6, "top": True, "right": True}
    for bnds, loc in [
        ((xmin, xmax), "right"),
        ((ymin, ymax), "bottom" if x_up else "top"),
    ]:
        if (bnds[0] < 0) and (bnds[1] > 0):
            ax.spines[loc].set_position(("data", 0))
            if grid:
                tick_params.update({loc: False})
        else:
            ax.spines[loc].set_visible(False)
            tick_params.update({loc: False})
    if x_up:
        tick_params.update({"labelbottom": False, "labeltop": True})

    ax.tick_params(**tick_params)  # type: ignore
    ax.spines["left"].set_bounds(ymin, ymax)
    ax.spines["right"].set_bounds(ymin, ymax)
    ax.spines["top"].set_bounds(xmin, xmax)
    ax.spines["bottom"].set_bounds(xmin, xmax)

    ax.set_xticks(xticks)
    ax.set_yticks(yticks)
    if grid:
        ygrid = np.array(yticks[1:-1])[~np.isclose(yticks[1:-1], 0)]
        xgrid = np.array(xticks[1:-1])[~np.isclose(xticks[1:-1], 0)]
        ax.hlines(ygrid, patch_left, patch_right, colors="w", lw=0.75)
        ax.vlines(xgrid, patch_bot, patch_top, colors="w", lw=0.75)


def make_autocorr_plots(
    seasonal=False,
    ndays=50,
    fig=None,
    pcode: Union[int, GridSpec] = 111,
    save: bool = False,
    mask_insig: bool = False,
    legkwargs: Optional[Dict] = None,
):
    # ssns = ["ann"] if not seasonal else ["DJF", "MAM", "JJA", "SON"]
    ssns = ["ann"] if not seasonal else ["ONDJFM"]
    if not seasonal:
        save = False
    pcds = get_PC_EOF(ssn=ssns)
    PC = pcds["PC"]
    slopeds = compute_autocorr(PC, ssns=ssns, ndays=ndays)
    if mask_insig:
        warnings.simplefilter("ignore", RuntimeWarning)
        boot_autocorr = Bootstrapper(compute_autocorr, nprocs=4, series_size=365 * 80)
        slopeds_rng = boot_autocorr((PC,), ssns=ssns, ndays=ndays)
        slope_is_sig = (slopeds_rng.slope.sel(bsq=0.95) < 0) | (
            slopeds_rng.slope.sel(bsq=0.05) > 0
        )
        tau_rng = (slopeds_rng.tau.sel(bsq=0.75) - slopeds_rng.tau.sel(bsq=0.25)) / 2
    else:
        slope_is_sig = xr.ones_like(slopeds.slope, "bool")
    lags = slopeds.lag
    dpi = 100
    if save:
        mpl.use("Agg")
        dpi = 300
    colors = ["#B6617F", "#FBB33D", "#4E389E"]
    mpl.rcParams.update(
        {
            "font.size": 8.5,
            "axes.prop_cycle": cycler(color=colors),
            # "axes.prop_cycle": cycler(color=[plt.cm.tab10(i) for i in range(4)]),
        }
    )
    if seasonal:
        # pcode = 221
        # figsize = (6.5, 7)
        if fig is not None:
            raise ValueError("can't provide figure when using more than one season")
    if fig is None:
        fig = plt.figure(figsize=(3.25, 4), dpi=dpi)
    vrnce = pcds.sel(pcrank=[0, 1])["vrnce"]

    ymin = slopeds.slope.sel(pcrank="2 leads/lags 1").min().values
    ymax = slopeds.slope.sel(pcrank="2 leads/lags 1").max().values
    yticks = [ymin, 0, ymax, np.exp(-2), np.exp(-1), np.exp(0)]
    xticks = np.arange(-ndays, ndays + 1, 20)
    xticks = np.insert(xticks, xticks.size // 2, 0)

    plotpcs = ["EOF1", "2 leads/lags 1", "EOF2"]
    axs: List[plt.Axes] = []
    for i, ssn in enumerate(ssns):
        # setup the plot
        loc = pcode + i if isinstance(pcode, int) else pcode[i]
        ax = fig.add_subplot(loc)
        tufte_range(xticks.tolist(), yticks, x_up=True)

        # annotate
        ax.set_yticks(
            yticks, [f"{ymin:.02f}", "0", f"{ymax:.02f}", r"$e^{-2}$", r"$e^{-1}$", "1"]
        )
        for i, label in enumerate(ax.get_yticklabels()):
            if i in [0, 2]:
                label.set_color(colors[1])
        ax.text(
            0.5, 1.1, "lag [days]", va="bottom", ha="center", transform=ax.transAxes
        )
        text_kwargs = {"transform": ax.transAxes, "color": colors[1]}
        ax.text(0.07, 0.85, "2 leads 1", weight="bold", ha="left", **text_kwargs)
        ax.text(0.95, 0.85, "1 leads 2", weight="bold", ha="right", **text_kwargs)

        # plot data
        handles = (
            slopeds.slope.where(slope_is_sig)
            .sel(season=ssn, pcrank=plotpcs)
            .plot(
                ax=ax,
                hue="pcrank",
                add_legend=False,
                _labels=False,
                lw=2.5,
            )
        )
        slopeds.slope.sel(season=ssn, pcrank=plotpcs).plot(
            ax=ax,
            lw=1.0,
            hue="pcrank",
            add_legend=False,
            _labels=False,
        )
        tau1 = slopeds.tau.sel(season=ssn, pcrank="EOF1").values
        tau2 = slopeds.tau.sel(season=ssn, pcrank="EOF2").values
        (h1,) = ax.plot(lags, np.exp(-np.abs(lags) / tau1), ls="--", c=colors[0])
        (h2,) = ax.plot(lags, np.exp(-np.abs(lags) / tau2), ls="--", c=colors[2])

        # construct the legend
        if mask_insig:
            rng1 = f"\u00b1{tau_rng.sel(season=ssn, pcrank='EOF1').values:.2f}"
            rng2 = f"\u00b1{tau_rng.sel(season=ssn, pcrank='EOF2').values:.2f}"
        else:
            rng1 = "\u00b10.00"
            rng2 = "\u00b10.00"
        if legkwargs is None:
            legkwargs = {}
        if seasonal:
            legkwargs["title"] = ssn
            legkwargs["loc"] = "upper right"
            legkwargs["bbox_to_anchor"] = (ndays + 3, ymin - 0.02)
            legkwargs["bbox_transform"] = ax.transData
            legkwargs["borderpad"] = 0.3
            legkwargs["columnspacing"] = 1
            legkwargs["handlelength"] = 1.5
            legkwargs["handleheight"] = 1
        else:
            legkwargs["loc"] = "lower center"
        fig.legend(
            handles[:: len(plotpcs) - 1] + [h1, h2],
            [
                f"EOF1: {vrnce.sel(season=ssn,pcrank=0).values*100:.1f}%",
                f"EOF2: {vrnce.sel(season=ssn,pcrank=1).values*100:.1f}%",
                rf"exp$\left(-t\,/\,{tau1:.2f}{rng1}\text{{ days}}\right)$",
                rf"exp$\left(-t\,/\,{tau2:.2f}{rng2}\text{{ days}}\right)$",
            ],
            ncol=2,
            **legkwargs,
        )

    if not seasonal:
        plt.subplots_adjust(bottom=0.03, top=0.9)
        return axs
    else:
        if len(ssns) > 1:
            fig.label_panels(wpad=0.02, hpad=0.01)
        # fig.tight_layout()
        plt.subplots_adjust(bottom=0.2, top=0.88, left=0.12, right=0.97)
        if save:
            fig.savefig(ODIR / f"UNAO_1D_autocorrs_{'_'.join(ssns)}.png")
        else:
            return


def plot_u_comp(qday: int = 4, save: bool = False):
    def regslope(y: np.ndarray, x: np.ndarray) -> np.ndarray:
        return np.dot(x, y) / np.dot(x, x)

    u_comp_all = setup_u_prop_comp()
    u_comp = u_comp_all.mean("ctime")
    bds = compute_cross_EOF()
    EOFs = get_PC_EOF().EOF.sel(pcrank=[0, 1])
    omega = bds["omega"].values.tolist()

    EOF_shift = EOFs.sel(pcrank=0)
    EOF_pulse = EOFs.sel(pcrank=1)
    lamimag = 2 * np.pi / omega
    u_comp_matched = match_qgpv_grid(u_comp, ["lat"]).sel(lat=EOFs.lat)
    u0 = u_comp_matched.sel(lag=0)
    u1 = u_comp_matched.sel(lag=qday, method="nearest")
    Zpulse = EOF_pulse.copy()
    Zshift = EOF_shift.copy()
    Zpulse /= np.linalg.norm(Zpulse.values)
    Zshift /= np.linalg.norm(Zshift.values)
    t = u_comp.lag
    c1 = regslope(u0.values, Zshift.values)
    c2 = regslope(
        u1.values + c1 * Zshift.values * np.cos(lamimag * qday),
        Zpulse.values * np.sin(lamimag * qday),
    )
    u_recon = c1 * Zshift * np.cos(lamimag * t) + c2 * Zpulse * np.sin(lamimag * t)

    dpi = 100
    if save:
        mpl.use("Agg")
        dpi = 300

    mpl.rcParams.update({"figure.dpi": dpi})

    cos_lat = np.cos(np.radians(u_comp_matched.lat))
    cs = (u_comp_matched * cos_lat).plot(
        x="lag",
        y="lat",
        vmax=1,
        center=0,
        figsize=(6.5, 4.5),
        cbar_kwargs=dict(orientation="horizontal", aspect=35, label="m/s"),
    )
    ax = cs.axes
    (u_recon * cos_lat).plot.contour(
        x="lag",
        y="lat",
        ax=ax,
        add_labels=False,
        colors="k",
        levels=np.arange(-4, 5, 2),
        linewidths=0.75,
    )
    (u_recon * cos_lat).plot.contour(
        x="lag",
        y="lat",
        ax=ax,
        add_labels=False,
        colors="k",
        levels=[-100, 0, 100],
        linewidths=1.5,
    )
    ax.yaxis.set_major_formatter(LATITUDE_FORMATTER)
    ax.set_ylabel("")
    ax.set_title("")
    # plt.subplots_adjust(bottom=0.15)
    plt.tight_layout()
    if save:
        plt.gcf().savefig(ODIR / "UNAO_1D_prop_comp.png")
    else:
        return


def plot_u_comp_npnl(npanels: int = 12, start=51, save=False):
    u_comp = setup_u_prop_comp()
    u_sub = u_comp.isel(ctime=slice(-start, -start + npanels))
    u_sub.lag.attrs["units"] = "days"
    days_apart = u_sub.ctime.diff("ctime").values.astype("timedelta64[D]")

    dpi = 100
    if save:
        mpl.use("Agg")
        dpi = 300
    mpl.rcParams.update({"font.size": 8, "figure.dpi": dpi})
    grid = (u_sub * np.cos(np.radians(u_comp.lat))).plot(
        x="lag",
        y="lat",
        figsize=(6.5, 9),
        center=0,
        robust=True,
        row="ctime",
        col_wrap=2,
        sharex=True,
        sharey=True,
        cbar_kwargs={
            "location": "bottom",
            "aspect": 40,
            "fraction": 0.04,
            "label": "m/s",
        },
    )
    for i, ax in enumerate(grid.axs.flatten()):
        ax.yaxis.set_major_formatter(LATITUDE_FORMATTER)
        ax.axhline(45, c="k", lw=0.75)
        ax.axvline(0, c="k", lw=0.75)
        ax.tick_params(axis="x", rotation=45)
        ax.locator_params(axis="y", nbins=5)
        if i > 0:
            ax.set_title(f"+{days_apart[i-1]}")
        else:
            ax.set_title(f"{u_comp.ctime[-start].values.astype('<M8[h]')}")
    grid.set_ylabels("")
    grid.fig.subplots_adjust(bottom=0.17)
    if save:
        grid.fig.savefig(ODIR / "UNAO_1D_prop_comp_npnl.png")
    else:
        return


def plot_autocorr_trajs(mask_insig: bool = False, save: bool = False):
    trajs = setup_complex_trajs()
    x = np.angle(np.concatenate(trajs), deg=True)
    x_mid = np.angle(
        np.concatenate([0.5 * (traj[1:] + traj[:-1]) for traj in trajs]), deg=True
    )
    y = np.abs(np.concatenate(trajs))
    y_mid = np.abs(np.concatenate([0.5 * (traj[1:] + traj[:-1]) for traj in trajs]))
    xy = np.vstack([x, y])
    xy_mid = np.vstack([x_mid, y_mid])
    z: np.ndarray = gaussian_kde(xy)(xy_mid)
    traj_sizes = [len(traj) - 1 for traj in trajs]
    splitz = np.split(z, np.cumsum(traj_sizes)[:-1])
    ind = np.argsort([np.percentile(sz, 50) for sz in splitz])
    sorted_z: List[np.ndarray] = [splitz[i] for i in ind]
    sorted_trajs: List[np.ndarray] = [trajs[i] for i in ind]

    if save:
        mpl.use("Agg")
        mpl.rcParams.update({"figure.dpi": 300})

    fig = plt.figure(figsize=(6.5, 3.75))
    gs = GridSpec(2, 2, height_ratios=[5.25, 1])
    make_autocorr_plots(
        seasonal=False,
        fig=fig,
        pcode=gs,
        mask_insig=mask_insig,
        legkwargs={"bbox_to_anchor": (0.25 + 0.01, 0.03)},
    )
    mpl.rcParams.update({"font.size": 8})
    ax2 = fig.add_subplot(gs[1], projection="polar")
    for i, (traj, iz) in enumerate(zip(sorted_trajs, sorted_z)):
        idx = iz.argsort()
        pts = np.stack([np.angle(traj, deg=True), np.abs(traj)], axis=-1).reshape(
            -1, 1, 2
        )
        segs = np.concatenate([pts[1:], pts[:-1]], axis=1)
        norm = plt.Normalize(z.min(), z.max())
        lc = LineCollection(
            segs[idx], cmap=cmocean.cm.thermal, norm=norm, zorder=2 + i * 0.002
        )
        lc.set_array(iz[idx])
        lc.set_alpha(0.6)
        lc.set_linewidth(1.25)
        ax2.add_collection(lc)
        for j in range(0, pts.shape[0] - 1, 30):
            ax2.annotate(
                "",
                xy=pts[j + 1, 0, :],
                xytext=pts[j - 1, 0, :],
                zorder=2.001 + i * 0.002,
                arrowprops={
                    "arrowstyle": "-|>",
                    "mutation_scale": 8,
                    "fc": cmocean.cm.thermal(norm(iz[j])),
                    "ec": "none",
                    "alpha": 0.8,
                },
            )

    rmax = np.ceil(y.max() * 1.05 * 10) / 10
    ax2.set_ylim(0, rmax)
    ax2.set_xticks(np.arange(0, 2 * np.pi, np.pi / 2))
    ax2.set_xticklabels(["", r"$\minus$EOF1", "", "+EOF1"])
    ax2.tick_params(axis="x", pad=0)
    for i, lab in enumerate(ax2.xaxis.get_ticklabels()[::2]):
        ax2.text(
            *lab.get_position(),
            (r"$\minus$" if i == 0 else "+") + "EOF2",
            rotation=-90 if i == 0 else 90,
            rotation_mode=lab.get_rotation_mode(),
            transform=lab.get_transform(),
            ha=lab.get_ha(),
            va=lab.get_va(),
        )
    yticks = np.linspace(rmax / 4, rmax, 4)
    ax2.set_yticks(yticks)
    ax2.set_yticklabels([f"{t:.1f}" for t in yticks], size=7)
    ax2.grid(True, c="k", lw=0.75)
    ax2.set_axisbelow(False)
    cax = fig.add_subplot(gs[3], aspect=1 / 5000)
    fig.colorbar(
        ScalarMappable(norm=norm, cmap=cmocean.cm.thermal),
        cax=cax,
        orientation="horizontal",
        aspect=20,
    )
    for label in ax2.yaxis.get_ticklabels():
        label.set_bbox({"fc": "w", "ec": "none", "alpha": 0.5})
    fig.subplots_adjust(left=0.06, right=0.95, bottom=0.03, top=0.87)
    labs = fig.label_panels(wpad=0.1, hpad=0.1)
    labs[-1].remove()
    if save:
        fig.savefig(ODIR / "UNAO_1D_autocorr_trajs.png")
    else:
        return


if __name__ == "__main__":
    # saving = True
    saving = False

    # plot_tau(save=saving)
    # plot_proj_budg(save=saving, mask_insig=True)
    # plot_proj_mom_budg(save=saving, mask_insig=False)
    # plot_proj_cross_mom_budg(save=saving, mask_insig=True)
    # plot_proj_diab_budg(save=saving, mode="normal", mask_insig=False)
    # plot_proj_diab_budg(save=saving, mode="cross_EOF", mask_insig=True)
    # plot_proj_diab_budg(save=saving, mode="all", mask_insig=True)
    plot_regs(save=saving, mask_insig=False)
    # compute_cross_EOF(make_figs=False, return_range=True, daily=False, cross_fdbk=False)
    # make_autocorr_plots(seasonal=True, mask_insig=True, save=saving)
    # plot_u_comp(save=saving)
    # plot_u_comp_npnl(save=saving)
    # plot_autocorr_trajs(mask_insig=True, save=saving)

    if not saving:
        plt.show()
