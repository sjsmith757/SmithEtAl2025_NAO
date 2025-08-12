from typing import Optional
import pandas as pd
import xarray as xr
import numpy as np
import matplotlib.pyplot as plt
from scipy.signal import detrend
import sys
import os
from pathlib import Path
import warnings
from metpy.calc import smooth_n_point

sys.path.append(os.environ["tools"])
from constants import RHO_WATER
from lanczos_filter import lanczos_low_pass
from xr_tools import area_ave

ROOT = Path(os.environ["merra2"])
MEINC = ROOT / "meiv2.nc"
UNC = ROOT / "6hrly/MERRA2_100.inst6_3d_ana_Np.U_NABAR_VINT.19800101_20231231.nc"

warnings.filterwarnings(action="ignore", category=FutureWarning)

PROP_YEARS = [
    1982,
    1984,
    1987,
    1988,
    1989,
    1992,
    1996,
    2004,
    2006,
    2009,
    2010,
    2013,
    2015,
    2019,
]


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


def get_signs(u_anoms: Optional[xr.DataArray]) -> xr.DataArray:
    if u_anoms is None:
        u = xr.open_dataset(UNC)["U"]
        u_anoms = lanczos_low_pass(comp_anoms(u), 1 / 24, 601)
        u_anoms = u_anoms.sel(time=slice("1980-09-01", "2023-07-01"))
    u_mon = u_anoms.resample(time="1MS").mean().sel(lat=15, method="nearest", drop=True)
    signs: xr.DataArray = np.sign(u_mon.where(u_mon.time.dt.month == 11, drop=True))  # type: ignore
    signs = (
        signs.assign_coords(time=signs.time.dt.year).rename(time="year")
        # .sel(year=PROP_YEARS)
    )
    return signs


def nov_comp(
    arr: xr.DataArray,
    keep_enso: bool = False,
    filter: Optional[float] = 1 / 28,
    is_u: bool = False,
) -> xr.DataArray:

    anoms = comp_anoms(arr, keep_enso=keep_enso)

    if filter:
        anom_lp = lanczos_low_pass(anoms, filter, int(1 / filter) * 30 + 1)
    else:
        anom_lp = anoms
    anom_lp = anom_lp.sel(time=slice("1980-09-01", "2023-07-01"))

    dates = [str(t.astype("<M8[h]"))[5:] for t in anom_lp["time"].values]
    years = anom_lp["time.year"].where(
        anom_lp["time.month"] > 8, anom_lp["time.year"] - 1
    )
    split_time = pd.MultiIndex.from_arrays(
        [dates, years.values], names=["date", "year"]
    )
    anom_split = (
        anom_lp.assign_coords(time=split_time)
        .unstack()
        .drop_sel(date=[f"02-29T{h:02d}" for h in range(0, 23, 6)], errors="ignore")
    )

    signs = get_signs(u_anoms=(anom_lp if is_u else None))
    anom_comp = (anom_split * signs).mean("year")
    anom_comp.name = arr.name
    anom_comp.attrs["units"] = arr.attrs.get("units", "")
    return anom_comp


def shift_dates(arr, date0="10-01", freq="6h") -> xr.DataArray:
    return arr.roll(
        date=-np.nonzero(arr.date.values == f"{date0}T00")[0][0], roll_coords=True
    ).assign_coords(
        date=xr.date_range(f"1981-{date0}", periods=arr.date.size, freq=freq)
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


filt_days = 90
var = "sst"

ncs = {
    "PRECTOT": ROOT / "daily/MERRA2_100.tavgD_2d_flx_Nx.PRECTOT.198001_202312.nc",
    "TLML": ROOT / "daily/MERRA2_100.tavg1_2d_flx_Nx.TLML.19800101_20231231.nc",
    "SLP": ROOT / "daily/MERRA2.instD_3d_ana_Np.SLP.198001_202312.nc",
    "sst": ROOT / "daily/630138.sst.oisst-avhrr-v02r01.19820101_20231231.nc",
}

u = xr.open_dataset(UNC)["U"]
u_comp = shift_dates(nov_comp(u, filter=1 / 4 / filt_days, is_u=True)).sel(
    lat=slice(10, 80)
)
u_cos_lat = np.cos(u_comp.lat * np.pi / 180)
cmap = plt.cm.RdBu_r

if var != "U":
    arr2d = remap_lon(xr.open_dataset(ncs[var])[var].squeeze()).sel(lon=slice(-100, 30))
    if var == "sst":
        pmask = (arr2d.lon < -85) & (arr2d.lat < 17)
        mmask = (arr2d.lon > -5) & (np.abs(arr2d.lat - 38) < 8)
        glmask = (arr2d.lon < -75) & (np.abs(arr2d.lat - 45) < 5)
        arr2d = arr2d.where(~(pmask | mmask | glmask))
    arr = area_ave(arr2d, "lon", keep_attrs=True)
    if var == "PRECTOT":
        arr = arr * 1000 / RHO_WATER * 3600 * 24
        arr.attrs["units"] = "mm/day"
        cos_lat = xr.ones_like(arr.lat)
        cmap = plt.cm.BrBG
    elif var == "TLML":
        arr = arr.assign_coords(time=arr.time.values.astype("<M8[D]").astype("<M8[ns]"))
        cos_lat = np.cos(arr.lat * np.pi / 180)
    elif var == "SLP":
        arr = arr / 100
        arr.attrs["units"] = "hPa"
        cos_lat = np.cos(arr.lat * np.pi / 180)
    elif var == "sst":
        arr = arr.assign_coords(time=arr.time.values.astype("<M8[D]").astype("<M8[ns]"))
        arr.attrs["units"] = "K"
        cos_lat = xr.ones_like(arr.lat)

    comp = shift_dates(nov_comp(arr, filter=1 / filt_days), freq="d").sel(
        lat=slice(10, 80)
    )
else:
    comp = u_comp
    cos_lat = u_cos_lat

(comp * cos_lat).plot(
    x="date",
    figsize=(6.5, 4),
    cmap=cmap,
    cbar_kwargs={"location": "bottom", "aspect": 30, "label": comp.attrs["units"]},
    robust=True,
)
if var != "U":
    u_smooth = smooth_n_point(u_comp * u_cos_lat, n=9, passes=3)
    (u_smooth).plot.contour(
        x="date", ax=plt.gca(), levels=np.arange(-1, 1.1, 0.5), colors="k"
    )
    (u_smooth).plot.contour(
        x="date", ax=plt.gca(), levels=[-100, 0, 100], colors="k", linewidths=2.5
    )

plt.gca().xaxis.set_major_formatter(
    lambda x, _pos: f"{pd.Timestamp(x.astype('<M8[D]')):%b %d}"
)
plt.xlim(np.datetime64("1981-10-01"), np.datetime64("1982-05-01"))
plt.gca().yaxis.set_major_formatter(lambda x, _pos: f"{x:.0f}\u00b0N")
plt.xlabel("")
plt.ylabel("")

plt.show()
