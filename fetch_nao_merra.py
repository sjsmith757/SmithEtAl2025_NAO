#!/usr/bin/env python
# coding: utf-8
from typing import Optional
import xarray as xr
import numpy as np
from pathlib import Path
from tqdm import tqdm
from multiprocessing import Pool
import logging

from utils.xr_tools import area_ave, vint
from utils.get_merra2_data import fetch_merra_data, parse_atts, get_oname
from utils.calc_emfc import calc_EMFC, match_grid

DEBUG = True

CODEDIR = Path(__file__).parent
ROOT = CODEDIR.parent / "data/6hrly"
TMPDIR = ROOT / "UV"
EWBOUNDS = slice(-100, 30)


def get_ofile(url: str, var: str) -> Path:
    of = (ROOT / var) / get_oname(parse_atts(url)["LABEL"], TMPDIR).replace(
        TMPDIR.name, var
    )
    if var != TMPDIR.name:
        of = Path(str(of).replace("MERRA2_401.", "MERRA2_400."))
    return of


def is_url_done(url: str) -> bool:
    u_exists = get_ofile(url, "U_NABAR").exists()
    momflx_exists = get_ofile(url, "MOM_FLX_NABAR").exists()
    uvint_exists = get_ofile(url, "U_NABAR_VINT").exists()
    momflx_vint_exists = get_ofile(url, "MOM_FLX_NABAR_VINT").exists()
    momflx_vintup_exists = get_ofile(url, "MOM_FLX_NABAR_VINT_UP").exists()
    return (
        u_exists
        & momflx_exists
        & uvint_exists
        & momflx_vint_exists
        & momflx_vintup_exists
    )


def remap_lon(arr: xr.DataArray):
    if (arr.lon > 0).all():
        nshift: int = np.abs(arr["lon"] - 180).argmin().values.item() * (
            -1 if arr.lon[0] < 180 else 1
        )
        return arr.assign_coords(lon=arr.lon.where(arr.lon < 180, arr.lon - 360)).roll(
            lon=nshift, roll_coords=True
        )
    else:
        return arr


def fmt_bnds(bnds: slice):
    def dirstr(bnd: float | int) -> str:
        return "E" if (bnd > 0 and bnd < 180) else "W"

    return (
        f"{abs(bnds.start)}\u00b0{dirstr(bnds.start)}"
        f"-{abs(bnds.stop)}\u00b0{dirstr(bnds.stop)}"
    )


def na_mean(da: xr.DataArray, adjust_lon: bool = False) -> xr.Dataset:
    if adjust_lon:
        da = remap_lon(da)
    meanda = area_ave(da.sel(lon=EWBOUNDS), "lon", keep_attrs=True)
    dname = da.attrs.get("long_name", da.name)
    meanda.attrs["long_name"] = f"{fmt_bnds(EWBOUNDS)} averaged {dname}"
    return meanda.to_dataset()


def download_and_process_file(
    url: str, raise_download_errors: bool = False, remove_tmp: bool = False
):
    def na_vint(da: xr.DataArray, ps: Optional[xr.DataArray] = None) -> xr.Dataset:
        if ps is not None:
            subda = da.sel(lev=slice(950, 100))
            vintda = vint(subda, ps / 100)
        else:
            subda = da.sel(lev=slice(500, 100))
            vintda = vint(subda)
        levstr = f"{subda.lev[0].values:.0f}-{subda.lev[-1].values:.0f}hPa"
        vintda.name = da.name
        vintda.attrs = da.attrs
        vintds = na_mean(vintda)
        dname = vintds[da.name].attrs["long_name"]
        vintds[da.name].attrs["long_name"] = levstr + f", {dname}"
        return vintds

    nsbounds = slice(5, 90)
    uvfile = get_ofile(url, TMPDIR.name)
    if not uvfile.exists():
        logging.info(f"downloading {uvfile.name}")
        fetch_merra_data(url, raise_download_errors, TMPDIR)

    ufile = get_ofile(url, "U_NABAR")
    uvint_file = get_ofile(url, "U_NABAR_VINT")
    momfile = get_ofile(url, "MOM_FLX_NABAR")
    momvint_file = get_ofile(url, "MOM_FLX_NABAR_VINT")
    momvintup_file = get_ofile(url, "MOM_FLX_NABAR_VINT_UP")
    try:
        with xr.open_dataset(uvfile).sel(lat=nsbounds) as ds:
            ncattrs = ds.attrs
    except OSError:
        return
    if not all([f.exists() for f in [momfile, momvint_file, momvintup_file]]):
        with xr.open_dataset(uvfile).sel(lat=nsbounds) as ds:
            emfc = calc_EMFC(ds["U"], ds["V"]).sel(lon=EWBOUNDS)
    else:
        emfc = xr.DataArray()

    if not ufile.exists():
        ufile.parent.mkdir(exist_ok=True)
        logging.info(f"not found: {ufile.absolute()}")
        with xr.open_dataset(uvfile).sel(lat=nsbounds) as ds:
            uds = na_mean(ds["U"])
            uds.attrs = ncattrs
            uds.to_netcdf(ufile)

    if not uvint_file.exists():
        uvint_file.parent.mkdir(exist_ok=True)
        logging.info(f"not found: {uvint_file.absolute()}")
        with xr.open_dataset(uvfile).sel(lat=nsbounds) as ds:
            uvintds = na_vint(ds["U"], ds["PS"])
            uvintds.attrs = ncattrs
            uvintds.to_netcdf(uvint_file)

    if not momfile.exists():
        momfile.parent.mkdir(exist_ok=True)
        logging.info(f"not found: {momfile.absolute()}")
        momds = na_mean(emfc)
        momds.attrs = ncattrs
        momds.to_netcdf(momfile)

    if not momvint_file.exists():
        momvint_file.parent.mkdir(exist_ok=True)
        logging.info(f"not found: {momvint_file.absolute()}")
        with xr.open_dataset(uvfile).sel(lat=nsbounds) as ds:
            momvintds = na_vint(emfc, match_grid(ds["PS"], ["lat", "lon"]))
            momvintds.attrs = ncattrs
            momvintds.to_netcdf(momvint_file)

    if not momvintup_file.exists():
        momvintup_file.parent.mkdir(exist_ok=True)
        logging.info(f"not found: {momvintup_file.absolute()}")
        momvintupds = na_vint(emfc)
        momvintupds.attrs = ncattrs
        momvintupds.to_netcdf(momvintup_file)

    if remove_tmp:
        uvfile.unlink()


def test_zonal_mean_daily():
    droot = ROOT.parent / "daily"
    files_by_var = {
        "sst": "630138.sst.oisst-avhrr-v02r01.19820101_19820331.nc",
        "PRECTOT": "MERRA2_100.tavgD_2d_flx_Nx.PRECTOT.198001_198003.nc",
        "TLML": "MERRA2_100.tavg1_2d_flx_Nx.TLML.19800101_19800331.nc",
        "SLP": "MERRA2.instD_3d_ana_Np.SLP.198001_198003.nc",
    }
    for var, file in files_by_var.items():
        ov = var.upper() + "_NABAR"
        od = droot / ov
        od.mkdir(exist_ok=True)
        of = od / file.replace("." + var, "." + (ov.lower() if var == "sst" else ov))
        # if not of.exists():
        inf = (droot / var.upper()) / file
        timecoder = xr.coders.CFDatetimeCoder(True)
        if inf.exists():
            with xr.open_dataset(inf, decode_times=timecoder) as ds:
                ods = na_mean(ds[var], adjust_lon=var == "sst")
                ods.attrs = ds.attrs
            ods.to_netcdf(of)
        else:
            # no OISST before 1982
            if not ((int(file.split(".")[-2][:4]) < 1982) and (var == "sst")):
                logging.warning(f"{inf.name} not found")


def lat_formatter(x: float, _pos):
    return f"{int(x)}\u00b0N"


def plot_var(f: Path):
    import matplotlib.pyplot as plt
    from utils.constants import RHO_WATER

    od = CODEDIR.parent / "results/test_figs"
    od.mkdir(exist_ok=True)

    if not (od / (f.stem + ".png")).exists():
        with xr.open_dataarray(f) as da:
            meanda = (
                da.sel(lat=slice(5, 85))
                .mean("time", keep_attrs=True)
                .squeeze(drop=True)
            )
            var = da.name

        # nice units
        if "EMFC" in var:
            meanda *= 24 * 3600
            meanda.attrs["units"] = "m/s/day"
        elif "SLP" in var:
            meanda /= 100
            meanda.attrs["units"] = "hPa"
        elif "PREC" in var:
            meanda *= 1000 * 24 * 3600 / RHO_WATER
            meanda.attrs["units"] = "mm/day"
        elif "TLML" in var:
            meanda -= 273.15
            meanda.attrs["units"] = "\u00b0C"
        plot2d = "lev" in meanda.dims
        plt.matplotlib.use("Agg")
        plt.figure()
        meanda.plot(x="lat", yincrease=not plot2d)
        plt.gca().xaxis.set_major_formatter(lat_formatter)
        plt.xlabel("")
        if plot2d:
            plt.ylabel("hPa")
            plt.yscale("log")
            yticks = [
                meanda["lev"].max().item(),
                *(850, 700, 500, 300, 200, 100),
                meanda["lev"].min().item(),
            ]
            plt.yticks(yticks, [f"{int(t)}" for t in yticks])
            plt.yticks([], minor=True)
        else:
            if "long_name" not in da.attrs:
                plt.xlabel(f"{var} [{da.attrs['units']}]")
            plt.xlim(5, 85)
            ymin, ymax = plt.ylim()
            if not ((ymin > 0) or (ymax < 0)):
                plt.axhline(0, c="k", lw=0.75)
        plt.tight_layout()
        plt.savefig(od / (f.stem + ".png"))


if __name__ == "__main__":
    urlfile = Path(ROOT / "uv_urls.txt")
    urlfile.stat()

    # open URL list
    with open(urlfile, "r") as f:
        urls = f.read().splitlines()

    do_urls = [url for url in urls if not is_url_done(url)]

    if DEBUG:
        logging.basicConfig(level=logging.INFO)
        logging.info(f"{len(do_urls)} urls remaining")
        for url in do_urls[:1]:
            download_and_process_file(url, raise_download_errors=True, remove_tmp=False)
        test_zonal_mean_daily()
        dirs = sorted(ROOT.glob("*_NABAR*/")) + sorted(
            ROOT.parent.glob("daily/*_NABAR*/")
        )
        for d in dirs:
            if d.is_dir():
                plot_var(next(d.absolute().glob("*.nc")))
    else:
        logging.basicConfig(level=logging.WARNING)
        with Pool(20) as p:
            list(
                tqdm(
                    p.imap_unordered(download_and_process_file, do_urls, 5),
                    total=len(do_urls),
                )
            )
