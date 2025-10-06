#!/usr/bin/env python
# coding: utf-8
from calendar import monthrange
from typing import Iterable, Optional, overload
import xarray as xr
from pathlib import Path
from tqdm import tqdm
from multiprocessing import Pool
import logging
from datetime import datetime
from dateutil.relativedelta import relativedelta
import os

from utils.xr_tools import area_ave, vint
from utils.get_merra2_data import fetch_merra_data, parse_atts, get_oname
from utils.calc_emfc import calc_EMFC, match_grid

DEBUG = True

CODEDIR = Path(__file__).parent
ROOT = Path(os.environ["SCRATCH"]) / "ERA5/6hrly"
TMPDIR = ROOT / "UV"
EWBOUNDS = slice(-100, 30)


def get_ofile(url_or_path: str | Path, var: str) -> Path:
    var = var.upper()
    if "://" in str(url_or_path):  # url
        oname = get_oname(parse_atts(str(url_or_path))["LABEL"], Path(var))
    else:  # path
        fname = str(Path(url_or_path).relative_to(ROOT / "U"))
        match var:
            case "SP":
                timestr = fname.split(".")[-2]
                start_time = datetime.strptime(timestr[:6], r"%Y%m")
                end_time = start_time + relativedelta(months=+1, hours=-6)
                outtimestr = "_".join(
                    t.strftime(r"%Y%m%d%H") for t in (start_time, end_time)
                )
                oname = fname.replace(
                    "pl.128_131_u.ll025uv", "sfc.128_134_sp.ll025sc"
                ).replace(timestr, outtimestr)
            case "V":
                oname = fname.replace("131_u", "132_v")
            case _:
                oname = fname.replace("131_u", var.lower())
    of = ROOT / var / oname
    if var != TMPDIR.name:
        of = Path(str(of).replace("MERRA2_401.", "MERRA2_400."))
    return of


def is_url_done(url_or_path: str | Path) -> bool:
    varlist = [
        "U_NABAR",
        "MOM_FLX_NABAR",
        "U_NABAR_VINT",
        "MOM_FLX_NABAR_VINT",
        "MOM_FLX_NABAR_VINT_UP",
    ]
    return all(get_ofile(url_or_path, var).exists() for var in varlist)


XObj = xr.DataArray | xr.Dataset


@overload
def remap_lon(arr: xr.DataArray) -> xr.DataArray: ...


@overload
def remap_lon(arr: xr.Dataset) -> xr.Dataset: ...


def remap_lon(arr: XObj) -> XObj:
    lon = arr["lon"]
    if (lon < 0).any():
        return arr
    else:
        return arr.assign_coords(lon=lon.where(lon < 180, lon - 360)).roll(
            lon=lon.size // 2, roll_coords=True
        )


def fix_era_coords(ds: xr.Dataset) -> xr.Dataset:
    ods = ds.rename({c: c[:3] for c in map(str, ds.dims) if c != "time"})
    if ods["lat"][0] >= ods["lat"][1]:
        ods = ods.sortby("lat")
    if "lev" in ods.dims:
        if ods["lev"][0] <= ods["lev"][1]:
            ods = ods.sortby("lev", ascending=False)
    return remap_lon(ods)


def load_uvds(
    url_or_path: str | Path, raise_download_errors: bool = False
) -> Optional[xr.Dataset]:
    if "://" in str(url_or_path):  # url
        uvfile = get_ofile(url_or_path, TMPDIR.name)
        if not uvfile.exists():
            logging.info(f"downloading {uvfile.name}")
            fetch_merra_data(str(url_or_path), raise_download_errors, TMPDIR)
        try:
            ds = xr.open_dataset(uvfile)
        except OSError:
            return None
    else:  # Path
        vfile = get_ofile(url_or_path, "V")
        spfile = get_ofile(url_or_path, "SP")
        date = Path(url_or_path).name.split(".")[-2][:8]
        ds = xr.open_mfdataset(
            [url_or_path, vfile, spfile],
            preprocess=lambda ds: ds.sel(time=f"{date[:4]}-{date[4:6]}-{date[6:]}"),
            compat="no_conflicts",
        )
        ds = fix_era_coords(ds).rename({"SP": "PS"})
        ds.load()
    return ds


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
    url_or_path: str | Path,
    raise_download_errors: bool = False,
    remove_tmp: bool = False,
):
    nsbounds = slice(5, 90)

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

    ufile = get_ofile(url_or_path, "U_NABAR")
    uvint_file = get_ofile(url_or_path, "U_NABAR_VINT")
    momfile = get_ofile(url_or_path, "MOM_FLX_NABAR")
    momvint_file = get_ofile(url_or_path, "MOM_FLX_NABAR_VINT")
    momvintup_file = get_ofile(url_or_path, "MOM_FLX_NABAR_VINT_UP")

    ds = load_uvds(url_or_path, raise_download_errors)
    if ds is None:
        return
    ds = ds.sel(lat=nsbounds)
    ncattrs = ds.attrs

    if not ufile.exists():
        ufile.parent.mkdir(exist_ok=True)
        logging.info(f"not found: {ufile.absolute()}")
        uds = na_mean(ds["U"])
        uds.attrs = ncattrs
        ufile.parent.mkdir(parents=True, exist_ok=True)
        uds.to_netcdf(ufile)

    if not uvint_file.exists():
        uvint_file.parent.mkdir(exist_ok=True)
        logging.info(f"not found: {uvint_file.absolute()}")
        uvintds = na_vint(ds["U"], ds["PS"])
        uvintds.attrs = ncattrs
        uvint_file.parent.mkdir(parents=True, exist_ok=True)
        uvintds.to_netcdf(uvint_file)

    if any(not f.exists() for f in [momfile, momvint_file, momvintup_file]):
        emfc = calc_EMFC(ds["U"], ds["V"]).sel(lon=EWBOUNDS)
    else:
        emfc = xr.DataArray()

    if not momvint_file.exists():
        logging.info(f"not found: {momvint_file.absolute()}")
        momvintds = na_vint(emfc, match_grid(ds["PS"], ["lat", "lon"]))
        momvintds.attrs = ncattrs
        momvint_file.parent.mkdir(parents=True, exist_ok=True)
        momvintds.to_netcdf(momvint_file)

    ds.close()

    if not momfile.exists():
        momfile.parent.mkdir(exist_ok=True)
        logging.info(f"not found: {momfile.absolute()}")
        momds = na_mean(emfc)
        momds.attrs = ncattrs
        momfile.parent.mkdir(parents=True, exist_ok=True)
        momds.to_netcdf(momfile)

    if not momvintup_file.exists():
        momvintup_file.parent.mkdir(exist_ok=True)
        logging.info(f"not found: {momvintup_file.absolute()}")
        momvintupds = na_vint(emfc)
        momvintupds.attrs = ncattrs
        momvintup_file.parent.mkdir(parents=True, exist_ok=True)
        momvintupds.to_netcdf(momvintup_file)

    if remove_tmp:
        if "://" in str(url_or_path):  # url
            get_ofile(url_or_path, TMPDIR.name).unlink()
        else:  # path
            Path(url_or_path).unlink()


def test_zonal_mean_daily(era5: bool = False):
    droot = ROOT.parent / "daily"
    if era5:
        yrmn = "198001"
        ld = str(monthrange(int(yrmn[:4]), int(yrmn[4:]))[1])
        files_by_var = {
            "SSTK": f"e5.oper.an.sfc.128_034_sstk.ll025sc.{yrmn}0100_{yrmn}{ld}00.nc",
            "MTPR": (
                f"e5.oper.fc.sfc.meanflux.235_055_mtpr.ll025sc.{yrmn}0100_{yrmn}{ld}00.nc"
            ),
            "2T": f"e5.oper.an.sfc.128_167_2t.ll025sc.{yrmn}0100_{yrmn}{ld}00.nc",
            "MSL": f"e5.oper.an.sfc.128_151_msl.ll025sc.{yrmn}0100_{yrmn}{ld}00.nc",
        }
        for var, file in files_by_var.items():
            files_by_var[var] = f"{yrmn}/" + file
    else:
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
        if era5:
            of.parent.mkdir(exist_ok=True)
        inf = (droot / var.upper()) / file
        timecoder = xr.coders.CFDatetimeCoder(True)
        if inf.exists():
            with xr.open_dataset(inf, decode_times=timecoder) as ds:
                if era5:
                    ds = fix_era_coords(ds)
                ods = na_mean(
                    ds["VAR_2T" if var == "2T" else var], adjust_lon=var == "sst"
                )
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
            var = str(da.name)

        # nice units
        if "EMFC" in var:
            meanda *= 24 * 3600
            meanda.attrs["units"] = "m/s/day"
        elif ("SLP" in var) or ("MSL" in var):
            meanda /= 100
            meanda.attrs["units"] = "hPa"
        elif ("PREC" in var) or ("MTPR" in var):
            meanda *= 1000 * 24 * 3600 / RHO_WATER
            meanda.attrs["units"] = "mm/day"
        elif ("TLML" in var) or ("2T" in var):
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
    files_are_local = True

    urls: Iterable[Path | str]
    if files_are_local:
        urls = sorted(
            f
            for f in (ROOT / "U").glob("*/*.nc")
            if f.name.split(".")[-2][:4] != "1979"
        )
    else:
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
        # test_zonal_mean_daily(era5=files_are_local)
        dirs = sorted(ROOT.glob("*_NABAR*/")) + sorted(
            ROOT.parent.glob("daily/*_NABAR*/")
        )
        for d in dirs:
            if d.is_dir():
                plot_var(
                    next(d.absolute().glob("*/*.nc" if files_are_local else "*.nc"))
                )
    else:
        logging.basicConfig(level=logging.WARNING)
        with Pool(20) as p:
            list(
                tqdm(
                    p.imap_unordered(download_and_process_file, do_urls, 5),
                    total=len(do_urls),
                )
            )
