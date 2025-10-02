from typing import Iterable, Optional, Union, overload
import xarray as xr
import sys
import os
from pathlib import Path
from tqdm import tqdm
from multiprocessing import Pool
import logging
from datetime import datetime
from dateutil.relativedelta import relativedelta

sys.path.extend(
    [os.environ["tools"], os.environ["fawa"], os.environ["tools"] + "/MERRA"]
)

from xr_tools import area_ave, vint
from get_merra2_data import fetch_merra_data, parse_atts, get_oname
from calc_epflx import calc_EMFC, match_grid

DEBUG = False

# ROOT = Path(os.environ["merra2"]) / "6hrly"
ROOT = Path(os.environ["SCRATCH"]) / "ERA5"
TMPDIR = ROOT / "UV"
# PHISNC = ROOT.parent / "MERRA2_101.const_2d_asm_Nx.PHIS.nc"
PHISNC = (
    Path(os.environ["HOME"] + "/ERA5/e5.oper.invariant/197901")
    / "e5.oper.invariant.128_129_z.ll025sc.1979010100_1979010100.nc"
)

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
        ds = ds.rename({c: c[:3] for c in map(str, ds.dims) if c != "time"})
        if ds["lat"][0] >= ds["lat"][1]:
            ds = ds.sortby("lat")
        if "lev" in ds.dims:
            if ds["lev"][0] <= ds["lev"][1]:
                ds = ds.sortby("lev", ascending=False)
        ds = remap_lon(ds).rename({"SP": "PS"})
        ds.load()
    return ds


def download_and_process_file(
    url_or_path: str | Path,
    raise_download_errors: bool = False,
    remove_tmp: bool = False,
):
    ewbounds = slice(-100, 30)
    nsbounds = slice(5, 90)

    def fmt_bnds(bnds: slice):
        def dirstr(bnd: Union[float, int]) -> str:
            return "E" if (bnd > 0 and bnd < 180) else "W"

        return (
            f"{abs(bnds.start)}\u00b0{dirstr(bnds.start)}"
            f"-{abs(bnds.stop)}\u00b0{dirstr(bnds.stop)}"
        )

    def na_mean(da: xr.DataArray) -> xr.Dataset:
        meanda = area_ave(da.sel(lon=ewbounds), "lon", keep_attrs=True)
        dname = da.attrs.get("long_name", da.name)
        meanda.attrs["long_name"] = f"{fmt_bnds(ewbounds)} averaged {dname}"
        return meanda.to_dataset()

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
        logging.info(f"not found: {ufile.absolute()}")
        uds = na_mean(ds["U"])
        uds.attrs = ncattrs
        ufile.parent.mkdir(parents=True, exist_ok=True)
        uds.to_netcdf(ufile)

    if not uvint_file.exists():
        logging.info(f"not found: {uvint_file.absolute()}")
        uvintds = na_vint(ds["U"], ds["PS"])
        uvintds.attrs = ncattrs
        uvint_file.parent.mkdir(parents=True, exist_ok=True)
        uvintds.to_netcdf(uvint_file)

    if any(not f.exists() for f in [momfile, momvint_file, momvintup_file]):
        emfc = calc_EMFC(ds["U"], ds["V"]).sel(lon=ewbounds)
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
        logging.info(f"not found: {momfile.absolute()}")
        momds = na_mean(emfc)
        momds.attrs = ncattrs
        momfile.parent.mkdir(parents=True, exist_ok=True)
        momds.to_netcdf(momfile)

    if not momvintup_file.exists():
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
        for url in do_urls[:2]:
            download_and_process_file(url, raise_download_errors=True, remove_tmp=False)
    else:
        logging.basicConfig(level=logging.WARNING)
        with Pool(20) as p:
            list(
                tqdm(
                    p.imap_unordered(download_and_process_file, do_urls, 5),
                    total=len(do_urls),
                )
            )
