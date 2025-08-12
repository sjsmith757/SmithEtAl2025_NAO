from typing import Optional, Union
import xarray as xr
import sys
import os
from pathlib import Path
from tqdm import tqdm
from multiprocessing import Pool
import logging

sys.path.extend(
    [os.environ["tools"], os.environ["fawa"], os.environ["tools"] + "/MERRA"]
)

from xr_tools import area_ave, vint
from get_merra2_data import fetch_merra_data, parse_atts, get_oname
from calc_epflx import calc_EMFC, match_grid

DEBUG = False

ROOT = Path(os.environ["merra2"]) / "6hrly"
TMPDIR = ROOT / "UV"
PHISNC = ROOT.parent / "MERRA2_101.const_2d_asm_Nx.PHIS.nc"


def get_ofile(url: str, var: str) -> Path:
    of = (
        ROOT
        / var
        / get_oname(parse_atts(url)["LABEL"], TMPDIR).replace(TMPDIR.name, var)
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


def download_and_process_file(
    url: str, raise_download_errors: bool = False, remove_tmp: bool = True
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
            emfc = calc_EMFC(ds["U"], ds["V"]).sel(lon=ewbounds)
    else:
        emfc = xr.DataArray()

    if not ufile.exists():
        logging.info(f"not found: {ufile.absolute()}")
        with xr.open_dataset(uvfile).sel(lat=nsbounds) as ds:
            uds = na_mean(ds["U"])
            uds.attrs = ncattrs
            uds.to_netcdf(ufile)

    if not uvint_file.exists():
        logging.info(f"not found: {uvint_file.absolute()}")
        with xr.open_dataset(uvfile).sel(lat=nsbounds) as ds:
            uvintds = na_vint(ds["U"], ds["PS"])
            uvintds.attrs = ncattrs
            uvintds.to_netcdf(uvint_file)

    if not momfile.exists():
        logging.info(f"not found: {momfile.absolute()}")
        momds = na_mean(emfc)
        momds.attrs = ncattrs
        momds.to_netcdf(momfile)

    if not momvint_file.exists():
        logging.info(f"not found: {momvint_file.absolute()}")
        with xr.open_dataset(uvfile).sel(lat=nsbounds) as ds:
            momvintds = na_vint(emfc, match_grid(ds["PS"], ["lat", "lon"]))
            momvintds.attrs = ncattrs
            momvintds.to_netcdf(momvint_file)

    if not momvintup_file.exists():
        logging.info(f"not found: {momvintup_file.absolute()}")
        momvintupds = na_vint(emfc)
        momvintupds.attrs = ncattrs
        momvintupds.to_netcdf(momvintup_file)

    if remove_tmp:
        uvfile.unlink()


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
