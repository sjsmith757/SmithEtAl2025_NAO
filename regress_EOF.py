#!/usr/bin/env python
# coding: utf-8
from pathlib import Path
from typing import Dict, List, Hashable, Literal
from threadpoolctl import threadpool_limits
import numpy as np
import xarray as xr
from utils.xr_tools import Bootstrapper, update_hist
from calc_EOF import expand_subset, comp_anoms
from fetch_and_calc_u_budg import fix_era_coords

coordDict = Dict[Hashable, slice]

# reanalysis root
CODEDIR = Path(__file__).parent
ROOT = CODEDIR.parent / "data"

# geographic region of focus
MODE_SUBSET: Dict[str, coordDict] = {
    "UNAO": {"lat": slice(30.0, 70.0), "lon": slice(-100.0, 30.0)},
}
ERA_VARS = ["SSTK", "MSL", "2T", "MTPR"]


def regress_EOF(
    X: xr.DataArray,
    Y: xr.DataArray,
    lag: int = 0,
    remove_ENSO: bool = False,
    cross: bool = False,
) -> xr.Dataset:
    # wrapper to simplify apply_ufunc call
    def reg_wrap(X: np.ndarray, Y: np.ndarray) -> np.ndarray:
        assert X.squeeze().ndim == 1, "PC timeseries should be 1D"
        assert Y.ndim < 3, "regressor should be 1/2D"
        assert (
            X.shape[-1] == Y.shape[-1]
        ), "number of times in X should match number in Y"
        # insert ones parallel to X
        with threadpool_limits(limits=1, user_api="blas"):
            X2 = np.atleast_2d(X)
            Xaug = np.concatenate([X2, np.ones_like(X2[:1])], axis=0)
            Xinv = np.linalg.pinv(Xaug)
            # (2 x ntime)(ntime x ngrid) = (2 x ngrid)
            return (Xinv.T @ Y.T)[:-1, :].T

    # calc anomaly and detrend
    sp_coords = [d for d in Y.dims if d != "time"]
    Y_detrend = comp_anoms(
        Y, keep_enso=not remove_ENSO, grouper="date", rolling_nday=7
    ).stack(grid=sp_coords)

    # compute regression
    tslice = slice(lag if lag >= 0 else None, lag if lag < 0 else None)
    if "pcrank" in X.dims:
        X1 = X.sel(pcrank=0).expand_dims("pcrank")
        X2 = X.sel(pcrank=1).expand_dims("pcrank")
        X1_shift = X1.shift(time=lag).isel(time=tslice)
        X2_shift = X2.shift(time=lag).isel(time=tslice)
        if cross:
            X12_shift = xr.concat([X1.isel(time=tslice), X2_shift], "pcrank")
            X12_shift.name = "PC1lag2"
            X21_shift = xr.concat([X2.isel(time=tslice), X1_shift], "pcrank")
            X21_shift.name = "PC2lag1"
            X_shifters = [X1_shift, X12_shift, X21_shift, X2_shift]
        else:
            X_shifters = [X1_shift, X2_shift]
    else:
        X_shifters = [X.shift(time=lag).isel(time=tslice).expand_dims("pcrank")]

    Y_shift = (
        Y_detrend.isel(time=tslice)
        .assign_coords(time=X_shifters[0].time)
        .sel(time=X_shifters[0].dropna("time").time)
    )

    singlepc_list = []
    crosspc_list = []
    for X_shift in X_shifters:
        X_shift = X_shift.dropna("time")
        if "lag" in str(X_shift.name):
            slopes = xr.apply_ufunc(
                reg_wrap,
                X_shift.where(X_shift.notnull().all("pcrank"), drop=True),
                Y_shift.where(X_shift.notnull().all("pcrank"), drop=True),
                input_core_dims=[
                    (["pcrank"] if "pcrank" in X_shift.dims else []) + ["time"],
                    ["time"],
                ],
                output_core_dims=[["pcrank"]],
            ).unstack()
        else:
            slopes = xr.apply_ufunc(
                reg_wrap,
                X_shift,
                Y_shift,
                input_core_dims=[
                    (["pcrank"] if "pcrank" in X_shift.dims else []) + ["time"],
                    ["time"],
                ],
                output_core_dims=[["pcrank"]],
            ).unstack()
        if slopes.pcrank.size == 1:
            slopes.name = Y.name
            singlepc_list.append(slopes)
        else:
            slopes.name = str(Y.name) + str(X_shift.name)[2:]
            crosspc_list.append(slopes)
    if singlepc_list:
        singlepc = xr.concat(singlepc_list, "pcrank")
    else:
        singlepc = xr.DataArray()
    allpc = xr.merge([singlepc] + crosspc_list)

    return allpc


def load_data(
    basevar: str,
    mode: str,
    all_years: bool = False,
) -> xr.Dataset:

    if all_years:
        files_by_var = {
            "TLML": "MERRA2_100.tavg1_2d_flx_Nx.TLML.19800101_20231231.nc",
            "PRECTOT": "MERRA2_100.tavgD_2d_flx_Nx.PRECTOT.198001_202312.nc",
            "SLP": "MERRA2.instD_3d_ana_Np.SLP.198001_202312.nc",
            "SST": "630138.sst.oisst-avhrr-v02r01.19820101_20231231.nc",
            "SSTK": "e5.oper.an.sfc.128_034_sstk.ll025sc.1979010100_2023123100.nc",
            "MSL": "e5.oper.an.sfc.128_151_msl.ll025sc.1979010100_2023123100.nc",
            "2T": "e5.oper.an.sfc.128_167_2t.ll025sc.1979010100_2023123100.nc",
            "MTPR": (
                "e5.oper.fc.sfc.meanflux.235_055_mtpr.ll025sc.1979010100_2023123100.nc"
            ),
        }
    else:
        files_by_var = {
            "SLP": "MERRA2.instD_3d_ana_Np.SLP.198001_198003.nc",
            "TLML": "MERRA2_100.tavg1_2d_flx_Nx.TLML.19800101_19800331.nc",
            "PRECTOT": "MERRA2_100.tavgD_2d_flx_Nx.PRECTOT.198001_198003.nc",
            "SST": "630138.sst.oisst-avhrr-v02r01.19820101_19820331.nc",
            "SSTK": "e5.oper.an.sfc.128_034_sstk.ll025sc.1980010100_1980033100.nc",
            "MSL": "e5.oper.an.sfc.128_151_msl.ll025sc.1980010100_1980033100.nc",
            "2T": "e5.oper.an.sfc.128_167_2t.ll025sc.1980010100_1980033100.nc",
            "MTPR": (
                "e5.oper.fc.sfc.meanflux.235_055_mtpr.ll025sc.1980010100_1980033100.nc"
            ),
        }

    sub = MODE_SUBSET[mode.split("_")[0]]

    # find all needed files
    if all_years:
        fd = Path(f"~/data/{'ERA5' if basevar in ERA_VARS else 'MERRA2'}/daily")
    else:
        fd = ROOT / f"{'ERA5' if basevar in ERA_VARS else 'MERRA2'}/daily" / basevar

    # expand dims for interpolation
    ds = xr.open_dataset(fd / files_by_var[basevar])
    dsattrs = ds.attrs.copy()
    if basevar == "SST":
        new_lon = ds.lon.where(ds.lon <= 180, ds.lon - 360)
        new_lon = new_lon.assign_coords(lon=new_lon.values)
        ds = ds.assign_coords(lon=new_lon)
    else:
        ds = fix_era_coords(ds)
    exp_sub = expand_subset(sub, ds)
    ds = ds.isel(exp_sub).squeeze(drop=True)
    ds = ds.drop_vars(["quantization_info", "utc_date"], errors="ignore")

    extravar_lookup: Dict[str, List[str]] = {"PRECTOT": ["SLP", "TLML"]}
    extravars = extravar_lookup.get(basevar, [])

    dslist = [ds]
    for ev in extravars:
        ed = fd if all_years else fd.parent / ev
        with xr.open_dataset(ed / files_by_var[ev]) as eds:
            exp_sub = expand_subset(sub, eds)
            dslist.append(
                fix_era_coords(eds.isel(exp_sub))
                .squeeze(drop=True)
                .drop_vars(["quantization_info", "utc_date"], errors="ignore")
            )

    ds = xr.merge(dslist, join="override")
    newtime = ds.time.values.astype("<M8[D]").astype("<M8[ns]")
    ds = ds.assign_coords(time=newtime)

    ds.attrs = dsattrs
    ds.encoding["source"] = files_by_var[basevar]

    return ds


if __name__ == "__main__":
    # std libs
    import logging
    from utils.calc_emfc import match_grid
    from argparse import ArgumentParser

    parser = ArgumentParser(description="regress collections of variables against EOFs")
    parser.add_argument(
        "basevar",
        help="variables to regress; some basevars include extra variables",
        choices=["PRECTOT", "SST"] + ERA_VARS,
    )
    parser.add_argument(
        "-r",
        "--return-range",
        action="store_true",
        help="compute bootstrapped spread of regression coefficients",
    )
    parser.add_argument(
        "-s",
        "--subset-years",
        action="store_true",
        help="compute coefficients for just a few months for testing",
    )
    parser.add_argument(
        "--seasons",
        nargs="+",
        type=str,
        default=["ann"],
        help="which seasons to subselect before regressing",
    )
    args = parser.parse_args()

    # mode must be in mode_atts
    mode = "UNAO_1D"
    ssn_list: list[str] = args.seasons
    basevar: Literal["PRECTOT", "SST", "MTPR", "SSTK", "MSL", "2T"] = args.basevar
    compute_rng: bool = args.return_range
    subset_years = args.subset_years

    data_root = ROOT / f"{'ERA5' if basevar in ERA_VARS else 'MERRA2'}"

    # set some defaults
    basic_mode = mode.split("_")[0]
    lags = [10, 14] if basevar[:3] == "SST" else [0]
    firsttime = "19820101T00" if basevar == "SST" else "19800101T00"

    if subset_years:
        lasttime = "19820331T23" if basevar == "SST" else "19800331T23"
    else:
        lasttime = "20231231T23"
    sub = MODE_SUBSET[basic_mode]

    odir = data_root / f"daily/EOFs/regs/{basic_mode}"
    odir.mkdir(exist_ok=True)

    logging.basicConfig(level=logging.INFO)
    logging.info(f"{mode}: {basevar}")

    # open EOF
    pcnc = next(
        (data_root / "6hrly/EOFs").glob(
            f"*{mode}.ann_DJF_MAM_JJA_SON_ONDJFM.19800101*_20231231*.nc"
        )
    )
    rawPC = xr.open_dataset(pcnc).sel(time=slice(firsttime, lasttime))["PC"]
    rawPC = rawPC.drop_vars("strftime", errors="ignore")
    dPC = rawPC.coarsen(time=4, coord_func="min").mean()
    PC = dPC / dPC.std("time", skipna=True)

    ds = load_data(basevar, mode, all_years=int(lasttime[:4]) > 1983)
    source: str = ds.encoding["source"]
    ncattrs: Dict = ds.attrs

    if basevar[:3] == "SST":
        ds = ds.reindex_like(PC.time)
    else:
        # match EOF grid if MERRA2 data, though not strictly necessary
        sp_coords = [d for d in ds.dims if d != "time" and ds[d].size > 3]
        ds = match_grid(ds.to_array(), dims=sp_coords, roll_lon=False).to_dataset(
            "variable"
        )
    sub["time"] = slice(firsttime, lasttime)
    ds = ds.sel(sub)

    bootstrap_series = Bootstrapper(
        regress_EOF, nseries=1000, series_size=28 * 365, chunksize=15
    )

    out_list: list[xr.Dataset] = []
    for dv in ds.data_vars:
        logging.info(dv)
        outds_ssn_list: list[xr.Dataset] = []
        for ssn in ssn_list:
            logging.debug(4 * " " + ssn)
            outds_lag_list: list[xr.Dataset] = []
            for lag in lags:
                logging.debug(8 * " " + str(lag))
                # compute EOFs
                regds = regress_EOF(
                    *(PC.sel(pcrank=slice(1), season=ssn), ds[dv]),
                    lag=lag,
                    remove_ENSO=True,
                )
                if compute_rng:
                    regda_rng = bootstrap_series(
                        (PC.sel(pcrank=slice(1), season=ssn), ds[dv]),
                        lag=lag,
                        remove_ENSO=True,
                    )
                    regda_rng = regda_rng.rename(
                        {v: f"{v}_rng" for v in regda_rng.data_vars}
                    )
                    regds = xr.merge([regds, regda_rng])
                outds_lag_list.append(regds.expand_dims(lag=[lag]))
            outds_ssn_list.append(
                xr.concat(outds_lag_list, dim="lag").expand_dims(season=[ssn])
            )
        outds_var = xr.concat(outds_ssn_list, dim="season")
        for ov in outds_var.data_vars:
            if str(ov)[-4:] != "_rng":
                long_name = (
                    f"{basic_mode}-correlated anomlies"
                    + f' for {ds[dv].attrs.get("long_name",dv)}'
                )
                outds_var[dv].attrs = ds[dv].attrs
                outds_var[dv].attrs["long_name"] = long_name
                if compute_rng:
                    outds_var[f"{dv}_rng"].attrs[
                        "long_name"
                    ] = f"bootstrapped range of {long_name}"
        out_list.append(outds_var)
    outds = xr.merge(out_list)
    # add attrs
    update_hist(ncattrs, "regressions computed")
    outds.attrs = ncattrs

    # write to file
    outnc = odir / (
        ".".join(
            source.split(".")[:2]
            + [
                f"{mode}_{basevar}_{'_'.join(ssn_list)}",
                f"{firsttime}_{lasttime}",
                "nc",
            ]
        )
    )
    outds.to_netcdf(outnc)
