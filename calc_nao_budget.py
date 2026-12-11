#!/usr/bin/env python
# coding: utf-8
import logging
from pathlib import Path
from typing import Optional
import numpy as np
import xarray as xr
from scipy.stats import linregress
from scipy.signal import correlate, correlation_lags
from utils.xr_tools import Bootstrapper
import sys

# from threadpoolctl import threadpool_limits


def llregress(x: np.ndarray, y: np.ndarray, win: int) -> np.ndarray:
    assert x.size == y.size, "two time series should have same length"
    win = int(win)
    mask = np.isfinite(x)
    slopes = []
    for i in range(-win, win + 1, 1):
        if i > 0:
            xsub = (x[:-i])[mask[:-i]]
            ysub = (y[i:])[mask[:-i]]
        elif i == 0:
            xsub = x[mask]
            ysub = y[mask]
        else:
            xsub = (x[-i:])[mask[-i:]]
            ysub = (y[:i])[mask[-i:]]
        # with threadpool_limits(limits=1, user_api="blas"):
        slopes.append(linregress(xsub, ysub).slope)
    return np.array(slopes)


def xllregress(
    x: xr.DataArray, y: xr.DataArray, u: Optional[xr.DataArray] = None, win: int = 1
) -> xr.DataArray:
    regy: xr.DataArray = xr.apply_ufunc(
        llregress,
        x,
        y,
        win,
        input_core_dims=[["time"], ["time"], []],
        output_core_dims=[["lag"]],
    )
    if u is not None:
        regu: xr.DataArray = xr.apply_ufunc(
            llregress,
            x,
            u,
            win,
            input_core_dims=[["time"], ["time"], []],
            output_core_dims=[["lag"]],
        )
        return regy / regu
    else:
        return regy


if __name__ == "__main__":
    mode = "UNAO_1D"
    var = "U_NABAR_VINT"
    seasons = ["ann", "ONDJFM"]  # , "MAMJJASON"]
    years = "19800101*_20231231*"
    lagwidth = 30
    regress = True

    logging.basicConfig(level=logging.INFO)

    dataset = "MERRA2" if len(sys.argv) == 1 else sys.argv[1]

    base_mode = mode.split("_")[0][-3:]
    datadir = Path(__file__).parent.parent / f"data/{dataset}"
    fd = datadir / "6hrly/EOFs/"
    odir = fd / f"projs/{base_mode}/"
    odir.mkdir(parents=True, exist_ok=True)

    ssnstr = "ann_DJF_MAM_JJA_SON_ONDJFM"
    fixcase = str.upper if dataset == "MERRA2" else str.lower
    var = fixcase(var)
    varnc = next(fd.glob(f"projs/*{var}_{mode}.{ssnstr}.{years}.nc"))
    fdset = xr.open_dataset(varnc)

    if var.upper() == "U_NABAR_VINT":
        flxdset = xr.open_dataset(
            next(
                fd.glob(
                    f"projs/*{fixcase('MOM_FLX_NABAR_VINT')}_{mode}.{ssnstr}.{years}.nc"
                )
            )
        )[["EMFC"]].rename(EMFC="FULL_EMFC")
        flxup = xr.open_dataset(
            next(
                fd.glob(
                    f"projs/*{fixcase('MOM_FLX_NABAR_VINT_UP')}_{mode}.{ssnstr}.{years}.nc"
                )
            )
        )["EMFC"]
        fdset = xr.merge([fdset, flxdset, flxup])
    else:
        if "U" not in fdset:
            udset = xr.open_dataset(
                next(fd.glob(f"projs/*{fixcase('U_VINT')}_{mode}.*{years}.nc"))
            )
            fdset = xr.merge([fdset, udset])

    pcdset = xr.open_dataset(next(fd.glob(f"*{mode}.{ssnstr}.{years}.nc"))).sel(
        time=fdset.time.values
    )

    # for XPC, YPC in [(0, 0), (1, 1)]:
    for XPC, YPC in [(0, 0), (0, 1), (1, 0), (1, 1)]:
        dset = fdset.sel(pcrank=YPC)
        pc = pcdset.PC.sel(pcrank=XPC)
        stdpc = pc / pc.std("time", skipna=True)
        XEOFsign = np.sign(
            pcdset.EOF.sel(pcrank=XPC).sel(
                lat=45.0 if XPC == 1 else 35.0, method="nearest"
            )
        )
        YEOFsign = np.sign(
            pcdset.EOF.sel(pcrank=YPC).sel(
                lat=45.0 if YPC == 1 else 35.0, method="nearest"
            )
        )

        # add missing data
        if ("du_dt" not in dset) and ("U" in dset):
            dset["du_dt"] = dset.U.differentiate(
                "time", edge_order=2, datetime_unit="s"
            )
        if ("U" in dset) and ("FULL_EMFC" in dset):
            dset["resid"] = dset.du_dt - dset.FULL_EMFC

        # rescale
        dset *= 24.0 * 3600.0
        if "U" in dset:
            dset["U"] /= 24.0 * 3600.0

        bootstrap_series = Bootstrapper(
            xllregress, nseries=1000, series_size=(80 * 365), nprocs=10
        )
        ssn_ds_list: list[xr.Dataset] = []
        for ssn in seasons:
            reg_ds = xr.Dataset()
            pc_ssn = stdpc.sel(season=ssn) * XEOFsign.sel(season=ssn).values
            ssndset = dset.sel(season=ssn) * YEOFsign.sel(season=ssn).values
            for v in dset.data_vars:
                # if v != "U":
                logging.info(f"{(XPC,YPC)}; {ssn}; {v}")
                da = ssndset[v]
                if regress:
                    reg_ds[v] = xllregress(pc_ssn, da, win=lagwidth * 4)
                else:
                    reg_ds[v] = xr.apply_ufunc(
                        correlate,
                        da,
                        pc_ssn,
                        input_core_dims=[["time"], ["time"]],
                        output_core_dims=[["lag"]],
                    )
                reg_ds[f"{v}_rng"] = bootstrap_series((pc_ssn, da), win=lagwidth * 4)
            if regress:
                reg_ds = reg_ds.assign_coords(
                    {"lag": np.arange(-lagwidth, lagwidth + 0.25, 0.25)}
                )
            else:
                reg_ds = reg_ds.assign_coords(
                    {"lag": correlation_lags(pc_ssn.size, da.size)}
                ).sel(lag=slice(-30.0, 30.0))
            reg_ds.lag.attrs["units"] = "days"
            ssn_ds_list.append(reg_ds.expand_dims(season=[ssn]))

        outds = xr.concat(ssn_ds_list, dim="season")
        outds.to_netcdf(
            odir
            / varnc.name.replace(
                f"{var}_{mode}",
                f"{var}_{mode}{'' if regress else '_corr'}_PC{XPC+1}PC{YPC+1}",
            ).replace(ssnstr, "_".join(seasons))
        )
