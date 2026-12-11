#!/usr/bin/env python
# coding: utf-8
# stdlibs
from typing import Literal, Mapping, Optional, Hashable, Any
import warnings
from pathlib import Path
from contextlib import nullcontext

# third-party
import numpy as np
from numpy.typing import ArrayLike
import xarray as xr
from scipy import signal
import cftime
from pandas import Timedelta
from dask.diagnostics import ProgressBar
import dask.array as da

# custom
from utils.dask_tools import dask_detrend, xr_using_dask, square_chunks, lin_slope
from fetch_and_calc_u_budg import fix_era_coords

CODEDIR = Path(__file__).parent
# DATADIR = Path("/home/samuelsmith/data")
DATADIR = CODEDIR.parent / "data"
MEINC = DATADIR / "meiv2.nc"


def remove_enso(arr: xr.DataArray) -> xr.DataArray:
    """
    linear ENSO removal using MEIv2

    Parameters
    ----------
    arr : xr.DataArray
        array to remove ENSO from, must have dimension "time"

    Returns
    -------
    xr.DataArray
        array with ENSO linearly removed
    """
    decode_kwargs: dict[str, Any] = {}
    if issubclass(type(arr["time"].values[0]), cftime.datetime):
        decode_kwargs["decode_times"] = xr.coders.CFDatetimeCoder(True)
    # mei is double precision, probably want precision of input
    with xr.open_dataset(MEINC, **decode_kwargs) as mds:
        mei = mds["MEI"].astype(arr.dtype)

    def regress_enso() -> xr.DataArray:
        sp_coords = [d for d in arr.dims if d != "time"]
        arr_mon = arr.resample(time="1MS").mean()
        # I think dropna requires a load, but groupby averaging did not
        # boost performance. Instead, let's not do it if we don't have to,
        # i.e., if data is continuous in time. Same for rolling mean
        if (arr.time.diff("time") > np.timedelta64(5, "D")).any():
            arr_mbi = arr_mon.dropna("time", how="all")
        else:
            # need to rechunk with dask, rolling raises an error otherwise
            if (np.array(arr_mon.chunksizes.get("time", 3)) < 2).all():
                arr_mon = arr_mon.chunk(time=2)
            arr_mbi = arr_mon.rolling(time=2, min_periods=1).mean()
        # resampling creates a lot of small chunks which need merging
        if xr_using_dask(arr_mbi):
            arr_mbi = arr_mbi.chunk({"time": -1})
        return xr.apply_ufunc(
            lin_slope,
            mei.sel(time=arr_mbi.time),
            arr_mbi.stack({"grid": sp_coords}) if sp_coords else arr_mbi,
            input_core_dims=[["time"], ["time"]],
            output_core_dims=[[]],
            dask="allowed",
        ).unstack()

    return arr - (
        mei.resample(time=xr.infer_freq(arr.time[:4])).ffill().sel(time=arr.time)
        * regress_enso()
    )


def comp_anoms(
    arr: xr.DataArray,
    keep_enso: bool = False,
    grouper: str | xr.DataArray = "time.month",
    rolling_nday: Optional[int] = None,
) -> xr.DataArray:
    """
    compute detrended anomalies from the climatology, with optional linear
    ENSO removal

    Parameters
    ----------
    arr : xr.DataArray
        array to compute anomalies for
    keep_enso : bool, optional
        whether to retain the ENSO signal (not remove it), by default False
    grouper : str | xr.DataArray
        the grouper for computing the climatology, default to monthly. Any valid string
        for xr.DataArray.groupby is allowed, as is another array for grouping. If the
        special string "date" is passed, grouping will be by the calendar date in the
        year (Jan 01, March 15, etc.)
    rolling_nday : int, optional
        smooth the climatology with a smoother of this length (in days). No smoothing
        done if not provided

    Returns
    -------
    xr.DataArray
        anomalies of arr
    """

    if rolling_nday is not None:
        freqstr = xr.infer_freq(arr.time[:4])
        steps_per_nday = int(
            Timedelta(f"{rolling_nday}D")
            / Timedelta(freqstr if freqstr[0].isnumeric() else f"1{freqstr}")
        )
    else:
        steps_per_nday = 1
    if grouper == "date":
        grouper = arr["time"].dt.strftime("%m-%d")
    climatology: xr.DataArray = (
        arr.rolling(time=steps_per_nday, min_periods=1, center=True)
        .mean()
        .groupby(grouper)
        .mean("time")
    )
    anom = (arr.groupby(grouper) - climatology).fillna(0.0)
    # groupby adds new coords that we don't want
    anom = anom.squeeze().reset_coords(drop=True)
    # groupby also creates a lot of small chunks
    if xr_using_dask(anom):
        detrend_func = dask_detrend
        anom = anom.chunk({"time": -1})
    else:
        detrend_func = signal.detrend
    anom_detrend: xr.DataArray = xr.apply_ufunc(
        detrend_func, anom.transpose(..., "time"), dask="allowed"
    ).transpose(*anom.dims)
    if not keep_enso:  # default False
        anom_detrend = remove_enso(anom_detrend)
    return anom_detrend


def calc_EOF(
    X: xr.DataArray,
    n: Optional[int] = None,
    *,
    return_decomp: bool = False,
    remove_ENSO: bool = False,
    anomalousX: bool = False,
) -> tuple[xr.DataArray, xr.DataArray, xr.DataArray]:
    """
    compute the EOFs for a given DataArray. does detrending and deseasonalizing, as well
    as mass/area weighting

    Parameters
    ----------
    X : xr.DataArray
        field for computing EOFs
    n : int, optional
        number of principal components/EOFs to keep, by default None
    return_decomp : bool, optional
        whether to return the raw SVD or the weighted EOF/timeseries such that the
        anomalies of X can be reconstructed as the product of the EOFs and timeseries,
        by default False

    Returns
    -------
    PCs : xr.DataArray
        the principal component timeseries
    EOFs : xr.DataArray
        the EOF spatial bases, weighted by singular values if return_decomp is False
    vrnce : xr.DataArray
        variance explained by each EOF, or singular values if return_decomp is True
    """

    # wrapper to simplify apply_ufunc call
    def svd_wrap(
        arr: ArrayLike, return_decomp: bool = return_decomp, **kwargs
    ) -> tuple[ArrayLike, ArrayLike, ArrayLike]:
        if "n" in kwargs:
            n = kwargs.pop("n")
        else:
            n = None
        if "full_matrices" in kwargs:
            kwargs.pop("full_matrices")
        # don't reshape array if using svd (only supports 1D chunking)
        if isinstance(arr, da.Array):
            U, s, VH = da.linalg.svd_compressed(
                square_chunks(arr), max(n, 40), n_power_iter=2, n_oversamples=20
            )
        else:
            U, s, VH = np.linalg.svd(arr, full_matrices=False, **kwargs)
        if return_decomp:
            return (
                U[:, slice(None, n)],
                VH[slice(None, n), :],
                s[slice(None, n)],
            )
        else:
            vrnce = s * s / (s * s).sum()
            return (
                U[:, slice(None, n)],
                (np.diag(s) @ VH)[slice(None, n), :],
                vrnce[slice(None, n)],
            )

    # calc anomaly and detrend if not done
    if anomalousX:
        X_detrend = X
    else:
        X_detrend = comp_anoms(
            X, keep_enso=not remove_ENSO, grouper="date", rolling_nday=7
        )
    # weight and compute EOFs
    weights = np.cos(np.pi / 180.0 * X["lat"]).astype(X.dtype)
    if "lev" in X_detrend.coords:
        if X["lev"].size > 1:
            Xlevs = X["lev"].sortby("lev", ascending=False)
            weights = weights * np.abs(
                (Xlevs.diff("lev") + Xlevs.diff("lev", label="lower")) / 2
            ).astype(X.dtype)
    Xweight = X_detrend * np.sqrt(weights)
    X_flat = Xweight.stack({"grid": [d for d in X_detrend.dims if d != "time"]})
    svd_out: tuple[xr.DataArray, xr.DataArray, xr.DataArray] = xr.apply_ufunc(
        svd_wrap,
        X_flat,
        input_core_dims=[["time", "grid"]],
        output_core_dims=[["time", "pcrank"], ["pcrank", "grid"], ["pcrank"]],
        exclude_dims=set(["time", "grid"]),
        kwargs={"n": n},
        dask="allowed",
    )
    PCs, EOF_flat, vrnce = svd_out

    PCs["time"] = X_flat["time"]
    # we actually don't want the behavior that is going to stop in the future
    with warnings.catch_warnings():
        warnings.filterwarnings("ignore", category=FutureWarning)
        EOF_flat = EOF_flat.assign_coords(grid=X_flat.get_index("grid"))
    EOFs = EOF_flat.unstack() / np.sqrt(weights)

    pcrank = xr.DataArray(
        np.arange(PCs.pcrank.size),
        dims=["pcrank"],
        coords={"pcrank": np.arange(PCs.pcrank.size)},
        name="pcrank",
    )
    pcrank.attrs = {"long_name": "sorted number of PCs", "units": ""}
    PCs.name = "PC"
    PCs.attrs = {"long_name": "principal component timeseries", "units": "std devs"}
    PCs = PCs.assign_coords({"pcrank": pcrank})
    EOFs.name = "EOF"
    EOFs.attrs = {"long_name": "empirical orthogonal function spatial basis"}
    EOFs = EOFs.assign_coords({"pcrank": pcrank})
    vrnce.name = "vrnce"
    vrnce.attrs = {"long_name": "variance explained by EOF", "units": ""}
    vrnce = vrnce.assign_coords({"pcrank": pcrank})

    return PCs, EOFs, vrnce


# since we need to interpolate to EMFC grid before subsetting data,
# we need to include some points on the boundaries of our selection
# so that data at the edges isn't lost. This way we don't have to interpolate
# all of the data but we get the proper domain
def expand_subset(
    sub: Mapping[Hashable, slice | int], arr: xr.DataArray | xr.Dataset
) -> dict[Hashable, slice]:
    exp_sub: dict[Hashable, slice] = {}
    bnds: tuple[int, int]
    for c in sub:
        indx = sub[c]
        if isinstance(indx, slice):
            sstart = indx.start if indx.start is not None else int(arr[c][0].values)
            sstop = indx.stop if indx.stop is not None else int(arr[c][-1].values)
            bnds = (sstart, sstop)
        else:
            bnds = (indx, indx)
        ibnds: np.ndarray = arr.get_index(c).get_indexer(bnds, method="nearest")
        lshift = -2 if ibnds[0] > 1 else -ibnds[0]
        rshift = 3 if ibnds[-1] < arr[c].size - 2 else arr[c].size - ibnds[-1]
        ibnds += np.array([lshift, rshift])
        exp_sub[c] = slice(*ibnds.tolist())
    return exp_sub


def get_mode_anomalies(
    dataset: Literal["ERA5", "MERRA2"],
    do_slp: bool,
    do_2d: bool,
    overwrite: bool = False,
) -> tuple[xr.DataArray, Path]:
    """
    load/create the anomalies for computing the given mode from the specified dataset

    Parameters
    ----------
    dataset : {"ERA5", "MERRA2"}
        the dataset to use for computing/loading anomalies
    do_slp : bool
        whether to compute anomalies based on SLP (True) or zonal wind (false)
    do_2d : bool
        if True, do a 2D EOF in latitude pressure space (UNAO) or lat-lon space (NAO)
    overwrite : bool
        if True, compute the anomalies regardless of whether a file exists already

    Returns
    -------
    xr.DataArray
        the anomalies
    Path
        the file created/loaded from
    """

    data_files = {
        "ERA5": {
            "ufile": (
                "e5.oper.an.pl.128_u_nabar_vint.ll025uv.1980010100_2023123118.nc"
            ),
            "2d_ufile": "e5.oper.an.pl.128_u_nabar.ll025uv.1980010100_2023123118.nc",
            "slpfile": (
                "e5.oper.an.sfc.128_151_msl_nabar.ll025sc.1979010100_2023123100.nc"
            ),
            "2d_slpfile": (
                "e5.oper.an.sfc.128_151_msl.ll025sc.1979010100_2023123100.nc"
            ),
        },
        "MERRA2": {
            "ufile": "MERRA2_100.inst6_3d_ana_Np.U_NABAR_VINT.19800101_20231231.nc",
            "2d_ufile": "MERRA2_100.inst6_3d_ana_Np.U_NABAR.19800101_20231231.nc",
            "slpfile": "MERRA2.instD_3d_ana_Np.SLP_NABAR.198001_202312.nc",
            "2d_slpfile": "MERRA2.instD_3d_ana_Np.SLP.198001_202312.nc",
        },
    }

    root = DATADIR / dataset / ("daily" if do_slp else "6hrly")
    files_by_var = data_files[dataset]

    open_kwargs = {}
    sub = {"lat": slice(15.0, 75.0)}
    var = "SLP" if do_slp else "U"
    if do_2d:
        if do_slp:
            file = files_by_var["2d_slpfile"]
            sub["lon"] = slice(-100.0, 30.0)
            if dataset == "ERA5":
                open_kwargs["chunks"] = {"time": -1}
        else:
            file = files_by_var["2d_ufile"]
            sub["lev"] = slice(950, 70)
    else:
        file = files_by_var["slpfile" if do_slp else "ufile"]

    fparts = file.split(".")
    if dataset == "ERA5":
        fparts[-4] = fparts[-4] + "_anom"
    else:
        fparts[-3] = fparts[-3] + "_ANOM"
    anomf = root / ".".join(fparts)
    if not anomf.exists() or overwrite:
        # open and prep
        ds = xr.open_dataset(root / file, **open_kwargs)
        if dataset == "ERA5":
            ds = fix_era_coords(ds).sel(time=slice("1980-01-01", None))
            if do_slp:
                ds = ds.rename(MSL="SLP")

        # need to match with EMFC grid, but first expand selection
        # so data at boundaries isn't lost
        exp_sub = expand_subset(sub, ds)
        ann_da: xr.DataArray = ds[var].isel(exp_sub).squeeze(drop=True)
        # need to rechunk after opening, as the chunking isn't native to the underlying
        # netCDF and it also gets splintered by rolling the coordinates
        if xr_using_dask(ann_da):
            ann_da = ann_da.chunk({"lon": -1, "lat": 5, "time": -1})

        # convert units and fix times
        if do_slp:
            ann_da /= 100.0
            ann_da = ann_da.assign_coords(
                time=ann_da["time"].values.astype("<M8[D]").astype("<M8[ns]")
            ).sel(sub)
        # match_grid
        else:
            sp_coords = [d for d in ann_da.dims if d != "time" and ann_da[d].size > 3]
            ann_da = match_grid(ann_da, dims=sp_coords, roll_lon=False).sel(sub)

        anoms = comp_anoms(ann_da, keep_enso=False, grouper="date", rolling_nday=7)
        anoms.name = var
        anoms.attrs = ds[var].attrs
        time_enc = ds["time"].encoding
        time_enc.setdefault("calendar", "gregorian")
        anoms["time"].encoding.update(time_enc)
        pbar = ProgressBar if xr_using_dask(anoms) else nullcontext
        with pbar():
            anoms.to_dataset().to_netcdf(anomf)
        logging.info("anomaly file written")
        # if we temporarily make this wider, it can be reused for DMD
        anoms = anoms.sel(lat=slice(20.0, 70.0))
    else:
        # if we temporarily make this wider, it can be reused for DMD
        anoms = xr.open_dataarray(anomf, **open_kwargs).sel(lat=slice(20.0, 70.0))
        # need different chunking pattern here
        if xr_using_dask(anoms):
            anoms = anoms.chunk({"lat": 5})
    return anoms, anomf


if __name__ == "__main__":
    import logging
    import time as tm
    from utils.xr_tools import sel_season
    from utils.calc_emfc import match_grid
    from argparse import ArgumentParser

    parser = ArgumentParser(description="calculate zonal wind EOFs")
    parser.add_argument(
        "--twod",
        action="store_true",
        help="compute the 2D EOF in altitude-latitude (U) or longitude-latitude "
        "(SLP) space",
    )
    parser.add_argument(
        "--slp",
        action="store_true",
        help="compute the SLP EOF in latitude-longitude space",
    )
    parser.add_argument(
        "--era", action="store_true", help="compute for ERA5 data instead of MERRA2"
    )
    parser.add_argument(
        "--overwrite", action="store_true", help="overwrite pre-computed anomaly file"
    )
    args = parser.parse_args()

    # all determined by mode, mode must be in mode_atts
    # mode = "NAO"
    do_2d: bool = args.twod
    dataset = "ERA5" if args.era else "MERRA2"
    overwrite_anoms = args.overwrite
    do_slp = args.slp

    if do_2d:
        ssns = ["ann"]
    else:
        ssns = ["ann", "DJF", "MAM", "JJA", "SON", "ONDJFM"]

    # determines number of EOFs to keep, EOFs explaining less
    # % variance than this are discarded; no more than 100 kept
    var_thresh = 0.05

    logging.basicConfig(level=logging.INFO)
    mode = "NAO" if do_slp else "UNAO"
    logging.info(mode)

    anoms, anomf = get_mode_anomalies(dataset, do_slp, do_2d, overwrite=overwrite_anoms)

    out_list: list[xr.Dataset] = []
    for ssn in ssns:
        logging.info(ssn)

        # compute EOFs
        arr = sel_season(anoms, ssn)
        PCs, EOFs, vrnce = calc_EOF(arr, n=min(100, arr["time"].size), anomalousX=True)
        # add attrs and merge
        EOFs.attrs["units"] = "hPa" if do_slp else "m/s"
        out_list.append(xr.merge([PCs, EOFs, vrnce]).expand_dims(season=[ssn]))

    # join seasonal EOFs
    outds = xr.concat(out_list, dim="season")
    # discard minor EOFs
    if xr_using_dask(outds):
        keep_n = 10
    else:
        keep_n = (
            outds["vrnce"].where(outds.vrnce >= var_thresh, drop=True)["pcrank"].size
        )
    outds = outds.isel(pcrank=slice(None, keep_n))
    # add attrs
    tm_stmp = tm.strftime("%B %d %Y %H%MZ", tm.gmtime())
    outds.attrs.update({"history": "computed by calc_EOF on " + tm_stmp})
    time_enc = anoms["time"].encoding
    time_enc.setdefault("calendar", "gregorian")
    outds["time"].encoding.update(time_enc)

    # write to file
    odir = anomf.parent / "EOFs/"
    odir.mkdir(exist_ok=True)
    fparts = anomf.name.split(".")
    fparts[-3:-2] = [f"{mode}_{anoms.ndim - 1}D", "_".join(ssns)]
    outnc = odir / ".".join(fparts).replace("_anom", "").replace("_ANOM", "")
    pbar = ProgressBar if xr_using_dask(outds) else nullcontext
    with pbar():
        outds.to_netcdf(outnc)
