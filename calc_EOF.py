#!/usr/bin/env python
# coding: utf-8
from typing import Mapping, Optional, Hashable, Any, TypedDict
import warnings
import numpy as np
import xarray as xr
from scipy import signal
from pathlib import Path
import cftime

CODEDIR = Path(__file__).parent
DATADIR = CODEDIR.parent / "data"
MEINC = DATADIR / "meiv2.nc"


def comp_anoms(arr: xr.DataArray, keep_enso: bool = False) -> xr.DataArray:
    """
    compute detrended anomalies from the monthly climatology, with optional linear
    ENSO removal

    Parameters
    ----------
    arr : xr.DataArray
        array to compute anomalies for
    keep_enso : bool, optional
        whether to retain the ENSO signal (not remove it), by default False

    Returns
    -------
    xr.DataArray
        anomalies of arr
    """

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
        with xr.open_dataset(MEINC, **decode_kwargs) as mds:
            mei = mds["MEI"]

        def lin_slope(x: np.ndarray, y: np.ndarray) -> np.ndarray:
            """returns the slope of a linear regression. x is assumed 1D."""
            return (np.linalg.pinv(np.stack([x, np.ones_like(x)], axis=-1)) @ y.T)[0]

        def regress_enso() -> xr.DataArray:
            sp_coords = [d for d in arr.dims if d != "time"]
            arr_mbi = (
                arr.resample(time="MS").mean().rolling(time=2, min_periods=1).mean()
            )
            valid_times = arr_mbi.notnull().any(sp_coords)
            if not valid_times.all():
                arr_mbi = arr_mbi.where(valid_times, drop=True)
            return xr.apply_ufunc(
                lin_slope,
                mei.sel(time=arr_mbi.time),
                arr_mbi.stack({"grid": sp_coords}),
                input_core_dims=[["time"], ["time"]],
                output_core_dims=[[]],
            ).unstack()

        return arr - (
            mei.resample(time=xr.infer_freq(arr.time[:4])).ffill().sel(time=arr.time)
            * regress_enso()
        )

    arrmean: xr.DataArray = arr.groupby("time.month").mean("time")
    anom = (arr.groupby("time.month") - arrmean).fillna(0.0)
    anom_detrend: xr.DataArray = xr.apply_ufunc(
        signal.detrend, anom.transpose(..., "time")
    )
    if not keep_enso:  # default False
        anom_detrend = remove_enso(anom_detrend)
    return anom_detrend


def calc_EOF(
    X: xr.DataArray,
    n: Optional[int] = None,
    return_decomp: bool = False,
    remove_ENSO: bool = False,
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
        arr: np.ndarray, return_decomp: bool = return_decomp, **kwargs
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        if "n" in kwargs:
            n = kwargs.pop("n")
        else:
            n = None
        if "full_matrices" in kwargs:
            kwargs.pop("full_matrices")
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

    # calc anomaly and detrend
    X_detrend = comp_anoms(X, keep_enso=not remove_ENSO)

    # weight and compute EOFs
    weights = np.cos(np.pi / 180.0 * X["lat"]).astype(X.dtype)
    if "lev" in X_detrend.coords:
        if X["lev"].size > 1:
            Xlevs = X["lev"].sortby("lev", ascending=False)
            weights = weights * np.abs(Xlevs.diff("lev", label="upper")).astype(X.dtype)
    Xweight = X_detrend * np.sqrt(weights)
    X_flat = Xweight.stack({"grid": [d for d in X_detrend.dims if d != "time"]})
    svd_out: tuple[xr.DataArray, xr.DataArray, xr.DataArray] = xr.apply_ufunc(
        svd_wrap,
        X_flat,
        input_core_dims=[["time", "grid"]],
        output_core_dims=[["time", "pcrank"], ["pcrank", "grid"], ["pcrank"]],
        exclude_dims=set(["time", "grid"]),
        kwargs={"n": n},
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
    sub: Mapping[Hashable, slice | int], da: xr.DataArray | xr.Dataset
) -> dict[Hashable, slice]:
    exp_sub: dict[Hashable, slice] = {}
    bnds: tuple[int, int]
    for c in sub:
        indx = sub[c]
        if isinstance(indx, slice):
            sstart = indx.start if indx.start is not None else int(da[c][0].values)
            sstop = indx.stop if indx.stop is not None else int(da[c][-1].values)
            bnds = (sstart, sstop)
        else:
            bnds = (indx, indx)
        ibnds: np.ndarray = da.get_index(c).get_indexer(bnds, method="nearest")
        lshift = -2 if ibnds[0] > 1 else -ibnds[0]
        rshift = 3 if ibnds[-1] < da[c].size - 2 else da[c].size - ibnds[-1]
        ibnds += np.array([lshift, rshift])
        exp_sub[c] = slice(*ibnds.tolist())
    return exp_sub


if __name__ == "__main__":
    import logging
    import time as tm
    from utils.xr_tools import sel_season
    from utils.calc_emfc import match_grid
    from argparse import ArgumentParser

    # May want to add VINT NAM/SAM for validation
    # var specifies type of dataset (filename)
    # dvar specifies variable within dataset (sometimes only one)
    # units is a formatted unit string for figs
    # subset is geographic region of focus
    class ModeAttrs(TypedDict, total=False):
        dvar: Hashable
        units: str
        freq: str
        subset: Mapping[Hashable, slice | int]
        file: Optional[str | Path]

    mode_atts: dict[ModeAttrs] = {
        "UNAO": {
            "dvar": "U",
            "units": "m/s",
            "freq": "6hrly",
            "subset": {"lat": slice(20.0, 70.0)},
            "file": None,
        },
        "NAO": {
            "dvar": "SLP",
            "units": "hPa",
            "freq": "daily",
            "subset": {"lat": slice(20.0, 70.0), "lon": slice(-100.0, 30.0)},
            "file": "MERRA2.instD_3d_ana_Np.SLP.198001_202312.nc",
        },
    }

    parser = ArgumentParser(description="calculate zonal wind EOFs")
    parser.add_argument(
        "--lev",
        action="store_true",
        help="compute the 2D EOF in altitude-latitude space",
    )
    args = parser.parse_args()

    # all determined by mode, mode must be in mode_atts
    # mode = "NAO"
    mode = "UNAO"
    do_lev: bool = args.lev

    if do_lev:
        ssns = ["ann"]
        mode_atts[mode][
            "file"
        ] = "MERRA2_100.inst6_3d_ana_Np.U_NABAR.19800101_20231231.nc"
    else:
        mode_atts[mode][
            "file"
        ] = "MERRA2_100.inst6_3d_ana_Np.U_NABAR_VINT.19800101_20231231.nc"
        ssns = ["ann", "DJF", "MAM", "JJA", "SON", "ONDJFM"]

    # determines number of EOFs to keep, EOFs explaining less
    # % variance than this are discarded; no more than 100 kept
    var_thresh = 0.05

    logging.basicConfig(level=logging.INFO)
    logging.info(mode)

    root = DATADIR / mode_atts[mode]["freq"]

    # open
    file: str = mode_atts[mode]["file"]
    ds = xr.open_dataset(root / file)

    # need to match with EMFC grid, but first expand selection
    # so data at boundaries isn't lost
    sub = mode_atts[mode]["subset"]
    exp_sub = expand_subset(sub, ds)
    ann_da: xr.DataArray = ds[mode_atts[mode]["dvar"]].isel(exp_sub).squeeze(drop=True)

    # convert units and fix times
    if mode == "NAO":
        ann_da /= 100.0
        ann_da = ann_da.assign_coords(
            time=ann_da["time"].values.astype("<M8[D]").astype("<M8[ns]")
        )
    # match_grid
    elif mode == "UNAO":
        sp_coords = [d for d in ann_da.dims if d != "time" and ann_da[d].size > 3]
        ann_da = match_grid(ann_da, dims=sp_coords, roll_lon=False).sel(sub)

    out_list: list[xr.Dataset] = []
    for ssn in ssns:
        logging.info(ssn)

        # compute EOFs
        da = sel_season(ann_da, ssn)
        PCs, EOFs, vrnce = calc_EOF(da, n=min(100, da["time"].size), remove_ENSO=True)

        # add attrs and merge
        EOFs.attrs["units"] = mode_atts[mode]["units"]
        out_list.append(xr.merge([PCs, EOFs, vrnce]).expand_dims(season=[ssn]))

    # join seasonal EOFs
    outds = xr.concat(out_list, dim="season")
    # discard minor EOFs
    keep_n = outds["vrnce"].where(outds.vrnce >= var_thresh, drop=True)["pcrank"].size
    outds = outds.isel(pcrank=slice(None, keep_n))
    # add attrs
    tm_stmp = tm.strftime("%B %d %Y %H%MZ", tm.gmtime())
    outds.attrs.update({"history": "computed by calc_EOF on " + tm_stmp})
    time_enc = ds["time"].encoding
    time_enc.setdefault("calendar", "gregorian")
    outds["time"].encoding.update(time_enc)

    # write to file
    odir = root / "EOFs/"
    odir.mkdir(exist_ok=True)
    fparts = file.split(".")
    fparts[-3:-2] = [f"{mode}_{ann_da.ndim - 1}D", "_".join(ssns)]
    outnc = odir / ".".join(fparts)
    outds.to_netcdf(outnc)
