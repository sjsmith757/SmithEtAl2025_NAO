#!/usr/bin/env python
# coding: utf-8
from typing import Optional
import numpy as np
import xarray as xr
import logging
from pathlib import Path
from dask.diagnostics import ProgressBar
from threadpoolctl import threadpool_limits
from calc_EOF import expand_subset
from utils.xr_tools import update_hist, OpenParams
from utils.calc_emfc import match_grid

# globals
MODE = "UNAO_1D"

CODEDIR = Path(__file__).parent
ROOT = CODEDIR.parent / "data/6hrly"
CFTIME_CODER = xr.coders.CFDatetimeCoder(True)
MNC = next(ROOT.glob(f"EOFs/*{MODE}.ann_DJF_MAM_JJA_SON_ONDJFM.19800101_20231231.nc"))
with xr.open_dataset(MNC, decode_times=CFTIME_CODER) as ds:
    EOF: xr.DataArray = ds["EOF"]

SUBSET = {
    c: slice(EOF[c].min().values.item(), EOF[c].max().values.item())
    for c in EOF.dims
    if c not in ["season", "pcrank"]
}


def projX(X: np.ndarray, e: np.ndarray, W: Optional[np.ndarray] = None) -> np.ndarray:
    """
    project an array onto a basis, potentially with weighting

    Parameters
    ----------
    X : np.ndarray (dim1, projdim)
        2D array to project
    e : np.ndarray (projdim,)
        1D basis to project onto
    W : np.ndarray, optional (projdim, projdim)
        weighting matrix, by default None (no weighting). If a 1D array, interpreted as
        a diagonal weighting matrix with diagonal elements given by W

    Returns
    -------
    np.ndarray (dim1,)
        projected array
    """
    assert e.ndim == 1, "basis should be vector"
    # assert X.ndim < 3, 'X should be vector/matrix'
    assert X.shape[-1] == e.size, "dimension of X should match that of basis"
    with threadpool_limits(limits=1, user_api="blas"):
        if W is None:
            W = np.eye(e.size)
        else:
            if W.ndim > 1:
                assert W.shape == [
                    e.size,
                    e.size,
                ], "Weight matrix must be aligned with basis vector"
            else:
                assert (
                    W.size == e.size
                ), "Weight matrix must be aligned with basis vector"
                W = np.diag(W)

        norm = np.sqrt(np.inner(e, W @ e))
        projX = (X @ W @ e) / norm
    return projX


def proj_EOF(dset: xr.Dataset, EOF: xr.DataArray, interpolate=False) -> xr.Dataset:
    """
    project a dataset onto an EOF spatial basis to get timeseries

    Parameters
    ----------
    dset : xr.Dataset
        dataset to project
    EOF : xr.DataArray
        EOF to project

    Returns
    -------
    xr.Dataset
        projected dataset
    """

    with ProgressBar():
        dset.load()

    if interpolate:
        match_arr = match_grid(
            dset.to_array(),
            dims=[d for d in dset.dims if (d != "time") and (dset[d].size > 3)],
        )
        try:
            subdset = match_arr.to_dataset(dim="variable").sel(SUBSET)
        except TypeError:
            subdset = (
                match_arr.expand_dims("variable").to_dataset("variable").sel(SUBSET)
            )
    else:
        subdset = dset.sel(SUBSET)

    if ("U_vint" in subdset.data_vars) or ("U" in subdset.data_vars):
        uvar = "U" if "U" in subdset.data_vars else "U_vint"
        dudt = subdset[uvar].differentiate("time", datetime_unit="s", edge_order=2)
        subdset[f"d{uvar.lower()}_dt"] = dudt

    subdset = subdset.fillna(0.0)

    weights: xr.DataArray = np.cos(np.pi / 180.0 * subdset["lat"])  # type: ignore
    if "lev" in subdset.coords:
        if subdset.lev.size > 2:
            if subdset["lev"][0] < 1000.0:
                newlev = 2.0 * subdset.lev.values[0] - subdset.lev.values[1]
                levs = xr.concat(
                    [
                        xr.DataArray(newlev, coords={"lev": [newlev]}, dims=["lev"]),
                        subdset["lev"],
                    ],
                    dim="lev",
                )
            else:
                levs = subdset["lev"]
            sort_levs = levs.sortby("lev", ascending=False)
            weights = np.abs(sort_levs.diff("lev", label="upper")) * weights  # type: ignore
    weights = weights.astype(dset[list(dset.data_vars)[0]].dtype)
    weights.name = "weights"
    align_weight = weights.broadcast_like(EOF.isel(season=0, pcrank=0))
    sp_coords = [d for d in subdset.coords if d != "time"]
    flat_dset = subdset.stack({"grid": sp_coords}).load()
    flat_weight = align_weight.stack(
        {"grid": [d for d in sp_coords if d != "lon"]}
    ).load()
    flat_EOF = EOF.stack({"grid": sp_coords})

    ssn_dsets: list[xr.Dataset] = []
    for ssn in EOF["season"].values:
        pc_dsets: list[xr.Dataset] = []
        for ipc in range(EOF.pcrank.size):
            sEOF = flat_EOF.sel(season=ssn, pcrank=ipc).squeeze(drop=True).load()
            proj_dset: xr.Dataset = xr.apply_ufunc(
                projX,
                flat_dset,
                sEOF,
                flat_weight,
                input_core_dims=[["grid"], ["grid"], ["grid"]],
                output_core_dims=[[]],
            )
            pc_dsets.append(proj_dset.expand_dims({"pcrank": [ipc]}))
        ssn_dsets.append(
            xr.concat(pc_dsets, dim="pcrank").expand_dims({"season": [ssn]})
        )

    # write to file
    out_dset = xr.concat(ssn_dsets, dim="season")
    for dvar in out_dset:
        if dvar in dset.data_vars:
            out_dset[dvar].attrs.update(dset[dvar].attrs)
    return out_dset


def wrap(nc: Path, interpolate: bool = False):
    var = nc.name.split(".")[3]
    odir = ROOT / f"EOFs/projs/{var}_{MODE}"
    odir.mkdir(exist_ok=True)

    # open data
    ncout = odir / nc.name.replace(f".{var}.", f".{var}_{MODE}.")
    logging.basicConfig(level=logging.INFO)
    logging.info("computing " + ncout.name)

    dset: xr.Dataset = xr.open_dataset(nc, decode_times=CFTIME_CODER)
    exp_sub = expand_subset(SUBSET, dset)
    dset = dset.drop_vars("quantization_info", errors="ignore")

    out_dset = proj_EOF(dset.isel(exp_sub), EOF, interpolate=interpolate)

    # save/tweak attributes
    ncattrs = dset.attrs
    update_hist(ncattrs, "projection computed")
    out_dset.attrs = ncattrs
    time_enc = dset["time"].encoding
    time_enc.setdefault("calendar", "gregorian")
    out_dset["time"].encoding.update(time_enc)

    out_dset.to_netcdf(ncout)

    logging.info(ncout.name + " computed!")


if __name__ == "__main__":
    from multiprocessing import Pool
    from tqdm import tqdm
    import dask
    from argparse import ArgumentParser
    from functools import partial

    parser = ArgumentParser(
        description="project the variable onto the EOF spatial pattern"
    )
    parser.add_argument("var", type=str, help="the variable to project")
    parser.add_argument(
        "-i",
        "--interpolate",
        action="store_true",
        help="interpolate the input before projecting",
    )
    parser.add_argument(
        "-N", "--ncores", help="number of processors to utilize", type=int, default=1
    )
    parser.add_argument(
        "-p",
        "--parallel",
        help="loop over files using multiprocessing",
        action="store_true",
    )
    args = parser.parse_args()

    var = args.var
    # var = "MOM_FLX_NABAR_VINT_UP"
    # var = "MOM_FLX_NABAR_VINT"
    # var = "U_NABAR_VINT"
    interpolate = args.interpolate  # EOF is on EMFC grid
    parallel = args.parallel
    ncores = args.ncores

    odir = ROOT / "EOFs/projs"
    odir.mkdir(exist_ok=True)

    # open data
    ncout = odir / (MNC.name.replace(f"{MODE}.", f"{var}_{MODE}."))

    # ncin = sorted((ROOT / f"{var}/").glob(f"M*.{var}.*.nc"))
    ncin = [ROOT / f"MERRA2_100.inst6_3d_ana_Np.{var}.19800101_20231231.nc"]

    if parallel:
        with Pool(ncores) as pool:
            list(
                tqdm(
                    pool.imap_unordered(partial(wrap, interpolate=interpolate), ncin),
                    total=len(ncin),
                    ascii=True,
                )
            )
        # for nc in ncin[:1]:
        # wrap(nc)
        ncouts = sorted(odir.glob(f"{var}_{MODE}/M*.{var}_{MODE}.*.nc"))
        ds = xr.open_mfdataset(ncouts, concat_dim="time")
        ds.to_netcdf(ncout)
    else:
        dask.config.set(num_workers=ncores)
        logging.basicConfig(level=logging.INFO)
        logging.info("computing " + ncout.name)
        kwargs: OpenParams = {
            "chunks": {},
            "join": "override",
            "concat_dim": "time",
            "decode_times": CFTIME_CODER,
            "combine": "nested",
            "parallel": True,
        }
        ds0 = xr.open_dataset(ncin[0], decode_times=CFTIME_CODER, chunks={})
        exp_sub = expand_subset(SUBSET, ds0)

        if len(ncin) > 1:
            dset = xr.open_mfdataset(ncin, **kwargs).isel(exp_sub)
        else:
            dset = ds0.isel(exp_sub)
        dset = dset.drop_vars("quantization_info", errors="ignore")
        out_dset = proj_EOF(dset, EOF, interpolate=interpolate)

        # save/tweak attributes
        ncattrs = ds0.attrs
        update_hist(ncattrs, "projection computed")
        out_dset.attrs = ncattrs
        time_enc = ds0["time"].encoding
        time_enc.setdefault("calendar", "gregorian")
        out_dset["time"].encoding.update(time_enc)

        out_dset.to_netcdf(ncout)

        logging.info(ncout.name + " computed!")
