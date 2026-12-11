#!/usr/bin/env python
# coding: utf-8
from typing import Callable, Hashable, Literal, Optional, Sequence
import numpy as np
import xarray as xr
import logging
from pathlib import Path
from dask.diagnostics import ProgressBar
from threadpoolctl import threadpool_limits
from calc_EOF import expand_subset
from utils.xr_tools import update_hist, OpenParams
from utils.calc_emfc import match_grid
from functools import partial

# globals
MODE = "UNAO_1D"

CODEDIR = Path(__file__).parent
ROOT = CODEDIR.parent / "data"
CFTIME_CODER = xr.coders.CFDatetimeCoder(True)


def get_pcnc(dataset: Literal["MERRA2", "ERA5"]) -> Path:
    return next(
        (ROOT / f"{dataset}/6hrly/EOFs/").glob(
            f"*{MODE}.ann_DJF_MAM_JJA_SON_ONDJFM.19800101*_20231231*.nc"
        )
    )


def get_subset_from_EOF(EOF: xr.DataArray) -> dict[Hashable, slice]:
    return {
        c: slice(EOF[c].min().values.item(), EOF[c].max().values.item())
        for c in EOF.dims
        if c not in ["season", "pcrank"]
    }


def hilbert_inner(
    f: np.ndarray, g: np.ndarray, x: np.ndarray, axis: int = -1
) -> np.ndarray:
    return np.trapz(f * g, x, axis=axis)


def projX(
    X: np.ndarray,
    e: np.ndarray,
    W: Optional[np.ndarray] = None,
    inner_prod: Callable[[np.ndarray, np.ndarray], np.ndarray] = np.inner,
) -> np.ndarray:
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

        norm = np.sqrt(inner_prod(e, W @ e))
        projX = inner_prod(X, W @ e) / norm
    return projX


def proj_EOF(
    dset: xr.Dataset, EOF: xr.DataArray, interpolate=False, l2norm: bool = False
) -> xr.Dataset:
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

    subset = get_subset_from_EOF(EOF)
    if interpolate:
        match_arr = match_grid(
            dset.to_array(),
            dims=[d for d in dset.dims if (d != "time") and (dset[d].size > 3)],
        )
        try:
            subdset = match_arr.to_dataset(dim="variable").sel(subset)
        except TypeError:
            subdset = (
                match_arr.expand_dims("variable").to_dataset("variable").sel(subset)
            )
    else:
        subdset = dset.sel(subset)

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
    grid = np.asarray(
        xr.align(flat_dset, flat_EOF["grid"])[1].values.tolist()
    ).squeeze()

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
                kwargs={
                    "inner_prod": np.inner if l2norm else partial(hilbert_inner, x=grid)
                },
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


def wrap(
    nc_or_list: Path | Sequence[Path],
    interpolate: bool = False,
    dataset: Literal["MERRA2", "ERA5"] = "MERRA2",
) -> Path:
    is_path = isinstance(nc_or_list, Path)
    nc0 = nc_or_list if is_path else nc_or_list[0]
    var = (
        nc0.name.split(".")[-3 if dataset == "MERRA2" else -4]
        .replace("128_", "")
        .upper()
    )
    pcnc = get_pcnc(dataset)
    with xr.open_dataset(pcnc, decode_times=CFTIME_CODER) as ds:
        EOF: xr.DataArray = ds["EOF"]
    odir = pcnc.parent / f"projs/{var}_{MODE}"
    odir.mkdir(exist_ok=True)

    # open data
    ncout = odir / nc0.name.replace(f".{var}.", f".{var}_{MODE}.").replace(
        f"_{var.lower()}.", f"_{var.lower()}_{MODE}."
    )
    logging.basicConfig(level=logging.INFO)
    logging.info("computing " + ncout.name)

    ds0: xr.Dataset = xr.open_dataset(nc0, decode_times=CFTIME_CODER, chunks={})
    if is_path or (len(nc_or_list) == 1):
        dset = ds0
    else:
        kwargs: OpenParams = {
            "chunks": {},
            "join": "override",
            "concat_dim": "time",
            "decode_times": CFTIME_CODER,
            "combine": "nested",
            "parallel": True,
        }
        dset = xr.open_mfdataset(nc_or_list, **kwargs)
    dset = dset.drop_vars("quantization_info", errors="ignore")

    exp_sub = expand_subset(get_subset_from_EOF(EOF), ds0)
    out_dset = proj_EOF(dset.isel(exp_sub), EOF, interpolate=interpolate)

    # save/tweak attributes
    ncattrs = ds0.attrs
    update_hist(ncattrs, "projection computed")
    out_dset.attrs = ncattrs
    time_enc = ds0["time"].encoding
    time_enc.setdefault("calendar", "gregorian")
    out_dset["time"].encoding.update(time_enc)

    out_dset.to_netcdf(ncout)

    logging.info(ncout.name + " computed!")
    return ncout


if __name__ == "__main__":
    from multiprocessing import Pool
    from tqdm import tqdm
    import dask
    from argparse import ArgumentParser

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
    parser.add_argument(
        "--era", action="store_true", help="compute for ERA5 data instead of MERRA2"
    )
    args = parser.parse_args()

    var = args.var
    # var = "MOM_FLX_NABAR_VINT_UP"
    # var = "MOM_FLX_NABAR_VINT"
    # var = "U_NABAR_VINT"
    interpolate = args.interpolate  # EOF is on EMFC grid
    parallel = args.parallel
    ncores = args.ncores
    dataset = "ERA5" if args.era else "MERRA2"
    var = var.lower() if args.era else var.upper()

    datadir = ROOT / f"{dataset}/6hrly/"
    odir = datadir / "EOFs/projs"
    odir.mkdir(exist_ok=True)

    # open data
    ncout = odir / (get_pcnc(dataset).name.replace(f"{MODE}.", f"{var}_{MODE}."))

    # ncin = sorted((ROOT / f"{var.upper()}/").glob(f"M*.{var}.*.nc"))
    ncin = {
        "ERA5": [datadir / f"e5.oper.an.pl.128_{var}.ll025uv.1980010100_2023123118.nc"],
        "MERRA2": [datadir / f"MERRA2_100.inst6_3d_ana_Np.{var}.19800101_20231231.nc"],
    }[dataset]

    if parallel:
        with Pool(ncores) as pool:
            ncouts = list(
                tqdm(
                    pool.imap_unordered(
                        partial(wrap, interpolate=interpolate, dataset=dataset), ncin
                    ),
                    total=len(ncin),
                    ascii=True,
                )
            )
        ncouts.sort()
        ds = xr.open_mfdataset(ncouts, concat_dim="time")
        ds.to_netcdf(ncout)
    else:
        dask.config.set(num_workers=ncores)
        tmpfile = wrap(ncin, interpolate=interpolate, dataset=dataset)
        tmpfile.rename(ncout)
        try:
            tmpfile.parent.rmdir()
        except OSError:
            pass
