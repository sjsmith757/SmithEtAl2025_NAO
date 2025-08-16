from typing import Hashable, Optional
from collections.abc import Iterable
import numpy as np
import xarray as xr
import warnings

from .xr_tools import area_ave, roll_diff, add_adj
from .constants import RAD_EARTH


xr.DataArray.diff = roll_diff  # type: ignore


def calc_EMFC(
    u: xr.DataArray,
    v: xr.DataArray,
    compute_eddies: bool = True,
    diff: bool = True,
    maxval: float = 0.01,
) -> xr.DataArray:
    if u.lat[0] > u.lat[1]:
        u = u.sortby("lat")
        v = v.sortby("lat")
    if u.lev[0] < u.lev[1]:
        u = u.sortby("lev", ascending=False)
        v = v.sortby("lev", ascending=False)
    lat = u.lat.astype(u.dtype)

    if compute_eddies:
        up = u - area_ave(u, dims="lon")
        vp = v - area_ave(v, dims="lon")
    else:
        up = u
        vp = v

    # eddy momentum flux
    upvp = up * vp
    if diff:
        cos_phi = np.cos(np.pi / 180.0 * lat)
        lat_deg_size = 2.0 * np.pi / 360.0 * RAD_EARTH
        emfc = (
            -(upvp * cos_phi * cos_phi).diff("lat")
            / (lat_deg_size * lat.diff("lat"))
            / (cos_phi * cos_phi)
        )
        latmid = mid_interp(lat, dim="lat", weight=cos_phi, coord=True)
        emfc = emfc.assign_coords(lat=latmid)
        # set to zero at poles
        emfc = emfc.where(np.abs(emfc.lat) < 89.5, 0.0)
        emfc = emfc.where(np.abs(emfc) < maxval, np.sign(emfc) * maxval)
        emfc = match_grid(emfc, ["lev", "lon"])
        emfc.name = "EMFC"
        emfc.attrs = {"long_name": "eddy momentum flux convergence", "units": "m.s-2"}
        return emfc
    else:
        upvp.name = "EMF"
        upvp.attrs = {"long_name": "eddy momentum flux", "units": "m2.s-2"}
        return upvp


def match_grid(
    flx_arr: xr.DataArray, dims: Iterable, roll_lon: bool = True
) -> xr.DataArray:
    if set(dims) - {"lat", "lev", "lon"}:
        warnings.warn(
            "unconventional dimention names will not be interpolated", stacklevel=2
        )
    flx_arr_interpd = flx_arr.copy()
    for c in flx_arr.coords:
        if c not in ["time", "variable"]:
            flx_arr_interpd[c] = flx_arr[c].astype(flx_arr.dtype)
    if "lev" in dims:
        rho_0 = flx_arr_interpd["lev"] / 1000.0
        flx_arr_mid = mid_interp(flx_arr_interpd, dim="lev", weight=rho_0)
        rho_0mid = mid_interp(rho_0, dim="lev")
        rho_0mid = rho_0mid.assign_coords({"lev": flx_arr_mid["lev"].values})
        flx_arr_interpd = mid_interp(flx_arr_mid, dim="lev", weight=rho_0mid)
    if "lat" in dims:
        cos_phi = np.cos(np.pi / 180.0 * flx_arr_interpd.lat)
        flx_arr_interpd = mid_interp(flx_arr_interpd, dim="lat", weight=cos_phi)
    if "lon" in dims:
        flx_arr_interpd = mid_interp(flx_arr_interpd, dim="lon", roll=roll_lon)

    return flx_arr_interpd


def mid_interp(
    regrid: xr.DataArray,
    dim: Optional[Hashable] = None,
    axis: Optional[int] = None,
    weight: Optional[xr.DataArray] = None,
    roll: bool = False,
    coord: bool = False,
) -> xr.DataArray:
    """
    Midpoint interpolation function allowing for a weighting function
    regrid :: array to be interpolated. Required
    axis :: axis to be interpolated along. Required
    weight :: performs a weighted average while interpolating along the
              specified axis. Default is no weighting.
              Weight should be one dimensional
    roll :: for interpolating between grid points which wrap around
            (i.e. longitude), default is not wrapped

    :: returns ::
    regrid_mid :: interpolated grid to midpoints of original array
    """

    # first create indices, using tuples to allow for any dimension of array
    if dim is not None:
        axis = regrid.dims.index(dim)
    elif axis is not None:
        dim = regrid.dims[axis]
    else:
        raise ValueError("One of either dim or axis must be provided")

    # coords shouldn't be weighted
    if weight is None or coord:
        weight = xr.ones_like(regrid[dim], dtype=regrid.dtype)
    else:
        # set code to exit if weight is not one-dimensional
        if weight.size != regrid[dim].size:
            raise ValueError(
                f"weight size {weight.size} should match "
                f"dimension size {regrid[dim].size}"
            )
        weight = weight.squeeze()

    if regrid.chunks is not None:
        orig_chunks = regrid.data.chunksize[axis]
    assert weight is not None  # for mypy
    # divide into routines based off whether we are rolling across the boundary
    # weighted interpolation is equivalent to
    # (point_1*weight_1 + point_2*weight_2)/(weight_1 + weight_2)
    # so if weight_1 = weight_2 it is equivalent to no weight
    weight_mid = add_adj(
        weight, dim, edge_mode="roll" if roll else "drop", mode="left"  # type: ignore
    )
    regrid_mid = add_adj(
        weight * regrid, dim, edge_mode="roll" if roll else "drop", mode="left"
    )
    if coord and roll:
        # weight always 1 for coords
        regrid_mid[-1] = 2 * regrid_mid[-2].values - regrid_mid[-3].values
    regrid_mid /= weight_mid
    if not coord:
        new_coords = mid_interp(regrid[dim], dim=dim, roll=roll, coord=True)
        regrid_mid = regrid_mid.assign_coords({dim: new_coords.values})

    if regrid_mid.chunks is not None:
        regrid_mid = regrid_mid.chunk({dim: orig_chunks})
    regrid_mid.name = regrid.name
    regrid_mid.attrs = regrid.attrs

    return regrid_mid
