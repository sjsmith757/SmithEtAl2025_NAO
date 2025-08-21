from typing import (
    Any,
    Callable,
    Dict,
    Hashable,
    Collection,
    List,
    Union,
    overload,
    TypedDict,
    Literal,
    Optional,
    Tuple,
)
import logging
import warnings
import xarray as xr
import numpy as np
from scipy.integrate import simpson
from scipy import signal
from functools import update_wrapper
from inspect import stack
import time
from warnings import warn
import tqdm
from itertools import repeat
from multiprocessing import get_context
from functools import partial

try:
    from typing import TypeAlias
except ImportError:
    from typing_extensions import TypeAlias
Xobj: TypeAlias = Union[xr.DataArray, xr.Dataset]


class OpenParams(TypedDict, total=False):
    """
    dummy class for statically typing dictionary-style inputs to xr.open_mfdataset
    """

    chunks: Optional[dict[str, Optional[str | int]]]
    join: Literal["outer", "inner", "left", "right", "exact", "override"]
    concat_dim: str
    coords: str
    combine: Literal["by_coords", "nested"]
    data_vars: list[str] | Literal["all", "minimal", "different"]
    decode_times: bool | xr.coders.CFDatetimeCoder
    parallel: bool
    compat: Literal[
        "identical", "equals", "broadcast_equals", "no_conflicts", "override"
    ]
    preprocess: Callable


@overload
def sel_season(da: xr.DataArray, ssn: str) -> xr.DataArray: ...


@overload
def sel_season(da: xr.Dataset, ssn: str) -> xr.Dataset: ...


def sel_season(da: Xobj, ssn: str) -> Xobj:
    """
    susbsets a timeseries stored as an xarray object to a specific season specified by a
    season code utilizing the first letters of each month in the season, e.g. DJF for
    December-February or AMJJAS for April-September

    Parameters
    ----------
    da : xr.DataArray or xr.Dataset
        timeseries of data to subset along dimension assumed to be named 'time'
    ssn : str
        season code made up of the first letter of consecutive months

    Returns
    -------
    xr.DataArray or xr.Dataset
        subset timeseries with values only during the requested season
    """

    if len(ssn) < 2:
        warn("using single-month codes is ambiguous and should be avoided")
    ssn_start = (2 * "JFMAMJJASOND").find(ssn.upper())
    if ssn_start != -1:
        month_inds = [(i + ssn_start) % 12 + 1 for i in range(len(ssn))]
        return da.where(
            xr.apply_ufunc(np.in1d, da["time.month"], month_inds), drop=True
        )
    else:
        if ssn[:3].lower() != "ann":
            warn("season was not recognized, returning year-round data", stacklevel=2)
        return da


def validate_units(
    da: Xobj,
    ps: Optional[xr.DataArray] = None,
    pascals: bool = False,
    pa_thresh: float = 1200.0,
) -> Tuple[Xobj, Optional[xr.DataArray]]:
    """
    ensure a 3D DataArray/Dataset and surface pressure have the same units for vertical
    integration

    Parameters
    ----------
    da : xr.DataArray or xr.Dataset
        the array to be integrated, should have one coordinate named "lev"
    ps : xr.DataArray, optional
        the surface pressure, by default None
    pascals : bool, optional
        whether the data is expected to be in Pa (True) or hPa (False), by default False
    pa_thresh : float, optional
        the value to distinguish between hPa and Pa, by default 1200.0

    Returns
    -------
    da : xr.DataArray or xr.Dataset
        input array with modified vertical coordinate (if necessary)
    ps : xr.DataArray, optional
        input surface pressure with modified units (if present)
    """
    surface_is_bottom = ps is not None
    if surface_is_bottom:
        ps_max = ps.max()  # type: ignore
    pbot: float = da["lev"].values[-1]  # type: ignore
    if pascals:
        hpa_warning = "expected data in Pa but data appears to be hPa, changing units"
        if pbot < pa_thresh:
            warnings.warn(hpa_warning, category=RuntimeWarning, stacklevel=2)
            da = da.assign_coords(lev=da["lev"].values * 100.0)  # type: ignore
        if surface_is_bottom:
            if ps_max < pa_thresh:
                warnings.warn(hpa_warning, category=RuntimeWarning, stacklevel=2)
                ps = ps * 100.0  # type: ignore
    else:
        pa_warning = "expected data in hPa but data appears to be Pa, changing units"
        if pbot > pa_thresh:
            warnings.warn(pa_warning, category=RuntimeWarning, stacklevel=2)
            da = da.assign_coords(lev=da["lev"].values / 100.0)  # type: ignore
        if surface_is_bottom:
            if ps_max > pa_thresh:
                warnings.warn(pa_warning, category=RuntimeWarning, stacklevel=2)
                ps = ps / 100.0  # type: ignore
    return da, ps


@overload
def vint(
    da: xr.DataArray,
    ps: Optional[xr.DataArray] = ...,
    pascals: bool = ...,
    skipna: bool = ...,
    simp_method: bool = ...,
) -> xr.DataArray: ...


@overload
def vint(
    da: xr.Dataset,
    ps: Optional[xr.DataArray] = ...,
    pascals: bool = ...,
    skipna: bool = ...,
    simp_method: bool = ...,
) -> xr.Dataset: ...


def vint(
    da: Xobj,
    ps: Optional[xr.DataArray] = None,
    pascals: bool = False,
    skipna: bool = True,
    simp_method: bool = True,
) -> Xobj:
    """
    vertically-integrate an xarray object with optional weighting by surface
    pressure/mass

    Parameters
    ----------
    da : xr.DataArray or xr.Dataset
        xarray data to integrate, with expected vertical coordinate lev
    ps : xr.DataArray, optional
        surface pressure data, by default None. Should be same units as lev
    pascals : bool, optional
        whether data is in pascals, by default False. Default assumes vertical
        coordinate is in hPa.
    skipna : bool, optional
        whether to treat NaN values as massless/zero, by default True
    simp_method: bool, optional
        whether to use the 4th order simpson scheme (true) or 2nd order trapezoidal
        scheme (False)

    Returns
    -------
    xr.DataArray or xr.Dataset
        vertically-integrated (mass-weighted) data
    """

    assert "lev" in da.coords, "Must have vertical coordinate (expected name lev)"
    surface_is_bottom = ps is not None
    if surface_is_bottom:
        assert np.all(
            sorted(map(str, ps.coords))  # type: ignore
            == sorted(c for c in map(str, da.coords) if c != "lev")
        ), "PS coords should match data coords, excluding lev"

    da_inc = da.copy(deep=False)
    # integrate top down (0 to ps)
    da_inc = da_inc.sortby("lev", ascending=True)
    # integration multiplies the coordinate values by the data values, which can
    # artificially inflate the precision of the data (i.e., lev is double but da is
    # single). We fix the precision of the coordinate values to those of the data
    dadtype = (
        da[list(da.data_vars)[0]].dtype if isinstance(da, xr.Dataset) else da.dtype
    )
    da_inc = da_inc.assign_coords(lev=da_inc["lev"].astype(dadtype))

    da_inc, ps = validate_units(da_inc, ps, pascals=pascals)

    # xarray forces skipna=False on integrate method,
    # so need to set nan to zero before integrating if not desired behaviour
    if skipna:
        da_inc = da_inc.fillna(0.0)
    if simp_method:
        dint = xr.apply_ufunc(
            lambda y, x: simpson(y, x=x),
            da_inc,
            da_inc["lev"],
            input_core_dims=[["lev"], ["lev"]],
        )
    else:
        dint = da_inc.integrate("lev")

    pbot = da_inc.lev.values[-1]
    ptop = da_inc.lev.values[0]
    if surface_is_bottom:
        col_mass = ps.where(ps <= pbot, pbot).squeeze(drop=True) - ptop  # type:ignore
    else:
        col_mass = pbot - ptop

    return dint / col_mass


def test_vint(
    reverse: bool = False,
    pascals: bool = False,
    levs: Optional[slice] = None,
    simp_method: bool = True,
):
    if levs is None:
        levs = slice(None)
    levlist = [1000.0, 975, 950, 900, 850, 800, 700, 600, 500, 250, 100, 70, 50, 25]
    lev = xr.DataArray(levlist, name="lev", dims=["lev"], coords={"lev": levlist})
    if pascals:
        lev = lev * 100
        lev = lev.assign_coords(lev=lev)
    lev0 = 1000 * (100 if pascals else 1)
    levtrop = 200 * (100 if pascals else 1)
    dlevtrop = lev0 - levtrop
    sin_lev: xr.DataArray = np.sin((lev0 - lev) / (dlevtrop) * np.pi)  # type: ignore
    if reverse:
        sin_lev = sin_lev.sortby("lev")
    tlev = levlist[levs][-1] * (100 if pascals else 1)
    blev = levlist[levs][0] * (100 if pascals else 1)
    ans = (
        np.cos((lev0 - blev) / (dlevtrop) * np.pi)
        - np.cos((lev0 - tlev) / (dlevtrop) * np.pi)
    ) / ((blev - tlev) / dlevtrop * np.pi)
    vint_ans = vint(sin_lev.sel(lev=levs), pascals=pascals, simp_method=simp_method)
    err = np.abs(ans - vint_ans) / ans * 100
    print(f"vint error is {err:.2f}%")


@overload
def xr_add_lon(
    arr: xr.DataArray,
    dim: Hashable = ...,
    mode: Literal["right", "left", "center"] = ...,
    ndeg: float = ...,
) -> xr.DataArray: ...


@overload
def xr_add_lon(
    arr: xr.Dataset,
    dim: Hashable = ...,
    mode: Literal["right", "left", "center"] = ...,
    ndeg: float = ...,
) -> xr.Dataset: ...


# xr cross prime meridian
def xr_add_lon(
    arr: Xobj,
    dim: Hashable = "lon",
    mode: Literal["right", "left", "center"] = "right",
    ndeg: float = 360.0,
) -> Xobj:
    """
    extends data across lon boundaries to enable periodic computations and plotting

    Parameters
    ----------
    arr : xr.DataArray or xr.Dataset
        array or dataset to extend
    dim : str, optional
        name of periodic coordinate, by default "lon"
    mode : str, optional
        location to add extended data to, by default "right"
        "right" - added data is after the final periodic coordinate (arr[dim][-1])
        "left" - added data is before the first periodic coordinate (arr[dim][0])
        "center" - added data is before and after (arr[dim][0,-1])
    ndeg : float, optional
        period of the periodic domain, by default 360.0

    Returns
    -------
    xr.DataArray or xr.Dataset
        data extended across the periodic boundary

    Raises
    ------
    ValueError
        if mode is not left right or center
    """

    if mode == "left":
        do_left = True
        do_right = False
    elif mode == "right":
        do_right = True
        do_left = False
    elif mode == "center":
        do_left = True
        do_right = True
    else:
        raise ValueError("mode must be right left or center")

    check = True
    add_arr: List[Xobj] = []
    xdim: xr.DataArray = arr[dim]  # type: ignore
    # addition for safer dtype casting
    dlon = np.abs(xdim[0].values - xdim[1].values)
    lonmin = xdim.min().values
    lonmax = xdim.max().values
    if do_right:
        add_lon = lonmax + dlon
        check = check and np.allclose(add_lon, lonmin + ndeg)
        add_arr += [arr.isel({dim: 0}).assign_coords({dim: add_lon})]
    if do_left:
        add_lon = lonmin - dlon
        check = check and (add_lon == lonmax - ndeg)
        add_arr += [arr.isel({dim: -1}).assign_coords({dim: add_lon})]
    if not check:
        logging.warning(
            "grid irregular or data not global. added data may"
            " not be in the correct location"
        )

    out_arr: Xobj = xr.concat([arr] + add_arr, dim=dim).sortby(dim)  # type: ignore

    if out_arr.chunks is not None:  # rechunk if using dask
        return out_arr.chunk({dim: -1})  # type: ignore
    else:
        return out_arr


def get_area_grid(lat: xr.DataArray, lon: xr.DataArray) -> xr.DataArray:
    """
    helper func to generate area of grid boxes on original grid, specified by
    lat/lon

    Parameters
    ----------
    lat : xr.DataArray
        latitudes of input grid
    lon : xr.DataArray
        longitudes of input grid

    Returns
    -------
    xr.DataArray
        area grid
    """

    # lat bound checking
    dlat = np.abs(lat[1].values - lat[0].values)
    minlat = lat.min().values
    maxlat = lat.max().values
    slatb = minlat - dlat if minlat - dlat > -90.0 else -90.0
    nlatb = maxlat + dlat if maxlat + dlat < 90.0 else 90.0
    # lon bound checking
    dlon = np.abs(lon[1].values - lon[0].values)
    minlon = lon.min().values
    maxlon = lon.max().values
    elonb = minlon - dlon
    wlonb = maxlon + dlon

    # boundaries
    ext_lon = xr.concat(
        [xr.DataArray([elonb, wlonb], dims="lon", coords={"lon": [elonb, wlonb]}), lon],
        "lon",
    ).sortby("lon")
    lonb: xr.DataArray = 0.5 * (
        ext_lon[:-1] + ext_lon[1:].assign_coords({"lon": ext_lon[:-1]})
    )
    ext_lat = xr.concat(
        [xr.DataArray([slatb, nlatb], dims="lat", coords={"lat": [slatb, nlatb]}), lat],
        "lat",
    ).sortby("lat")
    latb: xr.DataArray = 0.5 * (
        ext_lat[:-1] + ext_lat[1:].assign_coords({"lat": ext_lat[:-1]})
    )

    # weights
    sin_latb: Any = np.sin(np.radians(latb))
    dX = np.radians(np.abs(lonb.diff("lon", label="upper")))
    dY = np.abs(sin_latb.diff("lat", label="upper"))
    return dX * dY


@overload
def area_ave(
    arr: xr.DataArray,
    dims: Union[List[Hashable], str] = ...,
    filled: bool = ...,
    keep_attrs: bool = ...,
) -> xr.DataArray: ...


@overload
def area_ave(
    arr: xr.Dataset,
    dims: Union[List[Hashable], str] = ...,
    filled: bool = ...,
    keep_attrs: bool = ...,
) -> xr.Dataset: ...


def area_ave(
    arr: Xobj,
    dims: Union[Collection[Hashable], str] = ("lat", "lon"),
    filled: bool = False,
    keep_attrs: bool = False,
) -> Xobj:
    """
    computes areal average of an xarray object over the given dimensions

    Parameters
    ----------
    arr : xr.DataArray or xr.Dataset
        array or dataset to be averaged
    dims : list of hashable, optional
        coordinates to average over, by default ["lat", "lon"]
    filled : bool, optional
        whether nan values should be replaced by 0, by default False
    keep_attrs : bool, optional
        whether to keep the objects original attrs, by default False

    Returns
    -------
    xr.DataArray or xr.Dataset
        averaged array/dataset
    Optionally xr.DataArray
        area weights used for averaging
    """

    # be careful when passed data is not floats, may not behave as expected
    if isinstance(arr, xr.Dataset):
        modarr = arr[[d for d in arr.data_vars][0]]
        arrdims = list(modarr.dims)
        arrshape = modarr.shape
        arrtype = modarr.dtype
        for da in arr.data_vars:
            assert np.all(list(arr[da].dims) == arrdims), (
                "to perform area averaging on dataset objects,"
                " all arrays must have same dimensions"
            )
            assert np.all(arr[da].shape == arrshape), (
                "to perform area averaging on dataset objects,"
                " all arrays must have same grid"
            )
    else:
        modarr = arr
        arrtype = arr.dtype

    dA = (get_area_grid(arr.lat, arr.lon) * np.isfinite(modarr)).astype(arrtype)

    arr_bar = arr.weighted(dA).mean(dim=dims, skipna=True, keep_attrs=keep_attrs)
    if filled:
        arr_bar = arr_bar.where(np.isfinite(arr_bar), other=0.0)

    return arr_bar


@overload
def add_adj(
    da: xr.DataArray, dim: Hashable, edge_mode: str = ..., mode: str = ...
) -> xr.DataArray: ...


@overload
def add_adj(
    da: xr.Dataset, dim: Hashable, edge_mode: str = ..., mode: str = ...
) -> xr.Dataset: ...


def add_adj(
    da: Xobj, dim: Hashable, edge_mode: str = "drop", mode: str = "right"
) -> Xobj:
    """
    add adjacent elements in an xarray object, returning an object with coordinates
    corresponding to mode

    Parameters
    ----------
    da : xarray.DataArray or xarray.Dataset
        the xarray object to add adjacent elements
    dim : Hashable
        dimension to use for adding adjacent elements
    edge_mode : str, optional
        how to handle array boundaries, by default "drop"
        Must be either "drop", "roll", or "fill"
        "drop": remove data at the boundary(s) used by mode
                (a[1] + a[0] first, or a[-2]+a[-1] last)
        "roll": treat boundary as periodic and repeat data across it
                (a[-1] + a[0])
        "fill": repeat data at the boundary (most useful for center mode)
                (a[0]+a[0], a[-1]+a[-1], or a[0]+a[1] and a[-2]+a[-1])
    mode : str, optional
        determines which adjacent elements are added, by default "right"
        Must be either "right", "left", or "center"
        "right":  add the current element with the following element, using the
                  label for the following element (e.g., a[i] + a[i+1])
        "left":   add the current element with the previous element, using the
                  label for the current element (e.g., a[i-1] + a[i])
        "center": add the previous element with the element following the current one,
                  using the label for the current element (e.g., a[i-1] + a[i+1])

    Returns
    -------
    xarray.DataArray or xarray.Dataset
        array with added elements, of dimension dim.size - 1 (for left or right)
        or dim.size - 2 in dimension "dim", or of same size if using roll or fill
    """

    rshift = 1 if (mode == "right") or (mode == "center") else 0
    lshift = -1 if (mode == "left") or (mode == "center") else 0
    if rshift == lshift:
        raise ValueError("mode must be either right, left, or center")

    if edge_mode == "roll":
        rda = da.roll({dim: rshift}, roll_coords=False)
        lda = da.roll({dim: lshift}, roll_coords=False)
    else:
        rda = da.shift({dim: rshift})
        lda = da.shift({dim: lshift})
        if edge_mode == "drop":
            rda = rda.isel({dim: slice(rshift, None)})
            lda = lda.isel({dim: slice(0, -1 if lshift else None)})
        elif edge_mode == "fill":
            rda = rda.fillna(da.isel({dim: 0}) if rshift else np.nan)
            lda = lda.fillna(da.isel({dim: -1}) if lshift else np.nan)
        elif edge_mode == "stop":
            raise ValueError("Where's the fire?")
        else:
            raise ValueError("mode must be either drop, roll, or fill")

    return rda + lda


def roll_wrapper(
    func: Callable[..., xr.DataArray], **roll_kwargs
) -> Callable[..., xr.DataArray]:
    mode = roll_kwargs.pop("mode", "right")
    trim = roll_kwargs.pop("trim", True)

    def roll_func(da: Xobj, coord, **kwargs):
        roll = kwargs.pop("roll", False)
        if roll:
            da_exp = xr_add_lon(da, dim=coord, mode=mode, **roll_kwargs)
            if trim:
                if mode == "right":
                    rollslice = slice(None, -1)
                elif mode == "left":
                    rollslice = slice(1, None)
                else:
                    rollslice = slice(1, -1)
            else:
                rollslice = slice(None)
            return func(da_exp, coord, **kwargs).isel({coord: rollslice})
        else:
            return func(da, coord, **kwargs)

    update_wrapper(func, roll_func)

    return roll_func


roll_diff = roll_wrapper(xr.DataArray.diff, trim=False, mode="left")


class Bootstrapper(object):
    """
    wrapper for enabling bootstrapping of an analysis on xarray objects
    """

    def __init__(
        self,
        func: Callable[..., Xobj],
        dim: str = "time",
        nseries: int = 1000,
        series_size: int = 50,
        samp_kwargs: Optional[Dict] = None,
        nprocs: Optional[int] = None,
        chunksize: Optional[int] = None,
        conf: Optional[Union[List[float], float]] = None,
    ):
        """
        initialize the bootstrapper

        Parameters
        ----------
        func : Callable
            the function to be bootstrapped which accepts a tuple of xarray objects,
            possibly some other keyword arguments, and returns a single xarray object
        dim : str, optional
            the dimension of the input data to be subsampled, by default "time"
        nseries : int, optional
            number of subsamples to draw (with replacement), by default 1000
        series_size : int, optional
            size of each sample, by default 50
        samp_kwargs : Dict, optional
            keyword options to the subsampling routine. options are:
                tol : float, optional
                    the fraction of a complete sample allowed, by default 1
                rng : numpy.random.Generator, optional
                    the generator to use for sampling, to allow seeding for reproducible
                    results, by default np.random.default_rng
        nprocs : int, optional
            number of cores to use, by default 1 if on login node, else one less than
            the number of available cores
        chunksize : int, optional
            size of batches assigned to each core, by default set so that nseries is
            done in ~10 batches
        conf : List[float] or float, optional
            if float, it is interpreted as the confidence threshold for the confidence
            interval, e.g. .95 is equivalent to quantiles [.025, .975]. Otherwise,
            assumed to be a list of quantiles.
            By default [.025, .05, .25, .5, .75, .95, .975]
        """
        if nprocs is None:
            nprocs = 1
        if chunksize is None:
            chunksize = nseries // (10 * nprocs)
        if samp_kwargs is None:
            samp_kwargs = {}
        if isinstance(conf, list):
            quants = conf
        elif isinstance(conf, float):
            quants = [0.5 - conf / 2, 0.5 + conf / 2]
        else:
            quants = [0.025, 0.05, 0.25, 0.5, 0.75, 0.95, 0.975]
        if any([q < 0 or q > 1 for q in quants]):
            raise ValueError("confidence should be between 0 and 1, exclusive")
        if samp_kwargs is None:
            samp_kwargs = dict()

        self.func = func
        self.dim = dim
        self.nseries = nseries
        self.series_size = series_size
        self.samp_kwargs = samp_kwargs
        self.nprocs = nprocs
        self.chunksize = chunksize
        self.quants = quants
        return

    def __call__(self, arrs: Tuple[Xobj, ...], **kwargs) -> Xobj:
        args = repeat(arrs, self.nseries)
        tqdm_kwargs = {"total": self.nseries, "ascii": True}
        if self.nprocs > 1:
            with get_context("spawn").Pool(self.nprocs) as mypool:
                samples = list(
                    tqdm.tqdm(
                        mypool.imap_unordered(
                            partial(self._execute_on_subsample, kwargs=kwargs),
                            args,
                            chunksize=self.chunksize,
                        ),
                        **tqdm_kwargs,
                    )
                )
        else:
            samples = list(
                tqdm.tqdm(
                    (self._execute_on_subsample(arg, kwargs) for arg in args),
                    **tqdm_kwargs,
                )
            )
        return (
            xr.concat(samples, dim="nsample")
            .quantile(self.quants, dim="nsample")
            .rename(quantile="bsq")
        )

    def __repr__(self):
        msg = (
            f"<{'parellized ' if self.nprocs>1 else ''}bootstrapper object for func "
            f'"{self.func.__name__}" using sample size of {self.series_size} and '
            f"{self.nseries} samples>"
        )
        return msg

    def _execute_on_subsample(
        self,
        arrs: Tuple[Xobj, ...],
        kwargs: Dict,
    ) -> Xobj:
        @overload
        def subsample_series(
            da: xr.DataArray, tol: float = ..., rng: Optional[np.random.Generator] = ...
        ) -> xr.DataArray: ...

        @overload
        def subsample_series(
            da: xr.Dataset, tol: float = ..., rng: Optional[np.random.Generator] = ...
        ) -> xr.Dataset: ...

        def subsample_series(
            da: Xobj,
            tol: float = 1.0,
            rng: Optional[np.random.Generator] = None,
        ) -> Xobj:
            if not rng:
                rng = np.random.default_rng()
            if self.series_size > da[self.dim].size:
                if da[self.dim].size == 1:
                    extrahelp = ". ensure a tuple of objects is passed"
                else:
                    extrahelp = ""
                raise ValueError(
                    f"subsample size {self.series_size} should be shorter"
                    f" than the full length of data {da[self.dim].size}" + extrahelp
                )
            start_ind = rng.choice(
                da[self.dim].size - int(self.series_size * tol), replace=True
            )
            end_ind = (
                start_ind + self.series_size
                if start_ind < da[self.dim].size - self.series_size
                else da[self.dim].size
            )
            return da.isel({self.dim: slice(start_ind, end_ind)})

        samp_arrs = [subsample_series(arrs[0], **self.samp_kwargs)]
        for arr in arrs[1:]:
            samp_arrs.append(arr.sel({self.dim: samp_arrs[0][self.dim]}))

        return self.func(*samp_arrs, **kwargs)


def update_hist(attrs_dict: Dict, desc: str):
    """
    update a netcdf file history with a description of changes, timestamp, and file name

    Parameters
    ----------
    attrs_dict : Dict
        an attribute dictionary for a dataset
    desc : str
        a description of changes made to the data
    """
    attrs_dict.update(
        {
            "history": (
                attrs_dict.get("history", "")
                + f'; {time.strftime("%B %d %Y %H%MZ",time.gmtime())} '
                f"- {desc} by {stack()[1].filename}"
            ).lstrip("; ")
        }
    )
    return


def xstft(arr: xr.DataArray, **stft_kwargs: Optional[dict]) -> xr.DataArray:
    if stft_kwargs is None:
        stft_kwargs = {}
    n = stft_kwargs.get("nperseg", 256)
    hann_stft = signal.ShortTimeFFT.from_window(
        "hann", stft_kwargs.get("fs", 1), n, 1 * n // 2, scale_to="psd"
    )
    # stft_kwargs['boundary'] = None is equivalent to welch,
    # need to manually compute boundaries for ShortTimeFFT
    boundary = stft_kwargs.get("boundary", "even")
    if boundary is None:
        pub = hann_stft.upper_border_begin(arr.time.size)[1]
        plb = hann_stft.lower_border_end[1]
        boundary = "zeros"
    else:
        pub, plb = (None, None)
    Farr = hann_stft.stft(
        arr.transpose(..., "time").values, *(plb, pub), padding=boundary
    )
    freqs = hann_stft.f
    coords = {d: arr[d].values for d in arr.dims if d != "time"}
    coords["freq"] = freqs
    coords["window"] = np.arange(Farr.shape[-1])
    return xr.DataArray(Farr, dims=list(coords), coords=coords)


def xspec(
    arr: xr.DataArray,
    use_scipy: bool = False,
    normed: bool = False,
    verbose: bool = True,
    **stft_kwargs: Optional[dict],
) -> xr.DataArray:
    if stft_kwargs is None:
        stft_kwargs = {}
    norm = arr.var("time") if normed else 1

    if use_scipy:
        stft_kwargs["scaling"] = "density"
        stft_kwargs["detrend"] = False
        stft_kwargs.pop("axis", None)
        freqs, Px = signal.welch(arr.transpose(..., "time"), **stft_kwargs)
        coords = {d: arr[d] for d in arr.dims if d != "time"}
        coords["freq"] = freqs
        return xr.DataArray(Px, dims=list(coords), coords=coords) / norm
    else:
        average = stft_kwargs.pop("average", "mean")
        Farr = xstft(arr, **stft_kwargs)
        Farr = Farr.sortby("freq")
        if verbose:
            print("number of windowed samples:", Farr.window.size)
        Sxx = 2 * (Farr * Farr.conj()).real
        if average is not None:
            return Sxx.reduce(getattr(np, average), "window") / norm
        else:
            return Sxx / norm
