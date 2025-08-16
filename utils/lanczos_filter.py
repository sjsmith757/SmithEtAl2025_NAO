from typing import Hashable, Optional
import numpy as np
from pandas import DateOffset
from calendar import isleap
import xarray as xr


def lanczos_low_pass_weights(window: int, cutoff: float) -> np.ndarray:
    """
    Calculate weights for a low pass Lanczos filter.
    Adapted from https://github.com/liv0505/Lanczos-Filter

    Duchon C. E. (1979) Lanczos Filtering in One and Two Dimensions.
    Journal of Applied Meteorology, Vol 18, pp 1016-1022.

    Parameters
    ----------
    window: int
        The length of the filter window (odd number).

    cutoff: float
        The cutoff frequency (1/cut off time steps)

    Returns
    -------
        w: numpy.ndarray
            array of Lanczos filter weights of size ``window``
    """
    if window % 2 != 1:
        raise ValueError("window width must be odd")
    w = np.zeros(window)
    n = window // 2 + 1
    w[n - 1] = 2.0 * cutoff
    k = np.arange(1, n)
    sigma = np.sin(np.pi * k / n) * n / (np.pi * k)
    norm = np.sin(2.0 * np.pi * cutoff * k) / (np.pi * k)
    w[: n - 1] = (norm * sigma)[::-1]
    w[n:] = norm * sigma
    return w


def lanczos_low_pass(
    da_ts: xr.DataArray,
    cutoff: float,
    window: Optional[int] = None,
    dim: Hashable = "time",
    opt: str = "symm",
    nsymm_years: int = 1,
) -> xr.DataArray:
    """
    perform low-pass filtering of a timeseries as an :py:class:``xarray.DataArray``
    using a Lanczos filter

    Parameters
    ----------
    da_ts : xarray.DataArray
        timeseries data to filter
    cutoff : float
        the cutoff frequency for filtering
    window : int, optional
        the width of the filter (should be an odd number). Tries to guess good number
        based on cutoff if not provided (see Duchon et al. 1979)
    dim : Hashable, optional
        the name of the temporal dimension of the data to filter, by default "time"
    opt : str, optional
        use "symm" to do symmetric filtering, otherwise filtering will be asymmetric, by
        default "symm"
    nsymm_years : number of years to use for creating symmetric boundary conditions

    Returns
    -------
    xarray.DataArray
        the filtered timeseries data
    """

    def xr_isin(arr, vals):
        return xr.apply_ufunc(np.isin, arr, vals)

    if window is None:
        window = min(
            ((int(0.5 / cutoff) + 50) // 2) * 2 + 1, (da_ts[dim].size // 4) * 2 - 1
        )

    wgts = lanczos_low_pass_weights(window, cutoff)
    weight = xr.DataArray(wgts, dims=["window_dim"])

    if opt == "symm":
        # create symmetric front
        years = np.unique(da_ts[dim].dt.year.values).tolist()
        fyears = years[:nsymm_years]
        da_front = da_ts.where(xr_isin(da_ts[dim].dt.year, fyears), drop=True)
        try:
            front_times = da_front[dim].to_index().to_datetimeindex()
        except AttributeError:
            front_times = da_front[dim].to_index()
        ndays = sum([366 if isleap(y) else 365 for y in fyears])
        da_front = da_front.assign_coords(time=front_times - DateOffset(days=ndays))
        da_front = da_front.reindex({dim: da_front[dim][::-1]})

        # create symmetric end
        eyears = years[-nsymm_years:]
        da_end = da_ts.where(xr_isin(da_ts[dim].dt.year, eyears), drop=True)
        try:
            end_times = da_end[dim].to_index().to_datetimeindex()
        except AttributeError:
            end_times = da_end[dim].to_index()
        ndays = sum([366 if isleap(y) else 365 for y in eyears])
        da_end = da_end.assign_coords(time=end_times + DateOffset(days=ndays))
        da_end = da_end.reindex({dim: da_end[dim][::-1]})

        da_symm = xr.concat([da_front, da_ts, da_end], dim=dim)
        da_symm_filtered = (
            da_symm.rolling({dim: window}, center=True)
            .construct("window_dim")
            .dot(weight)
        )
        da_ts_filtered = da_symm_filtered.sel({dim: da_ts[dim]})

    else:
        da_ts_filtered = (
            da_ts.rolling({dim: window}, center=True)
            .construct("window_dim")
            .dot(weight)
        )

    return da_ts_filtered


def lanczos_high_pass(
    da_ts: xr.DataArray,
    cutoff: float,
    window: Optional[int] = None,
    dim: Hashable = "time",
    opt: str = "symm",
) -> xr.DataArray:
    """
    perform high-pass filtering of a timeseries as an :py:class:``xarray.DataArray``
    using a Lanczos filter

    Parameters
    ----------
    da_ts : xarray.DataArray
        timeseries data to filter
    cutoff : float
        the cutoff frequency for filtering
    window : int, optional
        the width of the filter (should be an odd number). Tries to guess good number
        based on cutoff if not provided (see Duchon et al. 1979)
    dim : Hashable, optional
        the name of the temporal dimension of the data to filter, by default "time"
    opt : str, optional
        use "symm" to do symmetric filtering, otherwise filtering will be asymmetric, by
        default "symm"

    Returns
    -------
    xarray.DataArray
        the filtered timeseries data
    """

    if window is None:
        window = min(
            ((int(2 / cutoff) + 30) // 2) * 2 + 1, (da_ts[dim].size // 4) * 2 - 1
        )

    da_ts_lowpass = lanczos_low_pass(da_ts, cutoff, window=window, dim=dim, opt=opt)
    da_ts_filtered = da_ts.transpose(..., dim) - da_ts_lowpass

    return da_ts_filtered


def lanczos_band_pass(
    da_ts: xr.DataArray,
    cutoff_low: float,
    cutoff_high: float,
    window: Optional[int] = None,
    dim: Hashable = "time",
    opt: str = "symm",
) -> xr.DataArray:
    """
    perform band-pass filtering of a timeseries as a :py:class:``xarray.DataArray``
    using a Lanczos filter

    Parameters
    ----------
    da_ts : xarray.DataArray
        timeseries data to filter
    cutoff_low : float
        the low cutoff frequency for filtering
    cutoff_high : float
        the high cutoff frequency for filtering
    window : int, optional
        the width of the filter (should be an odd number). Tries to guess good number
        based on cutoff if not provided (see Duchon et al. 1979)
    dim : Hashable, optional
        the name of the temporal dimension of the data to filter, by default "time"
    opt : str, optional
        use "symm" to do symmetric filtering, otherwise filtering will be asymmetric, by
        default "symm"

    Returns
    -------
    xarray.DataArray
        the filtered timeseries data
    """

    if window is None:
        window = min(
            (int(1.3 / (cutoff_high - cutoff_low) + 20) // 2) * 2 + 1,
            (da_ts[dim].size // 4) * 2 - 1,
        )

    da_ts_filtered = lanczos_low_pass(
        da_ts, cutoff_high, window=window, dim=dim, opt=opt
    )
    da_ts_filtered = lanczos_high_pass(
        da_ts_filtered, cutoff_low, window=window, dim=dim, opt=opt
    )

    return da_ts_filtered
