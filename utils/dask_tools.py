from math import prod
import dask.array as da
import xarray as xr
import numpy as np
from numpy.typing import ArrayLike


# regressor is always MEI, don't need/use dask I don't think.
# dask matmul returns a dask even if one input is NDArray
def lin_slope(x: np.ndarray, y: ArrayLike) -> ArrayLike:
    """returns the slope of a linear regression. x is assumed 1D."""
    x_lstsq = np.linalg.pinv(np.stack([x, np.ones_like(x)], axis=-1))
    if isinstance(y, da.Array):
        matmul = da.matmul
        # we want symmetric chunksizes for linear algebra
        yt = square_chunks(y.T)
    else:
        matmul = np.matmul
        yt = y.T
    return matmul(x_lstsq, yt)[0]


def xr_using_dask(xobj: xr.DataArray | xr.Dataset) -> bool:
    if isinstance(xobj, xr.DataArray):
        return isinstance(xobj.data, da.Array)
    else:
        return any(isinstance(xobj[v].data, da.Array) for v in xobj.data_vars)


def square_chunks(arr: da.Array) -> da.Array:
    square_chunks = int((arr.size / prod(arr.numblocks)) ** (1.0 / arr.ndim))
    return arr.rechunk(arr.ndim * (square_chunks,), balance=True)


def dask_detrend(data: da.Array, axis=-1, optimize_chunks=True) -> da.Array:
    # matches scipy.signal.detrend v1.15.2 if choosing 'linear'
    N = data.shape[axis]
    data0 = data.swapaxes(axis, 0)
    flat_data = data0.reshape((N, -1))
    if optimize_chunks:
        flat_data = square_chunks(flat_data)
    A = da.ones((N, 2), dtype=data.dtype)
    A[:, 0] = da.arange(1, N + 1, dtype=data.dtype) / N
    coef = da.linalg.lstsq(A, flat_data)[0]
    return (
        (flat_data - da.matmul(A, coef))
        .reshape(data0.shape)
        .swapaxes(0, axis)
        .rechunk(data.chunksize)
    )


def dask_pinv(a: da.Array, rcond: float = 1e-15) -> da.Array:
    rcond = da.asarray(rcond)
    u, s, vt = da.linalg.svd(a.conj())

    # discard small singular values
    cutoff = rcond[..., None] * s.max(axis=-1, keepdims=True)
    large = s > cutoff
    s = da.divide(1, s, where=large, out=s)
    s[~large] = 0

    return vt.T @ (s[..., None] * u.T)
