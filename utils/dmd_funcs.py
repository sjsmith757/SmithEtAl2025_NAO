from functools import partial
from typing import Callable, Literal, Union, Tuple, Optional, overload
import warnings
import numpy as np
import xarray as xr
import dask.array as da
from dask.diagnostics import ProgressBar
from .dask_tools import square_chunks, xr_using_dask

SelType = Union[int, slice]


def projmag(X: np.ndarray, e: np.ndarray) -> float:
    return np.linalg.norm((X @ e) / np.linalg.norm(e)) / np.linalg.norm(X)  # type: ignore


@overload
def exact_dmd(
    X: np.ndarray,
    tau: int,
    n: Union[int, float] = 5,
    correct_eigs: bool = True,
) -> Tuple[np.ndarray, np.ndarray]: ...


@overload
def exact_dmd(
    X: da.Array,
    tau: int,
    n: Union[int, float] = 5,
    correct_eigs: bool = True,
) -> Tuple[da.Array, da.Array]: ...


def exact_dmd(
    X: np.ndarray | da.Array,
    tau: int,
    n: Union[int, float] = 5,
    correct_eigs: bool = True,
) -> Tuple[np.ndarray | da.Array, np.ndarray | da.Array]:
    """
    Exact DMD ([Tu et al. 2014](http://doi.org/10.3934/jcd.2014.1.391)), adapted from J.
    Lu Matlab algorithm to Python by S. Smith

    Parameters
    ----------
    X : np.ndarray | da.Array
        array containing data snapshots. Snapshots are assumed to be the 2nd dimension
        (cols of X)
    tau : int
        the lag to use for computing the lagged covariance matrix
    n : int or float, optional
        n determines the number of modes to retain after SVD, by default 5. If n is an
        integer, it is interpreted as the Python index of the mode to retain all
        previous modes up to n (thus n can be negative). If n is a float, it must be
        between 0 and 1 (exclusive), and it determines the fraction of variance to
        retain after SVD. This is useful if the low-rank order of the system is not
        known a priori.

        Ex.
        If n = 0.95, we use the squared singular values to determine that the first 11
        modes capture 95% of the variance, and then keep those 11 modes.

    Returns
    -------
    eigs : np.ndarray
        the eigenvalues of the dynamics
    Phi : np.ndarray
        the DMD modes (eigenvectors of the dynamics)
    """

    X1 = X[:, :-tau]
    X2 = X[:, tau:]
    # truncated r-rank SVD of X
    if isinstance(X, da.Array):
        svd_result = da.linalg.svd_compressed(
            square_chunks(X1), n if n > 1 else 100, n_power_iter=2
        )
    else:
        svd_result = np.linalg.svd(X1, full_matrices=False)
    U, s, V = svd_result
    if isinstance(n, float):
        if (n < 1) & (n > 0):
            s2: np.ndarray | da.Array = (s**2) / (s**2).sum()
            n = int((s2.cumsum(axis=0) < n).sum()) + 2
        else:
            raise ValueError("if n is float, must be between 0 and 1")

    Sinv = np.diag(1 / s[:n])

    # low-rank approximation of A (SP17 sigma C_hat sigma^-1)
    # Atilde = U[:, :n].T @ X2 @ V[:n, :].T @ Sinv
    if isinstance(X, da.Array):
        with ProgressBar():
            Atilde = da.matmul(
                U[:, :n].T, da.matmul(square_chunks(X2), da.matmul(V[:n, :].T, Sinv))
            ).compute()
    else:
        Atilde = np.linalg.multi_dot([U[:, :n].T, X2, V[:n, :].T, Sinv])

    # eigen-decomposition of Atilde (W includes sigma)
    Lambda, W = np.linalg._umath_linalg.eig(Atilde)

    # DMD modes of A
    # Phi = X2 @ V[:n, :].T @ Sinv @ W @ np.diag(1 / Lambda)
    Phi = np.matmul(U[:, :n], W)
    eigs = np.log(Lambda) / tau

    # instead of below, repeat above using tau + 1 and then the phase needs
    # to be (tau + 1) * angle(eigs(tau+1)) - tau * angle(eigs(tau))
    # before taking the log... so maybe just add?

    # because numpy uses complex log, sometimes real eigenvalues get an imaginary part
    # (given phase -pi instead of 0)
    if correct_eigs:
        bad_real_eigs = np.isclose(np.abs(eigs.imag), np.pi / tau)
        eigs = np.where(bad_real_eigs, eigs.real, eigs)

    return eigs, Phi


@overload
def lag_dmd(
    X: np.ndarray, tau: int, n: Union[int, float] = 5, ord: Literal[1, 2] = 1
) -> Tuple[np.ndarray, np.ndarray]: ...


@overload
def lag_dmd(
    X: da.Array, tau: int, n: Union[int, float] = 5, ord: Literal[1, 2] = 1
) -> Tuple[da.Array, da.Array]: ...


def lag_dmd(
    X: np.ndarray | da.Array, tau: int, n: Union[int, float] = 5, ord: Literal[1, 2] = 1
) -> Tuple[np.ndarray | da.Array, np.ndarray | da.Array]:

    eigs0, Phi = exact_dmd(X, tau, n)
    if ord not in [1, 2]:
        raise ValueError("only first and second order schemes implemented")

    def get_lagged_eigs(lag: int) -> np.ndarray:
        return exact_dmd(X, lag, Phi.shape[1], correct_eigs=False)[0].imag

    if tau > ord:
        if ord == 1:
            eigs_1i = get_lagged_eigs(tau - 1)
            phase = eigs0.imag * tau - (tau - 1) * eigs_1i
        else:
            eigs1i = get_lagged_eigs(tau + 1)
            eigs_2i = get_lagged_eigs(tau - 2)
            phase = eigs0.imag * tau * 2 - (tau + 1) * eigs1i - (tau - 2) * eigs_2i
        phase = phase % (2 * np.pi)
        eigs = eigs0.real + phase * 1.0j
    else:
        eigs = eigs0
    return eigs, Phi


def xr_dmd(
    arr: xr.DataArray, lag: int, n: Union[int, float], ord: Literal[0, 1, 2] = 0
) -> Tuple[xr.DataArray, xr.DataArray, xr.DataArray]:
    """
    DMD wrapper for exact_dmd for xarray objects

    Parameters
    ----------
    arr : xr.DataArray
        Data with snapshots. Snapshots are assumed over dimension "time". All other
        dimensions are reshaped into a single dimension to become the new basis
        patterns. Dimensions beginning with "lat" or "lev" will be weighted according
        to mass, assuming that "lev" represents isobaric levels. The resulting modes
        will be of size nlev-2 if the original size of "lev" is nlev since centered
        differences are used to compute the mass weighting. See X in exact_dmd
    lag : int
        the lag for estimating the lagged covariance (see tau in exact_dmd)
    n : int or float
        the number of modes to keep (see exact_dmd)

    Returns
    -------
    DyEvals : xr.DataArray
        the eigenvalues of the modes
    DyModes : xr.DataArray
        the DMD modes, with the "time" dimension in arr replaced by "mode"
    DySeries : xr.DataArray
        the DMD timeseries, dimensions "time" and "mode"
    """
    arr_rnm = arr.rename(
        {d: d[:3].lower() for d in map(str, arr.dims) if d.lower() != "time"}
    )
    weights: xr.DataArray = np.cos(arr_rnm["lat"] * np.pi / 180)  # type: ignore
    stack_list = [d for d in arr_rnm.dims if d != "time"]
    if "lev" in stack_list:
        lev = arr_rnm["lev"]
        weights = weights * np.abs(lev.diff("lev") + lev.diff("lev", label="lower")) / 2
        arr_rnm = arr_rnm.sel(lev=weights["lev"])
    arr_weight = (arr_rnm * np.sqrt(weights).astype(arr_rnm.dtype)).stack(
        grid=stack_list
    )
    dmd_func: Callable = exact_dmd if ord == 0 else partial(lag_dmd, ord=ord)  # type: ignore
    dmdres: Tuple[xr.DataArray, xr.DataArray] = xr.apply_ufunc(
        dmd_func,
        arr_weight,
        kwargs={"tau": lag, "n": n},
        input_core_dims=[["grid", "time"]],
        output_core_dims=[["mode"], ["grid", "mode"]],
        dask="allowed",
    )
    eigs, zarr = dmdres
    eigs["mode"] = np.arange(eigs.size)
    zarr["mode"] = np.arange(eigs.size)

    eig_is_comp = np.abs(eigs.imag) > 1e-13
    eigs = eigs.where(eig_is_comp, eigs.real)
    data_freq = xr.infer_freq(arr.time[:10])
    if data_freq:
        if data_freq[0].isnumeric():
            mult = int(data_freq[0])
            freqstr = data_freq[1]
        else:
            mult = 1
            freqstr = data_freq[0]
        eigs = (np.timedelta64(1, "D") / np.timedelta64(mult, freqstr)) * eigs
        eig_units = "days-1"
    else:
        warnings.warn(
            "the temporal frequency of the data could not be estimated, eigenvalues "
            "will have units of the (inverse of the) data sampling rate",
            RuntimeWarning,
            2,
        )
        eig_units = "unknown-1"

    zarr = zarr.where(eig_is_comp, zarr.real)
    z_ts = get_dmd_ts(arr_weight, zarr)
    zarr = zarr.unstack("grid") / np.sqrt(weights)

    zarr.name = "DyModes"
    zarr.attrs = {"long_name": "DMD modes", "units": "none"}

    eigs.name = "DyEvals"
    eigs.attrs = {"long_name": "DMD eigenvalues", "units": eig_units}

    z_ts.name = "DySeries"
    z_ts.attrs = {"long_name": "DMD timeseries", "units": arr.attrs.get("units", "")}

    return eigs, zarr, z_ts


def get_dmd_ts(
    arr: xr.DataArray, zarr: xr.DataArray, mode: Optional[SelType] = None
) -> xr.DataArray:
    """
    Get the DMD timeseries for each mode by estimating the right inverse of the modes.
    Note that all modes should be provided to compute the timeseries, but if only some
    modes are needed, they can be specified with "mode"

    Parameters
    ----------
    arr : xr.DataArray
        the snapshots of the data (weighted if the DMD was weighted)
    zarr : xr.DataArray
        the DMD modes
    mode : slice or int, optional
        the number of mode timeseries to retain, by default all

    Returns
    -------
    xr.DataArray
        the DMD timeseries for each mode
    """
    if mode is None:
        mode = slice(None)
    inv_func = (da if xr_using_dask(arr) else np).linalg.inv
    Q = xr.apply_ufunc(
        lambda Z: Z.conj() @ inv_func(Z.T @ Z.conj()), zarr, dask="allowed"
    )
    return xr.apply_ufunc(
        lambda x, e: (x @ e).squeeze(),
        arr,
        Q,
        input_core_dims=[["grid"], ["grid", "mode"]],
        output_core_dims=[["mode"]],
        dask="allowed",
    ).sel(mode=mode)


def recover_dmd(
    arr_ts: xr.DataArray, zarr: xr.DataArray, mode: Optional[SelType] = None
) -> xr.DataArray:
    """
    reconstruct the original timeseries using the DMD modes

    Parameters
    ----------
    arr_ts : xr.DataArray
        the mode timeseries
    zarr : xr.DataArray
        the DMD modes
    mode : slice or int, optional
        the number of modes to use in the reconstruction, by default all

    Returns
    -------
    xr.DataArray
        the reconstructed data
    """
    if mode is None:
        mode = slice(None)
    return xr.apply_ufunc(
        lambda a, b: (a @ b.reshape(-1, b.shape[-1]).T)
        .squeeze()
        .reshape(a.shape[0], *b.shape[:-1]),
        arr_ts.sel(mode=mode),
        zarr.sel(mode=mode),
        input_core_dims=[["mode"], ["mode"]],
        output_core_dims=[[]],
        dask="allowed",
    ).real


def generate_synth_data(B, tau, freq):
    from ARFeedbackModel import ARFeedbackModel

    noise_model1 = ARFeedbackModel(
        noise_scale=0.5, noise_pdf="normal"
    )  # , rng_seed=30417)
    noise_model1.generate_synth_wind(
        B,
        tau,
        365 * 200,
        var_ratio=1.25,
        steps_per_day=freq,
        ny=61,
    )
    return noise_model1


def test_dmd_eigs():
    import matplotlib.pyplot as plt

    def smoother(x: np.ndarray, n=3) -> np.ndarray:
        return np.convolve(x, np.ones(n), "same") / n

    freq = 4
    tau = np.array([7.2, 7.3])
    B = np.array([[0.0516, -0.0349], [0.061, 0.0189]])
    model = generate_synth_data(B, tau, freq)
    true_Atilde = B - np.diag(1 / tau)
    true_eigs = np.linalg.eig(true_Atilde).eigenvalues
    lag_eigs = []
    lag2_eigs = []
    exact_eigs = []
    end_lag = 25
    for lag in range(1, freq * end_lag + 1):
        lag_eigs.append(lag_dmd(model.z.T, lag, n=2)[0])
        lag2_eigs.append(lag_dmd(model.z.T, lag, n=2, ord=2)[0])
        exact_eigs.append(exact_dmd(model.z.T, lag, n=2)[0])
    lags = np.arange(1.0, freq * end_lag + 1.0) / freq
    plt.plot(lags, -1 / np.real(lag_eigs)[:, 0] / freq, label="")
    plt.axhline(-1 / true_eigs[0].real, c="tab:blue", ls="--")
    plt.tick_params("y", labelcolor="tab:blue")
    plt.ylabel(r"$1/\lambda_R$ [days]", color="tab:blue")
    plt.text(
        0.03 * end_lag,
        -1 / true_eigs[0].real - 0.5,
        "true",
        color="tab:blue",
        ha="left",
        va="top",
    )
    plt.xlabel("lag [days]")
    ax2 = plt.twinx()
    ax2.plot(
        lags,
        2 * np.pi / smoother(np.imag(lag_eigs)[:, 0]) / freq,
        c="tab:orange",
        label="first-order correction",
    )
    ax2.plot(
        lags,
        2 * np.pi / smoother(np.imag(lag2_eigs)[:, 0]) / freq,
        c="tab:orange",
        ls=":",
        label="second-order correction",
    )
    ax2.plot(
        lags,
        2 * np.pi / np.imag(exact_eigs)[:, 0] / freq,
        c="tab:orange",
        ls="-.",
        label="no correction",
    )
    ax2.axhline(2 * np.pi / true_eigs[0].imag, c="tab:orange", ls="--")
    ax2.text(
        end_lag * 1.02,
        2 * np.pi / true_eigs[0].imag,
        "true",
        color="tab:orange",
        ha="left",
    )
    ax2.tick_params("y", labelcolor="tab:orange")
    ax2.set_ylabel(
        r"$2\pi/\lambda_I$ [days]", color="tab:orange", rotation=-90, labelpad=16
    )
    ymin, ymax = plt.ylim()
    plt.ylim(max(ymin, 0), min(ymax, 400))
    plt.gcf().legend(loc="lower center", ncol=2)
    plt.xlim(1.0 / freq, end_lag)
    plt.tight_layout()
    plt.subplots_adjust(bottom=0.22)
    plt.show()
    # check if correcting lambda helps high-frequency


if __name__ == "__main__":
    test_dmd_eigs()
