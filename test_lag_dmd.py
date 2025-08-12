# coding: utf-8
from typing import Optional
import xarray as xr
from dmd_funcs import xr_dmd, projmag
from plot_dmd_anim import compute_anoms
import numpy as np
import matplotlib.pyplot as plt
import os
from pathlib import Path
import sys

sys.path.append(os.environ["fawa"])
from xr_qgpv import match_qgpv_grid

CALC = False
ROOT = Path(os.environ["merra2"])


def smoother(x: np.ndarray, n=3) -> np.ndarray:
    return np.convolve(x, np.ones(n), "same") / n


def eigsort(
    eig: xr.DataArray, arr: Optional[xr.DataArray | xr.Dataset] = None
) -> xr.DataArray | xr.Dataset:
    if arr is None:
        arr = eig
    return (
        arr.sortby(eig.imag)
        .sortby(eig.real, ascending=False)
        .assign_coords(mode=np.arange(0, eig.mode.size))
    )


def check12(X: xr.DataArray):
    EOFs = xr.open_dataset(
        ROOT / "6hrly/EOFs/MERRA2_100.inst6_3d_ana_Np.UNAO_1D.1980_2023.nc"
    )["EOF"].sel(season="ann")
    EOFs /= EOFs.reduce(np.linalg.norm, "lat")
    Z1 = EOFs.sel(pcrank=0) + 1j * EOFs.sel(pcrank=1)
    Z2 = EOFs.sel(pcrank=1) + 1j * EOFs.sel(pcrank=0)
    arr = match_qgpv_grid(X, ["lat"]).sel(lat=Z1.lat).values
    return max([projmag(arr, iZ.values) / np.linalg.norm(arr) for iZ in [Z1, Z2]])


outnc = ROOT / "stats/MERRA2.U_NABAR_VINT.JIAN_DMD8.1980_2023.nc"
lags = np.arange(16.0, 4 * 16 + 1.0) / 4

if CALC:
    ds = xr.open_dataset(
        ROOT / "6hrly/MERRA2_100.inst6_3d_ana_Np.U_NABAR_VINT.19800101_20231231.nc"
    )
    u_anom = compute_anoms(ds.U)

    dss: list[xr.Dataset] = []
    for lag in lags:
        print(lag)
        dmd_ds = xr.merge(xr_dmd(u_anom, int(4 * lag), n=8)).sel(mode=slice(5))
        dss.append(dmd_ds)

    sorted_lag_ds: xr.Dataset = xr.concat(  # type: ignore
        [eigsort(ds.DyEvals, ds).expand_dims(lag=[lag]) for lag, ds in zip(lags, dss)],
        "lag",
    )
    sorted_lag_ds.to_netcdf(outnc, auto_complex=True)
else:
    sorted_lag_ds = xr.open_dataset(outnc, auto_complex=True).sel(lag=lags)

sorted_lag_eigs = sorted_lag_ds.DyEvals
sorted_modes = sorted_lag_ds.DyModes

inds0, inds1 = zip(
    *np.argwhere(
        (
            np.abs(
                np.abs(sorted_lag_eigs).sel(mode=slice(3)).diff("mode", label="lower")
            )
            < 1e-13
        ).values
    ).tolist()
)
leading_eig = sorted_lag_eigs[:, :3].values[inds0, np.array(inds1)]
lag_phase = leading_eig.imag * lags * 4
corrected_phase = np.diff(lag_phase, n=1) % (2 * np.pi)
corrected_phase2 = (lag_phase[2:-1] * 2 - lag_phase[3:] - lag_phase[:-3]) % (2 * np.pi)

axs = plt.subplots(1, 2, sharex=True, figsize=(6.5, 3.25), dpi=300)[1]
plt.sca(axs[0])
plt.plot(
    lags[list(inds0)],
    -1 / leading_eig.real,
)
plt.ylabel(r"$1/\lambda_R$ [days]", color="tab:blue")
plt.tick_params("y", labelcolor="tab:blue", color="tab:blue")
plt.xlabel("lag [days]")
plt.xlim(lags[0], lags[-1])
plt.grid(axis="x", ls=":", c="grey")
ax2 = plt.twinx()
ax2.plot(lags[list(inds0)], 2 * np.pi / leading_eig.imag, c="tab:orange")
# ax2.plot(
#     lags[list(inds0)][1:],
#     2 * np.pi / smoother(corrected_phase, 5),
#     c="tab:orange",
#     ls=":",
# )
# ax2.plot(
#     lags[list(inds0)][2:-1],
#     2 * np.pi / smoother(corrected_phase2, 5),
#     c="tab:orange",
#     ls="-.",
# )
ax2.tick_params("y", labelcolor="tab:orange", color="tab:orange")
ax2.set_ylabel(
    r"$2\pi/\lambda_I$ [days]", color="tab:orange", rotation=-90, labelpad=16
)
ax2.grid(axis="y", ls=":", c="tab:orange")
ymin, ymax = ax2.get_ylim()
ax2.set_ylim(max(0, ymin), min(400, ymax))

plt.sca(axs[1])
plt.plot(
    lags[list(inds0)],
    [
        check12(sorted_modes.isel(lag=inds0, mode=inds1))
        for inds0, inds1 in zip(inds0, inds1)
    ],
)
plt.xlim(lags[0], lags[-1])
plt.grid(ls=":", c="grey")
axs[1].yaxis.set_label_position("right")
axs[1].yaxis.tick_right()
plt.ylabel(
    r"pattern correlation w/ $\text{EOF1} + i \text{EOF2}$", rotation=-90, labelpad=16
)
plt.xlabel("lag [days]")
plt.tight_layout()

print(-1 / (leading_eig.real[np.abs(lags[list(inds0)] - 9.5) <= 2.5].mean()))
print(2 * np.pi / (leading_eig.imag[np.abs(lags[list(inds0)] - 9.5) <= 2.5].mean()))

plt.show()
