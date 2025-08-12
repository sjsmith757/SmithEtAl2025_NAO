# coding: utf-8
from pathlib import Path
import numpy as np
import xarray as xr
import os
import matplotlib.pyplot as plt
from matplotlib.colors import BoundaryNorm
from matplotlib.collections import PathCollection
from dmd_funcs import xr_dmd, recover_dmd
from matplotlib.animation import FuncAnimation, PillowWriter
from functools import partial
from typing import Union, Optional
import sys
from scipy.signal import detrend
from string import ascii_lowercase as alphabet

# from dmd_funcs import jian_dmd
# from scipy.linalg import sqrtm

sys.path.extend([os.environ["tools"], os.environ["fawa"]])
from lanczos_filter import lanczos_low_pass
from xr_qgpv import match_qgpv_grid

SelType = Union[int, slice]

SAVE = True
ANIMATE = False

UNC = (
    Path(os.environ["merra2"])
    # / "6hrly/MERRA2.inst6_3d_ana_Np.U_NABAR.2005_2019.nc"
    / "6hrly/MERRA2_100.inst6_3d_ana_Np.U_NABAR.19800101_20231231.nc"
)
EOFs = xr.open_dataset(
    Path(os.environ["merra2"] + "/6hrly/EOFs")
    / "MERRA2_100.inst6_3d_ana_Np.UNAO_2D.1980_2023.nc"
)["EOF"].sel(season="ann", lev=slice(900, 100))
EOFs /= EOFs.stack(grid=["lev", "lat"]).reduce(np.linalg.norm, "grid").unstack()
Z1 = EOFs.sel(pcrank=0) + 1j * EOFs.sel(pcrank=1)
Z2 = EOFs.sel(pcrank=1) + 1j * EOFs.sel(pcrank=0)


def projmag(X: np.ndarray, e: np.ndarray) -> float:
    return (
        np.abs(X.flatten() @ e.conj().flatten()) / np.linalg.norm(e) / np.linalg.norm(X)
    )


def check12(X: xr.DataArray):

    stacked = {"grid": ["lev", "lat"]}
    arr = X.sel(lat=Z1.lat, lev=Z1.lev).stack(stacked).values
    return max([projmag(arr, iZ.stack(stacked).values) for iZ in [Z1, Z2]])


def plot_dmd(eigs: xr.DataArray, Z: xr.DataArray, nmodes: Optional[int] = 12):
    ceigs = np.abs(eigs.imag) > 1e-12
    plot_eigs = [0] + [i for i in Z.mode.values[1:] if ~(ceigs[i] and ceigs[i - 1])]
    if nmodes is None:
        nmodes = len(plot_eigs)
    plotZ = Z.sel(mode=plot_eigs).isel(mode=slice(0, nmodes))
    ceigs = ceigs[plot_eigs][:nmodes]
    plotZ = plotZ * xr.where(ceigs, 2.0 + 2.0j, 1.0)
    # rvmax = np.max(
    #     [
    #         plotZ.real.quantile(0.98),
    #         -plotZ.real.quantile(0.02),
    #         plotZ.imag.quantile(0.98),
    #         -plotZ.imag.quantile(0.02),
    #     ]
    # )
    # rlevels = np.linspace(-rvmax, rvmax, 8)
    rlevels = np.linspace(-7.0, 7.0, 8)
    nrows = (nmodes + 2) // 3 + 1
    fig, axs = plt.subplots(
        nrows,
        3,
        sharey=True,
        figsize=(6.5, 2.125 * nrows),
        dpi=300 if SAVE else 100,
        gridspec_kw={"height_ratios": (nrows - 1) * [1.0] + [0.08]},
    )
    ax: plt.Axes
    plt_kwargs = {
        "levels": rlevels,
        "yincrease": False,
        "extend": "both",
        "x": "lat",
        "y": "lev",
        "add_labels": False,
    }
    for i, ax in enumerate(axs.flatten()):
        if i < nmodes:
            plt_kwargs.update({"ax": ax})
            eig = eigs[plot_eigs[i]].values
            iZ = plotZ.isel(mode=i)
            lev = iZ["lev"]
            newlev = lev.where(
                ~np.isclose(lev, 100, atol=10), np.round(lev / 10, 0) * 10
            )
            iZ = iZ.assign_coords(lev=newlev)
            cs = iZ.real.plot.contourf(  # type: ignore
                cmap=plt.cm.RdBu_r, add_colorbar=False, **plt_kwargs
            )
            ax.axvline(45, c="k", lw=0.75)
            eig_str = (
                f"Dynamic Mode {i+1}\n"
                r"$r_{\text{EOF1}+i\,\text{EOF2}}$: "
                # EOFs are on different grid, so need to use OG grid
                f"{check12(plotZ.isel(mode=i)):.2f},\n"
                rf"$\sigma^{{-1}}$: {1/eig.real:.1f} days"
            )
            if ceigs[i]:
                (-iZ.imag).plot.contour(colors="k", **plt_kwargs)  # type: ignore
                eig_str += rf", $\mathcal{{T}}\,$: {2*np.pi/eig.imag:.1f} days"
            ax.set_title(eig_str, size=10, zorder=100)

            if (i % 3) == 0:
                ax.set_ylabel("hPa")
            ax.set_xlabel("")
            ax.set_yscale("log")
            ax.yaxis.set_major_formatter(plt.ScalarFormatter())
            ax.yaxis.set_minor_formatter(plt.ScalarFormatter())
            ax.set_yticks([900, 700, 500, 250, 100])
            ax.set_yticks([], minor=True)
            ax.xaxis.set_major_formatter(lambda x, _pos: f"{x:.0f}\u00b0N")
            ax.set_xticks(np.arange(15, 76, 30))
            ax.set_xticks([30, 60], minor=True)
            ax.text(
                -0.12,
                1.2,
                f"{alphabet[i]}",
                transform=ax.transAxes,
                weight="bold",
                ha="right",
                va="bottom",
            )
        else:
            ax.remove()
    cax = fig.add_subplot(axs[0, 0].get_gridspec()[-1, :])
    plt.colorbar(cs, cax=cax, location="bottom", label="[m/s]")
    plt.tight_layout()
    # for is_c, eig, ax in zip(ceigs, eigs[plot_eigs].values, axs.flatten()):
    #     ax.text(
    #         -0.15 if is_c else 0.18,
    #         1.02,
    #         rf"$\sigma^{{-1}}$: {1/eig.real:.1f} days",
    #         ha="left",
    #         va="bottom",
    #         size=10,
    #         bbox={"fc": plt.cm.RdBu_r(0.6), "ec": "none", "pad": 0.2},
    #         color="none",
    #         transform=ax.transAxes,
    #     )
    #     if is_c:
    #         ax.text(
    #             0.53,
    #             1.025,
    #             rf"$\mathcal{{T}}\,$: {2*np.pi/eig.imag:.1f} days",
    #             ha="left",
    #             va="bottom",
    #             size=10,
    #             bbox={"fc": "none", "ec": "k", "ls": "--", "pad": 0.2},
    #             color="none",
    #             transform=ax.transAxes,
    #         )


def compute_anoms(arr: xr.DataArray) -> xr.DataArray:
    def remove_enso(arr: xr.DataArray) -> xr.DataArray:
        mei = xr.open_dataset(Path("~/data/MERRA2/") / "meiv2.nc").MEI

        def regress_enso():
            arr_monthly = arr.resample(time="MS").mean()
            arr_mbi = arr_monthly.rolling(time=2, min_periods=1).mean()
            return xr.apply_ufunc(
                lambda x, y: (
                    np.linalg.pinv(np.stack([x, np.ones_like(x)], axis=-1)) @ y.T
                )[0],
                mei.sel(time=arr_mbi.time),
                arr_mbi.stack(grid=[d for d in map(str, arr_mbi.dims) if d != "time"]),
                input_core_dims=[["time"], ["time"]],
                output_core_dims=[[]],
            ).unstack()

        return arr - (
            regress_enso() * mei.resample(time=xr.infer_freq(arr.time[:10])).ffill()
        )

    anom = arr.groupby("time.month") - arr.groupby("time.month").mean()
    anom = remove_enso(anom)
    anom = xr.apply_ufunc(detrend, anom.transpose(..., "time"))
    anom.name = arr.name
    anom.attrs["units"] = arr.attrs.get("units", "")
    return anom


if __name__ == "__main__":
    uds = xr.open_dataset(UNC)  # .isel(time=slice(14000))
    u = match_qgpv_grid(uds.U, ["lat", "lev"]).sel(
        lev=slice(925, 70), lat=slice(15, 75)
    )

    u_anom = compute_anoms(u).transpose("time", "lev", "lat")
    eigs, Z, u_ts = xr_dmd(u_anom, 10 * 4, n=0.9)
    print(eigs.size)
    stdu = np.abs(u_ts).std("time")  # type: ignore
    plot_dmd(eigs, Z * stdu, nmodes=3)
    # print(1.0 / np.abs(eigs) / (1.0 / np.abs(eigs)).sum())

    # recon_noprop = recover_dmd(u_ts, Z, mode=slice(2, None))
    recon_prop = recover_dmd(u_ts, Z, mode=slice(2))
    recon = recover_dmd(u_ts, Z, mode=slice(None))
    recon3 = recover_dmd(u_ts, Z, mode=slice(5))
    u_anom = u_anom.sel(lev=slice(900, 100))
    totproj = projmag(recon.values, u_anom.values)
    print(totproj)
    # print(
    #     1
    #     - projmag(recon_noprop.values.flatten(), u_anom.values.flatten())
    #     / np.linalg.norm(recon_noprop.values.flatten())
    # )
    print(projmag(recon_prop.values, u_anom.values))
    print(projmag(recon3.values, u_anom.values))
    # patcorrs = []
    # patcorrs.append(
    #     projmag(recon.values.flatten(), u_anom.values.flatten())
    #     / np.linalg.norm(recon.values.flatten())
    # )
    # modes = [0]
    # modes += [
    #     m
    #     for m in eigs.mode.values[1:]
    #     if ~(np.abs(eigs[m].imag) > 1e-12 and np.abs(eigs[m - 1].imag) > 1e-12)
    # ]
    # for i in range(len(modes)):
    #     # submodes = modes[:i] + modes[i + 1 :]
    #     submodes = [modes[i]] + (
    #         []
    #         if (i == (len(modes) - 1)) or (modes[i + 1] == (modes[i] + 1))
    #         else [modes[i + 1]]
    #     )
    #     recon = recover_dmd(u_ts, Z, mode=submodes)
    #     patcorrs.append(
    #         projmag(recon.values.flatten(), u_anom.values.flatten())
    #         / np.linalg.norm(recon.values.flatten())
    #     )
    # print(patcorrs[0], np.array(patcorrs[1:]))

    if ANIMATE:
        u_ts_low = lanczos_low_pass(u_ts.sel(mode=slice(3)), 1 / 32, window=301)
        recon = recover_dmd(u_ts_low, Z, mode=slice(3))
        u_rec = recon.sel(time=slice("2011-11-01", "2012-04-30"))
        # u_rec = lanczos_low_pass(u_anom, 1 / 32, window=301).sel(
        #     time=slice("2011-11-01", "2012-04-30")
        # )
        u_mean = u.sel(time=slice("2011-11-01", "2012-04-30")).mean("time")
        levels = np.linspace(-18, 18, 10)

        def setup():
            plt.gcf().clear()
            xr.zeros_like(u_rec[0]).plot.contourf(
                levels=levels,
                yincrease=False,
                add_labels=False,
                cmap=plt.cm.RdBu_r,
                cbar_kwargs={"label": "m/s"},
                extend="both",
            )
            plt.yscale("log")
            ax = plt.gca()
            ax.yaxis.set_major_formatter(plt.ScalarFormatter())
            ax.yaxis.set_minor_locator(plt.NullLocator())
            ax.locator_params(axis="y", subs=(1, 2, 3, 5, 7.5))
            ax.xaxis.set_major_formatter(lambda x, _pos: f"{x:.0f}\u00b0N")
            # line = ax.axvline(45, c="k", lw=0.75)
            line = u_mean.plot.contour(
                ax=ax,
                add_labels=False,
                yincrease=False,
                levels=np.arange(0, 31, 6),
                colors="k",
            )
            tx = ax.set_title("")
            ax.set_ylabel("hPa")
            return ax, tx, line

        def update(t, ax, tx, line):
            cs_list = [
                c
                for c in ax.get_children()
                if isinstance(c, PathCollection) and (c not in line.collections)
            ]
            for cs in cs_list:
                cs.remove()
            cs = u_rec[t].plot.contourf(
                levels=levels,
                cmap=plt.cm.RdBu_r,
                extend="both",
                yincrease=False,
                add_labels=False,
                add_colorbar=False,
                ax=ax,
            )
            # line.draw(fig.canvas.get_renderer())
            line.changed()
            tx.set_text(u_rec[t].time.values.astype("<M8[D]"))
            return ax, tx

        fig = plt.figure()
        ax, tx, line = setup()
        anim = FuncAnimation(
            fig,
            partial(update, ax=ax, tx=tx, line=line),
            blit=False,
            frames=range(u_rec.time.size),
            interval=50,
            # init_func=setup,
        )
        if SAVE:
            writer = PillowWriter(fps=50)
            anim.save(
                os.environ["HOME"] + "/u_prop3.201111_201205.gif",
                writer=writer,
                progress_callback=lambda i, n: (
                    print(f"Saving frame {i+1}/{n}") if i % 50 == 0 else None
                ),
            )
        else:
            plt.show()
    else:
        if SAVE:
            plt.savefig(
                (os.environ["HOME"] + "/projects/CLD_LWA/MERRA2_figs/nice_NAO_figs/")
                + "MERRA2.u_dmd.2D.1980_2023.png"
            )
        else:
            plt.show()
