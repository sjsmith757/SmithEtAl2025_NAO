#!/usr/bin/env python
# coding: utf-8
from pathlib import Path
import numpy as np
import xarray as xr
import matplotlib.pyplot as plt
from matplotlib.contour import ContourSet, QuadContourSet
from matplotlib.animation import FuncAnimation, PillowWriter
from functools import partial
from typing import Optional
from string import ascii_lowercase as alphabet
from utils.dmd_funcs import xr_dmd, recover_dmd
from calc_EOF import comp_anoms
from utils.lanczos_filter import lanczos_low_pass
from utils.calc_emfc import match_grid
from functools import lru_cache

CODEDIR = Path(__file__).parent
ROOT = CODEDIR.parent / "data/6hrly"


@lru_cache
def build_z1z2() -> tuple[xr.DataArray, xr.DataArray]:
    with xr.open_dataset(
        ROOT / "EOFs/MERRA2_100.inst6_3d_ana_Np.UNAO_2D.ann.19800101_20231231.nc"
    ) as ds:
        EOFs = ds["EOF"].sel(season="ann", lev=slice(900, 100))
    EOFs /= EOFs.stack(grid=["lev", "lat"]).reduce(np.linalg.norm, "grid").unstack()
    z1 = EOFs.sel(pcrank=0) + 1j * EOFs.sel(pcrank=1)
    z2 = EOFs.sel(pcrank=1) + 1j * EOFs.sel(pcrank=0)
    return z1, z2


def projmag(X: np.ndarray, e: np.ndarray) -> float:
    return (
        np.abs(X.flatten() @ e.conj().flatten()) / np.linalg.norm(e) / np.linalg.norm(X)
    )


def check12(X: xr.DataArray) -> float:
    z1, z2 = build_z1z2()
    stacked = {"grid": ["lev", "lat"]}
    arr = X.sel(lat=z1.lat, lev=z1.lev).stack(stacked).values
    return max([projmag(arr, iZ.stack(stacked).values) for iZ in [z1, z2]])


def plot_dmd(
    eigs: xr.DataArray, Z: xr.DataArray, nmodes: Optional[int] = 12, save: bool = False
):
    ceigs = np.abs(eigs.imag) > 1e-12
    plot_eigs = [0] + [i for i in Z.mode.values[1:] if ~(ceigs[i] and ceigs[i - 1])]
    if nmodes is None:
        nmodes = len(plot_eigs)
    plotZ = Z.sel(mode=plot_eigs).isel(mode=slice(0, nmodes))
    ceigs = ceigs[plot_eigs][:nmodes]
    plotZ = plotZ * xr.where(ceigs, 2.0 + 2.0j, 1.0)
    rlevels = np.linspace(-7.0, 7.0, 8)
    nrows = (nmodes + 2) // 3 + 1
    fig, axs = plt.subplots(
        *(nrows, 3),
        sharey=True,
        figsize=(6.5, 2.125 * nrows),
        dpi=300 if save else 100,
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


def animate_3d_array(arr: xr.DataArray, clim: Optional[xr.DataArray] = None):

    fig = plt.figure()
    contourf_kwargs = {
        "levels": np.linspace(-18, 18, 10),
        "yincrease": False,
        "add_labels": False,
        "cmap": plt.cm.RdBu_r,
        "extend": "both",
        "y": "lev",
    }

    def setup_animation() -> tuple[plt.Axes, plt.Text, Optional[QuadContourSet]]:
        fig.clear()
        xr.zeros_like(arr[0]).plot.contourf(
            cbar_kwargs={"label": "m/s"}, **contourf_kwargs
        )
        plt.yscale("log")
        ax = plt.gca()
        ax.yaxis.set_major_formatter(plt.ScalarFormatter())
        ax.yaxis.set_minor_locator(plt.NullLocator())
        ax.locator_params(axis="y", subs=(1, 2, 3, 5, 7.5))
        ax.xaxis.set_major_formatter(lambda x, _pos: f"{x:.0f}\u00b0N")
        ax.set_ylabel("hPa")
        tx = ax.set_title("")
        if clim is not None:
            latbnds = slice(arr["lat"][0], arr["lat"][-1])
            levbnds = slice(arr["lev"][0], arr["lev"][-1])
            cs = clim.sel(lat=latbnds, lev=levbnds).plot.contour(
                ax=ax,
                y="lev",
                add_labels=False,
                yincrease=False,
                levels=np.arange(0, 31, 6),
                colors="k",
            )
        else:
            cs = None
        return ax, tx, cs

    def update_animation(
        t: int, ax: plt.Axes, tx: plt.Text, cs: Optional[QuadContourSet]
    ) -> tuple[plt.Axes, plt.Text]:
        # remove the old contourf, but not the contour lines (if present)
        cs_list = [
            c for c in ax.get_children() if isinstance(c, ContourSet) and (c != cs)
        ]
        for c in cs_list:
            c.remove()
        # replot
        arr[t].plot.contourf(ax=ax, add_colorbar=False, **contourf_kwargs)
        tx.set_text(arr["time"][t].values.astype("<M8[D]"))
        # trigger redraw
        if cs is not None:
            cs.changed()
        return ax, tx

    ax, tx, cs = setup_animation()
    anim = FuncAnimation(
        fig,
        partial(update_animation, ax=ax, tx=tx, cs=cs),
        blit=False,
        frames=range(arr["time"].size),
        interval=50,
    )
    return fig, anim


if __name__ == "__main__":

    save = True
    animate = False
    odir = CODEDIR.parent / "results/paper_NAO_figs/"
    odir.mkdir(exist_ok=True)

    unc = ROOT / "MERRA2_100.inst6_3d_ana_Np.U_NABAR.19800101_20231231.nc"
    uds = xr.open_dataset(unc)  # .sel(time=slice("2010-01-01", None))
    u = match_grid(uds.U, ["lat", "lev"], roll_lon=False).sel(
        lev=slice(925, 70), lat=slice(15, 75)
    )

    u_anom = comp_anoms(u).transpose("time", "lev", "lat")
    eigs, Z, u_ts = xr_dmd(u_anom, 10 * 4, n=0.9)
    print(f"{eigs.size} modes found")

    if animate:
        u_ts_low = lanczos_low_pass(u_ts.sel(mode=slice(3)), 1 / (8 * 4), window=301)
        recon = recover_dmd(u_ts_low, Z, mode=slice(3))
        timebnds = slice("2011-11-01", "2012-04-30")
        u_rec = recon.sel(time=timebnds)
        u_mean = u.sel(time=timebnds).mean("time")

        fig, anim = animate_3d_array(u_rec, u_mean)

        if save:
            writer = PillowWriter(fps=50)
            anim.save(
                odir / f"u_prop3.{timebnds.start}_{timebnds.stop}.gif",
                writer=writer,
                progress_callback=lambda i, n: (
                    print(f"Saving frame {i+1}/{n}") if i % 50 == 0 else None
                ),
            )
    else:
        stdu = np.abs(u_ts).std("time")  # type: ignore
        plot_dmd(eigs, Z * stdu, nmodes=3)

        recon_prop = recover_dmd(u_ts, Z, mode=slice(2))
        recon = recover_dmd(u_ts, Z, mode=slice(None))
        recon3 = recover_dmd(u_ts, Z, mode=slice(5))
        u_anom = u_anom.sel(lev=slice(900, 100))
        print(f"full reconstruction r={projmag(recon.values, u_anom.values):.2f}")
        print(
            "prop mode reconstruction "
            f"r={projmag(recon_prop.values, u_anom.values):.2f}"
        )
        print(f"3 mode reconstruction r={projmag(recon3.values, u_anom.values):.2f}")
        if save:
            plt.savefig(odir / "MERRA2.u_dmd.2D.1980_2023.png")
    if not save:
        plt.show()
