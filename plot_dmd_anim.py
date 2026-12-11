#!/usr/bin/env python
# coding: utf-8
from contextlib import nullcontext
from dataclasses import dataclass
from argparse import ArgumentParser
from functools import lru_cache, partial
from typing import Literal, Optional, Sequence
from string import ascii_lowercase as alphabet
from pathlib import Path
import numpy as np
import xarray as xr
import matplotlib
import matplotlib.pyplot as plt
from matplotlib.contour import ContourSet, QuadContourSet
from matplotlib.animation import FuncAnimation, PillowWriter
import cartopy.crs as ccrs
from cartopy.mpl.geoaxes import GeoAxes
from dask.diagnostics import ProgressBar
from utils.dask_tools import xr_using_dask
from utils.dmd_funcs import xr_dmd, recover_dmd
from calc_EOF import comp_anoms
from utils.lanczos_filter import lanczos_low_pass
from utils.calc_emfc import match_grid
from fetch_and_calc_u_budg import fix_era_coords

CODEDIR = Path(__file__).parent
ROOT = CODEDIR.parent / "data"
EPS = 1e-12


@lru_cache
def build_z1z2(pcpath: Path) -> tuple[xr.DataArray, xr.DataArray]:
    with xr.open_dataset(pcpath) as ds:
        subset = {"season": "ann"}
        if "lev" in ds.dims:
            subset["lev"] = slice(900, 100)
        elif "lon" in ds.dims:
            subset["lon"] = slice(-100, 30)
        EOFs = ds["EOF"].sel(**subset).squeeze()
    EOFs /= (
        EOFs.stack(grid=[d for d in EOFs.dims if d != "pcrank"])
        .reduce(np.linalg.norm, "grid")
        .unstack()
    )
    z1 = (EOFs.sel(pcrank=0) + 1j * EOFs.sel(pcrank=1)).squeeze()
    z2 = 1j * z1.conj()
    return z1, z2


def projmag(X: np.ndarray, e: np.ndarray) -> float:
    return (
        np.abs(X.flatten() @ e.conj().flatten()) / np.linalg.norm(e) / np.linalg.norm(X)
    ).item()


def check12(X: xr.DataArray, Zs: Sequence[xr.DataArray]) -> float:
    stacked = {"grid": list(Zs[0].dims)}
    X, *Zs = xr.align(X, *Zs, copy=False)
    return max(
        [projmag(X.stack(stacked).values, iZ.stack(stacked).values) for iZ in Zs]
    )


def round_lev(arr: xr.DataArray) -> xr.DataArray:
    lev = arr["lev"]
    return arr.assign_coords(
        lev=lev.where(~np.isclose(lev, 100, atol=10), np.round(lev / 10, 0) * 10)
    )


def truncate_modes(
    eigs: xr.DataArray, Z: xr.DataArray, nmodes: Optional[int] = None
) -> tuple[xr.DataArray, xr.DataArray]:
    eigs_are_complex = np.abs(eigs.imag) > EPS
    free_modes = [0] + [
        i
        for i in Z.mode.values[1:]
        if ~(eigs_are_complex[i] and eigs_are_complex[i - 1])
    ]
    if nmodes is None:
        nmodes = len(free_modes)
    plotZ: xr.DataArray = Z.transpose("mode", ...).sel(mode=free_modes)[:nmodes]
    plot_eigs = eigs[free_modes][:nmodes]
    # renormalize
    plotZ = plotZ * xr.where(eigs_are_complex[free_modes][:nmodes], 2.0, 1.0)
    # need to ensure same sign across datasets
    if "lev" in plotZ.dims:
        plotZ = plotZ * -np.sign(
            plotZ.sel(lat=37.5, lev=250, method="nearest").reset_coords(drop=True)
        )
    return plot_eigs, plotZ


def make_mode_panel(
    eig: float,
    iZ: xr.DataArray,
    EOFs: Optional[Sequence[xr.DataArray]] = None,
    panellabel: Optional[str] = None,
    **plt_kwargs,
) -> QuadContourSet:
    ax: plt.Axes | GeoAxes = plt_kwargs.setdefault("ax", plt.gca())
    if "lev" in iZ.dims:
        iZ = round_lev(iZ)
    cs: QuadContourSet = iZ.real.plot.contourf(  # type: ignore
        cmap=plt.cm.RdBu_r, add_colorbar=False, **plt_kwargs
    )
    title_lines = [rf"$\sigma^{{-1}}$: {1/eig.real:.1f} days"]
    if EOFs is not None:
        if "lev" in EOFs[0].dims:
            EOFs = [round_lev(eof) for eof in EOFs]
        title_lines.insert(
            0, r"$r_{\text{EOF1}+i\,\text{EOF2}}$: " f"{check12(iZ,EOFs):.2f}"
        )
    if np.abs(eig.imag) > EPS:
        (-iZ.imag).plot.contour(colors="k", **plt_kwargs)  # type: ignore
        title_lines[-1] += r", $\mathcal{T}\,$: " f"{2*np.pi/eig.imag:.1f} days"
    ax.set_title("\n".join(title_lines), size=10, zorder=100)

    if "lon" in iZ.dims:
        ax.set_extent((*iZ.lon[[0, -1]], *iZ.lat[[0, -1]]), crs=ccrs.PlateCarree())
        ax.coastlines(edgecolor="gray")
    else:
        # format y axis
        ax.set_ylabel("")
        ax.set_yscale("log")
        ax.yaxis.set_major_formatter(plt.ScalarFormatter())
        ax.yaxis.set_minor_formatter(plt.ScalarFormatter())
        ax.set_yticks([900, 700, 500, 250, 100])
        ax.set_yticks([], minor=True)
        # format x axis
        ax.grid(axis="x", c="k", lw=0.75)
        ax.set_xlabel("")
        ax.xaxis.set_major_formatter(lambda x, _pos: f"{x:.0f}\u00b0N")
        ax.set_xticks(np.arange(15, 76, 30))
        ax.set_xticks([30, 60], minor=True)
    if panellabel:
        ax.text(
            *(-0.12, 1.12, panellabel),
            transform=ax.transAxes,
            weight="bold",
            ha="right",
            va="bottom",
        )
    return cs


def plot_dmd(
    eigs: Sequence[xr.DataArray],
    Z: Sequence[xr.DataArray],
    EOFs: Optional[Sequence[Sequence[xr.DataArray]]] = None,
    nmodes: Optional[int] = 12,
    *,
    save: bool = False,
) -> list[plt.Axes | GeoAxes]:
    # input checking
    slp = "lon" in Z[0].dims
    if (("lev" not in Z[0].squeeze().dims) and (not slp)) or (
        (("lev" in Z[0].squeeze().dims) and slp)
    ):
        raise ValueError("one of either lev or lon must be in Z, but not both")
    if not all(d in iZ.dims for iZ in Z for d in Z[0].dims) or not all(
        iZ.ndim == Z[0].ndim for iZ in Z
    ):
        raise ValueError("modes should be in the same physical dimensions")
    if not len(Z) == len(eigs):
        raise ValueError("must provide exactly one eig for every mode")
    if EOFs is not None:
        if not len(EOFs) == len(Z):
            raise ValueError("must provide exactly one group of EOFs for every mode")

    # truncate and renormalize modes
    plot_eigs: tuple[xr.DataArray]
    plotZ: tuple[xr.DataArray]
    plot_eigs, plotZ = zip(
        *[truncate_modes(eig, iZ, nmodes) for eig, iZ in zip(eigs, Z)]
    )
    if nmodes is None:
        nmodes = plot_eigs[0]["mode"].size
    nmodes *= len(Z)
    # setup figure
    if save:
        matplotlib.use("Agg")
        dpi = 300
    else:
        dpi = 100
    plt_kwargs = {"add_labels": False, "extend": "both"}
    subplot_kw = {}
    if slp:
        ncols = 2
        plt_kwargs["transform"] = ccrs.PlateCarree()
        subplot_kw["projection"] = ccrs.PlateCarree()
        un = "hPa"
        ncolors = 7
        clevel_width = 3
        levels = np.linspace(
            -ncolors * clevel_width / 2.0, ncolors * clevel_width / 2.0, ncolors + 1
        )
    else:
        clevel_width = 1.5
        ncols = min(nmodes, 3)
        plt_kwargs["y"] = "lev"
        plt_kwargs["yincrease"] = False
        un = "m/s"
        levels = np.insert(np.arange(-6.0, 7.0, 1.5), 4, -0.5)
        levels[levels.size // 2] = 0.5
    plt_kwargs["levels"] = levels
    nrows = (nmodes + ncols - 1) // ncols + 1
    fig, axs = plt.subplots(
        *(nrows, ncols),
        sharey=True,
        figsize=(6.5 / (2 if nmodes == 1 else 1), 2 * nrows + 0.25),
        dpi=dpi,
        gridspec_kw={"height_ratios": (nrows - 1) * [1.0] + [0.08]},
        subplot_kw=subplot_kw,
    )
    for i, ax in enumerate(axs.flatten()):
        if i >= nmodes:
            ax.remove()
        else:
            plt_kwargs.update({"ax": ax})
            ids = i // (nmodes // len(Z))
            imode = i % (nmodes // len(Z))
            cs = make_mode_panel(
                plot_eigs[ids][imode].item(),
                plotZ[ids][imode],
                EOFs[ids],
                panellabel=alphabet[i] if nmodes > 1 else None,
                **plt_kwargs,
            )
            if not slp:
                if (i % nrows) == 0:
                    ax.set_ylabel("hPa")
    cax = fig.add_subplot(axs.flatten()[0].get_gridspec()[-1, :])
    plt.colorbar(
        cs,
        cax=cax,
        location="bottom",
        label=f"[{un}]",
        aspect=25,
        spacing="proportional",
    )
    plt.tight_layout()
    return axs.flatten().tolist()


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


def load_raw_data(nc: Path, do_era: bool, do_slp: bool, **open_kwargs) -> xr.DataArray:
    arr = xr.open_dataarray(nc, **open_kwargs)
    if do_slp:
        if do_era:
            arr = fix_era_coords(arr)
        arr = arr.sel(lon=slice(-100, 30), lat=slice(15, 75)) / 100
        arr = arr.assign_coords(time=arr.time.values.astype("M8[D]").astype("M8[ns]"))
    else:
        arr = match_grid(arr, ["lat", "lev"], roll_lon=False).sel(
            lev=slice(925, 70), lat=slice(15, 75)
        )
    if xr_using_dask(arr):
        arr = arr.chunk({"time": -1, "lat": 5, "lon": -1})
    return arr


def compute_modes(nc: Path, do_era: bool, do_slp: bool, **open_kwargs):
    anomnc = get_tempfile(nc, "ANOM")
    if not anomnc.exists():
        arr = load_raw_data(nc, do_era, do_slp, **open_kwargs)
        anoms = comp_anoms(arr, grouper="date", rolling_nday=7).transpose(
            "time", *(("lat", "lon") if do_slp else ("lev", "lat"))
        )
        if verbose:
            print(f"{arr.name} anomalies computed", flush=True)
    else:
        anoms = xr.open_dataarray(anomnc, **open_kwargs)
        if xr_using_dask(anoms):
            anoms = anoms.chunk({"lat": 5})
    if "lon" in anoms.dims:
        anoms = anoms.sel(
            lon=slice(-90, 20),
            # time=anoms.time.dt.month.isin(list(range(1, 5)) + [11, 12]),
        )
    eigs, Z, dmdts = xr_dmd(anoms, 10 if do_slp else 40, n=0.9)
    if verbose:
        print(f"{eigs.size} modes found", flush=True)
    dmdds = xr.merge([eigs, Z, dmdts])
    pbar = ProgressBar if xr_using_dask(dmdds) else nullcontext
    rvalues = ""
    if not do_slp:
        arrvals = anoms.isel(lev=slice(1, -1)).values
        with pbar():
            fullr = projmag(
                recover_dmd(dmdts, Z, mode=slice(None)).transpose(*anoms.dims).values,
                arrvals,
            )
            propr = projmag(
                recover_dmd(dmdts, Z, mode=slice(2)).transpose(*anoms.dims).values,
                arrvals,
            )
            propr3 = projmag(
                recover_dmd(dmdts, Z, mode=slice(5)).transpose(*anoms.dims).values,
                arrvals,
            )
        rvalues = (
            f"full reconstruction r={fullr:.3f}\n"
            f"prop mode reconstruction r={propr:.3f}\n"
            f"3 mode reconstruction r={propr3:.3f}\n"
        )
        dmdds.attrs["rvalues"] = rvalues
    dmdnc = get_tempfile(nc, "DMD")
    with pbar():
        dmdds.to_netcdf(dmdnc, auto_complex=True)


def get_tempfile(nc: Path, mode: Literal["DMD", "ANOM"]) -> Path:
    # variable name is in a different spot in era5 vs merra2
    fieldstr = nc.name.split(".")[-4 if nc.name[0] == "e" else -3]
    field_in_nc = "_".join([sub for sub in fieldstr.split("_") if not sub.isnumeric()])
    if mode.upper() == "DMD":
        outvar = field_in_nc.split("_")[0] + "_DMD"
    elif mode.upper() == "ANOM":
        outvar = f"{field_in_nc}_ANOM"
    else:
        return ValueError("mode must be either 'DMD' or 'ANOM'")
    outvar = outvar.lower() if field_in_nc.lower() == field_in_nc else outvar.upper()
    return nc.parent / nc.name.replace(field_in_nc, outvar)


def get_input_files(do_era: bool, do_slp: bool) -> tuple[Path, Path]:
    if do_era:
        dataset = "ERA5"
        if do_slp:
            nc = "e5.oper.an.sfc.128_151_msl.ll025sc.1979010100_2023123100.nc"
            pcnc = "e5.oper.an.sfc.128_151_msl.NAO_2D.ann.1979010100_2023123100.nc"
        else:
            nc = "e5.oper.an.pl.128_u_nabar.ll025uv.1980010100_2023123118.nc"
            pcnc = "e5.oper.an.pl.128_u_nabar.UNAO_2D.ann.1980010100_2023123118.nc"
    else:
        dataset = "MERRA2"
        if do_slp:
            nc = "MERRA2.instD_3d_ana_Np.SLP.198001_202312.nc"
            pcnc = "MERRA2.instD_3d_ana_Np.NAO_2D.ann.198001_202312.nc"
        else:
            nc = "MERRA2_100.inst6_3d_ana_Np.U_NABAR.19800101_20231231.nc"
            pcnc = "MERRA2_100.inst6_3d_ana_Np.UNAO_2D.ann.19800101_20231231.nc"

    fd = ROOT / f"{dataset}/{'daily' if do_slp else '6hrly'}"
    return fd / nc, fd / "EOFs" / pcnc


@dataclass
class ArgNamespace:
    era: bool
    combine: bool
    slp: bool
    animate: bool
    show: bool
    overwrite: bool
    verbose: bool


def build_CLI() -> ArgNamespace:
    parser = ArgumentParser(description="compute DMD modes")
    dsgroup = parser.add_mutually_exclusive_group()
    dsgroup.add_argument(
        "--era", action="store_true", help="compute for ERA5 instead of MERRA2"
    )
    dsgroup.add_argument(
        "--combine", action="store_true", help="plot leading mode of each dataset"
    )
    parser.add_argument(
        "--slp", action="store_true", help="compute for SLP instead of U"
    )
    parser.add_argument(
        "--animate", action="store_true", help="create a 2D animation of the mode"
    )
    parser.add_argument(
        "--show", action="store_true", help="show the figure instead of saving"
    )
    parser.add_argument(
        "--overwrite", action="store_true", help="overwrite DMD file if precomputed"
    )
    parser.add_argument("-v", "--verbose", action="store_true", help="verbose output")
    return parser.parse_args()


if __name__ == "__main__":

    args = build_CLI()
    do_slp = args.slp
    do_era = args.era
    animate = args.animate
    save = not args.show
    verbose = args.verbose
    overwrite = args.overwrite
    combo = args.combine

    odir = CODEDIR.parent / "results/paper_NAO_figs/"
    odir.mkdir(exist_ok=True)

    Z_list: list[xr.DataArray] = []
    EOF_list: list[list[xr.DataArray]] = []
    eigs_list: list[xr.DataArray] = []
    if combo:
        doing_datasets = [False, True]
        datasets: list[str] = ["MERRA2", "ERA5"]
    else:
        doing_datasets = [do_era]
        datasets = []
    for do_era in doing_datasets:
        nc, pcnc = get_input_files(do_era, do_slp)

        open_kwargs = {}
        if do_slp:
            open_kwargs["chunks"] = {"time": -1}
        dmdnc = get_tempfile(nc, "DMD")
        if not dmdnc.exists() or overwrite:
            compute_modes(nc, do_era, do_slp, **open_kwargs)

        dmdds = xr.open_dataset(dmdnc, auto_complex=True)
        dmdts = dmdds["DySeries"]
        stdz = np.abs(dmdts).std("time")  # type: ignore
        dmdts /= stdz
        Z = dmdds["DyModes"] * stdz
        Z_list.append(Z)
        eigs_list.append(dmdds["DyEvals"])
        rvalues = dmdds.attrs.get("rvalues", "")
        print(rvalues, flush=True)

        EOFs = build_z1z2(pcnc)
        EOF_list.append(EOFs)

        if animate:
            ts_low = lanczos_low_pass(dmdts.sel(mode=slice(3)), 1 / (8 * 4), window=301)
            recon = recover_dmd(ts_low, Z, mode=slice(3))
            timebnds = slice("2011-11-01", "2012-04-30")
            arr_rec = recon.sel(time=timebnds)
            arr_mean = (
                load_raw_data(nc, do_era, do_slp, **open_kwargs)
                .sel(time=timebnds)
                .mean("time")
            )

            matplotlib.use("Agg" if save else "tkAgg")

            fig, anim = animate_3d_array(arr_rec, arr_mean)

            if save:
                writer = PillowWriter(fps=50)
                anim.save(
                    odir / f"u_prop3.{timebnds.start}_{timebnds.stop}.gif",
                    writer=writer,
                    progress_callback=lambda i, n: (
                        print(f"Saving frame {i+1}/{n}") if i % 50 == 0 else None
                    ),
                )

    match (combo, do_slp):
        case (True, True):
            plot_modes = 2
        case (True, False):
            plot_modes = 1
        case (False, True):
            plot_modes = 4
        case (False, False):
            plot_modes = 3

    axs = plot_dmd(eigs_list, Z_list, EOF_list, nmodes=plot_modes, save=save)

    if combo:
        lab_kwargs = {"ha": "center", "va": "center", "size": 12}
        if do_slp:
            lab_kwargs["rotation"] = 90
            for lab, ax in zip(datasets, axs[::2]):
                ax.text(*(-0.12, 0.5, lab), transform=ax.transAxes, **lab_kwargs)
            plt.subplots_adjust(left=0.08)
        else:
            lab_kwargs["va"] = "bottom"
            for lab, ax in zip(datasets, axs):
                ax.text(*(0.5, 1.2, lab), transform=ax.transAxes, **lab_kwargs)
            plt.subplots_adjust(top=0.82)

    if save:
        plt.savefig(
            odir
            / (
                ("combined" if combo else "ERA5" if do_era else "MERRA2")
                + f".{'slp' if do_slp else 'u'}_dmd{plot_modes}.2D.1980_2023.png"
            )
        )
    if not save:
        plt.show()
