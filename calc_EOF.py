from typing import List, Optional, Union, Tuple
import numpy as np
import xarray as xr
from scipy import signal
import os
import sys
import cftime

sys.path.append(os.environ["tools"])
from xr_tools import OpenParams


def calc_EOF(
    X: xr.DataArray,
    n: Optional[int] = None,
    return_decomp: bool = False,
    remove_ENSO: bool = False,
) -> Tuple[xr.DataArray, xr.DataArray, xr.DataArray]:
    """
    compute the EOFs for a given DataArray. does detrending and deseasonalizing, as well
    as mass/area weighting

    Parameters
    ----------
    X : xr.DataArray
        field for computing EOFs
    n : int, optional
        number of principal components/EOFs to keep, by default None
    return_decomp : bool, optional
        whether to return the raw SVD or the weighted EOF/timeseries such that the
        anomalies of X can be reconstructed as the product of the EOFs and timeseries,
        by default False

    Returns
    -------
    PCs : xr.DataArray
        the principal component timeseries
    EOFs : xr.DataArray
        the EOF spatial bases, weighted by singular values if return_decomp is False
    vrnce : xr.DataArray
        variance explained by each EOF, or singular values if return_decomp is True
    """

    # wrapper to simplify apply_ufunc call
    def svd_wrap(
        X: np.ndarray, return_decomp: bool = return_decomp, **kwargs
    ) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
        if "n" in kwargs:
            n = kwargs.pop("n")
        else:
            n = None
        if "full_matrices" in kwargs:
            kwargs.pop("full_matrices")
        U, s, VH = np.linalg.svd(X, full_matrices=False, **kwargs)
        if return_decomp:
            return (
                U[:, slice(None, n)],
                VH[slice(None, n), :],
                s[slice(None, n)],
            )
        else:
            vrnce = s * s / (s * s).sum()
            return (
                U[:, slice(None, n)],
                (np.diag(s) @ VH)[slice(None, n), :],
                vrnce[slice(None, n)],
            )

    def lin_slope(x: np.ndarray, y: np.ndarray) -> np.ndarray:
        return (np.linalg.pinv(np.stack([x, np.ones_like(x)], axis=0) @ y.T)).T[0]

    # calc anomaly and detrend
    Xmean: xr.DataArray = X.groupby("time.month").mean("time")
    Xanom = (X.groupby("time.month") - Xmean).fillna(0.0)

    X_detrend: xr.DataArray = xr.apply_ufunc(
        signal.detrend, Xanom.transpose(..., "time")
    )
    sp_coords = [d for d in X_detrend.dims if d != "time"]

    if remove_ENSO:
        using_cftime = issubclass(type(X.time.values[0]), cftime.datetime)
        mei = xr.open_dataset(
            os.environ["merra2"] + "/meiv2.nc",
            use_cftime=using_cftime,
            # os.environ["slate"] + "data/meiv2.nc", use_cftime=using_cftime
        ).MEI
        X_mbi = (
            X_detrend.resample(time="MS").mean().rolling(time=2, min_periods=1).mean()
        )
        valid_times = X_mbi.notnull().any(sp_coords)
        if not valid_times.all():
            X_mbi = X_mbi.where(valid_times, drop=True)
        X_enso = xr.apply_ufunc(
            lin_slope,
            mei.sel(time=X_mbi.time),
            X_mbi.stack({"grid": sp_coords}),
            input_core_dims=[["time"], ["time"]],
            output_core_dims=[[]],
        ).unstack()
        X_detrend -= (
            mei.resample(time=xr.infer_freq(X_detrend.time[:4]))
            .ffill()
            .sel(time=X_detrend.time)
            * X_enso
        )

    # weight and compute EOFs
    weights = np.cos(np.pi / 180.0 * X["lat"]).astype(X.dtype)
    if "lev" in X_detrend.coords:
        if X["lev"].size > 1:
            Xlevs = X["lev"].sortby("lev", ascending=False)
            weights = weights * np.abs(Xlevs.diff("lev", label="upper")).astype(X.dtype)
    Xweight = X_detrend * np.sqrt(weights)
    X_flat = Xweight.stack({"grid": sp_coords})
    svd_out: Tuple[xr.DataArray, xr.DataArray, xr.DataArray] = xr.apply_ufunc(
        svd_wrap,
        X_flat,
        input_core_dims=[["time", "grid"]],
        output_core_dims=[["time", "pcrank"], ["pcrank", "grid"], ["pcrank"]],
        exclude_dims=set(["time", "grid"]),
        kwargs={"n": n},
    )
    PCs, EOF_flat, vrnce = svd_out

    PCs["time"] = X_flat["time"]
    EOF_flat = EOF_flat.assign_coords(grid=X_flat.grid.indexes["grid"])
    EOFs = EOF_flat.unstack() / np.sqrt(weights)
    # PCstd = PCs.std("time")
    # stdize PCs, preserve product
    # PCs /= PCstd
    # EOFs *= PCstd

    pcrank = xr.DataArray(
        np.arange(PCs.pcrank.size),
        dims=["pcrank"],
        coords={"pcrank": np.arange(PCs.pcrank.size)},
        name="pcrank",
    )
    pcrank.attrs = {"long_name": "sorted number of PCs", "units": ""}
    PCs.name = "PC"
    PCs.attrs = {"long_name": "principal component timeseries", "units": "std devs"}
    PCs = PCs.assign_coords({"pcrank": pcrank})
    EOFs.name = "EOF"
    EOFs.attrs = {"long_name": "empirical orthogonal function spatial basis"}
    EOFs = EOFs.assign_coords({"pcrank": pcrank})
    vrnce.name = "vrnce"
    vrnce.attrs = {"long_name": "variance explained by EOF", "units": ""}
    vrnce = vrnce.assign_coords({"pcrank": pcrank})

    return PCs, EOFs, vrnce


def xfilt(da, ntimes, dim="time", filtype="lp"):
    sos = signal.butter(5, 2.0 / ntimes, filtype, output="sos")

    def butter_lpf(x):
        return signal.sosfiltfilt(sos, x, axis=-1)

    da_fill = da.fillna(da.mean("time", skipna=True))
    da_filt = xr.apply_ufunc(butter_lpf, da_fill.transpose(..., dim))

    return da_filt.transpose(*da.dims)


def plot_EOF(iEOF, iPC, clim=None, proj=None, units="", set_global=False, tol=0.0):
    import matplotlib.pyplot as plt
    import matplotlib.path as mpath
    from matplotlib.ticker import MaxNLocator  # , LogLocator
    from cartopy.mpl.gridliner import LATITUDE_FORMATTER
    import cartopy.crs as ccrs
    from plot_cld_lwa import get_clevels

    # import matplotlib, nc_time_axis

    lat_lon = False
    lat_height = False
    minlat, maxlat = iEOF.lat.min().values, iEOF.lat.max().values
    if "lev" in iEOF.coords:
        minlev, maxlev = iEOF.lev.min().values, iEOF.lev.max().values
        if iEOF.lev.size > 1:
            lat_height = True
    if "lon" in iEOF.coords:
        minlon, maxlon = iEOF.lon.min().values, iEOF.lon.max().values
        if iEOF.lon.size > 1:
            lat_lon = True
    if lat_lon and lat_height:
        raise RuntimeError(
            "format is either cross section or horizontal, not both "
            "(more than 2 spatial dims found)"
        )
    elif not (lat_lon or lat_height):
        raise RuntimeError(
            "format is either cross section or horizontal, only one spatial dim found"
        )

    if lat_lon:
        # assume global if num lons + 1 >= 360
        if maxlon - minlon + (maxlon - minlon) / (iEOF.lon.size - 1) >= 360.0:
            iEOF = xrt.xr_add_lon(iEOF)
            clim = xrt.xr_add_lon(clim)
            minlon, maxlon = iEOF.lon.min().values, iEOF.lon.max().values
    else:
        iEOF = iEOF.transpose("lev", "lat")

    fig = plt.figure(figsize=(5, 8))
    spax = fig.add_subplot(211, projection=proj)
    tax = fig.add_subplot(212)

    trans = ccrs.PlateCarree()
    if proj is None:
        if lat_height:
            trans = None

    cpad = 0.15
    if lat_lon:
        spax.coastlines(color="grey")
        if not isinstance(proj, ccrs.PlateCarree):
            proj._threshold /= 100.0
            # proj boundaries
            if not set_global:
                if isinstance(proj, ccrs.Orthographic):
                    theta = np.linspace(0, 2 * np.pi, 100)
                    verts = np.vstack([np.sin(theta), np.cos(theta)]).T
                    bord_poly = mpath.Path(verts * 0.5 + [0.5, 0.5])
                    btrans = spax.transAxes
                else:
                    corners = [
                        (n, m) for n in [minlon, maxlon] for m in [minlat, maxlat]
                    ]
                    corners[2], corners[3] = corners[3], corners[2]
                    bord_poly = mpath.Path(corners)
                    btrans = trans
                spax.set_boundary(bord_poly, transform=btrans)
                cpad = 0.04

        if not set_global:
            ext = [minlon, maxlon, minlat, maxlat]
            spax.set_extent(ext, crs=trans)
        else:
            spax.set_global()

    # sstr has space built in for when not needed
    scale, sstr, levs, clevs = get_clevels(iEOF, ncolors=9, tol=tol)
    # (iEOF).plot.contourf(
    (scale * iEOF).plot.contourf(
        x="lon" if lat_lon else "lat",
        y="lat" if lat_lon else "lev",
        extend="both",
        levels=clevs,
        ax=spax,
        transform=trans,
        cbar_kwargs={
            "ticks": levs,
            "orientation": "horizontal",
            "label": sstr + units,
            "pad": cpad,
        },
    )

    if clim is not None:
        clscale, clsstr, cllevs, clclevs = get_clevels(
            clim,
            ncolors=5,
            div=False,
            scilims=(-2, 4),
            dabmax=1 if "units" == "hPa" else None,
        )
        (clscale * clim).plot.contour(
            ax=spax, colors="k", levels=clclevs, linewidths=1.0, transform=trans
        )

    if lat_height:
        spax.set_ylabel("hPa")
        spax.set_yscale("log")
        spax.set_ylim(maxlev, minlev)
        yticks = [maxlev] + (500.0 * np.logspace(0, 2, 3, base=0.5)).tolist()
        spax.set_yticks(yticks)
        spax.set_yticklabels([str(int(t)) for t in yticks])
        spax.set_xlabel("")
        spax.xaxis.set_major_formatter(LATITUDE_FORMATTER)
        spax.xaxis.set_major_locator(MaxNLocator(4))
        spax.minorticks_off()

    # PC
    iPC.plot(c="k", ax=tax, lw=2.0)
    PC_int = iPC.interp(
        time=xr.cftime_range(iPC.time.values[0], iPC.time.values[-1], freq="1MS"),
        assume_sorted=True,
    )
    tax.fill_between(
        PC_int.time.values, PC_int, 1e-5, where=PC_int >= 0.0, color=plt.cm.RdBu_r(0.8)
    )
    tax.fill_between(
        PC_int.time.values, PC_int, -1e-5, where=PC_int <= 0.0, color=plt.cm.RdBu_r(0.2)
    )
    tax.set_xlabel("")
    tax.set_ylabel("")
    tax.axhline(0.0, lw=0.75, c="k")
    tax.grid(axis="y")
    tax.set_xlim(iPC.time[0].values, iPC.time[-1].values)
    plt.subplots_adjust(left=0.15, right=0.95, top=0.9, bottom=0.05)

    return fig, spax, tax


if __name__ == "__main__":
    # std libs
    # import pickle
    import logging
    import pathlib
    import warnings
    import time as tm

    # filter shapely warnings for some versions,
    # waiting for cartopy/xarray to be updated
    try:
        from shapely.errors import ShapelyDeprecationWarning

        warnings.filterwarnings("ignore", category=ShapelyDeprecationWarning)
    except ImportError:
        # older version don't have this warning
        pass
    import cartopy.crs as ccrs
    from dask.diagnostics import ProgressBar
    import dask

    sys.path.extend([os.environ["fawa"], os.environ["tools"]])
    import xr_tools as xrt
    from xr_qgpv import match_qgpv_grid

    # if string isn't consecutive group of months, just return all 12
    # will return first month if ambiguous (e.g., J/M/A)
    def get_month_inds(ssn: str) -> List[int]:
        ssn_start = (2 * "JFMAMJJASOND").find(ssn)
        if ssn_start == -1:
            return list(range(1, 13))
        else:
            return [(i + ssn_start) % 12 + 1 for i in range(len(ssn))]

    # file picker
    def get_file_list(
        dir: pathlib.Path,
        years: Optional[List[int]] = None,
        months: Optional[Union[List[int], str]] = None,
        var: str = "",
        stem: str = "nc",
    ):
        if isinstance(months, str):
            months = get_month_inds(months)
        elif months is None:
            months = list(range(1, 13))

        file_list = []
        if var != "":
            var = "*" + var
        for f in dir.glob(f"{var}*.{stem}"):
            datestr = f.name.split(".")[-2]
            yr = int(datestr[:4])
            mn = int(datestr[4:6])
            if years is not None:
                if yr in years:
                    if mn in months:
                        file_list.append(f.absolute())
            else:
                if mn in months:
                    file_list.append(f.absolute())
        if file_list == []:
            raise RuntimeError("No files found with given criteria")
        file_list.sort()
        return file_list

    # since we need to interpolate to PV grid first, then we want to subset data
    # we need to include some points on the boundaries of our selection
    # so that data at the edges isn't lost. This way we don't have to interpolate
    # all of the data (for performance) but we get the proper domain
    def expand_subset(sub, da):
        exp_sub = {}
        for c in sub:
            if isinstance(sub[c], slice):
                sstart = (
                    sub[c].start if sub[c].start is not None else int(da[c][0].values)
                )
                sstop = (
                    sub[c].stop if sub[c].stop is not None else int(da[c][-1].values)
                )
                bnds = [sstart, sstop]
            else:
                bnds = [sub[c], sub[c]]
            ibnds = da.get_index(c).get_indexer(bnds, method="nearest")
            lshift = -2 if ibnds[0] > 1 else -ibnds[0]
            rshift = 3 if ibnds[-1] < da[c].size - 2 else da[c].size - ibnds[-1]
            ibnds += np.array([lshift, rshift])
            exp_sub[c] = slice(*ibnds.tolist())
        return exp_sub

    # older versions of cartopy don't have threshold on LambertConformal
    # so we need subclass in some cases

    # modify lambert projection to use variable threshold
    # rather than fixed. default value below is the fixed value
    # may need to add threshold.setter
    class LambertAdjusted(ccrs.LambertConformal):
        def __init__(self, **kwargs):
            self._threshold = 1e5
            super(LambertAdjusted, self).__init__(**kwargs)

        @property
        def threshold(self):
            return self._threshold

    def lamproj(cent_lon):
        return ccrs.LambertConformal(central_longitude=cent_lon)
        # return LambertAdjusted(central_longitude=cent_lon)

    # May want to add VINT NAM/SAM for validation
    # var specifies type of dataset (filename)
    # dvar specifies variable within dataset (sometimes only one)
    # units is a formatted unit string for figs
    # subset is geographic region of focus
    # proj is if using special (not PlateCarree/no proj) projection
    mode_atts = {
        "NAM": {
            "var": "U",
            "dvar": "U",
            "units": "m/s",
            "proj": None,
            "subset": {"lat": slice(5.0, 85.0), "lev": slice(None, 100.0)},
        },
        "SAM": {
            "var": "U",
            "dvar": "U",
            "units": "m/s",
            "proj": None,
            "subset": {"lat": slice(-85.0, -5.0), "lev": slice(None, 100.0)},
        },
        "NBAM": {
            "var": "EKE",
            "dvar": "EKE",
            "units": "J/kg",
            "proj": None,
            "subset": {"lat": slice(5.0, 85.0), "lev": slice(None, 100.0)},
        },
        "SBAM": {
            "var": "EKE",
            "dvar": "EKE",
            "units": "J/kg",
            "proj": None,
            "subset": {"lat": slice(-85.0, -5.0), "lev": slice(None, 100.0)},
        },
        "FAWA_NH": {
            "var": "LWA_budget",
            "dvar": "Ae",
            "units": "m/s",
            "proj": None,
            "subset": {"lat": slice(5.0, 85.0), "lev": slice(900.0, 100.0)},
        },
        "FAWA_SH": {
            "var": "LWA_budget",
            "dvar": "Ae",
            "units": "m/s",
            "proj": None,
            "subset": {"lat": slice(-85.0, -5.0), "lev": slice(900.0, 100.0)},
        },
        "LWA500_NA": {
            "var": "LWA_budget",
            "dvar": "AeL",
            "units": "m/s",
            "proj": lamproj(-25.0),
            "subset": {
                "lat": slice(20.0, 85.0),
                "lon": slice(-90.0, 40.0),
                "lev": 500.0,
            },
        },
        "LWA250_NA": {
            "var": "LWA_budget",
            "dvar": "AeL",
            "units": "m/s",
            "proj": lamproj(-25.0),
            "subset": {
                "lat": slice(20.0, 85.0),
                "lon": slice(-90.0, 40.0),
                "lev": 250.0,
            },
        },
        "NAO": {
            "var": "SLP",
            "dvar": "SLP",
            "units": "hPa",
            "proj": lamproj(-35.0),
            # "subset": {"lat": slice(20.0, 85.0), "lon": slice(-90.0, 40.0)},
            "subset": {"lat": slice(20.0, 70.0), "lon": slice(-100.0, 30.0)},
        },
        "UNAO": {
            "var": "U",
            "dvar": "U",
            "units": "m/s",
            "proj": lamproj(-35.0),
            # "subset": {"lat": slice(15.0, 75.0), "lon": slice(-100.0, 30.0)},
            "subset": {"lat": slice(20.0, 70.0), "lon": slice(-100.0, 30.0)},
        },
        "AO": {
            "var": "H",
            "dvar": "H",
            "units": "m",
            "proj": ccrs.Orthographic(0.0, 90.0),
            "subset": {"lat": slice(20.0, None), "lev": 1000.0},
        },
        "AAO": {
            "var": "H",
            "dvar": "H",
            "units": "m",
            "proj": ccrs.Orthographic(0.0, -90.0),
            "subset": {"lat": slice(None, -20.0), "lev": 700.0},
        },
    }

    calc = True
    # calc = False
    dask.config.set(num_workers=6)  # ,memory_limit=f'{NCORES*14:d}G')

    # plot = True
    plot = False
    plot_ssn = "ann"

    # saving = True
    saving = False

    # only import plotters if plotting, helpful for broken screens
    if plot:
        # problem using Qt backend on quartz
        import matplotlib

        matplotlib.use("TkAgg")
        import matplotlib.pyplot as plt

    # all determined by mode, mode must be in mode_atts
    # mode = "SAM"
    mode = "UNAO"

    # freq = 'monthly'
    freq = "6hrly"
    # freq = "daily"
    years = list(range(1980, 2024))
    # years = list(range(2005, 2020))
    do_filt = False
    # do_filt = True
    filtype = "hp"
    ntimes = 60  # np.array([60.,10.]) #low freq cut, high freq cut
    do_vint = True
    # do_vint = False
    do_zm = True
    # do_zm = False

    # determines number of EOFs to keep, EOFs explaining less
    # % variance than this are discarded; no more than 100 kept
    var_thresh = 0.05

    # set some defaults
    is_daily = freq == "6hrly"
    var = mode_atts[mode]["var"]
    dvar = mode_atts[mode]["dvar"]
    if is_daily:
        if do_vint:
            if var == "U":
                if mode == "UNAO":
                    var += "_NABAR_VINT"
                else:
                    var = var + "_BAR_VINT"
                    dvar = dvar + "_vint"
        elif do_zm:
            if mode == "UNAO":
                var += "_NABAR"
            else:
                var = var + "_BAR"

    logging.basicConfig(level=logging.INFO)
    logging.info(mode)
    if calc:
        out_list = []
        root = pathlib.Path(os.environ["merra2"])
        fd = root / f"{freq}/{var}"
        fd.stat()
        # need to filter certain datasets to ensure only desired files
        name_filt = ".testnan." if "LWA_" in var else ""
        # find all needed files
        infiles = get_file_list(fd, years=years, var=name_filt, stem="nc")
        f0 = infiles[0].name

        # need to match with LWA grid, but first expand selection
        # so data at boundaries isn't lost
        sub = mode_atts[mode]["subset"]
        sub_slices = {c: sub[c] for c in sub if isinstance(sub[c], slice)}
        sub_singles = {c: sub[c] for c in sub if c not in sub_slices}
        if is_daily:
            if do_vint and ("lev" in sub_slices):
                sub_slices.pop("lev")
            if do_zm and ("lon" in sub_slices):
                sub_slices.pop("lon")

        # open
        ds0 = xr.open_dataset(infiles[0], use_cftime=True, chunks={})
        exp_sub = expand_subset(sub_slices, ds0)
        mfkwargs: OpenParams = dict(
            parallel=True,
            combine="nested",
            data_vars="minimal",
            coords="minimal",
            compat="override",
            join="override",
            concat_dim="time",
            use_cftime=True,
            chunks={"time": 128},
        )
        if mode in ["UNAO", "NAO"]:
            if mode == "UNAO":
                if do_vint:
                    file = (
                        "MERRA2_100.inst6_3d_ana_Np.U_NABAR_VINT.19800101_20231231.nc"
                    )
                else:
                    file = "MERRA2_100.inst6_3d_ana_Np.U_NABAR.19800101_20231231.nc"
            else:
                file = "MERRA2.instD_3d_ana_Np.SLP.198001_202312.nc"

            ds = xr.open_dataset(fd.parent / file).isel(exp_sub).squeeze(drop=True)
        else:
            ds = xr.open_mfdataset(infiles, **mfkwargs).isel(exp_sub).squeeze(drop=True)
            if sub_singles:
                ds = ds.sel(sub_singles, method="nearest").squeeze(drop=True)

        # AeL must be calculated
        if dvar == "AeL":
            ann_da = ds["AeLp"] - ds["AeLm"]
        else:
            ann_da = ds[dvar]

        # pressure data needs to be in hPa
        if var == "SLP" or var == "PS":
            ann_da /= 100.0
        # some monthly vars need zonal averaging
        if do_vint and not is_daily:
            ann_da = xrt.vint(ann_da)
        if do_zm:
            if not is_daily:
                ann_da = xrt.area_ave(ann_da, dims="lon")
            elif do_vint and mode not in ["UNAO", "SAM"]:
                ann_da = xrt.area_ave(ann_da, dims="lon")

        sp_coords = [d for d in ann_da.dims if d != "time" and ann_da[d].size > 3]
        roll_lon = False if ("lon" in sub) or do_zm else True
        # match_qgpv_grid
        ann_da = match_qgpv_grid(ann_da, sort_dims=sp_coords, roll_lon=roll_lon).sel(
            sub_slices
        )

        # output location
        odir = root.joinpath(f"{freq}/EOFs/")
        odir.mkdir(exist_ok=True)
        outnc = odir.joinpath(
            ".".join(f0.split(".")[:-3] + [f"{mode}_{ann_da.ndim - 1}D"])
            + f".ONDJFMA.{years[0]}_{years[-1]}.nc"
        )

        # all data must be loaded before EOF
        with ProgressBar():
            ann_da = ann_da.load()

        # compute climatology
        if plot:
            if is_daily:
                ssn_clim: List[xr.DataArray] = [
                    ann_da.groupby("time.season").mean("time")
                ]
                ann_clim = ann_da.mean("time").expand_dims({"season": ["ann"]})
                clim = xr.concat([*ssn_clim, ann_clim], dim="season")
            else:
                dpm = ann_da.time.dt.days_in_month
                weights = (dpm / dpm.sum("time")).astype(ann_da.dtype)
                ann_clim = (
                    ann_da.weighted(weights)
                    .mean("time")
                    .expand_dims({"season": ["ann"]})
                )
                ssn_clim = []
                for ssn in ["DJF", "JJA", "MAM", "SON"]:
                    ssn_da = ann_da.isel(time=ann_da.groupby("time.season").groups[ssn])
                    dpm = ssn_da.time.dt.days_in_month
                    weights = (dpm / dpm.sum("time")).astype(ann_da.dtype)
                    ssn_clim.append(
                        ssn_da.weighted(weights)
                        .mean("time")
                        .expand_dims({"season": [ssn]})
                    )
                clim = xr.concat([*ssn_clim, ann_clim], dim="season")

        # clean up daily data
        if is_daily:
            # resample to daily
            # ann_da = ann_da.resample(time="1D").mean("time")
            # filter
            if do_filt:
                ann_da = xfilt(ann_da, ntimes=ntimes, filtype=filtype)
                outnc = odir.joinpath(outnc.name.replace(mode, mode + "_" + filtype))

        for ssn in ["ONDJFM"]:
            # for ssn in ["ann", "DJF", "MAM", "JJA", "SON", "SONDJFMAM"]:
            # for ssn in ["ann", "DJF", "MAM", "JJA", "SON", "MAMJJASON"]:
            logging.info(ssn)

            if ssn != "ann":
                da = xrt.sel_season(ann_da, ssn)
            else:
                da = ann_da

            # compute EOFs
            PCs, EOFs, vrnce = calc_EOF(
                da,
                n=100 if da.time.size > 100 else da.time.size,
                remove_ENSO=mode == "UNAO",
            )

            # add attrs and merge
            EOFs.attrs["units"] = mode_atts[mode]["units"]
            PCs = PCs.expand_dims(season=[ssn])
            EOFs = EOFs.expand_dims(season=[ssn])
            vrnce = vrnce.expand_dims(season=[ssn])
            out_list.append(xr.merge([PCs, EOFs, vrnce]))

        # join seasonal EOFs
        outds = xr.concat(out_list, dim="season")
        # discard minor EOFs
        keep_n = outds.vrnce.where(outds.vrnce >= var_thresh, drop=True).pcrank.size
        outds = outds.isel(pcrank=slice(None, keep_n))
        # add attrs
        tm_stmp = tm.strftime("%B %d %Y %H%MZ", tm.gmtime())
        outds.attrs = {"history": "computed by calc_EOF on " + tm_stmp}
        time_enc = xr.open_dataset(infiles[0], use_cftime=True, chunks={}).time.encoding
        time_enc["calendar"] = (
            time_enc["calendar"] if "calendar" in time_enc else "gregorian"
        )
        outds.time.encoding = {att: time_enc[att] for att in ["units", "calendar"]}
        # write to file
        outds.to_netcdf(outnc)

    if plot:
        ssn = plot_ssn
        logging.info("plotting " + ssn)

        # if already computed, don't need to reopen
        if calc:
            pds = outds.sel(season=ssn)
            clim = clim.sel(season=ssn)
        # if not pre-calculated, need to open from file
        else:
            odir = pathlib.Path(os.environ["merra2"]) / f"{freq}/EOFs/"
            if do_filt:
                outnc = next(odir.glob(f"*.{mode}_{filtype}.{years[0]}_{years[-1]}.nc"))
            else:
                outnc = next(odir.glob(f"*.{mode}_2D.{years[0]}_{years[-1]}.nc"))
            pds = xr.open_dataset(outnc, use_cftime=True).sel(season=ssn)

            # also need to get climatology, note not all exist
            cdir = pathlib.Path(os.environ["merra2"]) / "stats/"
            if ("_BAR" in var) or ("_VINT" in var):
                var = var.split("_")[0]
                if "_vint" in dvar:
                    dvar = dvar.split("_")[0]
            cnc = next(cdir.glob(f"*.{var}.{years[0]}_{years[-1]}.nc"))
            cds = xr.open_dataset(cnc)  # .sel(season=ssn if ssn != "ann" else "annual")
            # LWA must be computed
            if dvar != "AeL":
                clim = cds[dvar]
            else:
                clim = cds["AeLp"] - cds["AeLm"]
            # match same geographic region as EOFs
            clim = clim.sel(mode_atts[mode]["subset"])
            if var == "SLP" or var == "PS":
                clim = clim / 100.0
            # some vars need zonal averaging
            if var == "U" or var == "EKE":
                if do_vint:
                    clim = xrt.vint(clim)
                else:
                    clim = xrt.area_ave(clim, dims="lon")

        # smooth and resample PCs
        if ssn == "ann":
            nsmooth = 5
            sPC = pds.PC.resample(time="1MS").mean("time")
            sPC = sPC.rolling(
                time=nsmooth,
                min_periods=np.ceil(nsmooth / 2.0).astype("int"),
                center=True,
            ).mean("time", skipna=True)
            PCdesc = f"{nsmooth}-month rolling mean"
        else:
            sPC = pds.PC.resample(time="QS-DEC").mean("time")
            # re-sampling introduces nans for in-between seasons, remove
            sPC = sPC.where(np.isfinite(sPC), drop=True)
            PCdesc = f"{ssn} mean"

        norm = sPC.std("time")
        sPC /= norm
        sEOF = pds.EOF * norm
        # plot
        for i in range(2):
            fig, spax, tax = plot_EOF(
                sEOF.isel(pcrank=i),
                sPC.isel(pcrank=i),
                clim=clim,
                # proj=ccrs.PlateCarree(),
                proj=mode_atts[mode]["proj"],
                units=mode_atts[mode]["units"],
                # set_global=True,
            )
            # add titles
            varpct = pds.vrnce.isel(pcrank=i).squeeze().values * 100.0
            spax.set_title(f"EOF {i+1}; variance explained = {varpct:.1f}%")
            tax.set_title(f"PC {i+1}; {PCdesc}")
            fig.suptitle(f"{mode}, {ssn}")

            # save figures or show
            if saving:
                yearstr = f"{years[0]}_{years[-1]}" if not is_daily else ""
                odir = pathlib.Path(
                    os.environ["HOME"] + "/projects/CLD_LWA/MERRA2_figs/EOF/"
                )
                os.makedirs(odir, exist_ok=True)
                fig.savefig(odir / f"{mode}_2D_EOF{i+1}.{freq}.{plot_ssn}.png")
            else:
                plt.show()
