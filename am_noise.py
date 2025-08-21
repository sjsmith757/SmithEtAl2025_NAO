#!/usr/bin/env python
# coding: utf-8
from argparse import ArgumentParser
from pathlib import Path
import numpy as np
import matplotlib.pyplot as plt
from matplotlib.ticker import NullLocator
from typing import Optional
from functools import partial
import xarray as xr
from cycler import cycler
from scipy.linalg import expm, sqrtm
from utils.ARFeedbackModel import ARFeedbackModel
from utils.plot_utils import tufte_range
from tqdm import tqdm
from multiprocessing.pool import ThreadPool


def projmag(args: tuple[np.ndarray, np.ndarray], axis=1) -> np.ndarray:
    X, e = args
    Xflat = X.swapaxes(axis, 0).reshape(X.shape[axis], -1)
    eflat = e.swapaxes(axis, 0).reshape(e.shape[axis], -1)
    return (
        np.abs((Xflat * eflat.conj()).sum(axis=-1))
        / np.linalg.norm(eflat, axis=-1)
        / np.linalg.norm(Xflat, axis=-1)
    )


def boot_int(
    f: np.ndarray,
    o: np.ndarray,
    nsamps: int = 2000,
    samp_size: int = 10000,
    alpha: float = 0.05,
) -> np.ndarray:
    # acc_samps = np.zeros((nsamps, f.shape[1]))
    inds = np.random.default_rng().choice(f.shape[0], size=(nsamps, samp_size))
    with ThreadPool(6) as pool:
        acc_samps = np.stack(
            list(
                tqdm(
                    pool.imap_unordered(
                        projmag, zip(f[inds], o[inds]), chunksize=nsamps // 100
                    ),
                    total=nsamps,
                )
            ),
            axis=0,
        )
    return np.percentile(acc_samps, q=[100 * alpha / 2, 100 - (50 * alpha)], axis=0)


def TCpred(
    model: ARFeedbackModel, lag: int, samp: Optional[slice | np.ndarray] = None
) -> np.ndarray:
    if samp is None:
        samp = slice(None)
    X = np.cov(model.z[samp, :], rowvar=False)
    A = model.B - np.diag(1 / model.tau)
    taus = np.arange(lag * model.nstep + 1.0) / model.nstep
    Ahat = np.linalg.pinv(sqrtm(X)) @ A @ sqrtm(X)
    pred_list = []
    for t in taus:
        s = np.linalg.svd(expm(Ahat * t))[1]
        pred_list.append((s**2).mean())
    return np.array(pred_list)


def boot_tc(model: ARFeedbackModel, win: int, nsamps=2000, samp_size=10000, alpha=0.05):
    pred_samps = np.zeros((nsamps, win * model.nstep + 1))
    for i in tqdm(range(nsamps)):
        inds = np.random.default_rng().choice(model.time.size, size=samp_size)
        pred_samps[i] = TCpred(model, win, samp=inds)
    return np.percentile(pred_samps, q=[100 * alpha / 2, 100 - (50 * alpha)], axis=0)


def str_formatter(x, _pos, places=3):
    return f"{np.around(x,places):.{places}f}"


if __name__ == "__main__":
    parser = ArgumentParser(description="assess NAO predictability")
    parser.add_argument(
        "-i",
        "--internal",
        action="store_true",
        help="compare prediction skill internally (following Supplemental Figure 7)",
    )
    parser.add_argument(
        "-r",
        "--recompute",
        action="store_true",
        help="overwrite the old output, if it exists. If not, this flag does nothing",
    )
    args = parser.parse_args()

    INTERNAL_SKILL = args.internal
    RECOMPUTE = args.recompute
    CODEDIR = Path(__file__).parent
    fd = CODEDIR.parent / "data/stats"
    fd.mkdir(exist_ok=True)
    outnc = (
        fd
        / f"am_noise_model.{'internal_' if INTERNAL_SKILL else ''}predictive_skill.nc"
    )
    outnc.parent.mkdir(exist_ok=True)

    if not outnc.exists() or RECOMPUTE:
        ndays = 365 * 500
        tau = np.array([7.2, 7.3])
        Bprop = np.array([[0.0516, 0.0349], [-0.061, 0.0189]])
        eigA = np.linalg.eig(Bprop - np.diag(1 / tau))[0]
        Bstat = np.diag(eigA.real) + np.diag(1 / tau)
        Bstat2 = np.array([[0.0441, 0], [0, -0.0099]])

        noise_model1 = ARFeedbackModel(noise_scale=0.5)  # rng_seed=30417)
        u_syn = noise_model1.generate_synth_wind(
            Bprop, tau, ndays, var_ratio=0.395 / 0.347, steps_per_day=4, ny=61
        )

        noise_model3 = ARFeedbackModel(noise_scale=0.5)  # rng_seed=30417)
        u_syn3 = noise_model3.generate_synth_wind(
            Bstat2,
            tau,
            ndays,
            var_ratio=noise_model1._var_ratio,
            steps_per_day=4,
            ny=61,
        )
        models = [noise_model1, noise_model3]
        if INTERNAL_SKILL:
            noise_model2 = ARFeedbackModel(noise_scale=0.5)  # rng_seed=30417)
            u_syn2 = noise_model2.generate_synth_wind(
                Bstat, tau, ndays, var_ratio=2.0, steps_per_day=4, ny=61
            )
            models.append(noise_model2)
        print("decay timescales:", *[model.period for model in models])
        print("periods:", *[model.decay_scale for model in models])

        N = 50000
        win = 28

        nstep = noise_model1.nstep
        p1 = np.zeros((N, win * nstep + 1, 2))
        p3 = np.zeros_like(p1)
        a1 = np.zeros_like(p1)
        a3 = np.zeros_like(p1)
        if INTERNAL_SKILL:
            p2 = np.zeros_like(p1)
            a2 = np.zeros_like(p1)
        rng = np.random.default_rng()
        for i in range(N):
            ti = (rng.choice(ndays - (2 + win)) + 2) * nstep
            tf = ti + win * nstep + 1
            a1[i] = noise_model1.z[ti:tf]
            p1[i] = noise_model1.predict(tf / nstep, t0=ti / nstep)
            a3[i] = noise_model3.z[ti:tf]
            if INTERNAL_SKILL:
                a2[i] = noise_model2.z[ti:tf]
                p2[i] = noise_model2.predict(tf / nstep, t0=ti / nstep)
                p3[i] = noise_model3.predict(tf / nstep, t0=ti / nstep)
            else:
                p3[i] = noise_model3.predict(win + 1 / nstep, 0, z0=noise_model1.z[ti])

        acc1 = projmag((p1, a1))
        bounds1 = boot_int(p1, a1)
        acc3 = projmag((p3, a3 if INTERNAL_SKILL else a1))
        bounds3 = boot_int(p3, a3 if INTERNAL_SKILL else a1)

        tc1 = TCpred(noise_model1, win)
        tcbound1 = boot_tc(noise_model1, win)
        tc3 = TCpred(noise_model3, win)
        tcbound3 = boot_tc(noise_model3, win)

        cases = ["case1", "case3"]
        accbndmeds = [(bounds1, acc1), (bounds3, acc3)]
        tcbndmeds = [(tcbound1, tc1), (tcbound3, tc3)]
        if INTERNAL_SKILL:
            acc2 = projmag((p2, a2))
            bounds2 = boot_int(p2, a2)
            tc2 = TCpred(noise_model2, win)
            tcbound2 = boot_tc(noise_model2, win)
            cases.append("case2")
            accbndmeds.append((bounds2, acc2))
            tcbndmeds.append((tcbound2, tc2))

        ds = xr.Dataset(
            {
                var: xr.DataArray(
                    np.stack(
                        [
                            np.concatenate([bnd, med[None, ...]], axis=0)
                            for (bnd, med) in bndmeds
                        ],
                        axis=-1,
                    ),
                    dims=("quantile", "lag", "case"),
                    coords={
                        "quantile": [0.025, 0.975, 0.5],
                        "lag": np.arange(bndmeds[0][1].size) / 4,
                        "case": cases,
                    },
                )
                for var, bndmeds in [("tc", tcbndmeds), ("acc", accbndmeds)]
            }
        )

        ds.to_netcdf(outnc)

    else:
        ds = xr.open_dataset(outnc)

    # prep dataset
    colors = ["#FBB33D", "#4E389E"]
    if INTERNAL_SKILL:
        colors.append("#576069")
    ds["color"] = ("case", colors)
    ds.tc.attrs["long_name"] = "NAO Predictive Information"
    ds.acc.attrs["long_name"] = "Prediction Skill (ACC)"
    plt.rcParams["axes.prop_cycle"] = cycler(color=ds.color.values)

    # estimate some good ticks
    base_yticks = []
    for i in range(3):
        base_yticks.extend(np.round(np.array([0.5, 1]) * 10 ** (i - 2), 8).tolist())
    base_xticks = np.arange(0, ds.lag[-1] + 0.1, 7).tolist()

    # plotting loop
    fig, axs = plt.subplots(2, 1, figsize=(6.5, 6.5), dpi=300)
    ax: plt.Axes
    for ax, var, panlab in zip(axs, ["tc", "acc"], "ab"):
        da = ds[var]

        # set the ticks
        damin: float = da.min().item()
        if INTERNAL_SKILL:
            xticks = base_xticks
            yticks = [tick for tick in base_yticks if tick >= damin] + [damin]
            if var == "acc":
                yticks.append(0.25)
        else:
            # important ticks first
            lag10 = 10 if var == "tc" else 20
            tenfolds = -da.lag.sel(lag=lag10) / np.log10(
                da.sel(lag=lag10, quantile=0.5)
            )
            xticks = tenfolds.values.tolist()
            ymins = da.sel(quantile=0.5).min("lag")
            yticks = ymins.values.tolist()
            # then add base ticks if they aren't near important ones
            for tick in base_xticks:
                if not np.isclose(tenfolds, tick, atol=0.5).any():
                    xticks.append(tick)
            for tick in base_yticks + [damin]:
                if not np.isclose(ymins, tick, rtol=0.2).any():
                    if tick >= damin:
                        yticks.append(tick)
        xticks.sort()
        yticks.sort()

        # set up Tufte plot
        ax.set_yscale("log")
        ax.yaxis.set_minor_locator(NullLocator())
        tufte_range(xticks, yticks, ax=ax, aspect=0.35, grid=True)
        hs = da.sel(quantile=0.5).plot(
            ax=ax, hue="case", zorder=2.5, _labels=False, add_legend=False
        )
        for case in ds.case:
            bnds = da.sel(quantile=[0.025, 0.975], case=case).transpose("quantile", ...)
            ax.fill_between(ds.lag, *bnds, alpha=0.25, ec="none", zorder=3)

        # formatting
        ax.yaxis.set_major_formatter(str_formatter)
        ax.xaxis.set_major_formatter(partial(str_formatter, places=1))
        ax.tick_params("both", labelsize=8.5)
        ax.set_xlabel("[days]", size=9)
        ax.text(-0.07, 1.1, panlab, transform=ax.transAxes, size=10, weight="bold")
        ax.set_title(da.attrs["long_name"], size=11)

        # color data ticks
        if not INTERNAL_SKILL:
            for axis, data_ticks, tol in [
                (ax.xaxis, tenfolds, 0.05),
                (ax.yaxis, ymins, 0.0005),
            ]:
                for lab in axis.get_ticklabels():
                    for tick in data_ticks:
                        if np.isclose(tick, float(lab.get_text()), atol=tol):
                            lab.set_weight("bold")
                            lab.set_color(ds.color.sel(case=tick.case).item())

    # legend
    labels = ["propagating (actual)", "non-propagating (classical)"]
    if INTERNAL_SKILL:
        labels.append("same eigenvalue")
    fig.legend(
        handles=hs, labels=labels, fontsize=9, ncol=len(labels), loc="lower center"
    )
    plt.tight_layout()
    plt.subplots_adjust(hspace=0.08, bottom=0.08)
    od = CODEDIR.parent / f"results/{'supp' if INTERNAL_SKILL else 'paper'}_NAO_figs"
    od.mkdir(exist_ok=True)
    plt.savefig(od / f"NAO{'_internal' if INTERNAL_SKILL else ''}_predictability.png")
