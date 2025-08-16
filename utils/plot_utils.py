from typing import Sequence, Optional
from string import ascii_lowercase as alphabet
import matplotlib.pyplot as plt
from matplotlib.patches import Rectangle
from matplotlib.transforms import offset_copy
import numpy as np
from scipy.stats import gaussian_kde
from copy import copy
import os
from pathlib import Path

Num = float | int


def label_panels(
    self: plt.Figure, hpad: float = 0.0, wpad: float = 0.0, **kwargs
) -> list[plt.Text]:
    """
    add method for subpanel labelling

    Parameters
    ----------
    self : plt.Figure
        the figure to add
    hpad : float, optional
        vertical label padding, in axes units, by default 0.0. positive up
    wpad : float, optional
        horizontal label padding, in axes units, by default 0.0. positive left
    **kwargs
        passed to plt.text()

    Returns
    -------
    list[matplotlib.Text]
        list of matplotlib label artists
    """

    kwargs.setdefault("fontsize", 9)
    kwargs.pop("transform", None)
    kwargs.setdefault("weight", "bold")
    kwargs.setdefault("ha", "right")
    kwargs.setdefault("va", "bottom")
    labs: list[plt.Text] = []
    for lab, ax in zip(alphabet, self.axes):
        labs.append(
            ax.text(
                -0.01 - wpad, 1.02 + hpad, lab + ")", transform=ax.transAxes, **kwargs
            )
        )
    return labs


# overriding for SVG saving
OLDSAVEFIG = copy(plt.Figure.savefig)


def svg_savefig(self, *args, **kwargs):
    savepath = args[0]
    args = args[1:] if len(args) > 1 else tuple()
    kwargs.pop("format", None)
    if isinstance(savepath, Path):
        savepath = savepath.parent / f"svgs/{savepath.stem}.svg"
    else:
        savedir, fname = os.path.split(savepath)
        savepath = os.path.join(
            savedir, "svgs", ".".join(fname.split(".")[:-1] + ["svg"])
        )
    with plt.rc_context({"svg.fonttype": "none"}):
        OLDSAVEFIG(self, savepath, *args, format="svg", **kwargs)


def tufte_range(
    xticks: Sequence[Num],
    yticks: Sequence[Num],
    ax: Optional[plt.Axes] = None,
    x_up: bool = False,
    axpad: Num = 6,
    aspect: float = 1.0,
    grid: bool = False,
):
    """
    create a rangeplot a la Tufte's Visual Display of Quantitative Information

    Parameters
    ----------
    xticks : Sequence[Num]
        the location of ticks along the x-axis
    yticks : Sequence[Num]
        the location of ticks along the y-axis
    ax : plt.Axes, optional
        an existing axis for creating the plot. If not provided, one will be created
    x_up : bool, optional
        whether to move the bottom axis to the top, by default False
    axpad : Num, optional
        distance between axes and canvas in points, by default 6
    aspect : float, optional
        aspect ratio, by default 1.0
    grid : bool, optional
        whether to add gridlines, by default False
    """

    if ax is None:
        ax = plt.gca()
    fig = ax.get_figure(root=True)
    if fig is None:
        fig = plt.gcf()
    figw, figh = fig.get_size_inches()

    xmin, xmax = xticks[:: len(xticks) - 1]
    ymin, ymax = yticks[:: len(yticks) - 1]
    ax.set_xlim(xmin, xmax)
    ax.set_ylim(ymin, ymax)
    width = xmax - xmin
    height = ymax - ymin
    if ax.get_yscale() == "log":
        height = np.log10(ymax) - np.log10(ymin)
    if ax.get_xscale() == "log":
        width = np.log10(ymax) - np.log10(ymin)
    ax.set_aspect(width / height * aspect)

    def shift_transform(x: Num, y: Num, dx: Num, dy: Num) -> tuple[float, float]:
        if aspect < 1.0:
            dy /= aspect
        else:
            dx *= aspect
        if figh > figw:
            dy *= figh / figw
        else:
            dx *= figw / figh
        shift_dxdy = (
            offset_copy(ax.transData, fig, dx, dy, units="points")
            + ax.transData.inverted()
        )
        return shift_dxdy.transform((x, y)).tolist()

    left, bot = shift_transform(xmin, ymin, -axpad, -(2 if x_up else axpad))
    right, top = shift_transform(xmax, ymax, 2, (axpad if x_up else 2))

    ax.set_xlim(left, right)
    ax.set_ylim(bot, top)

    patch_left, patch_bot = shift_transform(xmin, ymin, -1, -1)
    patch_right, patch_top = shift_transform(xmax, ymax, 1, 1)
    ax.add_patch(
        Rectangle(
            (patch_left, patch_bot),
            patch_right - patch_left,
            patch_top - patch_bot,
            ec="none",
            fc="gray",
            alpha=0.07,
            transform=ax.transData,
        )
    )
    tick_params = {"direction": "inout", "length": 6, "top": True, "right": True}
    for bnds, loc in [
        ((xmin, xmax), "right"),
        ((ymin, ymax), "bottom" if x_up else "top"),
    ]:
        if (bnds[0] < 0) and (bnds[1] > 0):
            ax.spines[loc].set_position("zero")
            if grid:
                tick_params.update({loc: False})
        else:
            ax.spines[loc].set_visible(False)
            tick_params.update({loc: False})
    if x_up:
        tick_params.update({"labelbottom": False, "labeltop": True})

    ax.tick_params(**tick_params)  # type: ignore
    ax.spines["left"].set_bounds(ymin, ymax)
    ax.spines["right"].set_bounds(ymin, ymax)
    ax.spines["top"].set_bounds(xmin, xmax)
    ax.spines["bottom"].set_bounds(xmin, xmax)

    ax.set_xticks(xticks)
    ax.set_yticks(yticks)
    if grid:
        ygrid = np.array(yticks[1:-1])[~np.isclose(yticks[1:-1], 0)]
        xgrid = np.array(xticks[1:-1])[~np.isclose(xticks[1:-1], 0)]
        ax.hlines(ygrid, patch_left, patch_right, colors="w", lw=0.75)
        ax.vlines(xgrid, patch_bot, patch_top, colors="w", lw=0.75)


def colorscatter(self: plt.Axes, x: np.ndarray, y: np.ndarray, **kwargs):
    xy = np.vstack([x, y])
    zz = gaussian_kde(xy)(xy)
    idx = zz.argsort()
    kwargs.setdefault("s", 10)
    return self.scatter(x[idx], y[idx], c=zz[idx], **kwargs)
