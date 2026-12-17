"""Plotting shared by parallell_monochromatic_sim.py and cone_polychromatic_sim.py.

Each script runs its own simulation and hands the results to these functions in one layout:
    img     true mu map (n, n) [1/mm]; spectrum-weighted for polychromatic runs
    recon   reconstructed mu map (n, n) [1/mm]
    sino    line integrals, int mu dl, shape (n_det, n_angles), dimensionless
    I       transmitted intensity I/I0, shape (n_det, n_angles)
    theta   projection angles [deg]
Call init(__file__) once at the top of the script's main block.
"""
import os
from datetime import datetime
from pathlib import Path

import matplotlib
import matplotlib.ticker
matplotlib.use("Agg")                      # save figures only, never open windows
import matplotlib.pyplot as plt
from matplotlib.colors import ListedColormap
from matplotlib.patches import Patch
import numpy as np
from scipy.ndimage import binary_erosion, distance_transform_edt

from samples_2D import NAMES, LABEL, mu, mass_att

plt.rcParams.update({"font.size": 11, "axes.titlesize": 12, "figure.dpi": 100})

# One colour per material, shared by every plot; anything not listed is black
MATERIAL_COLORS = {"vacuum": "white", "sandstone": "#d2b48c", "hydrate": "#d62728",
                   "water": "#1f77b4", "ice": "#17becf", "CO2 gas": "#c2c0b9",
                   "iron": "#2b2b2b", "bone": "#9467bd", "aluminium": "#8c8c8c"}
DASHED = {"ice"}                           # dashed in the mu plot so ice shows on top of water
LABEL_CMAP = ListedColormap([MATERIAL_COLORS.get(name, "black") for name in NAMES])

MU_LABEL = r"$\mu$ [1/mm]"
DMU_LABEL = r"$\Delta\mu$ [1/mm]"

FIG_DIR = None
SHOW = False


# ---------------------------------------------------------------- setup and helpers

FIG_DIR = None


def init(script_file):
    """Figures go to figures/<script name>/<date_time>/ next to the script."""
    global FIG_DIR
    script = Path(script_file).resolve()
    FIG_DIR = script.parent / "figures" / script.stem / datetime.now().strftime("%Y-%m-%d_%H%M")
    return FIG_DIR


def finish(fig, name):
    """Save the figure to FIG_DIR, then close it."""
    if FIG_DIR is None:
        raise RuntimeError("Call plots.init(__file__) before plotting.")
    FIG_DIR.mkdir(parents=True, exist_ok=True)
    fig.savefig(FIG_DIR / f"{name}.png", dpi=200, bbox_inches="tight")
    plt.close(fig)


def image_extent(n_pixel, pixel_size):
    """imshow extent in mm with y pointing down, like the array."""
    L = n_pixel * pixel_size
    return (0, L, L, 0)


def second_highest(img, margin=1.2):
    """vmax that skips the single brightest material, so weaker materials keep their contrast."""
    values = np.unique(img)
    return values[-2] * margin if len(values) > 2 else values[-1]


def fluid_window(mu_water, mu_hydrate, margin=0.5):
    """Grey window just around water and hydrate. margin is how far it reaches past
    the two values, in units of their difference."""
    lo, hi = sorted((mu_water, mu_hydrate))
    d = hi - lo
    return lo - margin * d, hi + margin * d


def inner_mask(labels, name, erode=2):
    """Pixels of one material, shrunk by erode pixels along every edge. Edge pixels mix
    with their neighbours (partial volume), so they bias the mean of thin regions."""
    mask = labels == LABEL[name]
    return binary_erosion(mask, iterations=erode) if erode > 0 else mask


def fluid_stats(image, labels, erode=2):
    """{"water": (mean, std, n_px), "hydrate": (...)} over the inner pixels of each phase."""
    stats = {}
    for name in ("water", "hydrate"):
        values = image[inner_mask(labels, name, erode)]
        if values.size == 0:
            raise ValueError(f"No inner {name} pixels left with erode={erode}; use a smaller erode.")
        stats[name] = (values.mean(), values.std(), values.size)
    return stats


def recon_window(image, labels, erode=2, margin=0.5):
    """Narrow grey window around the water and hydrate values found in this image."""
    stats = fluid_stats(image, labels, erode)
    return fluid_window(stats["water"][0], stats["hydrate"][0], margin)


def error_metrics(recon, img, sample, erode=2):
    """RMS error over the whole image, and the hydrate-water contrast-to-noise ratio
    of the reconstruction, CNR = (mu_hydrate - mu_water) / pooled std, inner pixels only.
    CNR above 1 means hydrate stands out from water; negative means the order flipped."""
    stats = fluid_stats(recon, sample.labels, erode)
    (mw, sw, _), (mh, sh, _) = stats["water"], stats["hydrate"]
    cnr = (mh - mw) / np.sqrt((sw**2 + sh**2) / 2)
    return np.sqrt(np.mean((recon - img)**2)), cnr


def noise_label(N0):
    return "No noise" if N0 is None else f"$N_0$ = {N0:.0e}"


SIDES = {"below": (1, 0), "above": (-1, 0), "left": (0, -1), "right": (0, 1)}   # (row, col)


def label_materials(ax, labels, pixel_size, skip=("vacuum",), gap=0.08, sides=None):
    """Name each material. The largest region (the container) is labelled inside;
    every other region gets its label just outside its edge, on the side facing away
    from the image centre. gap is the space between disk edge and text [mm].
    sides overrides the side per material, e.g. {"aluminium": "below"}."""
    sides = sides or {}
    box = dict(boxstyle="round,pad=0.2", fc="white", ec="none", alpha=0.8)
    names = [i for i in np.unique(labels) if NAMES[i] not in skip]
    container = max(names, key=lambda i: np.sum(labels == i))
    centre = np.array(labels.shape) / 2

    for i in names:
        region = labels == i
        if i == container:                                   # inside, at the deepest point
            depth = distance_transform_edt(region)
            row, col = np.unravel_index(depth.argmax(), depth.shape)
            ax.text((col + 0.5) * pixel_size, (row + 0.5) * pixel_size, NAMES[i],
                    ha="center", va="center", fontsize=9, bbox=box)
            continue

        rows, cols = np.nonzero(region)
        cy, cx = rows.mean(), cols.mean()                    # disk centre [px]
        radius = np.sqrt(region.sum() / np.pi)               # equivalent disk radius [px]
        if NAMES[i] in sides:
            d = np.array(SIDES[sides[NAMES[i]]], dtype=float)
        else:
            d = np.array([cy, cx]) - centre
            d = d / np.linalg.norm(d) if np.linalg.norm(d) > 0 else np.array([0.0, 1.0])
        x = (cx + 0.5) * pixel_size + d[1] * (radius * pixel_size + gap)
        y = (cy + 0.5) * pixel_size + d[0] * (radius * pixel_size + gap)
        ha = "left" if d[1] > 0.4 else "right" if d[1] < -0.4 else "center"
        va = "top" if d[0] > 0.4 else "bottom" if d[0] < -0.4 else "center"   # y axis points down
        ax.text(x, y, NAMES[i], ha=ha, va=va, fontsize=9, bbox=box)


# ---------------------------------------------------------------- simulation results

def simu_plots(img, sino, recon, I, pixel_size, theta, tag="", window=None, vmax=None):
    """Sinogram, detector intensity and reconstruction figures.
    window = (vmin, vmax) adds a reconstruction panel with a narrow grey scale.
    vmax sets the top of the full-range grey scale (default img.max())."""
    num_proj = len(theta)
    n_pixel = img.shape[0]
    ext = image_extent(n_pixel, pixel_size)
    vmax = img.max() if vmax is None else vmax
    dtheta = theta[1] - theta[0]
    half_det = sino.shape[0] * pixel_size / 2                      # detector centred on rotation axis
    det = (np.arange(sino.shape[0]) + 0.5) * pixel_size - half_det
    ext_sino = (-dtheta / 2, theta[-1] + dtheta / 2, -half_det, half_det)

    # Sinogram
    fig, ax = plt.subplots(figsize=(5.5, 4.5))
    im = ax.imshow(sino, cmap="Greys_r", extent=ext_sino, origin="lower", aspect="auto")
    ax.set_title("Sinogram")
    ax.set_xlabel("Projection angle [deg]")
    ax.set_ylabel("Detector position [mm]")
    fig.colorbar(im, ax=ax, label=r"$\int \mu \, dl$")
    fig.tight_layout()
    finish(fig, f"{tag}_sinogram_{num_proj}")

    # Intensity on the detector for a few angles
    fig, ax = plt.subplots(figsize=(6, 4.5))
    for k in (0, len(theta) // 4, len(theta) // 2, 3 * len(theta) // 4):
        ax.plot(det, I[:, k], lw=1.2, label=f"{theta[k]:.0f}°")
    ax.set_title("Transmitted intensity on the detector")
    ax.set_xlabel("Detector position [mm]")
    ax.set_ylabel("$I/I_0$")
    ax.set_xlim(-half_det, half_det)
    ax.set_ylim(0, 1.05)
    ax.legend(title="Angle", frameon=False)
    fig.tight_layout()
    finish(fig, f"{tag}_detector_intensity_{num_proj}")

    # Reconstruction, optional narrow window, and error
    error = recon - img
    lim = np.abs(error).max()                                      # symmetric scale around zero
    n_ax = 3 if window is not None else 2
    fig, axes = plt.subplots(1, n_ax, figsize=(5 * n_ax, 4.5), sharex=True, sharey=True)

    im = axes[0].imshow(recon, cmap="Greys", vmin=0, vmax=vmax, extent=ext)
    axes[0].set_title("Reconstruction")
    fig.colorbar(im, ax=axes[0], label=MU_LABEL)

    if window is not None:
        im = axes[1].imshow(recon, cmap="Greys_r", vmin=window[0], vmax=window[1], extent=ext)
        axes[1].set_title("Reconstruction, narrow window")
        fig.colorbar(im, ax=axes[1], label=MU_LABEL)

    im = axes[-1].imshow(error, cmap="RdBu_r", vmin=-lim, vmax=lim, extent=ext)
    axes[-1].set_title(f"Error, RMS = {np.sqrt(np.mean(error**2)):.2e} 1/mm")
    fig.colorbar(im, ax=axes[-1], label=DMU_LABEL)

    for ax in axes:
        ax.set_xlabel("x [mm]")
    axes[0].set_ylabel("y [mm]")
    fig.tight_layout()
    finish(fig, f"{tag}_reconstruction_{num_proj}")


def noise_comparison(img, runs, pixel_size, tag="", window=None):
    """runs: list of (title, recon), e.g. [("No noise", r0), ("$N_0$ = 1e+04", r1)].
    Top row: reconstructions. Bottom row: errors on one shared colour scale."""
    ext = image_extent(img.shape[0], pixel_size)
    vmin, vmax = window if window is not None else (0, img.max())
    lim = max(np.percentile(np.abs(recon - img), 99.5) for _, recon in runs)   # ignore rare outliers

    fig, axes = plt.subplots(2, len(runs), figsize=(5 * len(runs), 9),
                             sharex=True, sharey=True, squeeze=False)
    for col, (title, recon) in enumerate(runs):
        error = recon - img
        im = axes[0, col].imshow(recon, cmap="Greys", vmin=vmin, vmax=vmax, extent=ext)
        axes[0, col].set_title(f"Reconstruction, {title}")
        fig.colorbar(im, ax=axes[0, col], label=MU_LABEL)
        im = axes[1, col].imshow(error, cmap="RdBu_r", vmin=-lim, vmax=lim, extent=ext)
        axes[1, col].set_title(f"Error, RMS = {np.sqrt(np.mean(error**2)):.2e} 1/mm")
        fig.colorbar(im, ax=axes[1, col], label=DMU_LABEL)
    for ax in axes[1]:
        ax.set_xlabel("x [mm]")
    for ax in axes[:, 0]:
        ax.set_ylabel("y [mm]")
    fig.tight_layout()
    finish(fig, f"{tag}_noise_comparison")


def pore_window_plot(img, recon, labels, pixel_size, erode=2, margin=0.5, tag="rock"):
    """Reference and reconstruction side by side, each on a narrow window around its own
    inner water and hydrate values, so beam-hardening offsets do not hide the hydrate."""
    ext = image_extent(img.shape[0], pixel_size)
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11, 4.5), sharex=True, sharey=True)
    for ax, im, title in ((ax1, img, "Reference"), (ax2, recon, "Reconstruction")):
        vmin, vmax = recon_window(im, labels, erode, margin)
        h = ax.imshow(im, cmap="Greys_r", vmin=vmin, vmax=vmax, extent=ext)
        ax.set_title(f"{title}\nwindow on pore fluids")
        ax.set_xlabel("x [mm]")
        fig.colorbar(h, ax=ax, label=MU_LABEL)
    ax1.set_ylabel("y [mm]")
    fig.tight_layout()
    finish(fig, f"{tag}_pore_window")


def error_plots(x, results, xlabel, fname="error_plot", top_axis=None, marks=None):
    """results: {N0: (rms_list, cnr_list)}, one curve per noise level, N0=None for no noise.
    top_axis = (label, forward, inverse) adds a second x axis on top, e.g. mean energy.
    marks = (positions, labels[, title]) draws a dashed vertical line at each position in both
    panels, e.g. the mean detected energy of each tube voltage, labelled on top of the right panel."""
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11, 4), sharex=True)

    # No noise in black, noisy runs from dark (many photons) to bright (few photons)
    noisy = sorted((N0 for N0 in results if N0 is not None), reverse=True)
    colors = {N0: plt.cm.plasma(0.15 + 0.7 * k / max(len(noisy) - 1, 1)) for k, N0 in enumerate(noisy)}
    colors[None] = "black"

    for N0 in [None] * (None in results) + noisy:
        rms_all, cnr = results[N0]
        ax1.semilogy(x, rms_all, "o-", ms=4, color=colors[N0], label=noise_label(N0))
        ax2.plot(x, cnr, "o-", ms=4, color=colors[N0])

    ax1.set_ylabel("RMS error [1/mm]")
    ax2.set_ylabel("Hydrate–water CNR")
    ax2.axhline(1, color="grey", ls="--", lw=1)
    ax2.axhline(0, color="grey", lw=0.8)
    for ax in (ax1, ax2):
        ax.set_xlabel(xlabel)
        ax.grid(True, alpha=0.3)
    ax1.legend(frameon=False, fontsize=9)
    if top_axis is not None:
        label, forward, inverse = top_axis
        ax2.secondary_xaxis("top", functions=(forward, inverse)).set_xlabel(label)
    if marks is not None:
        positions, labels = marks[:2]
        for ax in (ax1, ax2):
            for pos in positions:
                ax.axvline(pos, color="grey", ls="--", lw=0.7, alpha=0.6, zorder=0)
        # Label only lines that are far enough apart to read
        span = max(positions) - min(positions)
        last = -np.inf
        for pos, lab in zip(positions, labels):
            if pos - last >= 0.08 * span:
                ax2.text(pos, 1.01, lab, transform=ax2.get_xaxis_transform(),
                         ha="center", va="bottom", fontsize=8, color="grey")
                last = pos
        if len(marks) > 2:
            ax2.set_title(marks[2], fontsize=9, color="grey", pad=14)
    fig.tight_layout()
    finish(fig, fname)


def scan_pair_plots(kVps, kVp_results, E_means, n_angles, angle_results, tag="poly"):
    """Two figures with the kVp scan (left) next to the projection scan (right):
    one for RMS error and one for hydrate-water CNR. Both panels share the y axis.
    kVp_results and angle_results: {N0: (rms_list, cnr_list)}, as for error_plots."""
    noisy = sorted((N0 for N0 in kVp_results if N0 is not None), reverse=True)
    colors = {N0: plt.cm.plasma(0.15 + 0.7 * k / max(len(noisy) - 1, 1)) for k, N0 in enumerate(noisy)}
    colors[None] = "black"
    order = [None] * (None in kVp_results) + noisy

    for k, (ylabel, fname, log) in enumerate((("RMS error [1/mm]", "rms", True),
                                               ("Hydrate–water CNR", "cnr", False))):
        fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11, 4.6), sharey=True, layout="constrained")
        for ax, x, results in ((ax1, kVps, kVp_results), (ax2, n_angles, angle_results)):
            for N0 in order:
                ax.plot(x, results[N0][k], "o-", ms=4, color=colors[N0], label=noise_label(N0))
            ax.grid(True, alpha=0.3)
            if log:
                ax.set_yscale("log")
            else:
                ax.axhline(1, color="grey", ls="--", lw=1)
                ax.axhline(0, color="grey", lw=0.8)
        ax1.set_xlabel("Tube voltage [kVp]")
        ax2.set_xlabel("Number of projections")
        ax1.set_ylabel(ylabel)
        ax1.set_title("(a)", loc="left", fontsize=10)
        ax2.set_title("(b)", loc="left", fontsize=10)

        # Dashed lines at each tube voltage, labelled with the mean detected energy
        for kv in kVps:
            ax1.axvline(kv, color="grey", ls="--", lw=0.7, alpha=0.6, zorder=0)
        span, last = kVps[-1] - kVps[0], -np.inf
        for kv, e in zip(kVps, E_means):
            if kv - last >= 0.08 * span:
                ax1.text(kv, 1.01, f"{e:.0f}", transform=ax1.get_xaxis_transform(),
                         ha="center", va="bottom", fontsize=8, color="grey")
                last = kv
        ax1.set_title("Mean detected energy [keV]", fontsize=9, color="grey", pad=14)

        fig.legend(*ax1.get_legend_handles_labels(), loc="outside lower center", ncol=len(order),
                   frameon=False, fontsize=9)
        finish(fig, f"{fname}_vs_kVp_and_projections_{tag}")


# ---------------------------------------------------------------- samples and materials

def plot_samples(simple_labels, rock_labels, pixel_size, energy, label_sides=None):
    """Material maps of the simple sample (labelled) and the rock, in the same
    colours as the mu plot. The legend gives each material's mu at this energy."""
    ext = image_extent(simple_labels.shape[0], pixel_size)
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(10, 5), sharex=True, sharey=True)

    for ax, labels, title in ((ax1, simple_labels, "Idealised sample"), (ax2, rock_labels, "Rock sample")):
        ax.imshow(labels, cmap=LABEL_CMAP, vmin=-0.5, vmax=len(NAMES) - 0.5,
                  interpolation="nearest", extent=ext)
        ax.set_title(title)
        ax.set_xlabel("x [mm]")
    ax1.set_ylabel("y [mm]")
    label_materials(ax1, simple_labels, pixel_size, sides=label_sides)

    present = np.unique(np.concatenate([simple_labels.ravel(), rock_labels.ravel()]))
    handles = [Patch(facecolor=LABEL_CMAP(i), edgecolor="k", lw=0.5,
                     label=f"{NAMES[i]}: {mu(NAMES[i], energy):.4f} 1/mm")
               for i in present if NAMES[i] != "vacuum"]
    fig.legend(handles=handles, loc="lower center", ncol=3, frameon=False,
               title=rf"$\mu$ at {energy:.0f} keV")
    fig.tight_layout(rect=(0, 0.14, 1, 1))
    finish(fig, "samples")


def plot_stages(stages, pixel_size):
    """stages: list of (labels, title) from Sample2D.growth_stages."""
    ext = image_extent(stages[0][0].shape[0], pixel_size)
    fig, axes = plt.subplots(1, len(stages), figsize=(4.5 * len(stages), 5),
                             sharex=True, sharey=True, squeeze=False)
    axes = axes[0]
    for ax, (labels, title) in zip(axes, stages):
        ax.imshow(labels, cmap=LABEL_CMAP, vmin=-0.5, vmax=len(NAMES) - 0.5,
                  interpolation="nearest", extent=ext)
        ax.set_title(title)
        ax.set_xlabel("x [mm]")
    axes[0].set_ylabel("y [mm]")

    # Legend with only the materials that appear
    present = np.unique(np.stack([labels for labels, _ in stages]))
    handles = [Patch(facecolor=LABEL_CMAP(i), edgecolor="k", lw=0.5, label=NAMES[i])
               for i in present if NAMES[i] != "vacuum"]
    fig.legend(handles=handles, loc="lower center", ncol=len(handles), frameon=False)
    fig.tight_layout(rect=(0, 0.08, 1, 1))
    finish(fig, "hydrate_formation_stages")


def mu_curves(ax, names, energies, mark_energy, ct_range, guide=None):
    """mu/rho against energy on log-log axes, CT range shaded, values read off at mark_energy."""
    ax.axvspan(*ct_range, color="0.92", zorder=0)
    ax.text(np.sqrt(ct_range[0] * ct_range[1]), 0.02, "CT range", color="0.45",
            ha="center", va="bottom", transform=ax.get_xaxis_transform())
    ax.axvline(mark_energy, color="0.5", ls=":", lw=1, zorder=1)

    for name in names:
        color, ls = MATERIAL_COLORS.get(name, "black"), "--" if name in DASHED else "-"
        curve = [mass_att(name, E) for E in energies]
        value = mass_att(name, mark_energy)
        ax.loglog(energies, curve, color=color, ls=ls, lw=2,
                  label=f"{name.capitalize()}: {value:.3f} cm$^2$/g")
        ax.plot(mark_energy, value, "o", color=color, ms=5, zorder=3)

    if guide is not None:                      # E^-3 line, starts on the guide material at 10 keV
        ylim = ax.get_ylim()                   # keep the y range of the materials
        ax.loglog(energies, mass_att(guide, 10) * (energies / 10) ** -3, color="black", ls="--", lw=1.2,
                  zorder=4, label=r"$\propto E^{-3}$")
        ax.set_ylim(ylim)

    ax.set_xlim(energies[0], energies[-1])
    ax.set_xticks([10, 20, 50, 100, 200])
    ax.xaxis.set_major_formatter(matplotlib.ticker.ScalarFormatter())
    ax.xaxis.set_minor_formatter(matplotlib.ticker.NullFormatter())
    ax.yaxis.set_minor_formatter(matplotlib.ticker.NullFormatter())
    ax.set_xlabel("Photon energy [keV]")
    ax.set_ylabel(r"$\mu/\rho$ [cm$^2$/g]")
    ax.legend(title=f"Value at {mark_energy:g} keV", loc="upper right", fontsize=9, frameon=False)

def plot_mu(groups={"Idealised sample": ("water", "bone", "aluminium", "iron"),
                    "Rock sample": ("sandstone", "hydrate", "water", "ice")},
            energies=np.geomspace(10, 500, 300), mark_energy=140, ct_range=(40, 220)):
    """One figure per sample."""
    for (title, names), fname in zip(groups.items(), ("mass_attenuation_simple", "mass_attenuation_rock")):
        fig, ax = plt.subplots(figsize=(6.5, 4.5))
        mu_curves(ax, names, energies, mark_energy, ct_range,
                  guide="sandstone" if "sandstone" in names else None)
        ax.set_title(title)
        fig.tight_layout()
        finish(fig, fname)

def plot_spectra(spectra, filter_label):
    """spectra: list of (kVp, E, S). Each spectrum scaled to unit area (arbitrary units),
    so the shapes can be compared directly."""
    fig, ax = plt.subplots(figsize=(6.5, 4.5))
    for kVp, E, S in spectra:
        area = np.sum(0.5 * (S[1:] + S[:-1]) * np.diff(E))
        E_mean = np.sum(E * S) / np.sum(S)
        ax.plot(E, S / area, lw=1.5, label=f"{kVp:g} kV (mean {E_mean:.0f} keV)")
    ax.set_xlabel("Energy [keV]")
    ax.set_ylabel("Intensity [arb. units]")
    ax.set_title(f"X-ray spectra with {filter_label} filtering")
    ax.set_xlim(0, max(k for k, _, _ in spectra))
    ax.set_ylim(bottom=0)
    ax.legend(frameon=False)
    fig.tight_layout()
    finish(fig, "spectrum")


# ---------------------------------------------------------------- tables

def contrast_table(energies=(40, 60, 80, 100, 140),
                   names=("water", "ice", "hydrate", "CO2 gas", "quartz", "sandstone", "brine")):
    w = 12                                                     # column width
    header = f"{'material':{w}s}" + "".join(f"{f'{e} keV':>{w}s}" for e in energies)

    print("Linear attenuation coefficient mu [1/mm]")
    print(header)
    for name in names:
        print(f"{name:{w}s}" + "".join(f"{mu(name, e):{w}.5f}" for e in energies))

    print("\nContrast relative to water, (mu - mu_water) / mu_water [%]")
    print(header)
    for name in ("hydrate", "ice"):
        rel = [100 * (mu(name, e) - mu("water", e)) / mu("water", e) for e in energies]
        print(f"{name:{w}s}" + "".join(f"{r:+{w}.1f}" for r in rel))

    print("\nContrast relative to ice, (mu_hydrate - mu_ice) / mu_ice [%]")
    print(header)
    rel = [100 * (mu("hydrate", e) - mu("ice", e)) / mu("ice", e) for e in energies]
    print(f"{'hydrate':{w}s}" + "".join(f"{r:+{w}.1f}" for r in rel))
    
    print("\nContrast relative to brine, (mu_hydrate - mu_brine) / mu_brine [%]")
    print(header)
    rel = [100 * (mu("hydrate", e) - mu("brine", e)) / mu("brine", e) for e in energies]
    print(f"{'hydrate':{w}s}" + "".join(f"{r:+{w}.1f}" for r in rel))


def plot_cnr_illustration(cnrs=(0.3, 1, 5)):
    """Pixel values in water and hydrate for a few CNR values, equal noise in both phases."""
    from scipy.stats import norm
    fig, axes = plt.subplots(1, len(cnrs), figsize=(11, 3.4), sharey=True)
    for ax, c in zip(axes, cnrs):
        x = np.linspace(-4, c + 4, 500)                # in units of the noise, water at 0
        water, hydrate = norm.pdf(x, 0, 1), norm.pdf(x, c, 1)
        ax.fill_between(x, np.minimum(water, hydrate), color="0.8")
        ax.plot(x, water, color=MATERIAL_COLORS["water"], lw=2, label="Water")
        ax.plot(x, hydrate, color=MATERIAL_COLORS["hydrate"], lw=2, label="Hydrate")
        ax.axvline(c / 2, color="black", ls="--", lw=1, label="Threshold")
        ax.set_title(f"CNR = {c:g}, {100 * norm.cdf(-c / 2):.2g} % misclassified")
        ax.set_xlabel(r"$(\mu - \bar{\mu}_W)\,/\,\sigma$")
        ax.set_yticks([])
    axes[0].set_ylabel("Share of pixels")
    fig.legend(*axes[0].get_legend_handles_labels(), loc="lower center", ncol=3, frameon=False)
    fig.tight_layout(rect=(0, 0.09, 1, 1))
    finish(fig, "cnr_illustration")