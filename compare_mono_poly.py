"""Compare the two existing simulations side by side.

Polychromatic: cone_polychromatic_sim.simulation (fan beam, tube spectrum, TIGRE FDK).
Monochromatic: parallell_monochromatic_sim.simulation (parallel beam, scikit-image iradon),
at the mean detected energy of the polychromatic beam and with the same N0.
Besides the spectrum, the two runs still differ in beam geometry and reconstruction,
so differences between them are not caused by beam hardening alone.

Settings: the "compare" section in config.yaml, beam from the "polychromatic" section.
GPU dependent (TIGRE), run on IDUN.
"""
import numpy as np

import plots                               # import before pyplot so the cluster backend is set
import matplotlib.pyplot as plt
import config
from cone_polychromatic_sim import simulation
import parallell_monochromatic_sim as mono_sim
from spectra import beam, weighted_mu
from samples_2D import LABEL

RUNS = ("Polychromatic", "Monochromatic")
COLORS = {"Polychromatic": "#d62728", "Monochromatic": "#1f77b4"}


def run_pair(sample, bm, pixel_size, sim_kw, mono_kw, N0=None):
    """{run name: (reference, reconstruction)}. Poly from the cone script, mono from the
    parallel script at the mean detected energy of the same beam."""
    img = weighted_mu(sample, bm["E"], bm["S"])
    poly = simulation(sample, bm["E"], bm["S"], pixel_size, N0=N0, **sim_kw)[1]
    img_mono = sample.mu_map(bm["E_mean"])
    mono = mono_sim.simulation(img_mono, pixel_size, N0=N0, **mono_kw)[1]
    return {"Polychromatic": (img, poly), "Monochromatic": (img_mono, mono)}


def inside_mask(labels):
    """Pixels that belong to the sample. Errors outside it (FDK corners) are left out."""
    return labels != LABEL["vacuum"]


def rms_inside(recon, img, inside):
    return np.sqrt(np.mean((recon - img)[inside] ** 2))


def stats(recon, img, sample, erode):
    """RMS inside the sample, mean error in the inner water and hydrate pixels, and CNR."""
    out = {"rms": rms_inside(recon, img, inside_mask(sample.labels))}
    for name in ("water", "hydrate"):
        m = plots.inner_mask(sample.labels, name, erode)
        out[f"bias_{name}"] = (recon - img)[m].mean() if m.any() else np.nan
    has_hydrate = (sample.labels == LABEL["hydrate"]).any()
    out["cnr"] = plots.error_metrics(recon, img, sample, erode)[1] if has_hydrate else np.nan
    return out


def compare_figure(runs, labels, pixel_size, tag, vmax, window=None):
    """Rows: polychromatic and monochromatic. Columns: reconstruction, optional narrow
    window and error. Every column shares one colour scale, so the rows compare directly."""
    inside = inside_mask(labels)
    ext = plots.image_extent(labels.shape[0], pixel_size)
    lim = max(np.percentile(np.abs(r - i)[inside], 99.5) for i, r in runs.values())

    cols = [("Reconstruction", "Greys", 0, vmax)]            # same colour maps as plots.simu_plots
    if window is not None:
        cols.append(("Reconstruction, narrow window", "Greys_r", *window))
    cols.append(("Error", "RdBu_r", -lim, lim))

    fig, axes = plt.subplots(len(RUNS), len(cols), figsize=(4.4 * len(cols), 7.6),
                             sharex=True, sharey=True, squeeze=False, layout="constrained")
    for row, name in enumerate(RUNS):
        img, recon = runs[name]
        for col, (title, cmap, vmin, vmax_c) in enumerate(cols):
            ax = axes[row, col]
            data = recon - img if title == "Error" else recon
            cm = plt.get_cmap(cmap).copy()
            cm.set_bad("white")
            im = ax.imshow(np.where(inside, data, np.nan), cmap=cm, vmin=vmin, vmax=vmax_c, extent=ext)
            if title == "Error":
                title = f"Error, RMS = {rms_inside(recon, img, inside):.2e} 1/mm"
            ax.set_title(title)
            if row == len(RUNS) - 1:
                ax.set_xlabel("x [mm]")
        axes[row, 0].set_ylabel(f"{name}\ny [mm]")
    for col, (title, *_) in enumerate(cols):
        label = plots.DMU_LABEL if title == "Error" else plots.MU_LABEL
        fig.colorbar(axes[-1, col].images[0], ax=axes[:, col], label=label, shrink=0.8)
    plots.finish(fig, f"{tag}_mono_vs_poly")


def radial_bias(recon, img, labels, pixel_size, name="water", erode=2, bin_mm=0.25):
    """Mean error recon - img in the inner pixels of one material, in rings around the centre.
    Cupping shows as a dip towards the centre."""
    n = labels.shape[0]
    c = (n - 1) / 2
    yy, xx = np.mgrid[:n, :n]
    r = np.hypot(xx - c, yy - c) * pixel_size
    mask = plots.inner_mask(labels, name, erode)
    edges = np.arange(0, r[mask].max() + bin_mm, bin_mm)
    centres, means, sems = [], [], []
    for lo, hi in zip(edges[:-1], edges[1:]):
        values = (recon - img)[mask & (r >= lo) & (r < hi)]
        if values.size >= 20:                              # skip nearly empty rings
            centres.append((lo + hi) / 2)
            means.append(values.mean())
            sems.append(values.std() / np.sqrt(values.size))
    return np.array(centres), np.array(means), np.array(sems)


def radial_figure(results, pixel_size, erode, bin_mm):
    """results: {sample title: (runs, labels)}. One panel per sample, water pixels only."""
    fig, axes = plt.subplots(1, len(results), figsize=(5.5 * len(results), 4),
                             sharey=True, squeeze=False, layout="constrained")
    for ax, (title, (runs, labels)) in zip(axes[0], results.items()):
        for k, name in enumerate(RUNS):
            img, recon = runs[name]
            r, m, s = radial_bias(recon, img, labels, pixel_size, "water", erode, bin_mm)
            shift = (k - 0.5) * 0.15 * bin_mm                 # small sideways offset per run
            ax.errorbar(r + shift, m, yerr=s, fmt="o-", ms=4, lw=1.5, capsize=2, elinewidth=1,
                        color=COLORS[name], label=name)
        ax.axhline(0, color="grey", lw=0.8)
        ax.set_title(title)
        ax.set_xlabel("Distance from centre [mm]")
        ax.grid(True, alpha=0.3)
    axes[0, 0].set_ylabel(r"Mean error in water, $\Delta\mu$ [1/mm]")
    axes[0, 0].legend(frameon=False)
    plots.finish(fig, "radial_bias_water")


def kVp_scan(sample, P, pixel_size, sim_kw, mono_kw, kVps, N0s, erode):
    """RMS and CNR against mean detected energy for both beams.
    Returns E_means and {(run, N0): (rms_list, cnr_list)}."""
    E_means, results = [], {}
    for kVp in kVps:
        bm = beam(P, kVp=kVp)
        E_means.append(bm["E_mean"])
        for N0 in N0s:
            N0_eff = None if N0 is None else N0 * bm["transmitted"]      # same rule as cone_polychromatic_sim
            for name, (img, recon) in run_pair(sample, bm, pixel_size, sim_kw, mono_kw, N0_eff).items():
                st = stats(recon, img, sample, erode)
                rms, cnr = results.setdefault((name, N0), ([], []))
                rms.append(st["rms"])
                cnr.append(st["cnr"])
        print(f"{kVp} kVp done (mean detected energy {bm['E_mean']:.1f} keV)")
    return np.array(E_means), results


def scan_figure(E_means, results, kVps):
    """Colour = noise level, solid = polychromatic, dashed = monochromatic at the same mean energy."""
    from matplotlib.lines import Line2D
    N0s = sorted({N0 for _, N0 in results}, key=lambda v: -1 if v is None else v)
    noisy = sorted((N0 for N0 in N0s if N0 is not None), reverse=True)
    colors = {N0: plt.cm.plasma(0.15 + 0.7 * k / max(len(noisy) - 1, 1)) for k, N0 in enumerate(noisy)}
    colors[None] = "black"

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11, 4.6), sharex=True, layout="constrained")
    for (name, N0), (rms, cnr) in results.items():
        ls = "-" if name == "Polychromatic" else "--"
        ax1.semilogy(E_means, rms, "o" + ls, ms=4, color=colors[N0])
        ax2.plot(E_means, cnr, "o" + ls, ms=4, color=colors[N0])
    ax1.set_ylabel("RMS error inside sample [1/mm]")
    ax2.set_ylabel("Hydrate–water CNR")
    ax2.axhline(1, color="grey", ls="--", lw=1)
    ax2.axhline(0, color="grey", lw=0.8)
    for ax in (ax1, ax2):
        ax.set_xlabel("Mean detected energy [keV]")
        ax.grid(True, alpha=0.3)

    # Tube voltage on top, only at the scanned kVps that are far enough apart to read
    top = ax2.secondary_xaxis("top", functions=(lambda e: np.interp(e, E_means, kVps),
                                                lambda k: np.interp(k, kVps, E_means)))
    keep, last = [], -np.inf
    for k, e in zip(kVps, E_means):
        if e - last >= 0.06 * (E_means[-1] - E_means[0]):
            keep.append(k)
            last = e
    top.set_xticks(keep)
    top.set_xlabel("Tube voltage [kVp]")

    handles = ([Line2D([], [], color=colors[N0], marker="o", ms=4, label=plots.noise_label(N0)) for N0 in N0s]
               + [Line2D([], [], color="grey", ls="-", label="Polychromatic"),
                  Line2D([], [], color="grey", ls="--", label="Monochromatic")])
    fig.legend(handles=handles, loc="outside lower center", ncol=len(handles), frameon=False, fontsize=9)
    plots.finish(fig, "mono_vs_poly_vs_energy")


if __name__ == "__main__":
    cfg = config.load()
    B, P, C = cfg["both"], cfg["polychromatic"], cfg["compare"]
    RUN = C["run"]

    plots.init(__file__)
    config.save_copy(plots.FIG_DIR)

    ps, ERODE = B["pixel_size"], B["erode"]
    sim_kw = dict(geometry=P["geometry"], theta_max=np.radians(P["theta_max"]),
                  n_angles=C["n_angles"], seed=B["noise_seed"])
    mono_kw = dict(theta_max=C["mono_theta_max"], n_angles=C["mono_n_angles"], seed=B["noise_seed"])

    simple, rock, _, _ = config.build_samples(B)           # rock.labels = final growth stage
    bm = beam(P)
    N0 = None if C["N0"] is None else C["N0"] * bm["transmitted"]
    print(f"{P['kVp']} kVp, {P['filter'][1]} mm {P['filter'][0]}: mean detected energy "
          f"{bm['E_mean']:.1f} keV, {C['n_angles']} fan / {C['mono_n_angles']} parallel projections, "
          + ("no noise" if N0 is None else f"N0 = {N0:.0f}"))

    pairs = {}
    if RUN["images"] or RUN["radial_profile"]:
        for title, tag, sample in (("Simple sample", "simple", simple), ("Rock sample", "rock", rock)):
            runs = run_pair(sample, bm, ps, sim_kw, mono_kw, N0)
            pairs[title] = (runs, sample.labels)

            print(f"\n{title}")
            print(f"{'':15s}{'RMS':>11s}{'bias water':>13s}{'bias hydrate':>14s}{'CNR':>7s}")
            for name in RUNS:
                st = stats(runs[name][1], runs[name][0], sample, ERODE)
                print(f"{name:15s}{st['rms']:11.2e}{st['bias_water']:13.2e}"
                      f"{st['bias_hydrate']:14.2e}{st['cnr']:7.2f}")

            if RUN["images"]:
                vmax = max(np.percentile(r, 99.9) for _, r in runs.values())
                if tag == "simple":
                    vmax, window = B["simple_vmax"], None
                else:                                      # one window that covers both rows
                    w = [plots.recon_window(r, sample.labels, ERODE) for _, r in runs.values()]
                    window = (min(lo for lo, _ in w), max(hi for _, hi in w))
                compare_figure(runs, sample.labels, ps, tag, vmax, window)

    if RUN["radial_profile"]:
        radial_figure(pairs, ps, ERODE, C["radial_bin"])

    if RUN["kVp_scan"]:
        kVps = np.arange(*C["scan_kVps"])
        E_means, results = kVp_scan(rock, P, ps, sim_kw, mono_kw, kVps, C["scan_N0s"], ERODE)
        scan_figure(E_means, results, kVps)

    print(f"Figures saved to {plots.FIG_DIR}")
