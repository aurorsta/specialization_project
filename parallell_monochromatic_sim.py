import numpy as np
from skimage.transform import radon, iradon

import plots                               # import before pyplot so the cluster backend is set
import config
from samples_2D import mu


def simulation(img, pixel_size, theta_max=180, n_angles=None, N0=None, seed=0):
    """Parallel beam, monochromatic. N0 = photons per detector pixel; None means no noise."""
    n_angles = n_angles or max(img.shape)
    theta = np.linspace(0.0, theta_max, n_angles, endpoint=False)
    sinogram = radon(img, theta=theta)                 # sum of mu along each ray [1/mm * px]
    I = np.exp(-sinogram * pixel_size)                 # I/I0, Beer-Lambert
    if N0 is not None:
        rng = np.random.default_rng(seed)
        counts = np.maximum(rng.poisson(N0 * I), 1)    # Poisson noise; floor at 1 avoids log(0)
        I = counts / N0
        sinogram = -np.log(I) / pixel_size
    recon = iradon(sinogram, theta=theta, filter_name="ramp")
    return sinogram, recon, I, theta


def error_scan(sample, pixel_size, energies, N0s, sim_kw):
    """{N0: (rms_list, cnr_list)} over the energies, for plots.error_plots."""
    results = {}
    for N0 in N0s:
        metrics = []
        for E in energies:
            img = sample.mu_map(E)
            recon = simulation(img, pixel_size, N0=N0, **sim_kw)[1]
            metrics.append(plots.error_metrics(recon, img, sample))
        results[N0] = tuple(zip(*metrics))
    return results


def matched_beam(M, P):
    """Energy and N0 for the mono run. "auto" takes them from the polychromatic beam in config,
    so the two runs are directly comparable."""
    energy, N0 = M["energy"], M["N0"]
    if "auto" in (energy, N0):
        from spectra import beam                    # needs xpecgen, only when auto is used
        bm = beam(P)
        if energy == "auto":
            energy = bm["E_mean"]
        if N0 == "auto":
            N0 = bm["N0_eff"]
        print(f"Matched to {P['kVp']} kVp polychromatic beam: E = {energy:.1f} keV"
              + (f", N0 = {N0:.0f}" if N0 is not None else ", no noise"))
    return energy, N0


if __name__ == "__main__":
    cfg = config.load()
    B, M, P = cfg["both"], cfg["monochromatic"], cfg["polychromatic"]
    RUN = M["run"]

    plots.init(__file__)
    config.save_copy(plots.FIG_DIR)

    ps = B["pixel_size"]
    energy, N0 = matched_beam(M, P)
    sim_kw = dict(theta_max=M["theta_max"], n_angles=M["n_angles"], seed=B["noise_seed"])

    simple, rock, stages, dry_rock_labels = config.build_samples(B)   # rock.labels = final growth stage

    if RUN["material_plots"]:
        plots.contrast_table()
        plots.plot_mu()
        plots.plot_samples(simple.labels, dry_rock_labels, ps, energy, label_sides={"aluminium": "below"})
        plots.plot_stages(stages, ps)
        plots.plot_cnr_illustration()

    windows = {"simple": (0, plots.second_highest(simple.mu_map(energy))),
               "rock": plots.fluid_window(mu("water", energy), mu("hydrate", energy), margin=0.5)}
    print(f"Rock window: {windows['rock'][0]:.5f} to {windows['rock'][1]:.5f} 1/mm")

    for tag, sample, vmax in (("simple", simple, B["simple_vmax"]), ("rock", rock, None)):
        img = sample.mu_map(energy)
        sino, recon, I, theta = simulation(img, ps, N0=None, **sim_kw)
        if vmax is None:
            vmax = max(img.max(), np.percentile(recon, 99.9))
        window = (plots.recon_window(recon, sample.labels, B["erode"])
                  if tag == "rock" else (0, vmax))
        plots.simu_plots(img, sino * ps, recon, I, ps, theta, tag=tag, window=window, vmax=vmax)
        if RUN["noise_comparison"] and N0 is not None:
            noisy = simulation(img, ps, N0=N0, **sim_kw)[1]
            plots.noise_comparison(img, [("No noise", recon), (plots.noise_label(N0), noisy)],
                                   ps, tag=tag, window=window)

    if RUN["energy_scan"]:
        energies = np.arange(*M["scan_energies"])
        plots.error_plots(energies, error_scan(rock, ps, energies, tuple(B["scan_N0s"]), sim_kw),
                          xlabel="Photon energy [keV]")
    print(f"Figures saved to {plots.FIG_DIR}")