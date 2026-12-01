# GPU dependent
import tigre
import tigre.algorithms as algs
import numpy as np

import plots                               # import before pyplot so the cluster backend is set
import config
from spectra import energy_spectrum, detected_spectrum, weighted_mu, beam


def simulation(sample, E, S, pixel_size, geometry, theta_max=2 * np.pi, n_angles=720, N0=None, seed=0):
    # 1. Geometry and angles for fan beam
    n = sample.n_pixel
    geo = tigre.geometry()
    # Distances
    geo.DSD = geometry["DSD"]  # Distance Source Detector      (mm)
    geo.DSO = geometry["DSO"]  # Distance Source Origin        (mm)
    mag = geo.DSD / geo.DSO
    # Image parameters
    geo.nVoxel = np.array([1, n, n])                       # (z, y, x) number of pixels, (1 voxel thick => 3D-->2D)
    geo.dVoxel = np.array([pixel_size] * 3)                # size of each pixel            (mm)
    geo.sVoxel = geo.nVoxel * geo.dVoxel                   # total size of the image       (mm^2)
    # Detector parameters
    geo.nDetector = np.array([1, int(geometry["detector_margin"] * n)])   # number of pixels, with margin (px)
    geo.dDetector = np.array([geo.dVoxel[0], pixel_size * mag])          # size of each pixel      (mm)
    geo.sDetector = geo.nDetector * geo.dDetector          # total size of the detector    (mm)

    # Offsets and alignment (FDK needs them set; zero means a perfectly aligned scanner)
    geo.offOrigin = np.array([0, 0, 0])            # image centre offset           (mm)
    geo.offDetector = np.array([0, 0])             # detector offset               (mm)
    geo.rotDetector = np.array([0, 0, 0])          # detector tilt                 (rad)
    geo.COR = 0                                    # centre of rotation shift      (mm)
    geo.accuracy = geometry["accuracy"]            # projector step, in voxels

    geo.mode = "cone"
    angles = np.linspace(0, theta_max, n_angles, endpoint=False)   # radians

    # 2. Projections, polychromatic: one forward projection per energy
    mu_E = sample.mu_map(E).astype(np.float32)          # (n_E, n, n), mu [1/mm] at each energy
    w = S / S.sum()                                     # fraction of photons in each energy bin
    I = 0
    for k in range(len(E)):
        p = tigre.Ax(mu_E[k][None], geo, angles)        # ∫mu(E_k) dl along every ray
        I = I + w[k] * np.exp(-p)                       # Beer-Lambert, summed over energies
    if N0 is not None:
        rng = np.random.default_rng(seed)
        I = np.maximum(rng.poisson(N0 * I), 1) / N0     # Poisson noise on photon counts
    proj = (-np.log(I)).astype(np.float32)

    # 3. Reconstruct
    img_fdk = algs.fdk(proj, geo, angles)[0]   # fan beam filtered backprojection, (n, n)
    return proj, img_fdk, I, angles


def error_scan(sample, pixel_size, kVps, N0s, P, sim_kw):
    """{N0: (rms_list, cnr_list)} over tube voltages, and the mean energy of each spectrum."""
    results, E_means = {}, []
    for N0 in N0s:
        metrics = []
        for kVp in kVps:
            E, S = energy_spectrum(kVp, *P["filter"], n_points=P["spectrum_points"])
            S = detected_spectrum(E, S, *P["detector"], E_min=P["E_min"])   # what the detector actually weighs
            if len(E_means) < len(kVps):
                E_means.append(np.sum(E * S) / np.sum(S))
            img = weighted_mu(sample, E, S)                   # weights from this kVp's own spectrum
            recon = simulation(sample, E, S, pixel_size, N0=N0, **sim_kw)[1]
            metrics.append(plots.error_metrics(recon, img, sample))
        results[N0] = tuple(zip(*metrics))
    return results, np.array(E_means)


def angle_scan(sample, E, S, pixel_size, n_angles_list, N0s, sim_kw):
    """{N0: (rms_list, cnr_list)} over number of projections, same spectrum throughout."""
    img = weighted_mu(sample, E, S)                       # reference is the same for every run
    kw = {k: v for k, v in sim_kw.items() if k != "n_angles"}
    results = {}
    for N0 in N0s:
        metrics = []
        for n_angles in n_angles_list:
            recon = simulation(sample, E, S, pixel_size, n_angles=n_angles, N0=N0, **kw)[1]
            metrics.append(plots.error_metrics(recon, img, sample))
        results[N0] = tuple(zip(*metrics))
    return results


if __name__ == "__main__":
    cfg = config.load()
    B, P = cfg["both"], cfg["polychromatic"]
    RUN = P["run"]

    plots.init(__file__)
    config.save_copy(plots.FIG_DIR)

    ps, ERODE, kVp = B["pixel_size"], B["erode"], P["kVp"]
    filter_label = f"{P['filter'][1]} mm {P['filter'][0]}"
    sim_kw = dict(geometry=P["geometry"], theta_max=np.radians(P["theta_max"]),
                  n_angles=P["n_angles"], seed=B["noise_seed"])

    simple, rock, stages, _ = config.build_samples(B)      # rock.labels = final growth stage
    plots.plot_stages(stages, ps)

    bm = beam(P)
    E, S, E_mean, N0_eff = bm["E"], bm["S"], bm["E_mean"], bm["N0_eff"]
    print(f"Filter: {filter_label}. Photons through it: {100 * bm['transmitted']:.0f}% "
          f"of a {P['reference_filter'][1]} mm {P['reference_filter'][0]} beam"
          + (f", so N0 = {N0_eff:.0f}" if N0_eff is not None else ""))
    print(f"Mean energy: tube {np.sum(E * bm['S_tube']) / np.sum(bm['S_tube']):.1f} keV, "
          f"detected {E_mean:.1f} keV")
    if RUN["mono_test"]:
        E, S = np.array([E_mean]), np.array([1.0])

    for tag, sample, vmax in (("simple", simple, B["simple_vmax"]), ("rock", rock, None)):
        if RUN["mono_test"]:
            tag += "_mono"
        img = weighted_mu(sample, E, S)                                # (n, n)
        proj, recon, I, angles = simulation(sample, E, S, ps, **sim_kw)
        if vmax is None:
            vmax = max(img.max(), np.percentile(recon, 99.9))

        window = None
        if tag.startswith("rock"):
            for name, image in (("ref", img), ("recon", recon)):
                st = plots.fluid_stats(image, sample.labels, ERODE)
                print(f"{name:5s} inner water {st['water'][0]:.5f} ± {st['water'][1]:.5f} ({st['water'][2]} px)"
                      f" | hydrate {st['hydrate'][0]:.5f} ± {st['hydrate'][1]:.5f} ({st['hydrate'][2]} px)")
            print(f"CNR hydrate vs water: {plots.error_metrics(recon, img, sample, ERODE)[1]:.2f}")
            window = plots.recon_window(recon, sample.labels, ERODE)  # around the reconstructed values

        # TIGRE layout (n_angles, 1, n_det) -> (n_det, n_angles), same as radon
        plots.simu_plots(img, proj[:, 0, :].T, recon, I[:, 0, :].T, ps, np.degrees(angles),
                         tag=tag, window=window, vmax=vmax)
        if tag.startswith("rock"):
            plots.pore_window_plot(img, recon, sample.labels, ps, erode=ERODE, tag=tag)

        # Same scan with Poisson noise, compared side by side with the noise-free one
        if RUN["noise_comparison"] and N0_eff is not None:
            noisy = simulation(sample, E, S, ps, N0=N0_eff, **sim_kw)[1]
            plots.noise_comparison(img, [("No noise", recon), (plots.noise_label(N0_eff), noisy)], ps,
                                   tag=tag, window=window if window is not None else (0, vmax))
            if tag.startswith("rock"):
                print(f"CNR hydrate vs water with N0 = {N0_eff:.0e}: "
                      f"{plots.error_metrics(noisy, img, sample, ERODE)[1]:.2f}")

    N0s = tuple(B["scan_N0s"])
    if RUN["kVp_scan"]:
        kVps = np.arange(*P["scan_kVps"])
        kVp_results, E_means = error_scan(rock, ps, kVps, N0s, P, sim_kw)
        results = kVp_results
        # x = tube voltage, the setting on the scanner. Dashed lines at each scanned voltage,
        # labelled on top with the mean detected energy of that spectrum.
        plots.error_plots(kVps, results, xlabel="Tube voltage [kVp]", fname="error_vs_kVp",
                          marks=(kVps, [f"{e:.0f}" for e in E_means], "Mean detected energy [keV]"))
    if RUN["angle_scan"]:
        n_angles_list = P["scan_n_angles"]
        angle_results = angle_scan(rock, E, S, ps, n_angles_list, N0s, sim_kw)
        plots.error_plots(n_angles_list, angle_results, xlabel="Number of projections",
                          fname="error_vs_projections")
    if RUN["kVp_scan"] and RUN["angle_scan"]:
        # RMS and CNR figures with the kVp scan and the projection scan side by side
        plots.scan_pair_plots(kVps, kVp_results, E_means, n_angles_list, angle_results)
        # Keep the numbers, so the figures can be remade later without rerunning the scans
        np.save(plots.FIG_DIR / "scan_results.npy",
                dict(kVps=kVps, kVp_results=kVp_results, E_means=E_means,
                     n_angles=n_angles_list, angle_results=angle_results), allow_pickle=True)

    plots.plot_spectra([(k, *energy_spectrum(k, *P["filter"], n_points=150)) for k in P["spectra_plot_kVps"]],
                       filter_label)
    print(f"Figures saved to {plots.FIG_DIR}")