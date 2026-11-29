# GPU dependent
import tigre
import tigre.algorithms as algs
from xpecgen import xpecgen as xg
import numpy as np

import plots                               # import before pyplot so the cluster backend is set
from samples_2D import Sample2D, LABEL, mu


FILTER_Z = {"Al": 13, "Cu": 29}            # atomic number for xpecgen


def energy_spectrum(kVp=100, filter_material="Al", filter_mm=1.0, n_points=100):
    """Tungsten tube spectrum through one filter. Returns energies E [keV] and photons per bin S."""
    # Check these calls against the xpecgen README
    spec = xg.calculate_spectrum(kVp, 12, 3, n_points, monitor=None, z=74)      # kVp, take-off angle [deg], E_min [keV], n points
    if filter_mm > 0:
        spec.attenuate(filter_mm / 10, xg.get_mu(FILTER_Z[filter_material]))              # filter, depth in cm
    E, S = spec.get_points()
    E, S = np.asarray(E), np.asarray(S)
    keep = E > 1                                                                         # drop the empty lowest bins
    return E[keep], S[keep]


def simulation(sample, E, S, pixel_size, theta_max=2 * np.pi, n_angles=50, N0=None, seed=0):
    # 1. Geometry and angles for fan beam
    n = sample.n_pixel
    geo = tigre.geometry()
    # Distances
    geo.DSD = 200  # Distance Source Detector      (mm)  <- use your scanner's values
    geo.DSO = 50   # Distance Source Origin        (mm)
    mag = geo.DSD / geo.DSO
    # Image parameters
    geo.nVoxel = np.array([1, n, n])                       # (z, y, x) number of pixels, (1 voxel thick => 3D-->2D)
    geo.dVoxel = np.array([pixel_size] * 3)                # size of each pixel            (mm)
    geo.sVoxel = geo.nVoxel * geo.dVoxel                   # total size of the image       (mm^2)
    # Detector parameters
    geo.nDetector = np.array([1, int(1.2 * n)])            # number of pixels, with margin (px)
    geo.dDetector = np.array([geo.dVoxel[0], pixel_size * mag])  # size of each pixel      (mm)
    geo.sDetector = geo.nDetector * geo.dDetector          # total size of the detector    (mm)

    # Offsets and alignment (FDK needs them set; zero means a perfectly aligned scanner)
    geo.offOrigin = np.array([0, 0, 0])            # image centre offset           (mm)
    geo.offDetector = np.array([0, 0])             # detector offset               (mm)
    geo.rotDetector = np.array([0, 0, 0])          # detector tilt                 (rad)
    geo.COR = 0                                    # centre of rotation shift      (mm)
    geo.accuracy = 0.5                             # projector step, in voxels

    geo.mode = "cone"
    angles = np.linspace(0, theta_max, n_angles, endpoint=False)   # radians

    # 2. Projections, polychromatic: one forward projection per energy
    mu_E = sample.mu_map(E).astype(np.float32)          # (n_E, n, n), mu [1/mm] at each energy
    w = S / S.sum()                                     # fraction of photons in each energy bin
    I = 0
    for k in range(len(E)):
        p = tigre.Ax(mu_E[k][None], geo, angles)        # ∫mu(E_k) dl along every ray, not sure if one need .utilities infront of Ax
        I = I + w[k] * np.exp(-p)                       # Beer-Lambert, summed over energies
    if N0 is not None:
        rng = np.random.default_rng(seed)
        I = np.maximum(rng.poisson(N0 * I), 1) / N0     # Poisson noise on photon counts
    proj = (-np.log(I)).astype(np.float32)

    # 3. Reconstruct
    img_fdk = algs.fdk(proj, geo, angles)[0]   # fan beam filtered backprojection, (n, n)
    print(f'Number of projections:{n_angles}')
    return proj, img_fdk, I, angles

# Scintillator material and thickness [mm]. The material must exist in samples_2D's mu().
DETECTOR = ("CsI", 0.5)


def efficiency(E, material, thickness_mm):
    """D(E): fraction of photons absorbed in the detector, 1 - exp(-mu z)."""
    return 1 - np.exp(-np.array([mu(material, e) for e in E]) * thickness_mm)


def detected_spectrum(E, S, material, thickness_mm, energy_integrating=True):
    """Weight of each energy bin in the measured signal: S(E) D(E), times E for an
    energy-integrating detector (signal follows deposited energy, not photon count)."""
    S_det = S * efficiency(E, material, thickness_mm)
    return S_det * E if energy_integrating else S_det


def weighted_mu(sample, E, S):
    """Spectrum-weighted mu map, the reference the reconstruction is compared with.
    Pass the detected spectrum, so the weights match those in simulation()."""
    return np.tensordot(S / S.sum(), sample.mu_map(E), axes=1)


def error_scan(sample, pixel_size, kVps, N0s, filter_material="Al", filter_mm=1.0):
    """{N0: (rms_list, cnr_list)} over tube voltages, and the mean energy of each spectrum."""
    results, E_means = {}, []
    for N0 in N0s:
        metrics = []
        for kVp in kVps:
            E, S = energy_spectrum(kVp=kVp, filter_material=filter_material, filter_mm=filter_mm)
            S = detected_spectrum(E, S, *DETECTOR)            # what the detector actually weighs
            if len(E_means) < len(kVps):
                E_means.append(np.sum(E * S) / np.sum(S))
            img = weighted_mu(sample, E, S)                   # weights from this kVp's own spectrum
            recon = simulation(sample, E, S, pixel_size, N0=N0)[1]
            metrics.append(plots.error_metrics(recon, img, sample))
        results[N0] = tuple(zip(*metrics))
    return results, np.array(E_means)

def angle_scan(sample, E, S, pixel_size, n_angles_list, N0s):
    """{N0: (rms_list, cnr_list)} over number of projections, same spectrum throughout."""
    img = weighted_mu(sample, E, S)                       # reference is the same for every run
    results = {}
    for N0 in N0s:
        metrics = []
        for n_angles in n_angles_list:
            recon = simulation(sample, E, S, pixel_size, n_angles=n_angles, N0=N0)[1]
            metrics.append(plots.error_metrics(recon, img, sample))
        results[N0] = tuple(zip(*metrics))
    return results

if __name__ == "__main__":
    plots.init(__file__, show=True)        # show on the PC as before; only saves on the cluster
    ps, n, r = 0.02, 300, 2.6
    kVp = 140
    FILTER = ("Cu", 0.5)                   # (material, thickness in mm): ("Al", 1.0), ("Cu", 0.2), ...
    filter_label = f"{FILTER[1]} mm {FILTER[0]}"
    ERODE = 2                              # pixels dropped along each edge when measuring water and hydrate
    MONO_TEST = False                      # True: one energy, no beam hardening
    RUN_SCAN = True                       # True: error scan over kVp (slow, one full simulation per kVp and N0)
    N0 = 1e4                               # photons per detector pixel for the noisy run; None skips it
    RUN_ANGLE_SCAN = True                  # True: error scan over number of projections

    simple = Sample2D(n_pixel=n, pixel_size=ps, radius=r, seed=1)
    simple.simple_sample([("bone", 0.5), ("iron", 0.3), ("water", 0.5)], container="aluminum")

    rock = Sample2D(n_pixel=n, pixel_size=ps, radius=r, seed=1)
    rock.rock_sample(porosity=0.3, grain_radius=0.15)
    stages = rock.growth_stages(S_H=0.35, S_CO2=0.2)        # ends with rock.labels = final stage
    plots.plot_stages(stages, ps)

    E, S_tube = energy_spectrum(kVp, *FILTER)
    _, S_ref = energy_spectrum(kVp, "Al", 1.0)                            # reference: 1 mm Al
    N0_eff = N0 * S_tube.sum() / S_ref.sum() if N0 is not None else None  # fewer photons through more filter
    print(f"Filter: {filter_label} only. Photons through it: {100 * S_tube.sum() / S_ref.sum():.0f}% "
          f"of a 1 mm Al beam, so N0 = {N0_eff:.0f}")
    S = detected_spectrum(E, S_tube, *DETECTOR)            # used for simulation and reference
    E_mean = np.sum(E * S) / np.sum(S)                     # mean detected energy
    print(f"Mean energy: tube {np.sum(E * S_tube) / np.sum(S_tube):.1f} keV, "
          f"detected {E_mean:.1f} keV")
    if MONO_TEST:
        E, S = np.array([E_mean]), np.array([1.0])

    for tag, sample, vmax in (("simple", simple, 0.15), ("rock", rock, None)):
        img = weighted_mu(sample, E, S)                                # (n, n)
        proj, recon, I, angles = simulation(sample, E, S, ps)
        if vmax is None:
            vmax = max(img.max(), np.percentile(recon, 99.9))

        window = None
        if tag == "rock":
            for name, image in (("ref", img), ("recon", recon)):
                st = plots.fluid_stats(image, sample.labels, ERODE)
                print(f"{name:5s} inner water {st['water'][0]:.5f} ± {st['water'][1]:.5f} ({st['water'][2]} px)"
                      f" | hydrate {st['hydrate'][0]:.5f} ± {st['hydrate'][1]:.5f} ({st['hydrate'][2]} px)")
            print(f"CNR hydrate vs water: {plots.error_metrics(recon, img, sample, ERODE)[1]:.2f}")
            window = plots.recon_window(recon, sample.labels, ERODE)  # around the reconstructed values

        # TIGRE layout (n_angles, 1, n_det) -> (n_det, n_angles), same as radon
        plots.simu_plots(img, proj[:, 0, :].T, recon, I[:, 0, :].T, ps, np.degrees(angles),
                         tag=tag, window=window, vmax=vmax)
        if tag == "rock":
            plots.pore_window_plot(img, recon, sample.labels, ps, erode=ERODE, tag=tag)

        # Same scan with Poisson noise, compared side by side with the noise-free one
        if N0_eff is not None:
            noisy = simulation(sample, E, S, ps, N0=N0_eff)[1]
            plots.noise_comparison(img, [("No noise", recon), (plots.noise_label(N0_eff), noisy)], ps,
                                   tag=tag, window=window if window is not None else (0, vmax))
            if tag == "rock":
                print(f"CNR hydrate vs water with N0 = {N0_eff:.0e}: "
                      f"{plots.error_metrics(noisy, img, sample, ERODE)[1]:.2f}")

    if RUN_SCAN:
        kVps = np.arange(40, 151, 10)
        results, E_means = error_scan(rock, ps, kVps, N0s=(None, 1e3, 1e4, 1e5),
                                      filter_material=FILTER[0], filter_mm=FILTER[1])
        plots.error_plots(kVps, results, xlabel="Tube voltage [kVp]", fname="error_vs_kVp",
                          top_axis=("Mean detected energy [keV]",
                                    lambda x: np.interp(x, kVps, E_means),
                                    lambda e: np.interp(e, E_means, kVps)))
    if RUN_ANGLE_SCAN:
        n_angles_list = [20, 45, 90, 180, 360, 720]
        results = angle_scan(rock, E, S, ps, n_angles_list, N0s=(None, N0_eff))
        plots.error_plots(n_angles_list, results, xlabel="Number of projections",
                          fname="error_vs_projections")
        
    E_plot, S_plot = energy_spectrum(kVp, *FILTER, n_points=150)          # finer grid, only for the plot
    plots.plot_spectra([(k, *energy_spectrum(k, *FILTER, n_points=150)) for k in (60, 80, 100, 140)],
                       filter_label)
    print(f"Figures saved to {plots.FIG_DIR}")