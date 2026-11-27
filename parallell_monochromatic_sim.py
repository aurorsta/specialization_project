import numpy as np
from skimage.transform import radon, iradon

import plots                               # import before pyplot so the cluster backend is set
from samples_2D import Sample2D, mu


def simulation(img, pixel_size, theta_max=180, N0=None, seed=0):
    """Parallel beam, monochromatic. N0 = photons per detector pixel; None means no noise."""
    theta = np.linspace(0.0, theta_max, max(img.shape), endpoint=False)
    sinogram = radon(img, theta=theta)                 # sum of mu along each ray [1/mm * px]
    I = np.exp(-sinogram * pixel_size)                 # I/I0, Beer-Lambert
    if N0 is not None:
        rng = np.random.default_rng(seed)
        counts = np.maximum(rng.poisson(N0 * I), 1)    # Poisson noise; floor at 1 avoids log(0)
        I = counts / N0
        sinogram = -np.log(I) / pixel_size
    recon = iradon(sinogram, theta=theta, filter_name="ramp")
    return sinogram, recon, I, theta


def error_scan(sample, pixel_size, energies, N0s):
    """{N0: (rms_list, ratio_list)} over the energies, for plots.error_plots."""
    results = {}
    for N0 in N0s:
        metrics = []
        for E in energies:
            img = sample.mu_map(E)
            recon = simulation(img, pixel_size, N0=N0)[1]
            metrics.append(plots.error_metrics(recon, img, sample))
        results[N0] = tuple(zip(*metrics))
    return results


if __name__ == "__main__":
    plots.init(__file__)
    ps, n, r, energy, N0 = 0.02, 300, 2.6, 140, 1e5

    simple = Sample2D(n_pixel=n, pixel_size=ps, radius=r, seed=1)
    simple.simple_sample([("bone", 0.5), ("iron", 0.3), ("aluminum", 0.5)], container="water")

    rock = Sample2D(n_pixel=n, pixel_size=ps, radius=r, seed=1)
    rock.rock_sample(porosity=0.23, grain_radius=0.12)
    dry_rock_labels = rock.labels.copy()                            # rock only, before CO2 and hydrate
    rock.hydrate_growth(S_H=0.3, S_CO2=0.2)

    plots.contrast_table()
    plots.plot_mu()
    plots.plot_samples(simple.labels, dry_rock_labels, ps, energy, label_sides={"aluminum": "below"})
    stages = rock.growth_stages(S_H=0.3, S_CO2=0.2)
    plots.plot_stages(stages, ps)

    # Reconstruct only the last growth stage. growth_stages may leave rock.labels in
    # another state, so set it explicitly from the last stage.
    if not np.array_equal(rock.labels, stages[-1][0]):
        print("Note: rock.labels differed from the last growth stage; using the last stage.")
    rock.labels = stages[-1][0].copy()

    windows = {"simple": (0, plots.second_highest(simple.mu_map(energy))),
               "rock": plots.fluid_window(mu("water", energy), mu("hydrate", energy), margin=0.5)}
    print(f"Rock window: {windows['rock'][0]:.5f} to {windows['rock'][1]:.5f} 1/mm")

    for tag, sample in (("simple", simple), ("rock", rock)):
        img = sample.mu_map(energy)
        sino, recon, I, theta = simulation(img, ps, N0=None)
        plots.simu_plots(img, sino * ps, recon, I, ps, theta, tag=tag, window=windows[tag])
        noisy = simulation(img, ps, N0=N0)[1]
        plots.noise_comparison(img, [("No noise", recon), (plots.noise_label(N0), noisy)],
                               ps, tag=tag, window=windows[tag])

    energies = np.arange(20, 151, 10)
    plots.error_plots(energies, error_scan(rock, ps, energies, N0s=(None, 1e5, 1e4, 1e3)),
                      xlabel="Photon energy [keV]")
    print(f"Figures saved to {plots.FIG_DIR}")
