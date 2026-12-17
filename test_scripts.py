import numpy as np
import config, plots
from parallell_monochromatic_sim import simulation

B = config.load()["both"]
_, rock, _, _ = config.build_samples(B)
img = rock.mu_map(140)
for N0 in (1e5, 1e6, 2e6):
    recon = simulation(img, B["pixel_size"], n_angles=940, N0=N0)[1]
    print(f"N0 = {N0:.0e}: CNR = {plots.error_metrics(recon, img, rock)[1]:.2f}")



plots.init(__file__)
d = np.load("figures/cone_polychromatic_sim/2026-12-01_1135/scan_results.npy", allow_pickle=True).item()
plots.scan_pair_plots(d["kVps"], d["kVp_results"], d["E_means"], d["n_angles"], d["angle_results"])
print(f"Figures saved to {plots.FIG_DIR}")