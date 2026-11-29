"""X-ray spectrum and detector model. No TIGRE import, so the monochromatic script can use it too."""
import numpy as np

from samples_2D import mu

FILTER_Z = {"Al": 13, "Cu": 29}            # atomic number for xpecgen


def energy_spectrum(kVp=100, filter_material="Al", filter_mm=1.0, n_points=100):
    """Tungsten tube spectrum through one filter. Returns energies E [keV] and photons per bin S."""
    from xpecgen import xpecgen as xg      # imported here so scripts with a fixed energy do not need xpecgen
    spec = xg.calculate_spectrum(kVp, 12, 3, n_points, monitor=None, z=74)    # kVp, take-off angle [deg], E_min [keV], n points
    if filter_mm > 0:
        spec.attenuate(filter_mm / 10, xg.get_mu(FILTER_Z[filter_material]))  # filter, depth in cm
    E, S = spec.get_points()
    E, S = np.asarray(E), np.asarray(S)
    keep = E > 1                                                               # drop the empty lowest bins
    return E[keep], S[keep]


# Scintillator materials, kept apart from the sample materials in samples_2D
# name -> (chemical formula, density [g/cm^3])
DETECTOR_MATERIALS = {
    "CsI": ("CsI", 4.51),
    "GOS": ("Gd2O2S", 7.32),
}


def efficiency(E, material, thickness_mm):
    """D(E): fraction of photons absorbed in the detector, 1 - exp(-mu z)."""
    import xraylib as xrl
    formula, rho = DETECTOR_MATERIALS[material]
    mu_det = np.array([xrl.CS_Total_CP(formula, float(e)) * rho / 10 for e in np.atleast_1d(E)])   # [1/mm]
    return 1 - np.exp(-mu_det * thickness_mm)


def detected_spectrum(E, S, material, thickness_mm, energy_integrating=True, E_min=40):
    """Weight of each energy bin in the measured signal: S(E) D(E), zero below E_min, times E
    for an energy-integrating detector (signal follows deposited energy, not photon count)."""
    S_det = S * efficiency(E, material, thickness_mm)
    S_det = np.where(E < E_min, 0, S_det)          # detector blind below E_min
    return S_det * E if energy_integrating else S_det


def weighted_mu(sample, E, S):
    """Spectrum-weighted mu map, the reference the reconstruction is compared with.
    Pass the detected spectrum, so the weights match those in the simulation."""
    return np.tensordot(S / S.sum(), sample.mu_map(E), axes=1)


def beam(poly, kVp=None):
    """Everything the scripts need about the polychromatic beam in config["polychromatic"]:
    E, tube spectrum, detected spectrum, mean detected energy and N0_eff.
    N0_eff is N0 scaled by the photons that get through the filter, relative to the reference filter."""
    kVp = poly["kVp"] if kVp is None else kVp
    n_pts = poly["spectrum_points"]
    E, S_tube = energy_spectrum(kVp, *poly["filter"], n_points=n_pts)
    _, S_ref = energy_spectrum(kVp, *poly["reference_filter"], n_points=n_pts)
    S = detected_spectrum(E, S_tube, *poly["detector"], E_min=poly["E_min"])
    E_mean = np.sum(E * S) / np.sum(S)
    transmitted = S_tube.sum() / S_ref.sum()
    N0_eff = None if poly["N0"] is None else poly["N0"] * transmitted
    return {"E": E, "S_tube": S_tube, "S": S, "E_mean": E_mean, "N0_eff": N0_eff,
            "transmitted": transmitted}
