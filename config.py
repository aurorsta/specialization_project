"""Reads config.yaml and builds the samples, so both simulation scripts use the same settings."""
import shutil
from pathlib import Path

import yaml

from samples_2D import Sample2D

CONFIG_FILE = Path(__file__).with_name("config.yaml")


def load(path=CONFIG_FILE):
    """The whole config as a dict: cfg["both"], cfg["monochromatic"], cfg["polychromatic"]."""
    with open(path) as f:
        return yaml.safe_load(f)


def save_copy(fig_dir, path=CONFIG_FILE):
    """Copy config.yaml next to the figures, so every run records the settings it used."""
    fig_dir = Path(fig_dir)
    fig_dir.mkdir(parents=True, exist_ok=True)
    shutil.copy(path, fig_dir / "config.yaml")


def build_samples(both):
    """simple, rock, stages and the dry rock labels, built from the "both" section.
    rock.labels ends as the final growth stage."""
    ps, n, r, seed = both["pixel_size"], both["n_pixel"], both["radius"], both["sample_seed"]

    simple = Sample2D(n_pixel=n, pixel_size=ps, radius=r, seed=seed)
    simple.simple_sample([tuple(d) for d in both["simple_disks"]], container=both["simple_container"])

    rk = both["rock"]
    rock = Sample2D(n_pixel=n, pixel_size=ps, radius=r, seed=seed)
    rock.rock_sample(porosity=rk["porosity"], grain_radius=rk["grain_radius"])
    dry_rock_labels = rock.labels.copy()
    stages = rock.growth_stages(S_H=rk["S_H"], S_CO2=rk["S_CO2"],
                                n_nuclei=rk["n_nuclei"], lateral=rk["lateral"])
    return simple, rock, stages, dry_rock_labels
