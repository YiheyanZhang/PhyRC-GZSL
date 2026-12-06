from __future__ import annotations

from pathlib import Path
import json

import matplotlib.pyplot as plt
from matplotlib.colors import BoundaryNorm, ListedColormap
from matplotlib.patches import Patch
import numpy as np

from baseline.evaluate_cada_vae import evaluate_split as evaluate_cada_vae
from baseline.evaluate_ce_gzsl import evaluate_split as evaluate_ce_gzsl
from baseline.evaluate_dgz import STRICT_DGZ, evaluate_split as evaluate_dgz
from baseline.evaluate_eszsl import evaluate_split as evaluate_eszsl
from baseline.evaluate_genzsl_strict import STRICT_GENZSL, evaluate_split as evaluate_genzsl
from baseline.evaluate_sae import evaluate_split as evaluate_sae
from evaluate_phyrc import evaluate_stage2_split
from generate_paviau_classification_map import build_prediction_map
from run_recent_baselines import CE_SETTINGS
from utils.config import class_names_from_config, load_config
from utils.data_loader import load_paviac_from_config


ROOT = Path(__file__).resolve().parent
OUTPUT = ROOT / "outputs" / "figures"
CACHE = ROOT / "checkpoints/visualization/houston_multi_unseen_seed43.json"
UNSEEN = [2, 6, 10]
COLORS = (
    "#000000", "#2E8B57", "#7CFC00", "#00BFFF", "#228B22", "#8B4513",
    "#1E90FF", "#FF6347", "#FF8C00", "#B22222", "#FFD700", "#708090",
    "#DDA0DD", "#9370DB", "#00CED1", "#FF1493",
)


def select_main_panels(gt: np.ndarray, maps: dict[str, np.ndarray]) -> tuple[tuple[str, np.ndarray], ...]:
    return (
        ("Ground Truth", gt),
        ("CE-GZSL", maps["CE-GZSL"]),
        ("GenZSL", maps["GenZSL"]),
        ("DGZ", maps["DGZ"]),
        ("PhyRC", maps["PhyRC"]),
    )


def main() -> None:
    config_path = ROOT / "configs/houston_p1.yaml"
    attributes = ROOT / "data/processed/Houston_structured_attributes.json"
    backbone = ROOT / "checkpoints/multi_unseen_stability/houston/group1/seed43/backbone.pt"
    config = load_config(config_path)
    _, gt = load_paviac_from_config(config, ROOT)

    calls = (
        ("ESZSL", lambda: evaluate_eszsl(config_path, backbone, attributes, ROOT, UNSEEN, 43, True)),
        ("SAE", lambda: evaluate_sae(config_path, backbone, attributes, ROOT, UNSEEN, 43, True)),
        ("CADA-VAE", lambda: evaluate_cada_vae(
            config_path, backbone, attributes, ROOT, UNSEEN, 43,
            return_predictions=True,
        )),
        ("CE-GZSL", lambda: evaluate_ce_gzsl(
            config_path, backbone, attributes, ROOT, UNSEEN, 43,
            return_predictions=True, **CE_SETTINGS,
        )),
        ("DGZ", lambda: evaluate_dgz(
            config_path, backbone, attributes, ROOT, UNSEEN, 43,
            return_predictions=True, **STRICT_DGZ,
        )),
        ("GenZSL", lambda: evaluate_genzsl(
            config_path, backbone, attributes, ROOT, UNSEEN, 43,
            return_predictions=True, **STRICT_GENZSL,
        )),
        ("PhyRC", lambda: evaluate_stage2_split(
            config_path, backbone, attributes, ROOT, UNSEEN, 43, "full", True,
        )),
    )
    results = json.loads(CACHE.read_text(encoding="utf-8"))["methods"] if CACHE.is_file() else {}
    for name, evaluate in calls:
        if name not in results:
            print(f"Generating {name} predictions...", flush=True)
            results[name] = evaluate()
    results = {name: results[name] for name, _ in calls}
    CACHE.parent.mkdir(parents=True, exist_ok=True)
    CACHE.write_text(json.dumps({
        "dataset": "Houston", "seed": 43, "unseen": UNSEEN, "methods": results,
    }, indent=2), encoding="utf-8")

    maps = {name: build_prediction_map(gt, result["predictions"]) for name, result in results.items()}
    if any(image.shape != gt.shape or not set(np.unique(image)).issubset(range(16)) for image in maps.values()):
        raise ValueError("invalid Houston prediction map")

    cmap = ListedColormap(COLORS)
    norm = BoundaryNorm(np.arange(-0.5, 16.5), cmap.N)
    panels = select_main_panels(gt, maps)
    fig = plt.figure(figsize=(3.3, 4.2))
    grid = fig.add_gridspec(5, 1, left=0.01, right=0.99, bottom=0.12, top=0.98, hspace=0.30)
    axes = [fig.add_subplot(grid[index, 0]) for index in range(len(panels))]
    for index, (axis, (name, image)) in enumerate(zip(axes, panels, strict=True)):
        axis.imshow(np.rot90(image), cmap=cmap, norm=norm, interpolation="nearest")
        axis.set_title(f"({chr(97 + index)}) {name}", fontsize=6.5, pad=1.5)
        axis.set_axis_off()

    names = class_names_from_config(config)
    legend = [Patch(facecolor=COLORS[class_id], edgecolor="black", linewidth=0.25,
                    label="Background" if class_id == 0 else names[class_id] + " (unseen)")
              for class_id in (0, *UNSEEN)]
    fig.legend(
        handles=legend, loc="lower center", bbox_to_anchor=(0.5, 0.01), ncol=2,
        frameon=False, fontsize=5.5, handlelength=0.8, handleheight=0.8,
        columnspacing=0.8, labelspacing=0.3,
    )
    OUTPUT.mkdir(parents=True, exist_ok=True)
    stem = OUTPUT / "houston_multi_unseen_baseline_comparison"
    fig.savefig(stem.with_suffix(".png"), dpi=600, bbox_inches="tight", facecolor="white")
    fig.savefig(stem.with_suffix(".pdf"), bbox_inches="tight", facecolor="white")
    plt.close(fig)

    full_panels = (("Ground Truth", gt), *maps.items())
    fig = plt.figure(figsize=(12.6, 9.0))
    grid = fig.add_gridspec(4, 4, left=0.025, right=0.975, bottom=0.19, top=0.97, wspace=0.10, hspace=0.22)
    positions = ((0, 0), (0, 2), (1, 0), (1, 2), (2, 0), (2, 2), (3, 0), (3, 2))
    axes = [fig.add_subplot(grid[row, column:column + 2]) for row, column in positions]
    for index, (axis, (name, image)) in enumerate(zip(axes, full_panels, strict=True)):
        axis.imshow(np.rot90(image), cmap=cmap, norm=norm, interpolation="nearest")
        axis.set_title(f"({chr(97 + index)}) {name}", fontsize=11, pad=5)
        axis.set_axis_off()
    full_legend = [Patch(facecolor=COLORS[0], edgecolor="black", label="Background")]
    full_legend.extend(Patch(
        facecolor=COLORS[class_id], edgecolor="black", linewidth=0.25,
        label=names[class_id] + (" (unseen)" if class_id in UNSEEN else ""),
    ) for class_id in range(1, 16))
    fig.legend(
        handles=full_legend, loc="lower center", bbox_to_anchor=(0.5, 0.015), ncol=4,
        frameon=False, fontsize=8.5, handlelength=1.1, handleheight=1.1,
    )
    full_stem = OUTPUT / "houston_multi_unseen_full_comparison"
    fig.savefig(full_stem.with_suffix(".png"), dpi=600, bbox_inches="tight", facecolor="white")
    fig.savefig(full_stem.with_suffix(".pdf"), bbox_inches="tight", facecolor="white")
    plt.close(fig)
    for name, result in results.items():
        print(name, {key: round(float(result["metrics"][key]), 2) for key in ("OA", "Seen_AA", "Unseen_AA", "H")})
    print(stem.with_suffix(".pdf"))


if __name__ == "__main__":
    main()
