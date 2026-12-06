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
from run_recent_baselines import CE_SETTINGS
from utils.config import class_names_from_config, load_config
from utils.data_loader import load_paviac_from_config


ROOT = Path(__file__).resolve().parent
OUTPUT = ROOT / "outputs" / "figures"
CACHE = ROOT / "checkpoints/visualization/paviau_asphalt_seed42.json"
COLORS = (
    "#000000", "#E41A1C", "#4DAF4A", "#377EB8", "#FFD92F",
    "#00C5CD", "#F781BF", "#BDBDBD", "#737373", "#7F0000",
)


def build_prediction_map(gt: np.ndarray, predictions: list[int]) -> np.ndarray:
    annotated = np.asarray(gt).reshape(-1) != 0
    if int(annotated.sum()) != len(predictions):
        raise ValueError("prediction count must equal the number of annotated pixels")
    output = np.zeros(np.asarray(gt).size, dtype=np.int64)
    output[annotated] = np.asarray(predictions, dtype=np.int64)
    return output.reshape(np.asarray(gt).shape)


def main() -> None:
    config_path = ROOT / "configs" / "paviau_p1.yaml"
    config = load_config(config_path)
    _, gt = load_paviac_from_config(config, ROOT)
    backbone = ROOT / "checkpoints/recent_baselines/backbones/single/paviau/seed42/backbone_s1.pt"
    attributes = ROOT / "data/processed/PaviaU_structured_attributes.json"
    calls = (
        ("ESZSL", lambda: evaluate_eszsl(config_path, backbone, attributes, ROOT, 1, 42, True)),
        ("SAE", lambda: evaluate_sae(config_path, backbone, attributes, ROOT, 1, 42, True)),
        ("CADA-VAE", lambda: evaluate_cada_vae(
            config_path, backbone, attributes, ROOT, 1, 42, return_predictions=True,
        )),
        ("CE-GZSL", lambda: evaluate_ce_gzsl(
            config_path, backbone, attributes, ROOT, 1, 42,
            return_predictions=True, **CE_SETTINGS,
        )),
        ("DGZ", lambda: evaluate_dgz(
            config_path, backbone, attributes, ROOT, 1, 42,
            return_predictions=True, **STRICT_DGZ,
        )),
        ("GenZSL", lambda: evaluate_genzsl(
            config_path, backbone, attributes, ROOT, 1, 42,
            return_predictions=True, **STRICT_GENZSL,
        )),
        ("PhyRC", lambda: evaluate_stage2_split(
            config_path, backbone, attributes, ROOT, unseen_override=1,
            seed_override=42, ablation="full", return_predictions=True,
        )),
    )
    results = json.loads(CACHE.read_text(encoding="utf-8"))["methods"] if CACHE.is_file() else {}
    for name, evaluate in calls:
        if name not in results:
            print(f"Generating {name} predictions...", flush=True)
            results[name] = evaluate()
    results = {name: results[name] for name, _ in calls}
    CACHE.parent.mkdir(parents=True, exist_ok=True)
    CACHE.write_text(
        json.dumps({"dataset": "PaviaU", "seed": 42, "unseen": 1, "methods": results}, indent=2),
        encoding="utf-8",
    )

    maps = {name: build_prediction_map(gt, result["predictions"]) for name, result in results.items()}
    if any(image.shape != gt.shape or not set(np.unique(image)).issubset(range(10)) for image in maps.values()):
        raise ValueError("invalid PaviaU prediction map")

    cmap = ListedColormap(COLORS)
    norm = BoundaryNorm(np.arange(-0.5, 10.5), cmap.N)
    fig = plt.figure(figsize=(3.3, 3.2))
    grid = fig.add_gridspec(2, 4, left=0.01, right=0.99, bottom=0.16, top=0.96, wspace=0.02, hspace=0.05)
    panels = (("Ground Truth", gt), *maps.items())
    axes = [fig.add_subplot(grid[index // 4, index % 4]) for index in range(len(panels))]
    for index, (axis, (name, image)) in enumerate(zip(axes, panels, strict=True)):
        axis.imshow(image, cmap=cmap, norm=norm, interpolation="nearest")
        axis.set_title(f"({chr(97 + index)}) {name}", fontsize=6.5, pad=1.5)
        axis.set_axis_off()

    names = class_names_from_config(config)
    legend = [Patch(facecolor=COLORS[0], edgecolor="black", label="Background")]
    legend.extend(
        Patch(
            facecolor=COLORS[class_id], edgecolor="black", linewidth=0.25,
            label=names[class_id] + (" (unseen)" if class_id == 1 else ""),
        )
        for class_id in range(1, 10)
    )
    fig.legend(
        handles=legend, loc="lower center", bbox_to_anchor=(0.5, 0.01), ncol=5,
        frameon=False, fontsize=5.2, handlelength=0.8, handleheight=0.8,
        columnspacing=0.8, labelspacing=0.3,
    )
    OUTPUT.mkdir(parents=True, exist_ok=True)
    stem = OUTPUT / "paviau_asphalt_baseline_comparison"
    fig.savefig(stem.with_suffix(".png"), dpi=600, bbox_inches="tight", facecolor="white")
    fig.savefig(stem.with_suffix(".pdf"), bbox_inches="tight", facecolor="white")
    plt.close(fig)
    for name, result in results.items():
        print(name, {key: round(float(result["metrics"][key]), 2) for key in ("OA", "Seen_AA", "Unseen_AA", "H")})
    print(stem.with_suffix(".png"))


if __name__ == "__main__":
    main()
