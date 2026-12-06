from __future__ import annotations

import contextlib
import io
import json
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

from baseline.dgz import train_dgz
from baseline.evaluate_eszsl import _ATTRIBUTE_KEYS
from evaluate_phyrc import _prediction_masks
from models.backbone import build_backbone
from utils.config import class_id_lists, load_config, resolve_device, set_seed, set_unseen_classes
from utils.data_loader import flatten_hsi, load_paviac_from_config, stratified_train_mask
from utils.metrics import gzsl_metrics


STRICT_DGZ = {
    "gan_epochs": 100, "classifier_epochs": 60, "batch_size": 512,
    "synthetic_per_class": 100, "hidden_dim": 512, "critic_steps": 5,
    "attribute_std": 0.08, "temperature": 0.04, "unseen_weight": 0.005,
}
STRICT_PROTOCOL = {
    "strict_inductive": True,
    "model_selection": "fixed_budget_no_test_peeking",
    "unseen_visual_data_used_for_training": False,
}


def evaluate_split(
    config_path: Path, checkpoint: Path, attribute_path: Path, root: Path,
    unseen_class: int | list[int], seed: int, *, return_predictions: bool = False, **settings,
) -> dict:
    if not checkpoint.is_file():
        raise FileNotFoundError(f"Backbone checkpoint not found: {checkpoint}")
    config = load_config(config_path)
    set_unseen_classes(config, [unseen_class] if isinstance(unseen_class, int) else unseen_class)
    config.setdefault("runtime", {})["seed"] = seed
    config.setdefault("data_split", {})["seed"] = seed
    config["model"].update({
        "backbone": "spectral_morphology", "pretrained_backbone": str(checkpoint),
        "freeze_backbone": True,
    })
    set_seed(seed)
    seen, unseen, all_classes = class_id_lists(config)
    x, gt = load_paviac_from_config(config, root)
    spectra, labels = flatten_hsi(x, gt, ignore_background=True)
    train_mask = stratified_train_mask(labels, seen, float(config["data_split"]["train_ratio"]), seed)
    device = resolve_device(config["runtime"].get("device", "auto"))
    with contextlib.redirect_stdout(io.StringIO()):
        backbone = build_backbone(x.shape[-1], config).to(device).eval()
    with torch.no_grad():
        features = torch.cat([
            backbone(batch.to(device)).cpu()
            for batch in torch.from_numpy(spectra.astype(np.float32)).split(512)
        ])
    features = F.normalize(features.float(), dim=1)
    seen_lookup = {class_id: index for index, class_id in enumerate(seen)}
    train_labels = torch.tensor([seen_lookup[int(label)] for label in labels[train_mask]])
    payload = json.loads(attribute_path.read_text(encoding="utf-8"))
    attributes = F.normalize(torch.tensor([
        [payload[str(class_id)][key] for key in _ATTRIBUTE_KEYS] for class_id in all_classes
    ], dtype=torch.float32), dim=1)
    _, classifier = train_dgz(
        features[torch.from_numpy(train_mask)], train_labels,
        attributes[:len(seen)], attributes, seed=seed, device=device, **settings,
    )
    test_mask = (~train_mask) & np.isin(labels, all_classes)
    prediction_mask, metric_mask = _prediction_masks(test_mask, return_predictions)
    lookup = {class_id: index for index, class_id in enumerate(all_classes)}
    targets = np.array([lookup[int(label)] for label in labels[prediction_mask]])
    with torch.no_grad():
        predictions = classifier(features[torch.from_numpy(prediction_mask)].to(device)).argmax(1).cpu().numpy()
    metrics = gzsl_metrics(
        predictions[metric_mask], targets[metric_mask], list(range(len(seen))), list(range(len(seen), len(all_classes))),
    )
    output = {"unseen": unseen[0] if len(unseen) == 1 else unseen, "metrics": metrics}
    if return_predictions:
        output["predictions"] = [all_classes[int(index)] for index in predictions]
    return output
