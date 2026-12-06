from __future__ import annotations

import argparse
import json
import math
from pathlib import Path
import subprocess
import sys

import numpy as np

from baseline.evaluate_ce_gzsl import evaluate_split as evaluate_ce
from baseline.evaluate_dgz import STRICT_DGZ, STRICT_PROTOCOL as DGZ_PROTOCOL, evaluate_split as evaluate_dgz
from baseline.evaluate_genzsl_strict import STRICT_GENZSL, STRICT_PROTOCOL as GENZSL_PROTOCOL, evaluate_split as evaluate_genzsl
from evaluate_phyrc import _validate_backbone_partition
from run_phyrc_multi_unseen import _atomic_json
from utils.config import class_id_lists, load_config, set_unseen_classes


ROOT = Path(__file__).resolve().parent
OUTPUT = ROOT / "checkpoints/recent_baselines"
METHODS = ("ce_gzsl", "dgz", "genzsl")
SEEDS = tuple(range(42, 47))
METRICS = ("OA", "AA", "Kappa", "Seen_AA", "Unseen_AA", "H")
DATASETS = {
    "paviau": {
        "config": "configs/paviau_p1.yaml",
        "attributes": "data/processed/PaviaU_structured_attributes.json",
        "classes": list(range(1, 10)), "multi": [3, 6],
    },
    "houston": {
        "config": "configs/houston_p1.yaml",
        "attributes": "data/processed/Houston_structured_attributes.json",
        "classes": list(range(1, 16)), "multi": [3, 7, 11],
    },
    "indian_pines": {
        "config": "configs/indian_pines_p1.yaml",
        "attributes": "data/processed/IndianPines_structured_attributes.json",
        "classes": list(range(1, 17)), "multi": [4, 8, 12],
    },
}
CE_SETTINGS = {
    "gan_epochs": 100, "classifier_epochs": 25, "synthetic_per_class": 100,
    "batch_size": 2048, "hidden_dim": 1024, "embedding_dim": 512,
    "projection_dim": 128, "relation_hidden_dim": 512,
}
PROTOCOLS = {
    "ce_gzsl": {
        "strict_inductive": True, "model_selection": "fixed_budget_no_test_peeking",
        "unseen_visual_data_used_for_training": False,
    },
    "dgz": DGZ_PROTOCOL,
    "genzsl": GENZSL_PROTOCOL,
}
SETTINGS = {"ce_gzsl": CE_SETTINGS, "dgz": STRICT_DGZ, "genzsl": STRICT_GENZSL}
EVALUATORS = {"ce_gzsl": evaluate_ce, "dgz": evaluate_dgz, "genzsl": evaluate_genzsl}


def _backbone(protocol: str, dataset: str, seed: int, unseen: list[int]) -> str:
    folder = f"checkpoints/recent_baselines/backbones/{protocol}/{dataset}/seed{seed}"
    return f"{folder}/backbone_s{unseen[0]}.pt" if protocol == "single" else f"{folder}/backbone.pt"


def _evaluation(protocol: str, method: str, dataset: str, seed: int, unseen: list[int]) -> dict:
    tag = f"s{unseen[0]}" if protocol == "single" else "multi"
    settings = DATASETS[dataset]
    return {
        "protocol": protocol, "method": method, "dataset": dataset, "seed": seed,
        "unseen_classes": unseen, "config": settings["config"],
        "attributes": settings["attributes"],
        "backbone": _backbone(protocol, dataset, seed, unseen),
        "result": f"checkpoints/recent_baselines/{protocol}/{method}/{dataset}/seed{seed}_{tag}.json",
        "strict_inductive": True,
    }


def build_manifest() -> dict:
    single_backbones = [
        {"dataset": dataset, "seed": seed, "unseen_classes": [cls],
         "config": values["config"], "backbone": _backbone("single", dataset, seed, [cls])}
        for dataset, values in DATASETS.items() for seed in SEEDS for cls in values["classes"]
    ]
    multi_backbones = [
        {"dataset": dataset, "seed": seed, "unseen_classes": list(values["multi"]),
         "config": values["config"], "backbone": _backbone("multi", dataset, seed, values["multi"])}
        for dataset, values in DATASETS.items() for seed in SEEDS
    ]
    return {
        "datasets": DATASETS, "methods": list(METHODS), "seeds": list(SEEDS),
        "single_backbones": single_backbones, "multi_backbones": multi_backbones,
        "single_evaluations": [
            _evaluation("single", method, row["dataset"], row["seed"], row["unseen_classes"])
            for row in single_backbones for method in METHODS
        ],
        "multi_evaluations": [
            _evaluation("multi", method, row["dataset"], row["seed"], row["unseen_classes"])
            for row in multi_backbones for method in METHODS
        ],
    }


def _partition(config_path: str, unseen: list[int]) -> list[int]:
    config = load_config(ROOT / config_path)
    set_unseen_classes(config, unseen)
    return class_id_lists(config)[0]


def _checkpoint_ok(job: dict) -> bool:
    path = ROOT / job["backbone"]
    if not path.is_file():
        return False
    try:
        _validate_backbone_partition(path, _partition(job["config"], job["unseen_classes"]))
        return True
    except (OSError, RuntimeError, TypeError, ValueError):
        return False


def _train_backbone(job: dict) -> None:
    subprocess.run([
        sys.executable, "-m", "train_spectral_mae", "--config", job["config"],
        "--backbone", "spectral_morphology", "--checkpoint", str(ROOT / job["backbone"]),
        "--unseen-classes", *map(str, job["unseen_classes"]), "--seed", str(job["seed"]),
    ], cwd=ROOT, check=True)


def _complete(job: dict) -> bool:
    try:
        payload = json.loads((ROOT / job["result"]).read_text(encoding="utf-8"))
        metrics = payload["result"]["metrics"]
        return (
            payload["method"] == job["method"] and payload["dataset"] == job["dataset"]
            and payload["seed"] == job["seed"] and payload["unseen_classes"] == job["unseen_classes"]
            and payload["protocol"]["strict_inductive"] is True
            and all(math.isfinite(float(metrics[key])) for key in METRICS)
        )
    except (FileNotFoundError, KeyError, TypeError, ValueError, json.JSONDecodeError):
        return False


def _evaluate(job: dict) -> dict:
    unseen = job["unseen_classes"]
    result = EVALUATORS[job["method"]](
        ROOT / job["config"], ROOT / job["backbone"], ROOT / job["attributes"],
        ROOT, unseen[0] if len(unseen) == 1 else unseen, job["seed"], **SETTINGS[job["method"]],
    )
    return {
        "method": job["method"], "dataset": job["dataset"], "seed": job["seed"],
        "unseen_classes": unseen, "result": result,
        "protocol": PROTOCOLS[job["method"]], "hyperparameters": SETTINGS[job["method"]],
    }


def _summary(jobs: list[dict]) -> dict:
    payloads = [json.loads((ROOT / job["result"]).read_text(encoding="utf-8")) for job in jobs if _complete(job)]
    methods = {}
    for method in METHODS:
        datasets = {}
        for dataset in DATASETS:
            rows = [row for row in payloads if row["method"] == method and row["dataset"] == dataset]
            if not rows:
                continue
            by_seed = []
            for seed in SEEDS:
                seed_rows = [row for row in rows if row["seed"] == seed]
                if seed_rows:
                    by_seed.append({"seed": seed, **{
                        key: float(np.mean([row["result"]["metrics"][key] for row in seed_rows]))
                        for key in METRICS
                    }})
            datasets[dataset] = {
                "seed_results": by_seed,
                **{key: {"mean": float(np.mean([row[key] for row in by_seed])),
                         "std": float(np.std([row[key] for row in by_seed], ddof=0))}
                   for key in METRICS},
            }
        methods[method] = datasets
    return {"completed_jobs": len(payloads), "expected_jobs": len(jobs), "methods": methods}


def main() -> None:
    parser = argparse.ArgumentParser(description="Strict CE-GZSL, DGZ, and GenZSL experiments.")
    parser.add_argument("--execute", action="store_true")
    parser.add_argument("--phase", choices=("single", "multi", "all"), default="all")
    parser.add_argument("--datasets", nargs="*", choices=tuple(DATASETS), default=list(DATASETS))
    parser.add_argument("--methods", nargs="*", choices=METHODS, default=list(METHODS))
    parser.add_argument("--seeds", nargs="*", type=int, default=list(SEEDS))
    parser.add_argument("--limit", type=int)
    args = parser.parse_args()
    manifest = build_manifest()
    _atomic_json(OUTPUT / "manifest.json", manifest)
    if not args.execute:
        print(json.dumps({"single": 600, "multi": 45, "manifest": str(OUTPUT / "manifest.json")}, indent=2))
        return
    phases = ("single", "multi") if args.phase == "all" else (args.phase,)
    for phase in phases:
        jobs = [job for job in manifest[f"{phase}_evaluations"]
                if job["dataset"] in args.datasets and job["method"] in args.methods and job["seed"] in args.seeds]
        if args.limit is not None:
            jobs = jobs[:args.limit]
        for index, job in enumerate(jobs, 1):
            if _complete(job):
                print(f"[{phase} {index}/{len(jobs)}] resume {job['method']} {job['dataset']} seed={job['seed']} unseen={job['unseen_classes']}", flush=True)
                continue
            if not _checkpoint_ok(job):
                print(f"[{phase} {index}/{len(jobs)}] train backbone {job['dataset']} seed={job['seed']} unseen={job['unseen_classes']}", flush=True)
                _train_backbone(job)
            _validate_backbone_partition(ROOT / job["backbone"], _partition(job["config"], job["unseen_classes"]))
            print(f"[{phase} {index}/{len(jobs)}] evaluate {job['method']} {job['dataset']} seed={job['seed']} unseen={job['unseen_classes']}", flush=True)
            _atomic_json(ROOT / job["result"], _evaluate(job))
            _atomic_json(OUTPUT / f"{phase}_summary.json", _summary(manifest[f"{phase}_evaluations"]))


if __name__ == "__main__":
    main()
