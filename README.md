# PhyRC: Physics-Guided Relational Prototype Learning for Hyperspectral Generalized Zero-Shot Learning

**AAAI 2027 · Main Technical Track**

Yiheyan Zhang<sup>1</sup>, Yuwen Pan<sup>1</sup>, Shiwei Wu<sup>1</sup>, Zhi Li<sup>1</sup>, Zhizhuo Jiang<sup>2</sup>, You He<sup>1</sup>

<sup>1</sup> Shenzhen International Graduate School, Tsinghua University  
<sup>2</sup> Computer Science, Nankai University

PhyRC classifies hyperspectral pixels from both seen and unseen land-cover classes using only seen-class spectra during training and calibration. It estimates unseen prototypes by mapping differences in eight ordinal class attributes to shifts from observed class centers. Cross-fitted leave-one-class-out episodes provide seen and pseudo-unseen evidence for calibration. PhyRC uses those episodes to select a joint decoder under constraints on seen-class losses.

![Training and inference in PhyRC, showing relational prototype learning, cross-fitted calibration, and risk-calibrated joint decoding](assets/phyrc-overview.png)

## Benchmark results

H is the harmonic mean of seen and unseen class-average accuracies. Scores are percentages, reported as mean ± standard deviation across seeds 42–46.

| Dataset | Single-unseen H (%) | Fixed multi-unseen H (%) |
| --- | ---: | ---: |
| Pavia University | 64.01 ± 2.94 | 56.78 ± 8.19 |
| Houston 2013 | 64.15 ± 1.03 | 46.37 ± 2.58 |
| Indian Pines | 38.57 ± 2.40 | 12.09 ± 6.22 |

The single-unseen sweep holds out each class in turn. The multi-unseen scores correspond to the fixed class groups in Table 3 of the paper. [Archived results](#archived-results)

## Quick start

### Installation and data

Install the dependencies in a Python 3.10 virtual environment.

```bash
python -m pip install -r requirements.txt
```

Prepare the scenes according to the [data guide](data/README.md). Each dataset has a configuration file and a fixed class-attribute table. Set `runtime.device` to `cpu` in the configuration for CPU execution.

| Dataset | Configuration | Class attributes |
| --- | --- | --- |
| Pavia University | [paviau_p1.yaml](configs/paviau_p1.yaml) | [PaviaU](data/processed/PaviaU_structured_attributes.json) |
| Houston 2013 | [houston_p1.yaml](configs/houston_p1.yaml) | [Houston](data/processed/Houston_structured_attributes.json) |
| Indian Pines | [indian_pines_p1.yaml](configs/indian_pines_p1.yaml) | [Indian Pines](data/processed/IndianPines_structured_attributes.json) |

### Train and evaluate one split

This example holds out Asphalt (class 1) on Pavia University at seed 42. The second command evaluates the backbone saved by the first.

```bash
python -m train_spectral_mae --config configs/paviau_p1.yaml \
  --unseen-class 1 --seed 42 --checkpoint outputs/paviau_seed42_s1.pt

python -m evaluate_phyrc --config configs/paviau_p1.yaml \
  --attributes data/processed/PaviaU_structured_attributes.json \
  --unseen-classes 1 --seed 42 --backbone-pattern 'outputs/paviau_seed42_s{unseen}.pt' \
  --output outputs/paviau_seed42_s1.json
```

The paper uses 100 training epochs. Add `--epochs 1` to the training command for a quick check. For the full single-unseen sweep, train a backbone for each class at each seed from 42 through 46. For a given seed, `--unseen-classes` evaluates each listed class as a separate holdout with its matching checkpoint.

### Experiment runners

| Experiment | Runner |
| --- | --- |
| Indian Pines single- and multi-unseen splits | [run_indian_pines_submission.py](run_indian_pines_submission.py) |
| Fixed multi-unseen PhyRC splits | [run_phyrc_multi_unseen.py](run_phyrc_multi_unseen.py) |
| Shifted multi-unseen groups | [run_multi_unseen_stability.py](run_multi_unseen_stability.py) |
| Controlled CE-GZSL, DGZ, and GenZSL comparisons | [run_recent_baselines.py](run_recent_baselines.py) |

Each runner provides `--help` and uses `--execute` to run jobs. Runners can reuse completed results from the archive.

## Archived results

The JSON archive includes the seven ranked methods in Tables 2 and 3, the shifted multi-unseen tests, and the ablations. It records the held-out classes, scores, and decoder-selection outputs for the relevant runs.

| Evidence | Location |
| --- | --- |
| Single-unseen PhyRC, ESZSL, SAE, and CADA-VAE | Seed-42 PhyRC records in [checkpoints/](checkpoints/), [additional seeds](checkpoints/multiseed/), [baseline results](checkpoints/baselines/), and [Indian Pines single-unseen results](checkpoints/indian_pines_submission/single/) |
| CE-GZSL, DGZ, and GenZSL | [Single-unseen](checkpoints/recent_baselines/single/) and [fixed multi-unseen](checkpoints/recent_baselines/multi/) |
| Fixed and shifted multi-unseen splits | [Fixed groups](checkpoints/multi_unseen/), [Indian Pines fixed group](checkpoints/indian_pines_submission/multi/), and [shifted groups](checkpoints/multi_unseen_stability/) |
| Decoder ablations, paired statistics, and map predictions | [Ablations](checkpoints/ablations/phyrc/), [statistics](checkpoints/statistics/), and [predictions](checkpoints/visualization/) |

Recompute the paired statistical analysis from the archived scores.

```bash
python -c "import json; from pathlib import Path; from analyze_phyrc_statistics import build_analysis; print(json.dumps(build_analysis(Path('.')), indent=2))"
```

## Figures and tests

Generate the risk and failure analysis plots under `outputs/figures/`.

```bash
python -m generate_paper_figures
```

The map scripts also write to `outputs/figures/` and use the archived predictions with the local scene labels.

```bash
python -m generate_paviau_classification_map
python -m generate_houston_classification_map
```

Run the layout check on the clean release before adding local data or weights.

```bash
python -B test_release_layout.py
python -B -m pytest -p no:cacheprovider tests -q
```

## Citation

```bibtex
@inproceedings{zhang2027phyrc,
  author    = {Zhang, Yiheyan and Pan, Yuwen and Wu, Shiwei and Li, Zhi and Jiang, Zhizhuo and He, You},
  title     = {{PhyRC}: Physics-Guided Relational Prototype Learning for Hyperspectral Generalized Zero-Shot Learning},
  booktitle = {Proceedings of the AAAI Conference on Artificial Intelligence},
  year      = {2027}
}
```

## License

PhyRC uses the [Apache License 2.0](LICENSE). The corresponding third-party notices are retained in [baseline/](baseline/).
