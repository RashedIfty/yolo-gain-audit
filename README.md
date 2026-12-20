# A Multi-Seed Statistical Audit of Attention and Fusion Modules in YOLO Detectors for Autonomous Vehicle Perception

Code, run outputs and analysis.

An audit of plug-in module gains, protocol freedom and run-to-run noise for YOLO11n on BDD100K and UA-DETRAC.

## Authors
- Rashedul Arefin Ifty, Department of Computer Science, Graduate School of Science and Technology, University of Tsukuba, Tsukuba, Ibaraki, Japan
- Nasif Shahriar Ifaz, Department of Computer Science and Engineering, Military Institute of Science and Technology (MIST), Dhaka, Bangladesh
- Fatema Mostafa Tarin, Centre for Advanced Mechanical and Green Technology, and Centre of Excellence for Robotics and Sensing Technologies, Faculty of Engineering and Technology, Multimedia University, Melaka, Malaysia
- Ekramul Haque Tusher, Faculty of Computing, Universiti Malaysia Pahang Al-Sultan Abdullah, Pekan, Pahang, Malaysia
- Yasothei Suppiah, Centre for Advanced Mechanical and Green Technology, and Centre of Excellence for Robotics and Sensing Technologies, Faculty of Engineering and Technology, Multimedia University, Melaka, Malaysia (corresponding author, yasothei.suppiah@mmu.edu.my)

To cite this repository, use the metadata in `CITATION.cff` (GitHub shows it under "Cite this repository").

## Minimum detectable effect calculator
How large must a gain be before your seeds can detect it? `tools/mde_calculator.py` takes the seed-to-seed SD of your metric (or one of the noise floors measured here) and reports, for each number of seeds per arm, the significance cutoff, the minimum detectable effect (80% power, exact noncentral t), and the expected inflation from reporting the best of n seeds. With `--delta` it also gives the seeds per arm needed to detect that gain.
```
python tools/mde_calculator.py --dataset bdd100k                 # YOLO11n noise floor on BDD100K (SD 0.106)
python tools/mde_calculator.py --dataset ua-detrac --delta 0.5   # seeds needed for a 0.5-point gain on UA-DETRAC
python tools/mde_calculator.py --sd 0.25 --seeds 3 5 10          # your own noise floor
```
It needs only `numpy` and `scipy`.

## Layout
| Path | Contents |
|---|---|
| `src/` | Modules (`modules.py`), model YAML builder (`build_models.py`), data preparation (`prep_bdd.py`, `prep_detrac.py`), single-run job runner (`run_job.py`) |
| `configs/` | Frozen experiment settings (`exp.yaml`) and the generated model YAMLs |
| `manifests/` | Run matrix (`runs.csv`), its generator (`make_manifest.py`) and the retry scheduler (`make_retry.py`) |
| `kaggle/session.py` | Session driver: runs one slice of the manifest on a Kaggle session with two T4 GPUs |
| `analysis/` | Statistics (`stats.py`, validated by `sim_check.py`), image-level match tables (`image_level.py`), final analysis (`final.py`), exploratory controls (`post_reset.py`), completeness check (`check_complete.py`), figures, number macros, literature audit (`lit_audit.py`) |
| `tools/mde_calculator.py` | Minimum detectable effect calculator (see above) |
| `tools/make_release.py` | Builds the public packages (masks user names in run metadata; leaves out weights, images, labels) |
| `results/` | Per-run outputs (`a<batch>_s<session>/runs/<run_id>/done.json`, `preds_last.json.gz`), split lists (`splits/`), literature-audit data, final results (`final/`) |

## Reproduce
```
uv venv --python 3.11 .venv && uv pip install --python .venv/bin/python -r requirements.txt
make test       # unit tests + simulation checks of every statistical routine
make check      # every manifest row has done.json, per-image predictions and a code hash
make all        # match tables -> final analysis (B=2000) -> figures -> numbers
make release    # rebuild the public packages in release/
```
`make tables` needs the YOLO-format test labels in `results/gt/data/` (not redistributed). Regenerate them from the original annotations with `src/prep_bdd.py --out results/gt/data/bdd_sub ...` and `src/prep_detrac.py --out results/gt/data ...`; the released split lists in `results/splits/` fix which images belong to each split.

## Released packages
| Where | Contents |
|---|---|
| GitHub (this repository) | Code, manifests, per-run metadata and metrics (`done.json`, training curves, settings), session logs, split lists, analysis results, literature-audit data |
| Zenodo (`array-audit-<version>-predictions-<session>.zip`) | Per-image test predictions of every run (`preds_last.json.gz`, COCO format), one zip per Kaggle session, ~5 GB in total |

Unzip all packages into the same folder; the prediction zips add `results/a*_s*/runs/*/preds_last.json.gz` next to the metadata. `SHA256SUMS` and `SHA256SUMS-predictions` list the hashes of every file. Checkpoint weights are not included.
`make figures` and `make numbers` write the figures, LaTeX tables and number macros used in the article to `paper/`. The manuscript itself is not part of this repository, so `make paper` applies only to the authors' working copy.

## Training runs (Kaggle sessions with two T4 GPUs)
1. Prepare data on a CPU session: `src/prep_bdd.py` and `src/prep_detrac.py` (seed 20261215). BDD100K images came from the `marquis03/bdd100k` mirror with labels from `solesensei/solesensei_bdd100k`; UA-DETRAC from `bratjay/ua-detrac-orig`.
2. Run `python kaggle/session.py --account A --session S --data_root <prepared data>` in a GPU session, where `A` and `S` select a slice of the manifest (Ultralytics 8.3.253).
3. Re-run failures once with `manifests/make_retry.py` (same manifest rows).

Main runs vary both `seed` and `data_seed`. In the pinned Ultralytics 8.3.253, `seed` alone does not change data order or worker augmentation streams (see `tests/smoke.py`), so `run_job.py` replaces the library's hard-coded data-loader seed. Upstream fixed this in 8.4.124 (PR #25815, August 2026); the pin is kept because it matches the versions used in the audited literature.

## Data terms
BDD100K and UA-DETRAC images and annotations are not redistributed. Split lists and model predictions are released; the YOLO-format labels used for evaluation are regenerated from the original annotations by `src/prep_*.py`. Obtain the datasets from their owners under their terms.

## Licence
Code: MIT (see `LICENSE`). Run outputs, split lists and predictions: CC BY 4.0. Predictions: Zenodo, https://doi.org/10.5281/zenodo.25434119.
