# ST-Models

Single-task baseline models (random forest, Gaussian process regression, support vector regression
and a deep neural network) for solubility, lipophilicity, melting point and hydration free energy
prediction.

Code accompanying the preprint **Multitask Neural Networks for Multi-Solvent Solubility Prediction:
Joint Learning with Lipophilicity, Melting Point, and Hydration Free Energy** (P. Kalhor, 2026).
Preprint: https://doi.org/10.26434/chemrxiv.15012822/v1

## Overview

The scripts train one model per prediction task and are used as single-task baselines for the
multitask models of the study. Molecules are represented by Morgan fingerprints computed from SMILES
strings and combined with precomputed molecular features.

| File | Description |
|---|---|
| `RF.py` | Random forest regression (scikit-learn), with randomised hyperparameter search. |
| `GP.py` | Gaussian process regression (scikit-learn). |
| `SVR.py` | Support vector regression (scikit-learn), with randomised hyperparameter search. |
| `DNN.py` | Single-task deep neural network (TensorFlow/Keras). Its hyperparameters were taken from selected models of the multitask MT-DNN optimisation (see Table S3 of the Supporting Information of the preprint) |

## Requirements

Python with the following main packages: NumPy, pandas, scikit-learn, RDKit, TensorFlow/Keras
(for `DNN.py`) and Matplotlib (for `DNN.py`).

The scripts use RDKit's `GetMorganFingerprintAsBitVect`, which is deprecated in recent RDKit
releases. If it is no longer available in your RDKit version, use a release in which it still works
(or replace it with the equivalent Morgan fingerprint generator).
The experiments were run with Python 3.10.6, TensorFlow 2.9.1, PyTorch 1.10.2, BoTorch 0.6.2,
GPyTorch 1.8.1, RDKit 2022.09.1, scikit-learn 1.1.1, NumPy 1.23.1 and pandas 2.1.4.

## Input data

Each script reads the following three files from the working directory:

- `smiles.csv`: molecular SMILES strings (column `smiles`).
- `solubilities.csv`: target values for the prediction tasks.
- `Normalized_features.csv`: precomputed molecular features.

Rows in the three files correspond to the same molecules in the same order. The files are not
stored in this repository; they are the same input files as in
[MT-DNN](https://github.com/payamkalhor/MT-DNN), but in single-task form. 

The data (16 of the 19 tasks; the three Reaxys-derived datasets cannot be redistributed) are
available on Zenodo: https://doi.org/10.5281/zenodo.24731798. The files there are named
`smiles_public.csv`, `solubilities_public.csv` and `Normalized_features_public.csv`; rename them to
`smiles.csv`, `solubilities.csv` and `Normalized_features.csv` to run the code.

## Usage

Place the three input files in the working directory and run a script, for example:

```
python RF.py
```

The same applies to `GP.py`, `SVR.py` and `DNN.py`. The scripts first compute the Morgan
fingerprints and write them to `fingerprints.csv`, then train and evaluate the model.

## Related repositories

This repository is part of a set of repositories accompanying the preprint
(https://doi.org/10.26434/chemrxiv.15012822/v1):

* [MT-DNN](https://github.com/payamkalhor/MT-DNN): multitask DNN with multi-objective Bayesian
  optimisation for the 19 tasks.
* [MT-ST-MEGAN](https://github.com/payamkalhor/MT-ST-MEGAN): multitask and single-task MEGAN model.
* [ST-GATv2](https://github.com/payamkalhor/ST-GATv2): single-task GATv2 models.
* [ST-Models](https://github.com/payamkalhor/ST-Models): single-task RF, GPR, SVR and DNN
  (hyperparameters taken from selected MT-DNN) baselines.
* [ST-DNN-Full](https://github.com/payamkalhor/ST-DNN-Full): single-task DNN model with the
  hyperparameters optimized fully with multi-objective Bayesian optimisation.

## Citation

If you use this code, please cite the associated preprint:

```bibtex
@misc{kalhor2026multitask,
  author    = {Kalhor, Payam},
  title     = {Multitask Neural Networks for Multi-Solvent Solubility Prediction: Joint Learning with Lipophilicity, Melting Point, and Hydration Free Energy},
  year      = {2026},
  publisher = {ChemRxiv},
  doi       = {10.26434/chemrxiv.15012822/v1},
  url       = {https://doi.org/10.26434/chemrxiv.15012822/v1},
  note      = {Preprint}
}
```

## License

The code in this repository is released under the MIT License (see `LICENSE`). This licence applies
to the code only. The data remain subject to the licences of their original sources, which are
listed in the preprint cited above.
