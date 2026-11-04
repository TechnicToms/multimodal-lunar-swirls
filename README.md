<a id="readme-top"></a>

<br />
<div align="center">
  <a href="https://github.com/TechnicToms/multimodal-lunar-swirls">
    <img src="images/SelectedSites.png" alt="Selected lunar swirl sites" width="450">
  </a>

  <h3 align="center">Multimodal Lunar Swirls</h3>

  <p align="center">
    A masked-autoencoder framework with a probing protocol for cross-modal structure in heterogeneous lunar remote sensing archives.
  </p>
</div>


## About
This repository contains the data pipeline, the tokenizers, the multimodal masked autoencoder, and every analysis script behind the paper *"Probing Lunar Swirls with a Multimodal Transformer: A Masked Autoencoder Framework for Heterogeneous Planetary Remote Sensing"* (Computers & Geosciences, manuscript CAGEO-D-26-00840, under review).

Twelve co-registered modalities at 300 pixels per degree enter the model: WAC reflectance, four elemental abundances (titanium, iron, aluminum, calcium), two mineral abundances (plagioclase, pyroxene), the 1 µm integrated band depth, brightness temperature from the M³ thermal correction, two Mini-RF polarization channels, and the geographic position as a text channel. The dataset covers 53 sites in 8 swirl complexes. One Cosmos-style VQ-VAE tokenizer is trained per image modality, a regex tokenizer handles the coordinates, and one shared transformer encoder-decoder is trained to reconstruct masked tokens of any modality from the others.

The trained model is then used as a probe rather than as a detector:
- **Leave-One-Out and Leave-One-In** probes measure how necessary and how sufficient each modality is for separating swirl tokens from their surroundings, scored by AUROC and AUPRC under stratified and leave-one-complex-out cross-validation with bootstrap intervals.
- **Permutation importance** cross-checks the ablations within the probe's training distribution.
- **Decoder cross-attention** and **Representational Similarity Analysis** describe how the model routes and arranges information.
- **Reconstruction metrics** separate tokenizer round-trip loss from cross-modal inference.
- **Spatially resolved cross-modal coupling** contrasts the reconstruction loss of a target modality inside and outside swirls when a group of inputs is withheld, with cluster-bootstrap intervals over complexes and sites.
- **Baselines**: a non-masked autoencoder, a CNN, single-modality autoencoders, and classical classifiers on per-token statistics, plus a control with the Clementine optical maturity parameter.

Built with PyTorch and Lightning. Spectral normalization, the derivation of the M³ products, and the co-registration are done in MATLAB. Everything downstream is Python.

## Environment
Python 3.13.5, CUDA 12.8, PyTorch 2.9.1, Lightning 2.5.6, scikit-learn 1.8.0. The exact package set of the paper runs is in [`requirements-pinned.txt`](requirements-pinned.txt), a loose list in [`requirements.txt`](requirements.txt).

```sh
git clone https://github.com/TechnicToms/multimodal-lunar-swirls
cd multimodal-lunar-swirls
python -m venv .venv && source .venv/bin/activate
pip install -r requirements-pinned.txt
```

Hardware used for the paper: two NVIDIA RTX A6000 (48 GB). Training the full model needs one GPU with 24 GB or more. The probes and the coupling analysis run on a single GPU.

## Data
The orbital products are public: LRO WAC and Mini-RF, Chandrayaan-1 M³, and Clementine OMAT from the NASA Planetary Data System, and the swirl outlines of Denevi et al. (2016). The co-registered site cubes (one MATLAB `.mat` cube per site, about 10 GB per site), the derived abundance and brightness-temperature maps, and the trained weights are not in this repository. They are available from the corresponding author on request.

All scripts expect the site cubes under one data root. The root is set in two places:
- `DATA_DIR` at the top of [`experimental_results/common.py`](experimental_results/common.py) (the revision analyses),
- the `data_dir` entry of the hyperparameter dictionary in [`trainModel.py`](trainModel.py) (training).

Site folders follow the names in `data/mmAllLoader.py` (`rainer-gamma`, `swirl` for Descartes, `swirl-airy`, `swirl-goddard-c`, `swirl-moscoviense`, `swirl-mare-ingenii`, `swirl-gerasimovich`, `swirl-rumfold-t`). Large intermediate artefacts (pre-tokenized tiles, cached embeddings, checkpoints of the retrained models) are written below the data root, paper-facing CSV and JSON tables to `revision_results/` in the repository.

## Pipeline
Run every script from the repository root.

### 1. Per-modality tokenizers (paper Section 4.2)
```sh
python trainTokenizerCosmos.py
```
Trains one Cosmos VQ-VAE tokenizer per image modality declared in [`data/modalityInfo.py`](data/modalityInfo.py). The regex tokenizer for the coordinates is under [`tokenizer/wordpiece/`](tokenizer/wordpiece/).

### 2. Multimodal masked autoencoder (paper Section 4.1)
```sh
python trainModel.py
```
Two stages: the 11 image modalities first, then the full 12-modality model initialized from that checkpoint. The exact hyperparameters, epochs, optimizer steps, and parameter counts of both stages of the paper model are recorded in [`configs/paper_model_config.json`](configs/paper_model_config.json).

### 3. Analyses of the paper (Section 5)
The scripts in [`experimental_results/`](experimental_results/) produce every table and figure of the paper. Shared code (site registry, tile datasets, the paper's 90/10 split, the linear probe, bootstrap intervals, run metadata) lives in `common.py`.

| Script | Produces | Paper |
|---|---|---|
| `pretokenize.py`, `build_raw_cache.py` | pre-tokenized tiles and raw-tile cache below the data root | preparation |
| `exp1_loco_probe.py` | linear probe, LOO drops, LOI gains under stratified, LOCO, and never-seen protocols | Section 5.1, 5.2, Figure 4, Table 1 |
| `train_revision_mae.py`, `train_revision_cnn.py`, `cnn_model.py`, `fast_attention.py` | retrained MAEs (other held-out complex, from scratch, single-modality, non-masked) and the CNN | Section 5.3 |
| `exp2_eval.py`, `collect_run.py`, `exp3_summary.py` | reconstruction metrics, coupling contrasts, deviation maps, and the baseline summary of every trained model | Table 2 |
| `taskJ_classical_baselines.py`, `taskM_classical_more.py`, `taskP_forest_auc.py` | classical classifiers on per-token statistics | Table 2 |
| `taskT_omat.py`, `taskU_omat_probes.py` | Clementine OMAT alignment and maturity control | Section 5.3, Table 2, Appendix B.1, Figure 11 |
| `taskB_attention_rsa.py`, `taskF_input_correlation.py` | decoder cross-attention, RSA, input correlations | Sections 5.4, 5.5, Figures 6, 7 |
| `taskC_bt_check.py`, `taskC_bt_masked.py` | brightness-temperature coverage and masked reconstruction metrics | Section 5.6, Table 3 |
| `taskD_per_complex_coupling.py`, `taskK_cluster_coupling.py`, `taskL_threshold_free.py`, `taskO_auc_supplement.py`, `taskR_retrained_loo_auc.py` | per-complex coupling signs, cluster-bootstrap and random-effects intervals, AUROC of the deviation maps | Section 5.7, Table 6, Figures 9, 10 |
| `taskE_permutation.py`, `taskE_rank_agreement.py` | permutation importance and agreement between the importance measures | Section 5.8, Table 7 |
| `taskG_dataset_facts.py`, `taskH_site_clarity.py` | site, tile, token, and positive-ratio counts | Section 3, Appendix B |
| `taskH_figdata.py`, `taskN_figures.py`, `taskQ_site_figure.py`, `taskS_figures.py` | figure data and the site, deviation, and OMAT map figures | Figures 5, 9, 11 |
| `paper_model_config.py`, `revision_data.py`, `strip_checkpoints.py` | configuration export, data helpers, tokenizer-free release checkpoints | Appendix A |
| `experiment_utils.py`, `exp2_loo_ablation.py`, `exp3_loi_evaluation.py`, `exp4_attention_analysis.py`, `exp6_rsa.py`, `exp7_recon_acc.py`, `exp8_anomaly.py`, `exp9_anomaly_group.py` | model loading, embedding extraction, and the original probe, attention, RSA, reconstruction, and coupling routines that the scripts above import | library |

Every output folder receives a `metadata.json` with seed, git commit, host, and configuration. Seeds are 42 throughout (data split, probes, bootstrap) and 1000 to 1004 for the permutation shuffles.

Site-map figures (paper Figure 1) come from [`visualizeExtractedSites.py`](visualizeExtractedSites.py). The MATLAB scripts for normalization and co-registration are in [`matlab_preprocessing/`](matlab_preprocessing/).

## Repository layout
```
data/                  Site datasets, transformations, modality registry
tokenizer/             Cosmos VQ-VAE and regex-based coordinate tokenizer
embeddings/            Per-modality encoder and decoder embedding heads
masking/               Dirichlet-weighted unified masking across modalities
model/                 Transformer encoder and decoder of the MAE
losses/                L1, gradient, perceptual (VGG-19), and token-modality losses
prediction/            Inference helpers
experimental_results/  Analyses of the paper (Section 5)
configs/               Hyperparameters of the paper model
matlab_preprocessing/  MATLAB pipeline for normalization and co-registration
helpers/               Logger, Lambert shading, TikZ exporter
```

## Checkpoints and result tables
The stripped checkpoints of the paper model and of the retrained baselines (under 40 MB each without the tokenizer weights) and the CSV and JSON tables behind every figure will be attached to a tagged release once the paper is accepted.

## License
Distributed under the MIT License. See [`LICENSE.txt`](LICENSE.txt).

## Contact
Tom Sander, Image Analysis Group, TU Dortmund University, `tom.sander@tu-dortmund.de`
