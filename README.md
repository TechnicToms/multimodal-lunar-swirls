<a id="readme-top"></a>

<br />
<div align="center">
  <a href="https://github.com/TechnicToms/multimodal-lunar-swirls">
    <img src="images/SelectedSites.png" alt="Selected lunar swirl sites" width="450">
  </a>

  <h3 align="center">Multimodal Lunar Swirls</h3>

  <p align="center">
    A masked-autoencoder framework for probing non-linear cross-modal structure in heterogeneous lunar remote sensing archives.
  </p>
</div>


## About
This repository contains the data pipeline, tokenizers, multimodal masked autoencoder, and probing experiments used in the paper *"Probing Lunar Swirls with a Multimodal Transformer: A Masked Autoencoder Framework for Heterogeneous Planetary Remote Sensing"*.

We co-register 12 remote-sensing modalities (optical WAC reflectance, M³-derived elemental abundance and mineralogy, spectral indices, Mini-RF radar Stokes parameters, Diviner brightness temperature, and a textual position channel) over 56 globally distributed lunar swirl sites across 8 swirl complexes at 300 ppd. One Cosmos-style VQ-VAE tokenizer is trained per modality, and a single shared masked-autoencoder transformer is trained on top of the resulting token streams.

The trained model is then turned into a diagnostic instrument via a structured probing protocol:
- **Leave-One-Out / Leave-One-In** ablations to measure modality necessity and sufficiency,
- **Cross-modal attention** inspection,
- **Representational Similarity Analysis** (RSA) to test whether geophysical content is embedded separately from spatial coordinates,
- **Reconstruction metrics** for image and text channels,
- **Spatially-resolved cross-modal coupling** that contrasts in-swirl versus off-swirl behaviour to test competing swirl-formation hypotheses (maturation retardation, cometary impact, electrostatic dust transport, thermophysical modification).

Built with PyTorch + Lightning. Spectral normalization and inter-modality coregistration are performed in MATLAB; everything downstream of that is in Python.

## Getting started

### Prerequisites
Hardware: a Linux workstation with at least one CUDA-capable GPU (training in the paper used two NVIDIA A6000 GPUs; inference runs on a single GPU with 24 GB of VRAM).

The processed `swirls-correlations` dataset is required. It is not distributed in this repository.

* Mount the network share (Linux):
  ```sh
  sudo mount -t cifs -o username=YOUR_USERNAME //SERVER_IP_ADDRESS/swirls-correlations /mnt/swirls-correlations
  ```
* Or copy it to a local directory and point the training/evaluation scripts
  at that path via their `data_dir` / `root` hyperparameter.

### Installation
```sh
git clone https://github.com/TechnicToms/multimodal-lunar-swirls
cd multimodal-swirl
pip install -r requirements.txt
```
Tested with Python 3.12 and a single CUDA GPU.

## Usage
The pipeline runs in three stages, in order.

### 1. Per-modality tokenizers (paper §4.2)
```sh
python trainTokenizerCosmos.py
```

Iterates over every modality declared in [`data/modalityInfo.py`](data/modalityInfo.py) and trains a dedicated Cosmos VQ-VAE tokenizer, skipping any modality that already has a checkpoint under `tb_logs/tokenizerCosmos/<modality>/`.

### 2. Multimodal masked autoencoder (paper §4.1)
```sh
python trainModel.py
```

Loads the frozen tokenizers from step 1, embeds every modality into a shared token sequence, applies the unified Dirichlet-weighted masking strategy, and trains the encoder-decoder transformer with the modality-wise cross-entropy objective described in equations (1)-(2) of the paper. The textual position channel uses the regex-based geospatial tokenizer described in §4.3 (implementation under [`tokenizer/wordpiece/`](tokenizer/wordpiece/)).

### 3. Downstream experiments (paper §5)
Each script in [`experimental_results/`](experimental_results/) corresponds to one analysis in the paper:

| Script | Paper section |
|---|---|
| [`exp1_baseline.py`](experimental_results/exp1_baseline.py) | §5.1 baseline F1 of the linear probe |
| [`exp2_loo_ablation.py`](experimental_results/exp2_loo_ablation.py) | §5.1–5.2 Leave-One-Out ablation |
| [`exp3_loi_evaluation.py`](experimental_results/exp3_loi_evaluation.py) | §5.1–5.2 Leave-One-In evaluation |
| [`exp4_attention_analysis.py`](experimental_results/exp4_attention_analysis.py) | §5.3 cross-modal attention weights |
| [`exp6_rsa.py`](experimental_results/exp6_rsa.py) | §5.4 Representational Similarity Analysis |
| [`exp7_recon_acc.py`](experimental_results/exp7_recon_acc.py) | §5.5 image and text reconstruction metrics |
| [`exp9_anomaly_group.py`](experimental_results/exp9_anomaly_group.py) | §5.6 spatially-resolved multi-modal coupling (per target) |
| [`exp9_merge_targets.py`](experimental_results/exp9_merge_targets.py) | §5.6 aggregation across targets |

Run each script from the repository root:

```sh
python experimental_results/exp2_loo_ablation.py
```

Site-map figures (paper Fig. 1) are produced by
[`visualizeExtractedSites.py`](visualizeExtractedSites.py).

MATLAB scripts used for spectral normalization and the WAC ↔ Mini-RF ↔ M³ coregistration are kept in [`matlab_preprocessing/`](matlab_preprocessing/) for reference.


## Repository layout
```
data/                  Per-region datasets, transformations, modality registry
tokenizer/             Cosmos VQ-VAE and regex-based positional tokenizer
embeddings/            Per-modality encoder/decoder embedding heads + Merge4
masking/               Dirichlet-weighted unified masking across modalities
model/                 Transformer encoder/decoder used by the MAE
losses/                L1, gradient, perceptual (VGG-19), and token/modality losses
prediction/            Inference helpers (init full input / empty target)
experimental_results/  Downstream evaluations from paper §5
matlab_preprocessing/  MATLAB pipeline for normalization and coregistration
helpers/               Logger, Lambert shading, TikZ exporter
```

## License
Distributed under the MIT License. See [`LICENSE.txt`](LICENSE.txt) for details.


## Contact
Tom Sander — Image Analysis Group, TU Dortmund University —
`tom.sander@tu-dortmund.de`

## Top contributors
<a href="https://github.com/TechnicToms/multimodal-lunar-swirls/graphs/contributors">
  <img src="https://contrib.rocks/image?repo=TechnicToms/multimodal-lunar-swirls" alt="Top contributors" />
</a>

