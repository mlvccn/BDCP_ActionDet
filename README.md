# BDCP

This repository contains the open-source release of **Mitigating Background Bias and Exploiting Class Text Priors for Open-Vocabulary Spatiotemporal Action Detection (BDCP)**. This release is organized for the `JHMDB` setup only, and only the `JHMDB` configuration file is provided for training and evaluation.

## Abstract

Spatiotemporal action detection (STAD) aims to localize action instances in untrimmed videos and recognize their action classes. Open-vocabulary STAD further extends this task by requiring models to detect both seen base classes and unseen novel classes during training. Despite recent progress, existing methods suffer from two major limitations: 1) action recognition tends to be biased toward static background cues that co-occur with base classes, weakening generalization to novel classes; and 2) most methods predict each class independently against a single text prototype, thereby neglecting the semantic relationships among class labels. To address these issues, we propose the Background Debiasing with Class-text Priors (BDCP) framework for open-vocabulary STAD. Specifically, we design a Background Debiasing (BD) module that decomposes global video features into dynamic and background components, and randomly suppresses the background component during training to reduce the reliance of model on static scene cues, thereby improving generalization to novel classes. We further introduce a Class text-Visual semantic Fusion (CVF) module that models the textual relationships among action classes as class text priors, which guide the instance-level visual feature enhancement via cross-attention. Experiments on three benchmarks, including UCF101-24, J-HMDB-21, and AVA, demonstrate that BDCP achieves state-of-the-art results among open-vocabulary spatiotemporal action detection methods.

<p align="center">
<img src="assets/bdcp_framework.png" alt="BDCP Framework" width="600px"/>
</p>

## Installation
- Create conda environment:
```bash
conda create -n bdcp python=3.7
```

- Install PyTorch:
```bash
pip install torch==1.13.1+cu117 torchvision==0.14.1+cu117 torchaudio==0.13.1 --extra-index-url https://download.pytorch.org/whl/cu117
```

- Install other libraries:
```bash
pip install -r requirements.txt
```

## Data Preparation
- Please refer to the dataset preparation steps for [JHMDB](https://github.com/open-mmlab/mmaction2/blob/main/tools/data/jhmdb/README.md).

- Organize the data folders as follows:

```bash
data
|-- JHMDB
|   |-- openworld
|   |-- Frames
|   |-- JHMDB-MaskRCNN.pkl
|   `-- JHMDB-GT.pkl
```

## Models
- Please download the pretrained `CLIP-ViP-B/16` checkpoint from [XPretrain/CLIP-ViP](https://github.com/microsoft/XPretrain/tree/main/CLIP-ViP). After downloading, make sure the file is located at `./pretrained/pretrain_clipvip_base_16.pt`.

## Configuration
- `config_files/jhmdb/bdcp_e2e.yaml`: JHMDB open-vocabulary training and evaluation.

## Main Results on JHMDB
The table below reports the main open-vocabulary results on the JHMDB-21 dataset under the 50%-50% base/novel split.

| Method | Backbone | Pre-train | frame-mAP@0.5 (Mean/Base/Novel) | video-mAP@0.5 (Mean/Base/Novel) |
| --- | --- | --- | --- | --- |
| STMixer | CLIP-ViP | HD-VILA-100M | - / - / - | 49.16 / 73.06 / 27.44 |
| OpenMixer | CLIP-ViP | HD-VILA-100M | 81.20 / 88.22 / 74.82 | 86.34 / 90.75 / 82.33 |
| **BDCP (Ours)** | CLIP-ViP | HD-VILA-100M | **83.47 / 90.17 / 77.37** | **87.58 / 92.58 / 83.03** |


## Training
```bash
CUDA_VISIBLE_DEVICES=0,1,2,3 bash trainval.sh train
```

## Validation
```bash
CUDA_VISIBLE_DEVICES=0,1,2,3 bash trainval.sh eval
```

## Qualitative Results

Representative qualitative results on JHMDB-21 are shown below.

<p align="center">
<img src="assets/bdcp_qualitative_jhmdb.png" alt="BDCP Qualitative Results on JHMDB" width="400px"/>
</p>

## Contact
If you have any questions, please feel free to contact Mr. Lingfeng He via email(232050197@hdu.edu.cn).

## Acknowledgements

This project is built upon [STMixer](https://github.com/MCG-NJU/STMixer), [CLIP-ViP](https://github.com/microsoft/XPretrain/CLIP-ViP), and [OpenAI-CLIP](https://github.com/openai/CLIP). We sincerely thank contributors of all these great open-source repositories.

## Citation
If this project helps your research, please update the citation entry below with your final publication metadata:

```bibtex
@article{bdcp,
  title={Mitigating background bias and exploiting class text priors for open-vocabulary spatiotemporal action detection},
  author={Author information to be updated},
  journal={To be updated},
  year={To be updated}
}
```
