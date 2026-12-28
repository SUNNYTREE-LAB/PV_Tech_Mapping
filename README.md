<h1 align="center">Global technology-resolved mapping enables differentiated photovoltaic recycling</h1>

<h4 align="center">
    <a href="https://scholar.google.com/citations?user=GJSPWXYAAAAJ">Xiaopeng Zeng</a><sup>1, 2</sup>,
    <a href="https://github.com/">Weilu Sun</a><sup>1</sup>,
    <a href="https://scholar.google.com/citations?hl=en&user=vDS0bxMAAAAJ">Yifei Yuan</a><sup>1, 3</sup>,
    <a href="https://scholar.google.com/citations?hl=en&user=fK57HDMAAAAJ">Zaiwei Wang</a><sup>1</sup>,
    <a href="https://scholar.google.com/citations?hl=en&user=IUEzvAsAAAAJ">Liqun Sun</a><sup>1, *</sup>

</h4>
<p align="center">
  <sup>1</sup>Shenzhen Institutes of Advanced Technology, Chinese Academy of Sciences<br>
  <sup>2</sup>School of Computer Science and Technology, Harbin Institute of Technology (Shenzhen)<br>
  <sup>3</sup>Department of Geography and Resource Management, The Chinese University of Hong Kong<br>
  <sup>*</sup>Corresponding author
</p>

<h5 align="center">

[arXiv](https://link.springer.com/article/10.1007/s11432-025-5107-7)
</h5>

We mapped five photovoltaic (PV) module technologies across **37,545 utility-scale plants** worldwide and reconstructed their deployment from **1984 to 2025**. This repository provides the two models we used to locate PV arrays in satellite imagery and identify their module technologies.

## ✅Mapping Product
Our technology-resolved PV mapping product is publicly available on [Zenodo](https://zenodo.org/records/21901922)

## 🌍 Global Technology-resolved PV Mapping

The global mapping product shows the distribution of module technologies at individual PV plants. In the Fig. 1, each point represents a plant. Colour indicates module technology and point size indicates installed capacity. The profiles beside and below the world map show total capacity in 2° latitude and longitude bands.

![Global distribution of PV plants by module technology and capacity, with seven regional enlargements and capacity profiles](asset/pv_tech_mapping.jpg)


## 📖 Abstract
Rapid expansion of global solar photovoltaic (PV) locks in substantial waste containing valuable metals and potential pollutants. Yet assessments assuming regional technology averages obscure differences in module composition and treatment. Here we develop a technology-resolved global asset inventory to classify five technologies across 37,545 utility-scale PV plants, and reconstruct their deployment and technological transitions from 1984 to 2025. Under early-loss assumptions, cumulative retired system waste reaches 188.5-277.4 Mt by 2050, with US$380 billion recoverable in the net-zero scenario. Precious-metal hotspots coincide with pollution risks from crystalline-silicon (c-Si), but diverge from co-occurring potential pollutants and critical minerals in thin-film modules. Although thin films represent under 1.9% of capacity, 65.0% of their retired mass falls within c-Si-dominated areas. For a fixed collection area, plant-level technology labels raise thin-film coverage from 60.6% under volume-based siting to 97.7%, sharply cutting search costs for targeted recovery of scarce and high-risk waste. From thin-film distributions, we propose 12 candidate centres worldwide to assess dedicated-line recycling feedstock. Our results show that tailoring recycling to module composition and retirement timing strengthens critical-mineral circularity and reduces pollution risks at source. This study informs differentiated global PV recycling, supporting sustainable PV expansion.

![Study framework linking satellite-based PV mapping to material flow analysis and recycling network planning](asset/framework.jpg)

*The code in this repository covers the two mapping stages in the left panel. The study uses the resulting inventory to estimate when and where modules will retire and to assess recycling options by technology.*

## 🛰️ Two-Stage PV Mapping

### 1. PV segmentation · [`pv_recog/`](pv_recog/README.md)

**Where are the PV arrays?** TransUNet processes 12-band satellite images in tiles of 256 × 256 pixels and exports a binary mask for each scene. The mask separates PV arrays from roads, vegetation and other background features so that the classifier can focus on the arrays.

### 2. Module technology classification · [`pv_cls/`](pv_cls/README.md)

**Which module technologies are installed?** SpectralFormer (CAF mode) uses the spectral measurements in a 5 × 5 neighbourhood to classify each selected pixel. The resulting colour-coded map distinguishes five technologies in two groups.

| Technology group | Module technologies |
| --- | --- |
| Crystalline silicon (c-Si) | Monocrystalline silicon (Mono-Si) and polycrystalline silicon (Poly-Si) |
| Thin film | Cadmium telluride (CdTe), copper indium gallium selenide (CIGS) and amorphous silicon (a-Si) |

Plant-level labels help locate thin-film modules even in regions dominated by crystalline silicon. For example, recyclers can use the map to find CdTe plants when assessing how much material a dedicated tellurium recovery line could receive.

## 📗Datasets
<center>
    <img src="asset/global_pv_seg_dataset.jpg" alt="Global_PV_seg_dataset.">
</center>

`Global_PV_seg_dataset.zip` contains the global utility-scale PV power plant segmentation dataset developed in this study.
<center>
    <img src="asset/global_pv_cls_dataset.jpg" alt="Global_PV_cls_dataset.">
</center>

`Global_PV_cls_data.zip` contains the PV module technology data at the power-plant scale.

`Global_PV_cls_dataset.zip` contains the global dataset used for PV module technology classification in this study.

The dataset can be downloaded from [Zenodo dataset](https://zenodo.org/records/21903668).

## 🛠️ Getting Started

Choose a task and place the corresponding images and masks from the [Zenodo dataset](https://zenodo.org/records/21903668) in the data directory below. Download the trained weights and save them at the indicated path, creating directories as needed. All paths are relative to the repository root.

| Trained weights | Default data directory | Save weights as |
| --- | --- | --- |
| [TransUNet for segmentation](https://drive.google.com/file/d/1vkY4j7bxsasMuH-gNaq6Yu_n5OhL3IzR) | `pv_recog/data/Global_PV_seg_dataset/` | `pv_recog/model/pv_seg.pth` |
| [SpectralFormer for classification](https://drive.google.com/file/d/1g_KziiTGRVhR2x_wsHEmbfIXsBoKUBh7) | `pv_cls/data/Global_PV_cls_dataset/` | `pv_cls/checkpoint/pv.pt` |

Install a CUDA-enabled build of PyTorch 2.7.0 and run each example separately from the repository root.

**Test PV segmentation**

```bash
cd pv_recog
python -m pip install -r requirements.txt
python test.py --ckpt_path ./model/pv_seg.pth
```

**Validate module technology classification**

```bash
cd pv_cls
python -m pip install -r requirements.txt
python val.py --ckpt_path ./checkpoint/pv.pt
```

The scripts evaluate the two models independently. `pv_recog/test.py` writes binary masks to `pv_recog/results/PV/`. `pv_cls/val.py` uses the dataset’s five-class reference masks to select and score labelled pixels, then saves technology maps to `pv_cls/results/`. The binary segmentation masks alone cannot supply the reference technology labels.

For the expected file layout, training commands and evaluation metrics, see the [segmentation guide](pv_recog/README.md) and [classification guide](pv_cls/README.md).

## 📜 Citation

If you use this code in your research, please cite our preprint. If you use the mapping product or dataset, please also cite the preprint or corresponding Zenodo record.
```bibtex
@article{FusionPVMapping,
  title={Global high-resolution mapping of photovoltaic power plants from 2019 to 2025 using unsupervised index-based multi-source data fusion method},
  author={Xiaopeng Zeng, Weilu Sun, Mingming Jia, Zhaohui Xue, Chan Zhou, and Liqun Sun},
  journal={International Journal of Applied Earth Observation and Geoinformation},
  year={2025},
  volume={145},
  pages={105005},
  issn={1569-8432},
  doi={https://doi.org/10.1016/j.jag.2025.105005}
}
```

## 🙏 Acknowledgements

Thanks to [geemap](https://geemap.org/) and the [Google Earth Engine (GEE) platform](https://earthengine.google.com/). 
GEE provides open access to global remote sensing data. Geemap offers convenient data download APIs, enabling us to download data from the GEE platform. We also thank the authors of [TransUNet](https://github.com/Beckschen/TransUNet) and [SpectralFormer](https://github.com/danfenghong/IEEE_TGRS_SpectralFormer) for sharing their implementations. 

## 📬Contact
If you have any questions regarding the repo, please contact Xiaopeng Zeng (xpzeng666@gmail.com) or create an issue.
