# CFM: Language-aligned Concept Foundation Model for Vision
<h3 align="center">
<a href="https://explainablemachines.com/members/kai-wittenmayer.html">Kai Wittenmayer</a>,
<a href="https://sukrutrao.github.io">Sukrut Rao</a>,
<a href="https://m-parchami.github.io">Amin Parchami-Araghi</a>,
<a href="https://www.mpi-inf.mpg.de/departments/computer-vision-and-machine-learning/people/bernt-schiele">Bernt Schiele</a>,
<a href="https://explainablemachines.com/members/jonas-fischer.html">Jonas Fischer</a>
<h3 align="center">
Max Planck Institute for Informatics, Saarland Informatics Campus, Saarbrücken, Germany  
  
<h3 align="center">
European Conference on Computer Vision (ECCV) 2026
</div>
</h3>

<h3 align="center">
<a href="https://arxiv.org/abs/2601.13798">Paper</a>
|
<a href="https://concept-foundation-model.mpi-inf.mpg.de/">Concept Network</a>
|
<a href="https://www.youtube.com/watch?v=bsljjwZ-gXE">Video</a>
|
<a href="assets/poster.pdf">Poster</a>
</h3>

---

<p align="center">
  <a href="assets/teaser.png">
    <img src="assets/teaser.png" width="100%">
  </a>
</p>

---

<p align="center">
  <b>Interactive Concept Network Demo:</b><br>
  <a href="https://concept-foundation-model.mpi-inf.mpg.de/">
    <img src="assets/teaser_website.gif" width="100%" alt="CFM Concept Network Demo">
  </a>
</p>


---

## 📰 News
* **[Sep 2026]**: 🚀 Interactive **Concept Network** has been released. Check out all 8k discoverd Concepts [here](https://concept-foundation-model.mpi-inf.mpg.de/)!
* **[Jun 2026]**: 🎉 CFM has been accepted as a **Spotlight** presentation at ECCV 2026!
* **[Apr 2026]**: Initial codebase released.
* **[Jan 2026]**: Our arXiv preprint is now available.
---

## Contents
- [Abstract](#abstract)
- [Set-up](#set-up)
- [Citation](#citation)

## Abstract

Language-aligned vision foundation models perform strongly across diverse downstream tasks. Yet, their learned representations remain opaque, making interpreting their decision-making difficult. 
Recent work decompose these representations into human-interpretable concepts, but provide poor spatial grounding and are limited to image classification tasks.
In this work, we propose CFM, a *language-aligned concept foundation model for vision* that provides fine-grained concepts, which are human-interpretable and spatially grounded in the input image.
When paired with a foundation model with strong semantic representations, we get explanations for *any of its downstream tasks*. Examining local co-occurrence dependencies of concepts allows us to define concept relationships through which we improve concept naming and obtain richer explanations.
On benchmark data, we show that CFM provides performance on classification, segmentation, and captioning that is competitive with opaque foundation models while providing fine-grained, high quality concept-based explanations.

---
## Set-up
### Prerequisites
- Miniforge/conda installed.
- Python 3.11 
- Recommended disk space: 4.5 TBs (For saving all dense features for SAE training) 

### Installing the Packages

Follow this workflow below to create a environment and
install the Python dependencies used by this project.

Conda / Miniforge:

```bash
# create the environment from the repository environment.yml
conda env create -f environment.yml

# activate
conda activate cfm-env

# install any remaining pip packages
pip install -r requirements.txt

# install cfm
pip install -e .
```
### CLIP-DINOiser Backbone
This repository requires the [CLIP-DINOiser](https://github.com/wysoczanska/clip_dinoiser) backbone. Download the `last.pt` checkpoint [here](https://github.com/wysoczanska/clip_dinoiser/blob/main/checkpoints/last.pt) and place it at `cfm/clip_dinoiser_backbone/checkpoints/last.pt`.
### Dataset for training Sparse Autoencoder (CC12M)

Download the Conceptual 12M (CC12M) dataset directly from Hugging Face: [conceptual_12m](https://huggingface.co/datasets/pixparse/cc12m-wds).

Once downloaded, configure the dataset path in `config.py`.
### Vocabularies for naming concepts
We use the following vocabularies for naming concepts:
* From [CLIP-Dissect](https://arxiv.org/abs/2204.10965) download [20k.txt](https://github.com/first20hours/google-10000-english/blob/master/20k.txt) and place in the vocab_dir as "clipdissect_20k.txt"
Additional custom vocabularies will be released soon. 

Set the path to vocab_dir in `config.py`.
### Datasets for training downstream classification probes, open-vocab segmentation evaluation and image captioning 
#### Classification probes datasets
These are the datasets on which linear probes are trained on the learnt concept bottleneck to form a concept bottleneck model (CBM). In our paper, we use 2 datasets: Places365, ImageNet. Instructions for running experiments on these datasets are provided below, for other datasets you may need to define your own utils.

* Download the respective datasets:
    * [Places365](https://pytorch.org/vision/main/generated/torchvision.datasets.Places365.html)
    * [ImageNet](https://www.image-net.org/): the validation images need to be sorted into one folder per class under `<imagenet_root>/val_categorized` (same layout as `<imagenet_root>/train`).
* Set the paths to the datasets in `config.py`.
#### Segmentation evaluation datasets
Please follow the [MMSeg data preparation document](https://github.com/open-mmlab/mmsegmentation/blob/main/docs/en/user_guides/2_dataset_prepare.md). 
```shell
dataset
├── ADE
│   ├── ADEChallengeData2016
│   │   ├── annotations
│   │   │   ├── training
│   │   │   ├── validation
│   │   ├── images
│   │   │   ├── training
│   │   │   ├── validation
├── Cityscapes
│   ├── leftImg8bit
│   │   ├── train
│   │   ├── val
│   ├── gtFine
│   │   ├── train
│   │   ├── val
├── coco_stuff164k
│   ├── images
│   │   ├── val2017
│   ├── annotations
│   │   ├── val2017  # *_labelTrainIds.png (COCO-Stuff) and *_instanceTrainIds.png (COCO-Object)
├── PascalVOC
│   ├── VOC2012
│   │   ├── JPEGImages
│   │   ├── SegmentationClass
│   │   ├── ImageSets
│   │   │   ├── Segmentation
│   ├── VOC2010
│   │   ├── JPEGImages
│   │   ├── SegmentationClassContext
│   │   ├── ImageSets
│   │   │   ├── SegmentationContext
│   │   │   │   ├── train.txt
│   │   │   │   ├── val.txt
```
#### Image Captioning
For image captioning (data, training, inference and concept steering), please refer to the [captioner/](captioner/README.md) folder.
## Usage
### Training (Can be skipped if you want to directly use the provided checkpoints and assigned names for concepts)
#### Concept Mapping: Training a Matryoshka BatchTopK Sparse Autoencoder (SAE)
##### Save the dense CLIP features on CC12M to train the SAE on
```
python scripts/save_dense_features.py --img_enc_name dinoclip_ViT-B/16 --probe_dataset cc12m
```
##### Train the SAE
```
python scripts/train_dict_sae.py --img_enc_name dinoclip_ViT-B/16 --use_wandb
```
#### Concept Relation Discovery
```
python scripts/save_conf_matrix_and_top_act.py --probe_dataset cc12m --probe_split "train" 
```
#### Concept Naming
```
Text embedding saving coming soon!
python scripts/save_concept_names.py --probe_dataset cc12m --probe_split "train"
```
### Download Pre-trained Checkpoints and Concept Names

You can download the necessary checkpoints and associated data from our cloud storage:  
[**Checkpoints and Assigned Names**](https://nextcloud.mpi-klsb.mpg.de/index.php/s/GBFQc3WRP45eY7t)

After downloading, please place the files into the following directory structures:

1. **SAE Checkpoint & Concept Names:**  
   Extract and place inside:  
   `{save_dir_root}/cc12m/dinoclip_ViT-B16/matryoshka/sae_checkpoints/k_12_ef_16_lr_0.0001_mf_[0.008,0.03,0.06,0.12,0.24,0.542]/trainer_0`

2. **Conditional Probability Matrix (D):**  
   Place inside:  
   `{probe_dir}/cc12m/dinoclip_ViT-B16/out/k_12_ef_16_lr_0.0001_mf_[0.008,0.03,0.06,0.12,0.24,0.542]/cc12m/train/Athres_0.001`

3. **Places365 Classification Probe Checkpoint:**  
   Place here:  
   `{probe_dir}/cc12m/dinoclip_ViT-B16/out/k_12_ef_16_lr_0.0001_mf_[0.008,0.03,0.06,0.12,0.24,0.542]/places365/example_linear_probe_places365.pt`

4. **ImageNet Classification Probe Checkpoint:**  
   Place here:  
   `{probe_dir}/cc12m/dinoclip_ViT-B16/out/k_12_ef_16_lr_0.0001_mf_[0.008,0.03,0.06,0.12,0.24,0.542]/imagenet/example_linear_probe_imagenet.pt`
### Quickstart Notebook: CFM and Downstream Tasks
Explore the `cfm_introduction.ipynb` notebook for a hands-on guide on running CFM and applying it to various downstream tasks.
### Visualization
#### Concept Visualization
```
python scripts/visualization/save_top_images_per_concept.py --probe_dataset cc12m --probe_split "train" 
```
### Evaluation
All commands below use the released SAE checkpoint (the default arguments). Run them from the repository root.

#### Interpretability metrics: Locality, Consistency, Impurity (Fig. 3)
Compute the metrics for one dataset, then summarize them:
```
python scripts/evaluation/interpretability/eval_concept_metrics.py --dataset partimagenet --partimagenet_root <PartImageNet_Seg/PartImageNet>
python scripts/evaluation/interpretability/summarize_concept_metrics.py --run "label=CFM,sae_dataset=cc12m,sae_type=matryoshka,img_enc_name=dinoclip_ViT-B/16,k=12,expansion_factor=16,lr=0.0001" \
    --metrics_subdir part_imagenet --dataset_title PartImageNet --plot_prefix partimagenet --summary_prefix partimagenet --background_label 40 --min_images 5

python scripts/evaluation/interpretability/eval_concept_metrics.py --dataset coco_stuff --coco_root <coco_stuff164k> --old_coco_label_mode
python scripts/evaluation/interpretability/summarize_concept_metrics.py --run "label=CFM,sae_dataset=cc12m,sae_type=matryoshka,img_enc_name=dinoclip_ViT-B/16,k=12,expansion_factor=16,lr=0.0001" \
    --metrics_subdir coco_stuff --dataset_title COCO-Stuff --plot_prefix coco --summary_prefix coco --background_label 0 --min_images 20
```
In the summary, `part_iou_mean_fg` is Locality, `consistent_iou_mean_fg` is Consistency and `impurity_mean_masked` is Impurity. PartImageNet expects `images/val` and `annotations/val`; COCO-Stuff (with `--old_coco_label_mode`) expects `images/val2017` and `stuffthingmaps/val2017` (from `stuffthingmaps_trainval2017.zip` of the [COCO-Stuff repository](https://github.com/nightrome/cocostuff)).

#### C<sup>2</sup>-Score (Fig. 3)
The C<sup>2</sup>-Score uses the implementation from [FaCT](https://github.com/m-parchami/FaCT). Clone it into `third_party/FaCT`, set the ImageNet path in `config.py`, then dump the top-activating images per concept and score them:
```
git clone https://github.com/m-parchami/FaCT.git third_party/FaCT
python scripts/evaluation/c2/save_c2_top_activations.py --probe_dataset imagenet --probe_split val --top_k 10 --min_activation 0.1 --output_dir output/c2_dump
python scripts/evaluation/c2/run_c2_score.py --concept_dump_path output/c2_dump --method_name cfm --min_entry_count 10 --output_path output/cfm_c2_scores.pt
```

#### Open-vocabulary segmentation (Tab. 1)
Segmentation needs MMSegmentation and a separate environment:
```
conda create -n cfm-seg python=3.10 && conda activate cfm-seg
pip install -r requirements-segmentation.txt && pip install -e .
```
Set `data_root` in the dataset configs in `open_seg_configs/` (see the dataset layout above), then evaluate one or more configs:
```
python scripts/evaluation/segmentation/eval_open_vocab_segmentation.py --upsampler bilinear \
    --dataset_config_name cfg_voc20 --dataset_config_name cfg_ade20k
```
Without background prompt: `cfg_voc20`, `cfg_context59`, `cfg_coco_stuff164k`, `cfg_city_scapes`, `cfg_ade20k`. With background prompt: `cfg_context60`, `cfg_coco_object`, `cfg_voc21`. COCO-Stuff and Cityscapes need the label conversion from the [MMSeg data preparation](https://github.com/open-mmlab/mmsegmentation/blob/main/docs/en/user_guides/2_dataset_prepare.md). `--method clip_dinoiser` evaluates the opaque CLIP-DINOiser baseline. `--upsampler anyup` gives the CFM<sup>+(AnyUp)</sup> rows, but AnyUp requires torch>=2.4, which this environment does not provide.

#### Classification probes (Tab. 2)
With the released checkpoint, this reproduces the classification results (IMN, Places) of the 8k (Default) row in Tab. 2. Save the dense features and train the probe with the best configuration of the hyperparameter sweep in App. B.5 (selected on a held-out 10% of the training set):
```
python scripts/save_dense_features.py --probe_dataset imagenet
python scripts/evaluation/classification/train_linear_probe.py --probe_dataset imagenet --probe_aggregation_method mean_max \
    --probe_train_bs 512 --probe_lr 1e-4 --probe_sparsity_loss L1 --probe_sparsity_loss_lambda 8
```
For Places365, use `--probe_dataset places365` and `--probe_sparsity_loss_lambda 4`.

---
## Citation

If you find this work useful, please cite the arXiv preprint:

```tex
@inproceedings{wittenmayer2026cfm,
  title={CFM: Language-aligned Concept Foundation Model for Vision},
  author={Wittenmayer, Kai and Rao, Sukrut and Parchami-Araghi, Amin and Schiele, Bernt and Fischer, Jonas},
  booktitle={European Conference on Computer Vision},
  pages={173--191},
  year={2026},
  organization={Springer}
}
```


