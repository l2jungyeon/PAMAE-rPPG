# PAMAE-rPPG
> PAMAE-rPPG: Peak-Aware Masked AutoEncoder with Physiological Prior Learning for Time-Domain rPPG Enhancement

<p align="center">
  <img src="./figures/overview_framework.png" alt="framework" style="zoom: 25%;" />
</p>

---

## :wrench: Setup

1.  `bash setup.sh`

2.  `conda activate rppg-toolbox`

3.  `pip install -r ./requirements.txt`

---

## :dart: Fine-Tuning on Datasets (PURE and UBFC-rPPG)
This guide details the process for fine-tuning the MAE pre-trained model on individual benchmarks, such as PURE or UBFC-rPPG.

### 1. 📋 Data Preparation
Before running the script, you must prepare the target dataset.

* **Download Raw Data:** Obtain the PURE or UBFC-rPPG datasets from their official sources.
* **Pre-process Data:** **This script does not work on raw video files.** You must first run your pre-processing scripts to convert the raw data into the expected format (e.g., the `.pickle` files containing predictions and labels that your Dataset classes use).
* **Organize Files:** Place your pre-processed files (e.g., `.pickle`) in an accessible directory.

### 2. 🚀 Run Fine-Tuning Script
The pre-trained (Stage 1) model is in `./PAMAE-rPPG/MAE_pretrain_pth`.

The `./PAMAE-rPPG/fine_tuning.py` script is used to load the MAE pre-trained weights and fine-tune the model on a specific rPPG dataset.

You must provide arguments such as the dataset name, the path to your pre-processed data, and the path to the pre-trained model weights.

---

## :gear: Pre-Training the MAE Model (Optional)
If you do not wish to use the provided pre-trained weights, you can train the Masked Autoencoder (MAE) from scratch using a large, unlabeled dataset (e.g., BIDMC).

### 1. :file_folder: Data Preparation
* **Download the Dataset:** Obtain the raw BIDMC dataset from an official source, such as PhysioNet.
* **Organize Files:** Place all your pre-processed data files into a single directory (e.g., `data/bidmc/`).

### 2. :computer: Run the Pre-Training Script
Once your data is prepared, you can start the MAE pre-training by running the `./PAMAE-rPPG/pre-training.py` script.

---

## :chart_with_upwards_trend: Evaluating the Model

### 1. :heartbeat: Standard Heart Rate (HR) Metrics
Use the `./PAMAE-rPPG/evaluation_metrics.py` script to calculate the primary rPPG performance metrics (e.g., MAE, RMSE, Pearson's correlation) on a test dataset.

This script will load your fine-tuned model, run inference on the test data, and compare the predicted HR against the ground-truth HR.

### 2. :wave: Heart Rate Variability (HRV) Metrics
To assess the morphological quality and physiological accuracy of the predicted waveform, use the `./PAMAE-rPPG/hrv_evaluation.py` script.

---

## :mortar_board: Acknowledgement
This work builds upon the [rPPG-Toolbox](https://github.com/ubicomplab/rPPG-Toolbox) [1].  
We sincerely thank the authors for providing this valuable resource to the community.

---

## :link: References
[1] Liu, Xin, et al. "rppg-toolbox: Deep remote ppg toolbox." *Advances in Neural Information Processing Systems*, vol. 36, 2024.
