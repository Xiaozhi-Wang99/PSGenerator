<div align="center">
  <img src="https://github.com/Xiaozhi-Wang99/PSGenerator/blob/main/logo.png" width="180"/>
  
  # PSGenerator
  ## Scaffold-Guided Generative AI for Type I Photosensitizer Design in Hypoxic Photodynamic Therapy

[![Python 3.8+](https://img.shields.io/badge/Python-3.8.20-3776AB?logo=python&logoColor=white)](https://www.python.org/)
[![PyTorch 2.0+](https://img.shields.io/badge/PyTorch-2.0.1-EE4C2C?logo=pytorch&logoColor=white)](https://pytorch.org/)
[![RDKit](https://img.shields.io/badge/RDKit-2024.03.5-1D8A70?logo=chemfig)](https://www.rdkit.org/)
[![PyQt5](https://img.shields.io/badge/GUI-PyQt5-orange.svg)](https://pypi.org/project/PyQt5/)
</div>

---

## 📖 About

**Type I photosensitizers (PSs)** are promising for photodynamic therapy (PDT) of hypoxic tumors, yet their discovery remains largely empirical. Herein, we report a **scaffold-guided AI framework** that connects literature reading, structure recognition, type I mechanism prediction, and scaffold-based generation for intelligent type I PS design.

## 🖥️ Graphical User Interface (GUI)

We provide a user-friendly GUI to make the entire workflow accessible without coding.

<div align="center">
  <img src="https://github.com/Xiaozhi-Wang99/PSGenerator/blob/main/Figure/GUI.jpg" width="850"/>
  <p><i>Figure 1. Screenshots and workflow of the GUI.</i></p>
</div>

---

## 📦 Requirements

The following packages are required. We recommend using **Conda** for environment management.

| Package | Version | | Package | Version |
| :--- | :--- | :--- | :--- | :--- |
| Python | 3.8.20 | | Scikit-learn | 1.3.2 |
| PyTorch | 2.0.1 | | XGBoost | 1.0.2 |
| Numpy | 1.24.3 | | Hyperopt | 0.2.7 |
| Pandas | 1.5.3 | | Torch_geometric | 2.6.1 |
| Matplotlib | 3.6.2 | | Captum | 0.6.0 |
| RDKit | 2024.3.5 | | PyQt5 | 5.15.11 |

---

## 🛠 Installation

```bash
# 1. Clone the repository
git clone https://github.com/Xiaozhi-Wang99/PSGenerator.git
cd PSGenerator

# 2. Create and activate a conda environment
conda create -n psgen python=3.8.20 -y
conda activate psgen

# 3. Install PyTorch (adjust the CUDA version to your device)
pip install torch==2.0.1

# 4. Install remaining dependencies
pip install numpy==1.24.3 pandas==1.5.3 matplotlib==3.6.2
pip install scikit-learn==1.3.2 xgboost==1.0.2 hyperopt==0.2.7
pip install torch_geometric==2.6.1 captum==0.6.0
pip install rdkit==2024.3.5
pip install PyQt5==5.15.11

```
**Note**: All pre-trained model weights should be downloaded from https://zenodo.org/records/19658106 and placed in model_path/ as provided in the repository structure.


## 🚀 Quick Start
# Option 1: Launch the GUI (Recommended)

The easiest way to use PSGenerator is through the interactive graphical interface:

```bash
python main_GUI.py
```

# Option 2: Classifier Evaluation
To perform Type I mechanism predictions using all 8 trained classifiers (BiCAM-PS, 1-PS-GCN, CNN, DNN, RF, XGBoost, SVC, KNN) on test data sets (eg., data/test.csv):
```bash
python main_classify.py
```
Input: data/test.csv (Column 0: SMILES, Column 1: Label)
Weights: Automatically loaded from model_path/models_classifier/
Output: Performance metrics (Accuracy, ROC-AUC, Precision, Recall, F1 score, Confusion Matrix, Classification report) saved to Results/classification_metrics.txt

# Option 3: Scaffold-based Generation via Script

To generate candidate molecules from given scaffolds:

```bash
python sample_scaffolds.py -m PSGenerator/model_path/model.trained.90 -i scaffold_target.smi --of csv -o Result/Gen_molecules.csv -r 16 -n 32 -d multi
```


## 📁 Repository Structure
```text
PSGenerator/
├── data/                             # Input data sets for prediction
│   ├── test.csv
├── Figure/
│   ├──GUI.jpg                        # GUI screenshots
├── model_path/                       # Pre-trained model weights directory
│   ├── models_classifier/            # 8 trained classifiers & StandardScaler
│   │   ├── 1-PS-GCN_best_model.pt
│   │   ├── BiCAM-PS_best_model.pt
│   │   ├── CNN_best_model.pt
│   │   ├── DNN_best_model.pt
│   │   ├── KNN_best_model.joblib
│   │   ├── RF_best_model.joblib
│   │   ├── SVC_best_model.joblib
│   │   ├── XGBoost_best_model.json
│   │   └── Classification_standard_scaler.joblib
│   └── models_generator/             # Pre-trained generative model weights
│   │   ├── model.trained.90
├── models/                           # Model architectures and definitions
├── other relevant files/             # Supplementary files (PSprompt, AI recognizer)
├── Results/                          # Output metrics and generated molecules directory
├── utils/                            # Core utility functions
├── main_classify.py                  # Script for Prediction
├── utils_classify.py                 # Utilities for feature extraction & classification
├── main_GUI.py                       # Main entry for GUI application
├── utils_GUI.py                      # Utility functions for GUI
├── sample_scaffolds.py               # Script for scaffold-based generation
├── smiles_include_invalid.csv        # Example data set (SMILES)
├── style.qss                         # GUI stylesheet
└── logo.png                          # Project logo
```

## ✍️ Citation
If you find PSGenerator useful in your research, please cite the associated manuscript and repository release. 


## ✉️ Contact
For questions or collaborations, please feel free to contact us:
```text
Author: Xiao-Zhi Wang
Email: wangxiaozhi@hnu.edu.cn
Affiliation: Hunan University
```
