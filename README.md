# Chest X-Ray Disease Classification

A deep learning solution for multi-label classification of thoracic diseases from chest X-ray images using a custom CNN architecture built with PyTorch.

---

## Overview

This project implements an end-to-end pipeline for detecting 14 thoracic pathologies from chest radiographs. The system processes corrupted medical imaging data, performs comprehensive data cleaning, and trains a custom convolutional neural network for multi-label disease classification.

### Supported Pathologies

| Category | Diseases |
|----------|----------|
| Pulmonary | Atelectasis, Consolidation, Emphysema, Fibrosis, Infiltration, Pneumonia, Pneumothorax |
| Cardiac | Cardiomegaly, Edema |
| Pleural | Effusion, Pleural Thickening |
| Other | Hernia, Mass, Nodule |

---

## Project Structure

```
chest-xray-classification/
├── Technions_project.ipynb    # Main notebook with complete pipeline
├── README.md                  # Project documentation
├── LICENSE                    # MIT License
├── requirements.txt           # Python dependencies
├── .gitignore                 # Git ignore rules
│
├── data/                      # Data directory (not tracked)
│   ├── raw/                   # Original corrupted CSV files
│   └── processed/             # Cleaned datasets
│
├── images/                    # X-ray image directories
│   ├── images_001/
│   ├── images_002/
│   └── ...
│
├── outputs/                   # Generated outputs
│   ├── models/                # Saved model weights
│   └── visualizations/        # Generated plots and figures
│
└── docs/                      # Additional documentation
    └── architecture.md        # Model architecture details
```

---

## Technical Architecture

### Data Pipeline

```
Raw Data → Cleaning → Validation → Augmentation → DataLoader
```

The preprocessing pipeline handles:
- Malformed image filenames and patient identifiers
- Invalid age values and gender encoding
- Corrupted disease labels
- Duplicate record removal
- View position standardization (PA/AP)

### Model Architecture

Custom CNN with 4 convolutional blocks:

```
Input (3, 96, 96)
    │
    ▼
┌─────────────────────────────────────┐
│  Conv Block 1: 3 → 64 channels      │
│  [Conv → BN → ReLU] × 2 → MaxPool   │
└─────────────────────────────────────┘
    │
    ▼
┌─────────────────────────────────────┐
│  Conv Block 2: 64 → 128 channels    │
│  [Conv → BN → ReLU] × 2 → MaxPool   │
└─────────────────────────────────────┘
    │
    ▼
┌─────────────────────────────────────┐
│  Conv Block 3: 128 → 256 channels   │
│  [Conv → BN → ReLU] × 2 → MaxPool   │
└─────────────────────────────────────┘
    │
    ▼
┌─────────────────────────────────────┐
│  Conv Block 4: 256 → 512 channels   │
│  Conv → BN → ReLU → AdaptiveAvgPool │
└─────────────────────────────────────┘
    │
    ▼
┌─────────────────────────────────────┐
│  Classifier                         │
│  Flatten → Dropout(0.5) → FC(256)   │
│  → ReLU → Dropout(0.3) → FC(15)     │
└─────────────────────────────────────┘
    │
    ▼
Output (15 classes)
```

### Training Configuration

| Parameter | Value |
|-----------|-------|
| Image Size | 96 x 96 |
| Batch Size | 64 |
| Epochs | 10 |
| Learning Rate | 0.001 |
| Optimizer | Adam |
| Loss Function | BCEWithLogitsLoss (weighted) |
| Train/Val Split | 80/20 |

---

## Installation

### Prerequisites

- Python 3.8+
- CUDA-capable GPU (recommended)

### Setup

```bash
# Clone the repository
git clone https://github.com/yourusername/chest-xray-classification.git
cd chest-xray-classification

# Create virtual environment
python -m venv venv
source venv/bin/activate  # Linux/Mac
venv\Scripts\activate     # Windows

# Install dependencies
pip install -r requirements.txt
```

---

## Usage

### Running the Complete Pipeline

Open and execute the Jupyter notebook:

```bash
jupyter notebook Technions_project.ipynb
```

The notebook is organized into sequential sections:

1. Environment Setup and Dependencies
2. Data Loading and Exploration
3. Data Cleaning and Validation
4. Exploratory Data Analysis
5. Dataset and DataLoader Creation
6. Model Definition
7. Training Loop
8. Evaluation and Metrics
9. Visualization of Results

### Quick Start

```python
import torch
from model import ChestXrayCNN

# Load trained model
model = ChestXrayCNN(num_classes=15)
model.load_state_dict(torch.load('outputs/models/best_model.pth'))
model.eval()

# Inference
with torch.no_grad():
    prediction = model(image_tensor)
    probabilities = torch.sigmoid(prediction)
```

---

## Data Cleaning Process

The raw dataset contains intentionally corrupted entries. The cleaning pipeline addresses:

| Issue | Solution |
|-------|----------|
| Truncated image names | Regex-based reconstruction (e.g., `03_003.png` → `00000003_003.png`) |
| Invalid ages | Parsing with validation (0-120 range), median imputation |
| Unknown genders | Filtering to M/F only |
| Malformed labels | Validation against known disease classes |
| Non-standard views | Standardization to PA/AP |
| Duplicates | Removal based on Image Index |

---

## Evaluation Metrics

The model is evaluated using multi-label classification metrics:

- Precision (micro-averaged)
- Recall (micro-averaged)
- F1 Score (micro-averaged)
- Per-class AUC-ROC

---

## Visualizations

The project generates several analytical visualizations:

- Disease frequency distribution
- Normal vs abnormal case ratio
- Age and gender demographics
- Disease correlation heatmap
- Sample X-ray images per category
- Training loss and metric curves
- Per-class performance analysis

---

## Dependencies

```
torch>=2.0.0
torchvision>=0.15.0
pandas>=2.0.0
numpy>=1.24.0
matplotlib>=3.7.0
seaborn>=0.12.0
scikit-learn>=1.2.0
pillow>=9.5.0
```

---

## Limitations

- Model trained on subset of full dataset for computational efficiency
- Single-view classification (PA/AP only)
- No external validation on independent datasets
- Requires further optimization for clinical deployment

---

## Future Improvements

- Integration of attention mechanisms
- Multi-view fusion for improved accuracy
- Grad-CAM visualization for interpretability
- Transfer learning with pretrained medical imaging models
- External validation on CheXpert/MIMIC-CXR datasets

---

## License

This project is licensed under the MIT License. See [LICENSE](LICENSE) for details.

---

## Acknowledgments

- NIH Clinical Center for the ChestX-ray14 dataset
- PyTorch team for the deep learning framework
- Technions Hackathon for the project challenge

---

## Citation

If you use this work in your research, please cite:

```bibtex
@misc{chestxray-classification,
  author = {Your Name},
  title = {Chest X-Ray Disease Classification using Deep Learning},
  year = {2026},
  publisher = {GitHub},
  url = {https://github.com/yourusername/chest-xray-classification}
}
```
