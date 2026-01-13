# Model Architecture Documentation

## Overview

The ChestXrayCNN is a custom convolutional neural network designed specifically for multi-label classification of thoracic diseases from chest X-ray images. The architecture prioritizes efficiency while maintaining strong feature extraction capabilities.

---

## Network Design Philosophy

The model follows a VGG-inspired design with progressive channel expansion:

- Starts with 64 channels and doubles at each block
- Uses 3x3 convolutions throughout for consistent receptive field growth
- Batch normalization after each convolution for training stability
- Aggressive pooling to reduce spatial dimensions quickly

---

## Layer-by-Layer Breakdown

### Feature Extractor

#### Block 1 (Input Processing)
```
Input: (batch, 3, 96, 96)
Conv2d(3, 64, 3, padding=1)    → (batch, 64, 96, 96)
BatchNorm2d(64)
ReLU
Conv2d(64, 64, 3, padding=1)   → (batch, 64, 96, 96)
BatchNorm2d(64)
ReLU
MaxPool2d(2, 2)                → (batch, 64, 48, 48)
```

#### Block 2 (Low-Level Features)
```
Conv2d(64, 128, 3, padding=1)  → (batch, 128, 48, 48)
BatchNorm2d(128)
ReLU
Conv2d(128, 128, 3, padding=1) → (batch, 128, 48, 48)
BatchNorm2d(128)
ReLU
MaxPool2d(2, 2)                → (batch, 128, 24, 24)
```

#### Block 3 (Mid-Level Features)
```
Conv2d(128, 256, 3, padding=1) → (batch, 256, 24, 24)
BatchNorm2d(256)
ReLU
Conv2d(256, 256, 3, padding=1) → (batch, 256, 24, 24)
BatchNorm2d(256)
ReLU
MaxPool2d(2, 2)                → (batch, 256, 12, 12)
```

#### Block 4 (High-Level Features)
```
Conv2d(256, 512, 3, padding=1) → (batch, 512, 12, 12)
BatchNorm2d(512)
ReLU
AdaptiveAvgPool2d(1)           → (batch, 512, 1, 1)
```

### Classifier Head

```
Flatten                        → (batch, 512)
Dropout(0.5)
Linear(512, 256)               → (batch, 256)
ReLU
Dropout(0.3)
Linear(256, 15)                → (batch, 15)
```

---

## Parameter Count

| Component | Parameters |
|-----------|------------|
| Block 1 | 38,720 |
| Block 2 | 221,440 |
| Block 3 | 885,248 |
| Block 4 | 1,180,160 |
| Classifier | 135,183 |
| Total | ~2.46M |

---

## Design Decisions

### Why Custom Architecture vs Transfer Learning

1. Medical images differ significantly from ImageNet
2. Smaller model footprint for faster inference
3. Full control over feature extraction
4. Reduced risk of negative transfer

### Regularization Strategy

- Batch Normalization: Stabilizes training, acts as regularizer
- Dropout (0.5, 0.3): Prevents co-adaptation in classifier
- Data Augmentation: Horizontal flip, rotation, color jitter

### Activation Functions

- ReLU throughout for computational efficiency
- No activation on final layer (BCEWithLogitsLoss handles sigmoid)

---

## Loss Function

Binary Cross-Entropy with Logits Loss with class weighting:

```python
criterion = nn.BCEWithLogitsLoss(pos_weight=class_weights)
```

Class weights computed as inverse frequency to handle imbalance.

---

## Inference Pipeline

```python
def predict(model, image, threshold=0.5):
    model.eval()
    with torch.no_grad():
        logits = model(image)
        probabilities = torch.sigmoid(logits)
        predictions = (probabilities > threshold).int()
    return predictions, probabilities
```

---

## Performance Considerations

- Input size of 96x96 balances detail preservation with memory efficiency
- Adaptive pooling allows flexible input sizes during inference
- Model can process ~200 images/second on modern GPU
