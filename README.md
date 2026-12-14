# Digits Detection (MNIST)

Handwritten digit classification (0–9) on the MNIST dataset with a small fully connected network in PyTorch.

## Model

```
Flatten → Linear(784, 128) → ReLU → Linear(128, 10)
```

| Setting | Value |
|---|---|
| Loss | CrossEntropyLoss |
| Optimizer | Adam, lr = 0.001 |
| Batch size | 64 (training), 1000 (evaluation) |
| Epochs | 10 |
| Normalization | mean 0.1307, std 0.3081 |
| Device | CUDA if available, otherwise CPU |

## Project structure

- `main.ipynb`: data loading, model, training and evaluation
- `data/`: MNIST files, downloaded on the first run (not tracked by git)

## How to run

```bash
pip install torch torchvision notebook
jupyter notebook main.ipynb
```

Run the cells from top to bottom.

## Results

**Test accuracy: 97.63%** after 10 epochs, measured on the 10,000 MNIST test images. The model is trained on the 60,000 training images.

| Epoch | 1 | 2 | 3 | 4 | 5 | 6 | 7 | 8 | 9 | 10 |
|---|---|---|---|---|---|---|---|---|---|---|
| Test accuracy, % | 96.04 | 96.24 | 97.31 | 97.25 | 97.58 | 97.54 | 97.69 | 97.55 | 97.38 | 97.63 |
