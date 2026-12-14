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

## Results and known issue

The saved notebook output shows 99.75% "Test Accuracy" after 10 epochs. **This is not a real test score.** In the current code:

- `train_dataset` is assigned twice, both times with `train=False`, so the model trains on the 10,000 test images instead of the 60,000 training images;
- `test_loader` is built from the same `train_dataset`, so the model is evaluated on the data it was trained on.

The fix is to load the two splits separately:

```python
train_dataset = torchvision.datasets.MNIST(
    root='./data', train=True, download=True, transform=transform)
test_dataset = torchvision.datasets.MNIST(
    root='./data', train=False, download=True, transform=transform)

train_loader = DataLoader(train_dataset, 64, shuffle=True)
test_loader = DataLoader(test_dataset, 1000, shuffle=False)
```
