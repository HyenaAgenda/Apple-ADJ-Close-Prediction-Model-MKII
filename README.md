# PyTorch: ADJ Stock Close Prediction

A small project that trains a feed-forward neural network to predict Apple stock adjusted close price using historical data. This code is for training a neural network regression model to predict Apple's adjusted closing stock price based on historical stock data. It includes data loading, preprocessing, model definition, training, evaluation and saving the trained model along with data scalers.

Deffo dont use this for IRL trading, i wouldnt trust it that much :)

This README shows how to prepare the environment, run training, where outputs are saved, and quick troubleshooting tips.

## Files

- `train_model.py`  training script (prepare data, train model, evaluate, save checkpoint and scalers).
- `use_model.py`  simple script to load a saved model and make predictions (if present).
- Outputs (created after training): `stocks_model.pt`, `scaler_x.pkl`, `scaler_y.pkl`.

## Quick start

1. Install dependencies:

```bash
python -m pip install torch pandas scikit-learn datasets
```

2. Run training from this folder:

```bash
python train_model.py
```

Training prints epoch MSE during training and an evaluation summary when finished.

## Where saved files go

The script saves files to the script's directory by default. The script prints both the current working directory and the script directory (`base_dir`). If files are reported saved but you can't find them, check the printed `Saving files to:` path.

To force writing into this repository folder the script uses `base_dir = Path(__file__).resolve().parent` and writes to `base_dir / <filename>`.

## Model architecture (summary)

- Input: 5 features
- Layers: 64 -> 32 -> 16 -> 8 -> 4 -> 1
- Activations: ReLU between layers

## Example: load the saved checkpoint and scalers

```python
import torch
import pickle
from pathlib import Path

base_dir = Path(__file__).resolve().parent
ckpt = torch.load(base_dir / "stocks_model.pt")
# create model instance and load state
# model = NN_Regression()
# model.load_state_dict(ckpt['model_state_dict'])

with open(base_dir / 'scaler_x.pkl','rb') as f:
    scaler_x = pickle.load(f)
with open(base_dir / 'scaler_y.pkl','rb') as f:
    scaler_y = pickle.load(f)

# Use scalers to transform or inverse_transform as needed
```

## Troubleshooting

- "Files saved successfully" but files not visible: check the printed `Saving files to:` path and `os.getcwd()` output; VS Code may run the script from a different working directory.
- If `scaler.inverse_transform(...)` raises an error, ensure you pass NumPy arrays (e.g. `tensor.detach().cpu().numpy()`) not PyTorch tensors.
- If `torch.save` or `pickle.dump` raises an exception, the script prints the exception  inspect it and report it if unsure.

