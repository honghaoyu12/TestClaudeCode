# TestClaudeCode

This project is a test for learning purposes.

It implements a simple fully connected neural network to classify the MNIST handwritten digit dataset using PyTorch.

## Project Structure

- `model.py` - FCNet model definition (784 → 512 → 256 → 10)
- `train.py` - Training and evaluation script
- `requirements.txt` - Python dependencies

## Usage

```bash
pip install -r requirements.txt
python train.py
```

The MNIST dataset will be downloaded automatically on first run.
