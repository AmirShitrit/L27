# Keras ANN for AND & XOR Operators with Noisy Dataset

A Python implementation that trains two separate Keras neural networks to learn the **AND** and **XOR** logical operators from synthetic noisy datasets, then visualizes both the datasets and the trained networks with their weights.

## Overview

This project demonstrates:
- **Dataset Generation**: Creates noisy binary classification datasets for logical operators
- **Neural Network Training**: Trains minimal architectures to learn each operator
- **Visualization**: Generates comprehensive charts showing both data and learned network weights

### Key Features

- ✅ **600-sample datasets** with controlled Gaussian noise (σ=0.005)
- ✅ **Two distinct models**: Simple perceptron for AND, multi-layer network for XOR
- ✅ **MSE loss** with SGD optimizer
- ✅ **Interactive visualizations** showing datasets and network architectures with weights
- ✅ **Truth table validation** to verify learned functions
- ✅ **Clean console output** with suppressed TensorFlow warnings

## Requirements

- Python 3.10 or higher
- Dependencies listed in `requirements.txt`:
  - numpy >= 2.0.0
  - keras >= 3.0.0
  - tensorflow >= 2.20.0
  - matplotlib >= 3.10.0
  - networkx >= 3.6.0

## Installation

### Option 1: Using pip

```bash
pip install -r requirements.txt
```

### Option 2: Using uv

```bash
uv pip install -r requirements.txt
```

## Usage

### Running the Program

Simply execute the main script from the project directory:

```bash
python train_and_xor.py
```

### What Happens

The program will:

1. **Generate Datasets** (2 datasets, 600 samples each)
   - AND operator dataset
   - XOR operator dataset
   - Both with additive Gaussian noise

2. **Train Models** (~1-2 minutes)
   - AND model: Single perceptron (3 parameters)
   - XOR model: Hidden layer network (17 parameters)
   - 500 epochs with SGD optimizer

3. **Display Visualizations** (4 charts total)
   - Each chart opens in a popup window
   - **Close each window** to continue to the next step

4. **Save Results**
   - 4 PNG files saved to the current directory
   - Training summaries printed to console

### Output Files

After execution, you'll find these files:

- `dataset_and.png` - Scatter plot of AND dataset with noisy responses
- `network_and.png` - AND neural network architecture with trained weights
- `dataset_xor.png` - Scatter plot of XOR dataset with noisy responses
- `network_xor.png` - XOR neural network architecture with trained weights

## Configuration

You can modify training parameters at the top of `train_and_xor.py`:

```python
# Random seed for reproducibility
RANDOM_SEED = 42

# Dataset parameters
NUM_SAMPLES = 600
NOISE_STD = 0.005  # Standard deviation for Gaussian noise

# Training parameters
LEARNING_RATE = 0.1
EPOCHS = 500
BATCH_SIZE = 32
VALIDATION_SPLIT = 0.2  # 80/20 train/validation split
```

## Technical Details

### Dataset Generation

- **Base Values**: Binary inputs sampled from {0, 1}
- **Noise Model**: Zero-mean Gaussian with σ=0.005
- **Noise Application**: Added to both features (X) and labels (y)
- **Reproducibility**: Fixed random seed ensures consistent results

### Model Architectures

#### AND Operator Model
```
Input (2) → Dense (1, sigmoid) → Output
```
- **Parameters**: 3 (2 weights + 1 bias)
- **Rationale**: AND is linearly separable, single perceptron sufficient

#### XOR Operator Model
```
Input (2) → Dense (4, ReLU) → Dense (1, sigmoid) → Output
```
- **Parameters**: 17 (12 hidden + 5 output layer)
- **Rationale**: XOR is not linearly separable, requires hidden layer

### Training Configuration

- **Loss Function**: Mean Squared Error (MSE)
- **Optimizer**: Stochastic Gradient Descent (SGD)
- **Learning Rate**: 0.1
- **Epochs**: 500
- **Batch Size**: 32
- **Validation Split**: 20%

## Results

### Expected Performance

#### AND Model
```
Truth Table Predictions:
x1  x2  | Predicted | Expected
--------|-----------|----------
0   0   | ~0.001    | 0
0   1   | ~0.086    | 0
1   0   | ~0.097    | 0
1   1   | ~0.881    | 1
```

#### XOR Model
```
Truth Table Predictions:
x1  x2  | Predicted | Expected
--------|-----------|----------
0   0   | ~0.026    | 0
0   1   | ~0.978    | 1
1   0   | ~0.977    | 1
1   1   | ~0.020    | 0
```

### Typical Loss Values

- **AND Model**: Final validation loss ~0.007
- **XOR Model**: Final validation loss ~0.0006

## Visualizations

### Dataset Charts

#### AND Dataset
![AND Dataset](dataset_and.png)

The AND operator dataset shows the distribution of noisy samples. Notice that most samples cluster around the four corners (binary values), with noise creating small clouds around each point.

#### XOR Dataset
![XOR Dataset](dataset_xor.png)

The XOR operator dataset demonstrates the non-linear separability of the problem. The response values create a diagonal pattern that cannot be separated by a single line.

### Network Diagrams

#### AND Network Architecture
![AND Network](network_and.png)

The AND network uses a simple single-layer perceptron. The weights and biases shown demonstrate how a linear boundary successfully separates the AND function.

- **2D scatter plots** with (x1, x2) as axes
- **Color encoding** represents noisy response values
- **Colorbar** shows mapping from colors to response values

#### XOR Network Architecture
![XOR Network](network_xor.png)

The XOR network requires a hidden layer with 4 neurons. The weights reveal how the hidden layer creates non-linear features that the output layer combines to solve the XOR problem.

- **Node visualization**: Input (green), hidden (blue), output (red)
- **Weight display**: Blue edges = positive, red edges = negative
- **Weight values**: Labeled on each connection
- **Bias values**: Shown below each neuron

## Project Structure

```
L27/
├── train_and_xor.py      # Main implementation script
├── requirements.txt      # Python dependencies
├── README.md            # This file
├── PRD.md               # Product Requirements Document
├── dataset_and.png      # Generated: AND dataset visualization
├── network_and.png      # Generated: AND network diagram
├── dataset_xor.png      # Generated: XOR dataset visualization
└── network_xor.png      # Generated: XOR network diagram
```

## Troubleshooting

### Issue: Charts Don't Display

**Problem**: Only console output, no chart windows appear.

**Solution**: The script uses TkAgg backend. Ensure you have a display available:
- On Linux: Make sure X11 is running
- On WSL: Install and configure X server (e.g., VcXsrv)
- On headless server: Charts will only be saved as PNG files

### Issue: TensorFlow Warnings

**Problem**: Seeing CUDA or oneDNN warnings.

**Solution**: These are suppressed by default. If you still see them:
```python
os.environ['TF_CPP_MIN_LOG_LEVEL'] = '3'
os.environ['TF_ENABLE_ONEDNN_OPTS'] = '0'
```

### Issue: Import Errors

**Problem**: `ModuleNotFoundError` for numpy, keras, etc.

**Solution**: Install dependencies:
```bash
pip install -r requirements.txt
```

## Implementation Notes

### Why Different Architectures?

- **AND operator** is **linearly separable**: A single perceptron can draw a line separating the classes
- **XOR operator** is **not linearly separable**: Requires a hidden layer to create a non-linear decision boundary

### Noise Purpose

Adding small noise:
- Makes the problem more realistic (real-world data is noisy)
- Tests the network's ability to learn underlying patterns despite noise
- Prevents overfitting to exact binary values

### Design Choices

1. **MSE Loss**: Standard for regression-style outputs (values between 0 and 1)
2. **Sigmoid Activation**: Outputs continuous values in [0, 1] range
3. **ReLU Hidden Layer**: Provides non-linearity for XOR
4. **Small Learning Rate**: Prevents overshooting minima

## License

This project is for educational purposes.

## Author

Generated for AI Course - Lesson 27
