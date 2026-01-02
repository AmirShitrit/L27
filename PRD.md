# Requirements: Keras ANN for AND & XOR (Noisy Dataset)

## Goal
Build a Python program that trains **two separate Keras neural networks** to learn the **AND** and **XOR** logical operators from a **synthetic noisy dataset**, then visualizes the dataset and the trained networks (including weights).

## Scope
- Two binary classification tasks: **AND** and **XOR**
- Two independent training runs/models (one per operator)
- Dataset generation, model training, and visualization in a single runnable program

## Functional Requirements

### 1) Dataset Generation
For **each** operator (AND, XOR), generate a dataset with:
- **600 samples**
- **Features (X):** two inputs per sample: `x1, x2`
- **Base clean values:** sampled from `{0, 1}` for each feature
- **Label (y):** computed from the clean inputs using the operator:
  - AND: `y = x1 AND x2`
  - XOR: `y = x1 XOR x2`

#### Noise
Add **0.5% additive noise** to:
- **Features:** `X_noisy = X_clean + εx`
- **Responses:** `y_noisy = y_clean + εy`

Where noise:
- Is **zero-mean** and **small magnitude**; implement as Gaussian noise with standard deviation:
  - `σ = 0.005` (interpreted as ~0.5% of a unit-scale signal)
- Apply independently per sample and per dimension.

#### Reproducibility
- Use a fixed random seed (configurable) so results are repeatable.

### 2) Model Training
Train **two** Keras models:
- `model_and` trained on AND dataset
- `model_xor` trained on XOR dataset

Common training requirements:
- **Loss:** Mean Squared Error (**MSE**)
- **Optimizer:** Gradient Descent variant is acceptable (e.g., `SGD`)
- **Learning rate:** choose a reasonable default (documented in code), and make it configurable
- **Train/validation split:** allowed (recommended) but must be documented; default 80/20 split
- **Epochs & batch size:** choose sensible defaults; configurable
- Track training history (loss curves optional)

### 3) Visualizations (Required Outputs)

#### (1) Dataset Chart (per operator)
Produce a chart showing the **entire dataset including the response**:
- One figure per operator (AND and XOR)
- Recommended visualization:
  - 2D scatter for inputs `(x1, x2)` with color/marker/size encoding `y_noisy`
  - Include a legend or colorbar labeled with response value
- Title and axis labels must clearly identify the operator and what is being shown.

#### (2) Network Graph with Weights (per operator)
Produce a graph depicting each trained network **and its weights**:
- One diagram per trained model (AND and XOR)
- Must show:
  - Layer structure (input → hidden (if any) → output)
  - Connection weights (numeric values) after training

Acceptable implementations:
- Use `keras.utils.plot_model()` for structure **plus** a weight overlay/annotation, **or**
- A custom matplotlib/networkx diagram that includes nodes and weighted edges.

## Non-Functional Requirements
- **Runtime:** should run end-to-end on CPU in a typical laptop environment
- **Dependencies:** Python 3.10+; TensorFlow/Keras; NumPy; Matplotlib (and optional NetworkX/Graphviz)
- **Code quality:** clear structure, minimal configuration at top, and comments explaining choices

## Deliverables
- A runnable Python script (or notebook) that:
  1. Generates both datasets (AND + XOR) with noise
  2. Trains both Keras models using MSE
  3. Saves/prints training summaries
  4. Renders dataset charts and network-with-weights diagrams

## Acceptance Criteria
- Program generates **exactly 600 samples** per operator.
- Noise is applied to **both X and y** with magnitude consistent with **σ=0.005**.
- Both models train without errors and produce final predictions near the target truth tables.
- Outputs include:
  - **2 dataset charts** (AND and XOR) showing inputs and noisy responses
  - **2 network diagrams** (AND and XOR) that include **trained weights**
