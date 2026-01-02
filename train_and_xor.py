"""
Keras ANN for AND & XOR Operators with Noisy Dataset

This program trains two separate Keras neural networks to learn the AND and XOR
logical operators from synthetic noisy datasets, then visualizes the datasets
and the trained networks with their weights.
"""

import os
import warnings

# Suppress TensorFlow warnings and info messages
os.environ['TF_CPP_MIN_LOG_LEVEL'] = '3'  # Suppress TF logging
os.environ['TF_ENABLE_ONEDNN_OPTS'] = '0'  # Disable oneDNN messages
warnings.filterwarnings('ignore', category=FutureWarning)
warnings.filterwarnings('ignore', category=UserWarning)

import numpy as np
import matplotlib.pyplot as plt
import keras
from keras import layers, models, optimizers
import networkx as nx
from matplotlib.patches import FancyBboxPatch

# ============================================================================
# CONFIGURATION
# ============================================================================

# Random seed for reproducibility
RANDOM_SEED = 42

# Dataset parameters
NUM_SAMPLES = 600
NOISE_STD = 0.005  # Standard deviation for Gaussian noise (0.5%)

# Training parameters
LEARNING_RATE = 0.1
EPOCHS = 500
BATCH_SIZE = 32
VALIDATION_SPLIT = 0.2  # 80/20 train/validation split

# ============================================================================
# DATASET GENERATION
# ============================================================================

def generate_logical_dataset(operator_name, num_samples=NUM_SAMPLES, noise_std=NOISE_STD, seed=None):
    """
    Generate a noisy dataset for a logical operator (AND or XOR).

    Parameters:
    -----------
    operator_name : str
        Either 'AND' or 'XOR'
    num_samples : int
        Number of samples to generate (default: 600)
    noise_std : float
        Standard deviation for additive Gaussian noise (default: 0.005)
    seed : int or None
        Random seed for reproducibility

    Returns:
    --------
    X_noisy : ndarray of shape (num_samples, 2)
        Noisy input features
    y_noisy : ndarray of shape (num_samples, 1)
        Noisy labels
    """
    if seed is not None:
        np.random.seed(seed)

    # Generate clean binary inputs from {0, 1}
    X_clean = np.random.randint(0, 2, size=(num_samples, 2)).astype(np.float32)

    # Compute labels based on operator
    if operator_name.upper() == 'AND':
        y_clean = (X_clean[:, 0] * X_clean[:, 1]).astype(np.float32)
    elif operator_name.upper() == 'XOR':
        y_clean = (X_clean[:, 0] != X_clean[:, 1]).astype(np.float32)
    else:
        raise ValueError(f"Unknown operator: {operator_name}. Use 'AND' or 'XOR'.")

    y_clean = y_clean.reshape(-1, 1)

    # Add Gaussian noise to features and labels
    noise_X = np.random.normal(0, noise_std, size=X_clean.shape)
    noise_y = np.random.normal(0, noise_std, size=y_clean.shape)

    X_noisy = X_clean + noise_X
    y_noisy = y_clean + noise_y

    return X_noisy, y_noisy


# ============================================================================
# MODEL BUILDING
# ============================================================================

def build_model_and():
    """
    Build a Keras neural network for the AND operator.
    Architecture: 2 inputs -> 1 output (single perceptron can learn AND)
    """
    model = models.Sequential([
        layers.Input(shape=(2,)),
        layers.Dense(1, activation='sigmoid', name='output')
    ])
    return model


def build_model_xor():
    """
    Build a Keras neural network for the XOR operator.
    Architecture: 2 inputs -> 4 hidden neurons (ReLU) -> 1 output (sigmoid)
    XOR is not linearly separable, so we need a hidden layer.
    """
    model = models.Sequential([
        layers.Input(shape=(2,)),
        layers.Dense(4, activation='relu', name='hidden'),
        layers.Dense(1, activation='sigmoid', name='output')
    ])
    return model


# ============================================================================
# TRAINING
# ============================================================================

def train_model(model, X, y, operator_name):
    """
    Train a Keras model using MSE loss and SGD optimizer.

    Parameters:
    -----------
    model : keras.Model
        The model to train
    X : ndarray
        Input features
    y : ndarray
        Target labels
    operator_name : str
        Name of the operator for display purposes

    Returns:
    --------
    history : keras.callbacks.History
        Training history containing loss curves
    """
    # Compile model with MSE loss and SGD optimizer
    model.compile(
        optimizer=optimizers.SGD(learning_rate=LEARNING_RATE),
        loss='mse',
        metrics=['mae']
    )

    print(f"\n{'='*60}")
    print(f"Training {operator_name} Model")
    print(f"{'='*60}")
    model.summary()

    # Train the model
    history = model.fit(
        X, y,
        epochs=EPOCHS,
        batch_size=BATCH_SIZE,
        validation_split=VALIDATION_SPLIT,
        verbose=0
    )

    # Print final metrics
    final_loss = history.history['loss'][-1]
    final_val_loss = history.history['val_loss'][-1]
    print(f"\nFinal Training Loss: {final_loss:.6f}")
    print(f"Final Validation Loss: {final_val_loss:.6f}")

    # Test on clean truth table
    test_inputs = np.array([[0, 0], [0, 1], [1, 0], [1, 1]], dtype=np.float32)
    predictions = model.predict(test_inputs, verbose=0)

    print(f"\n{operator_name} Truth Table Predictions:")
    print("x1  x2  | Predicted")
    print("-" * 25)
    for i, (inp, pred) in enumerate(zip(test_inputs, predictions)):
        print(f"{int(inp[0])}   {int(inp[1])}   | {pred[0]:.4f}")

    return history


# ============================================================================
# VISUALIZATION - DATASET
# ============================================================================

def visualize_dataset(X, y, operator_name):
    """
    Create a scatter plot of the dataset with response encoded in color.

    Parameters:
    -----------
    X : ndarray of shape (n_samples, 2)
        Input features (x1, x2)
    y : ndarray of shape (n_samples, 1)
        Noisy response values
    operator_name : str
        Name of the operator (for title)
    """
    plt.figure(figsize=(8, 6))

    # Flatten y for plotting
    y_flat = y.flatten()

    # Create scatter plot with color encoding the response
    scatter = plt.scatter(
        X[:, 0], X[:, 1],
        c=y_flat,
        cmap='RdYlBu_r',
        s=30,
        alpha=0.6,
        edgecolors='black',
        linewidth=0.5
    )

    # Add colorbar
    cbar = plt.colorbar(scatter)
    cbar.set_label('y (noisy response)', fontsize=12)

    # Labels and title
    plt.xlabel('x1 (noisy)', fontsize=12)
    plt.ylabel('x2 (noisy)', fontsize=12)
    plt.title(f'{operator_name} Operator Dataset\n({NUM_SAMPLES} samples with noise σ={NOISE_STD})',
              fontsize=14, fontweight='bold')
    plt.grid(True, alpha=0.3)

    plt.tight_layout()
    plt.savefig(f'dataset_{operator_name.lower()}.png', dpi=300, bbox_inches='tight')
    print(f"Dataset chart saved: dataset_{operator_name.lower()}.png")
    plt.show()


# ============================================================================
# VISUALIZATION - NETWORK WITH WEIGHTS
# ============================================================================

def visualize_network_with_weights(model, operator_name):
    """
    Create a network diagram showing layer structure and trained weights.

    Parameters:
    -----------
    model : keras.Model
        Trained model
    operator_name : str
        Name of the operator (for title)
    """
    fig, ax = plt.subplots(figsize=(14, 8))
    ax.axis('off')

    # Get model architecture
    layers_list = model.layers
    num_layers = len(layers_list)

    # Extract weights and biases
    weights_info = []
    for layer in layers_list:
        w, b = layer.get_weights()
        weights_info.append({'weights': w, 'biases': b, 'name': layer.name})

    # Define positions for nodes
    max_neurons = max([2] + [w['weights'].shape[1] for w in weights_info])
    layer_spacing = 3.0
    neuron_spacing = 1.0

    # Position calculations
    positions = {}
    node_labels = {}

    # Input layer (2 neurons)
    x_pos = 0
    y_offset = (max_neurons - 2) * neuron_spacing / 2
    for i in range(2):
        node_id = f'input_{i}'
        positions[node_id] = (x_pos, y_offset + i * neuron_spacing)
        node_labels[node_id] = f'x{i+1}'

    # Hidden and output layers
    for layer_idx, layer_info in enumerate(weights_info):
        x_pos = (layer_idx + 1) * layer_spacing
        num_neurons = layer_info['weights'].shape[1]
        y_offset = (max_neurons - num_neurons) * neuron_spacing / 2

        for i in range(num_neurons):
            node_id = f'layer{layer_idx}_{i}'
            positions[node_id] = (x_pos, y_offset + i * neuron_spacing)
            if layer_idx == len(weights_info) - 1:
                node_labels[node_id] = 'y'
            else:
                node_labels[node_id] = f'h{i+1}'

    # Draw connections with weights
    for layer_idx, layer_info in enumerate(weights_info):
        weights = layer_info['weights']

        # Determine source nodes
        if layer_idx == 0:
            source_nodes = [f'input_{i}' for i in range(2)]
        else:
            prev_num = weights_info[layer_idx-1]['weights'].shape[1]
            source_nodes = [f'layer{layer_idx-1}_{i}' for i in range(prev_num)]

        # Determine target nodes
        num_neurons = weights.shape[1]
        target_nodes = [f'layer{layer_idx}_{i}' for i in range(num_neurons)]

        # Draw edges
        for i, src in enumerate(source_nodes):
            for j, tgt in enumerate(target_nodes):
                weight = weights[i, j]
                x_src, y_src = positions[src]
                x_tgt, y_tgt = positions[tgt]

                # Color and width based on weight magnitude
                color = 'red' if weight < 0 else 'blue'
                alpha = min(abs(weight) / 5.0, 1.0)  # Scale alpha by weight magnitude
                linewidth = 0.5 + min(abs(weight), 3.0)

                ax.plot([x_src, x_tgt], [y_src, y_tgt],
                       color=color, alpha=alpha, linewidth=linewidth, zorder=1)

                # Add weight label
                mid_x = (x_src + x_tgt) / 2
                mid_y = (y_src + y_tgt) / 2
                ax.text(mid_x, mid_y, f'{weight:.2f}',
                       fontsize=8, ha='center', va='center',
                       bbox=dict(boxstyle='round,pad=0.3', facecolor='white',
                                edgecolor='gray', alpha=0.8),
                       zorder=3)

    # Draw neurons
    for node_id, (x, y) in positions.items():
        if 'input' in node_id:
            color = 'lightgreen'
        elif node_labels[node_id] == 'y':
            color = 'lightcoral'
        else:
            color = 'lightblue'

        circle = plt.Circle((x, y), 0.3, color=color, ec='black', linewidth=2, zorder=4)
        ax.add_patch(circle)
        ax.text(x, y, node_labels[node_id], fontsize=12, ha='center', va='center',
               fontweight='bold', zorder=5)

    # Add bias labels
    for layer_idx, layer_info in enumerate(weights_info):
        biases = layer_info['biases']
        num_neurons = len(biases)

        for i in range(num_neurons):
            node_id = f'layer{layer_idx}_{i}'
            x, y = positions[node_id]
            bias_text = f'b={biases[i]:.2f}'
            ax.text(x, y - 0.5, bias_text, fontsize=8, ha='center', va='top',
                   bbox=dict(boxstyle='round,pad=0.3', facecolor='lightyellow',
                            edgecolor='orange', alpha=0.9))

    # Add layer labels
    ax.text(0, max_neurons * neuron_spacing / 2 + 1, 'Input\nLayer',
           fontsize=11, ha='center', fontweight='bold')

    for layer_idx, layer_info in enumerate(weights_info):
        x_pos = (layer_idx + 1) * layer_spacing
        if layer_idx == len(weights_info) - 1:
            label = 'Output\nLayer'
        else:
            label = f'Hidden\nLayer'
        ax.text(x_pos, max_neurons * neuron_spacing / 2 + 1, label,
               fontsize=11, ha='center', fontweight='bold')

    # Set axis limits
    ax.set_xlim(-0.8, num_layers * layer_spacing + 0.8)
    ax.set_ylim(-1.5, max_neurons * neuron_spacing / 2 + 2)

    # Title
    plt.title(f'{operator_name} Neural Network Architecture with Trained Weights\n' +
              f'(Blue=positive, Red=negative weights)',
              fontsize=14, fontweight='bold', pad=20)

    plt.tight_layout()
    plt.savefig(f'network_{operator_name.lower()}.png', dpi=300, bbox_inches='tight')
    print(f"Network diagram saved: network_{operator_name.lower()}.png")
    plt.show()
    plt.close()


# ============================================================================
# MAIN EXECUTION
# ============================================================================

def main():
    """Main execution function."""
    print("="*60)
    print("Keras ANN for AND & XOR Operators with Noisy Dataset")
    print("="*60)
    print(f"\nConfiguration:")
    print(f"  Random Seed: {RANDOM_SEED}")
    print(f"  Number of Samples: {NUM_SAMPLES}")
    print(f"  Noise Std Dev: {NOISE_STD}")
    print(f"  Learning Rate: {LEARNING_RATE}")
    print(f"  Epochs: {EPOCHS}")
    print(f"  Batch Size: {BATCH_SIZE}")
    print(f"  Validation Split: {VALIDATION_SPLIT}")

    # Set global random seeds
    np.random.seed(RANDOM_SEED)
    keras.utils.set_random_seed(RANDOM_SEED)

    # ========================================================================
    # AND OPERATOR
    # ========================================================================
    print("\n" + "="*60)
    print("PROCESSING AND OPERATOR")
    print("="*60)

    # Generate AND dataset
    print("\nGenerating AND dataset...")
    X_and, y_and = generate_logical_dataset('AND', num_samples=NUM_SAMPLES,
                                             noise_std=NOISE_STD, seed=RANDOM_SEED)
    print(f"Generated {len(X_and)} samples for AND operator")

    # Visualize AND dataset
    print("\nVisualizing AND dataset...")
    visualize_dataset(X_and, y_and, 'AND')

    # Build and train AND model
    print("\nBuilding AND model...")
    model_and = build_model_and()
    history_and = train_model(model_and, X_and, y_and, 'AND')

    # Visualize AND network
    print("\nVisualizing AND network...")
    visualize_network_with_weights(model_and, 'AND')

    # ========================================================================
    # XOR OPERATOR
    # ========================================================================
    print("\n" + "="*60)
    print("PROCESSING XOR OPERATOR")
    print("="*60)

    # Generate XOR dataset
    print("\nGenerating XOR dataset...")
    X_xor, y_xor = generate_logical_dataset('XOR', num_samples=NUM_SAMPLES,
                                             noise_std=NOISE_STD, seed=RANDOM_SEED+1)
    print(f"Generated {len(X_xor)} samples for XOR operator")

    # Visualize XOR dataset
    print("\nVisualizing XOR dataset...")
    visualize_dataset(X_xor, y_xor, 'XOR')

    # Build and train XOR model
    print("\nBuilding XOR model...")
    model_xor = build_model_xor()
    history_xor = train_model(model_xor, X_xor, y_xor, 'XOR')

    # Visualize XOR network
    print("\nVisualizing XOR network...")
    visualize_network_with_weights(model_xor, 'XOR')

    # ========================================================================
    # SUMMARY
    # ========================================================================
    print("\n" + "="*60)
    print("EXECUTION COMPLETE")
    print("="*60)
    print("\nGenerated files:")
    print("  - dataset_and.png (AND dataset visualization)")
    print("  - network_and.png (AND network with weights)")
    print("  - dataset_xor.png (XOR dataset visualization)")
    print("  - network_xor.png (XOR network with weights)")
    print("\n" + "="*60)


if __name__ == "__main__":
    main()
