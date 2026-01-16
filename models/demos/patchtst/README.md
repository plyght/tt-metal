# PatchTST Model Implementation for Tenstorrent Hardware

This directory contains the TTNN implementation of the PatchTST (Patch Time Series Transformer) model optimized for Tenstorrent hardware (Wormhole and Blackhole).

## Overview

PatchTST is a state-of-the-art transformer-based model designed for efficient long-term multivariate time-series forecasting. Published in 2023, it introduces a novel patching mechanism combined with channel-independence to achieve superior performance with reduced computational complexity.

### Key Features

- **Patch-Based Segmentation**: Divides time series into subseries-level patches (tokens)
  - Retains local semantic information in embeddings
  - Reduces attention computation quadratically (fewer tokens)
  - Enables attention over much longer historical context

- **Channel-Independence**: Each channel (variable) processed independently
  - Shares embedding and transformer weights across channels
  - Dramatically reduces parameters and improves generalization
  - Prevents negative transfer between unrelated variables
  - Highly parallelizable architecture

- **Optional Channel Attention**: Can enable cross-channel attention when needed

- **Self-Supervised Pre-Training**: Supports masked pre-training for transfer learning
  - Random masking strategy (similar to BERT)
  - Forecast masking strategy (predict future patches)

- **Multiple Task Support**: Forecasting, classification, regression, and pre-training

## Installation and Setup

### Prerequisites

- Access to Tenstorrent hardware (Wormhole or Blackhole)
- TT-Metalium and TTNN installed
- Python 3.8+
- PyTorch
- HuggingFace Transformers

### Environment Setup

```bash
# Navigate to tt-metal root
cd /path/to/tt-metal

# Source the environment (if using provided setup scripts)
source ./create_venv.sh

# Install additional dependencies
pip install transformers datasets pandas
```

## Quick Start

### Basic Forecasting Example

```python
import torch
import ttnn
from transformers import PatchTSTConfig, PatchTSTForPrediction
from models.demos.patchtst.tt.patchtst import patchtst_for_prediction, preprocess_inputs
from models.demos.patchtst.reference.patchtst_reference import create_reference_model

# Open TTNN device
device = ttnn.open_device(device_id=0)

# Load pretrained model from HuggingFace
model_name = "ibm/patchtst-etth1-forecasting-96"
reference_model = create_reference_model(model_name=model_name, device="cpu")
config = reference_model.config

# Prepare input data
batch_size = 8
context_length = config.context_length  # 512
num_channels = config.num_input_channels  # 7
past_values = torch.randn(batch_size, context_length, num_channels)

# Convert to TTNN tensors
past_values_ttnn = preprocess_inputs(past_values, device)

# Load model parameters
parameters = ttnn.load_model_parameters_from_torch(
    reference_model.model, device=device, dtype=ttnn.bfloat16
)

# Run inference
predictions = patchtst_for_prediction(
    config,
    past_values_ttnn,
    device=device,
    channel_independent=True,
    parameters=parameters,
)

# Convert back to PyTorch
predictions_torch = ttnn.to_torch(predictions)
print(f"Predictions shape: {predictions_torch.shape}")

# Close device
ttnn.close_device(device)
```

### Running Demo Scripts

```bash
# Basic demo
pytest models/demos/patchtst/demo/demo.py

# Optimized demo
pytest models/demos/patchtst/demo/demo_optimized.py
```

## Model Architecture

### Core Components

1. **Patching Layer** (`tt/patching.py`)
   - Converts time series into patches (subseries segments)
   - Supports overlapping and non-overlapping patches
   - Channel-independent and channel-mixed modes

2. **Patch Embedding** (`tt/embedding.py`)
   - Linear projection of patches to embedding space
   - Supports shared embedding across channels
   - Optional CLS token for classification tasks

3. **Positional Encoding** (`tt/positional_encoding.py`)
   - Sinusoidal positional encoding (default)
   - Learnable positional encoding (alternative)

4. **Transformer Encoder** (`tt/transformer_encoder.py`)
   - Multi-head self-attention
   - Feed-forward network
   - Layer normalization
   - Residual connections

5. **Channel Attention** (`tt/channel_attention.py`)
   - Optional cross-channel attention mechanism
   - Enables modeling dependencies between channels

6. **Task-Specific Heads** (`tt/heads.py`)
   - Forecasting head: Multi-horizon prediction
   - Classification head: Time-series classification
   - Regression head: Direct regression tasks
   - Pre-training head: Masked reconstruction

7. **Masking** (`tt/masking.py`)
   - Random masking for self-supervised pre-training
   - Forecast masking for future prediction

## Supported Task Modes

### 1. Time-Series Forecasting

```python
predictions = patchtst_for_prediction(
    config,
    past_values,
    device=device,
    channel_independent=True,
    parameters=parameters,
)
```

### 2. Classification

```python
logits = patchtst_for_classification(
    config,
    past_values,
    device=device,
    channel_independent=False,
    use_cls_token=True,
    parameters=parameters,
)
```

### 3. Regression

```python
output = patchtst_for_regression(
    config,
    past_values,
    device=device,
    channel_independent=False,
    parameters=parameters,
)
```

### 4. Pre-Training

```python
reconstructed, mask = patchtst_for_pretraining(
    config,
    past_values,
    device=device,
    channel_independent=True,
    mask_type="random",  # or "forecast"
    mask_ratio=0.4,
    parameters=parameters,
)
```

## Channel Modeling Modes

### Channel-Independent (Default)

Each channel processed separately through shared transformer:

```python
channel_independent=True
```

- **Advantages**: Highly parallelizable, prevents negative transfer
- **Use case**: Channels represent unrelated variables

### Channel Attention (Cross-Channel)

Enables dependencies between channels:

```python
channel_independent=False
config.channel_attention = True
```

- **Advantages**: Models inter-channel dependencies
- **Use case**: Channels have strong correlations

### Shared Embedding

Default behavior - embeddings shared across all channels:

```python
config.share_embedding = True  # Default
```

## Configuration Options

### Common Configuration Parameters

```python
from transformers import PatchTSTConfig

config = PatchTSTConfig(
    # Data dimensions
    num_input_channels=7,           # Number of input channels
    context_length=512,              # Input sequence length
    prediction_length=96,            # Forecast horizon
    
    # Patching
    patch_length=16,                 # Length of each patch
    patch_stride=8,                  # Stride for patch extraction
    
    # Model architecture
    d_model=128,                     # Hidden dimension
    num_attention_heads=4,           # Number of attention heads
    num_hidden_layers=3,             # Number of transformer layers
    ffn_dim=256,                     # Feed-forward dimension
    
    # Regularization
    dropout=0.1,
    attention_dropout=0.1,
    head_dropout=0.0,
    
    # Normalization
    norm_type="layernorm",          # "layernorm" or "batchnorm"
    
    # Positional encoding
    positional_encoding_type="sincos",  # "sincos" or "learnable"
    
    # Channel modeling
    channel_attention=False,         # Enable cross-channel attention
    
    # Pooling (for classification/regression)
    pooling_type="mean",            # "mean" or "max"
)
```

## Optimizations

### Stage 1: Basic Implementation

- Core model implementation with TTNN APIs
- All architecture components functional
- Performance: ≥150 sequences/second (512-step input)
- Latency: <40ms (batch size 1)

### Stage 2: Basic Optimizations (`tt/optimized/`)

- Optimal sharding/interleaved memory configs
- Efficient sharding strategies
- Operation fusion (patching + embedding + positional encoding)
- Fused FFN layers
- Optimized memory usage

### Stage 3: Advanced Optimizations (`tt/optimized/patchtst_stage3.py`)

- Flash Attention implementation (`flash_attention.py`)
- Multi-core parallel processing (`multicore.py`)
- Long context support (4096+ steps) (`long_context.py`)
- Streaming inference (`streaming.py`)
- KV-cache for autoregressive prediction
- Pipeline optimization

#### Using Stage 3 Optimizations

```python
from models.demos.patchtst.tt.optimized.patchtst_stage3 import patchtst_for_prediction_stage3

predictions = patchtst_for_prediction_stage3(
    config,
    past_values_ttnn,
    device=device,
    use_flash_attention=True,
    use_multicore=True,
    use_long_context=True,
    parameters=parameters,
)
```

## Performance Benchmarks

### Stage 1 Baseline

- Throughput: 150+ sequences/second (512-step input, batch=32)
- Latency: <40ms (single sequence, batch=1)
- Accuracy: MSE/MAE within 5% of PyTorch reference
- Correlation: >0.90 vs reference implementation

### Stage 3 Target Goals

- Throughput: 800+ sequences/second (batch inference)
- Latency: <15ms (single sequence)
- Long context: 4096+ time steps (256+ patches)
- High-dimensional: 100+ channels

## Testing

### Unit Tests

```bash
# Component tests
pytest models/demos/patchtst/tests/test_patchtst_model.py -v

# Performance tests
pytest models/demos/patchtst/tests/test_performance.py -v

# Optimized performance tests
pytest models/demos/patchtst/tests/test_optimized_performance.py -v

# Stage 3 advanced features
pytest models/demos/patchtst/tests/test_stage3.py -v
```

### Local Validation (No Hardware Required)

```bash
# Syntax and structure validation
python models/demos/patchtst/tests/test_local_validation.py
```

## Datasets

### Supported Benchmarks

1. **ETT (Electricity Transformer Temperature)**
   - ETTh1, ETTh2 (hourly, 7 features)
   - ETTm1, ETTm2 (15-minute, 7 features)

2. **Weather Dataset**
   - 21 meteorological indicators
   - 10-minute intervals

3. **Traffic Dataset**
   - 862 road occupancy sensors
   - Hourly data

4. **Electricity (ECL) Dataset**
   - 321 client consumption data
   - Hourly intervals

### Loading Datasets

```python
from models.demos.patchtst.datasets.ett_dataset import load_ett_dataset

# Load ETTh1 dataset
train_data, val_data, test_data = load_ett_dataset("ETTh1")
```

## Project Structure

```
models/demos/patchtst/
├── __init__.py
├── README.md                      # This file
├── IMPLEMENTATION_STATUS.md       # Implementation status tracker
├── OPTIMIZATIONS.md               # Optimization strategies guide
├── reference/
│   └── patchtst_reference.py     # PyTorch reference implementation
├── datasets/
│   └── ett_dataset.py            # Dataset loaders
├── tt/
│   ├── patchtst.py               # Main model implementation
│   ├── patching.py               # Patching layer
│   ├── embedding.py              # Patch embedding
│   ├── positional_encoding.py   # Positional encoding
│   ├── transformer_encoder.py   # Transformer encoder
│   ├── channel_attention.py     # Channel attention
│   ├── heads.py                  # Task-specific heads
│   ├── masking.py                # Masking strategies
│   └── optimized/
│       ├── patchtst_optimized.py         # Stage 2 optimizations
│       ├── patchtst_stage3.py            # Stage 3 optimizations
│       ├── embedding_optimized.py        # Optimized embedding
│       ├── transformer_encoder_optimized.py  # Optimized transformer
│       ├── heads_optimized.py            # Optimized heads
│       ├── flash_attention.py            # Flash Attention
│       ├── multicore.py                  # Multi-core processing
│       ├── long_context.py               # Long context support
│       ├── streaming.py                  # Streaming inference
│       └── memory_config.py              # Memory configuration
├── tests/
│   ├── test_patchtst_model.py    # Component tests
│   ├── test_performance.py       # Performance tests
│   ├── test_optimized_performance.py  # Optimized performance tests
│   ├── test_stage3.py            # Stage 3 feature tests
│   └── test_local_validation.py  # Local validation
├── demo/
│   ├── demo.py                   # Basic demo
│   └── demo_optimized.py         # Optimized demo
└── utils/
    ├── config_presets.py         # Configuration presets
    ├── helpers.py                # Helper functions
    └── profiling.py              # Performance profiling

```

## References

### Academic Resources

- **Original Paper**: Nie et al., "A Time Series is Worth 64 Words: Long-term Forecasting with Transformers", ICLR 2023
- **arXiv**: https://arxiv.org/abs/2211.14730
- **GitHub**: https://github.com/yuqinie98/PatchTST

### HuggingFace Resources

- **Documentation**: https://huggingface.co/docs/transformers/en/model_doc/patchtst
- **Blog Post**: https://huggingface.co/blog/patchtst
- **Pretrained Models**: https://huggingface.co/models?search=patchtst

### Tenstorrent Resources

- **TTNN Model Bring-up Guide**: [tech_reports/ttnn/TTNN-model-bringup.md](../../../tech_reports/ttnn/TTNN-model-bringup.md)
- **TTNN Documentation**: https://docs.tenstorrent.com/tt-metal/latest/ttnn/index.html
- **Performance Profiling**: https://docs.tenstorrent.com/tt-metal/latest/ttnn/ttnn/profiling_ttnn_operations.html

## Contributing

For questions, issues, or contributions, please refer to the main TT-Metal repository guidelines.

## License

See LICENSE file in the tt-metal repository root.



