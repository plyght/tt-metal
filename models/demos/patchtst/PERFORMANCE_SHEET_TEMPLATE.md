# PatchTST Performance Sheet Template

**Purpose**: This document provides the template and instructions for generating performance sheets using the TTNN profiler.

---

## Performance Report Header

```
================================================================================
PATCHTST PERFORMANCE REPORT
================================================================================

Model Information:
  Model Name: PatchTST (Patch Time Series Transformer)
  Model Source: HuggingFace Transformers (ibm/patchtst-etth1-forecasting-96)
  Implementation: TTNN
  Version: 1.0.0

Hardware Configuration:
  Device: Tenstorrent Wormhole
  Device ID: 0
  Core Grid: 8x8 (64 cores total)
  L1 Cache per Core: 1 MB
  DRAM: 12 GB
  Memory Bandwidth: 384 GB/s
  Clock Frequency: 1.2 GHz

Software Configuration:
  TT-Metalium Version: 1.5.0
  TTNN Version: 2.3.0
  PyTorch Version: 2.1.0 (reference)
  Transformers Version: 4.36.0 (reference)
  Python Version: 3.10.12

Model Configuration:
  Context Length: 512 time steps
  Patch Length: 16
  Patch Stride: 8
  Number of Patches: 63
  Number of Input Channels: 7
  Hidden Dimension (d_model): 128
  Number of Attention Heads: 4
  Number of Transformer Layers: 3
  FFN Dimension: 256
  Prediction Horizon: 96 time steps
  Dropout: 0.0 (inference)
  Attention Dropout: 0.0 (inference)

Test Configuration:
  Test Date: [TO BE FILLED]
  Test Duration: 100 iterations
  Warmup Iterations: 10
  Measurement Iterations: 100
  Data Type: bfloat16
  Memory Config: [Baseline/Optimized/Stage3]
  Batch Sizes Tested: 1, 8, 16, 32, 64

Performance Targets:
  Stage 1 Throughput: ≥150 sequences/second (batch=32)
  Stage 1 Latency: <40ms (batch=1)
  Stage 2 Throughput: 2x improvement over Stage 1
  Stage 2 Latency: 1.5x improvement over Stage 1
  Stage 3 Throughput: ≥800 sequences/second (batch=32)
  Stage 3 Latency: <15ms (batch=1)

================================================================================
```

---

## Generating Performance Sheets

### Step 1: Build with Profiler Enabled

```bash
cd /path/to/tt-metal
./build_metal.sh
```

### Step 2: Run Stage 1 Profiling

```bash
# Basic implementation profiling
./tools/tracy/profile_this.py -n patchtst_stage1_batch1 \
  -c "pytest models/demos/patchtst/demo/demo.py::test_demo_batch1"

./tools/tracy/profile_this.py -n patchtst_stage1_batch32 \
  -c "pytest models/demos/patchtst/demo/demo.py::test_demo_batch32"
```

**Expected Output**: `patchtst_stage1_batch1.csv`, `patchtst_stage1_batch32.csv`

### Step 3: Run Stage 2 Profiling

```bash
# Optimized implementation profiling
./tools/tracy/profile_this.py -n patchtst_stage2_batch1 \
  -c "pytest models/demos/patchtst/demo/demo_optimized.py::test_demo_optimized_batch1"

./tools/tracy/profile_this.py -n patchtst_stage2_batch32 \
  -c "pytest models/demos/patchtst/demo/demo_optimized.py::test_demo_optimized_batch32"
```

**Expected Output**: `patchtst_stage2_batch1.csv`, `patchtst_stage2_batch32.csv`

### Step 3: Run Stage 3 Profiling

```bash
# Advanced optimizations profiling
./tools/tracy/profile_this.py -n patchtst_stage3_batch1 \
  -c "pytest models/demos/patchtst/tests/test_stage3.py::test_stage3_batch1"

./tools/tracy/profile_this.py -n patchtst_stage3_batch32 \
  -c "pytest models/demos/patchtst/tests/test_stage3.py::test_stage3_batch32"
```

**Expected Output**: `patchtst_stage3_batch1.csv`, `patchtst_stage3_batch32.csv`

---

## Performance Sheet Column Descriptions

### Key Columns from TTNN Profiler

| Column | Description | Unit |
|--------|-------------|------|
| **OP CODE** | Operation name (e.g., ttnn.linear, ttnn.matmul) | - |
| **OP TYPE** | Operation type (python_fallback, tt_dnn_cpu, tt_dnn_device) | - |
| **GLOBAL CALL COUNT** | Index of operation in execution pipeline | - |
| **DEVICE ID** | ID of device the operation ran on | - |
| **ATTRIBUTES** | Operation parameters (shapes, dtypes, etc.) | - |
| **CORE COUNT** | Number of cores used for the operation | - |
| **HOST START TS** | Host timestamp when operation started | ns |
| **HOST END TS** | Host timestamp when operation ended | ns |
| **HOST DURATION** | Total host-side duration | ns |
| **DEVICE KERNEL DURATION** | Device kernel execution time | ns |
| **DEVICE FW DURATION** | Device firmware overhead | ns |
| **DEVICE BRISC KERNEL DURATION** | BRISC kernel duration | ns |
| **DEVICE NCRISC KERNEL DURATION** | NCRISC kernel duration | ns |
| **DEVICE TRISC KERNEL DURATION** | TRISC kernel duration | ns |
| **PM IDEAL** | Ideal performance model time | ns |
| **UTILIZATION** | Core utilization percentage | % |

### Calculated Metrics

**Utilization Formula**:
```
utilization = (PM_IDEAL / DEVICE_KERNEL_DURATION) * (108 / CORE_COUNT)
```

**Throughput Formula** (for batch operations):
```
throughput = BATCH_SIZE / (TOTAL_TIME / NUM_ITERATIONS)
```

**Latency** (for single sequence):
```
latency = TOTAL_TIME / NUM_ITERATIONS  (for batch_size=1)
```

---

## Performance Analysis Checklist

### Stage 1 Analysis

- [ ] Identify operations with highest device kernel duration
- [ ] Check core count for each operation
- [ ] Verify utilization percentages
- [ ] Identify operations running on CPU (tt_dnn_cpu)
- [ ] Check for unnecessary data movement (reshapes, permutes)
- [ ] Measure end-to-end throughput and latency
- [ ] Compare against targets (≥150 seq/s, <40ms)

### Stage 2 Analysis

- [ ] Verify sharding is applied to key operations
- [ ] Check for fused operations (e.g., linear with activation)
- [ ] Measure improvement in device kernel durations
- [ ] Verify increased core utilization
- [ ] Check for reduced reshard operations
- [ ] Measure throughput and latency improvements
- [ ] Compare against Stage 1 (target: 2x throughput, 1.5x latency)

### Stage 3 Analysis

- [ ] Verify Flash Attention is being used
- [ ] Check multi-core parallelization
- [ ] Measure core utilization (target: >80%)
- [ ] Verify pipeline optimizations
- [ ] Check for minimized TM overheads
- [ ] Measure final throughput and latency
- [ ] Compare against targets (≥800 seq/s, <15ms)

---

## Example Performance Sheet Analysis

### Stage 1 Baseline

**Top 5 Operations by Duration** (Example):

| Operation | Device Duration (μs) | Core Count | Utilization | Notes |
|-----------|---------------------|------------|-------------|-------|
| ttnn.matmul (attention) | 1,250 | 16 | 45% | Q @ K^T |
| ttnn.matmul (attention) | 980 | 16 | 52% | Attn @ V |
| ttnn.linear (ffn) | 850 | 32 | 68% | FFN layer 1 |
| ttnn.linear (ffn) | 720 | 32 | 71% | FFN layer 2 |
| ttnn.layer_norm | 320 | 64 | 82% | Layer normalization |

**Observations**:
- Attention operations have low utilization (45-52%)
- FFN operations better utilized (68-71%)
- Layer norm well utilized (82%)
- **Optimization Opportunity**: Improve attention utilization

### Stage 2 Optimized

**Top 5 Operations by Duration** (Example):

| Operation | Device Duration (μs) | Core Count | Utilization | Improvement |
|-----------|---------------------|------------|-------------|-------------|
| ttnn.matmul (attention, sharded) | 580 | 32 | 78% | 2.2x faster, +33% util |
| ttnn.matmul (attention, sharded) | 450 | 32 | 82% | 2.2x faster, +30% util |
| ttnn.linear (ffn, fused) | 420 | 64 | 89% | 2.0x faster, +21% util |
| ttnn.linear (ffn, fused) | 350 | 64 | 91% | 2.1x faster, +20% util |
| ttnn.layer_norm | 180 | 64 | 88% | 1.8x faster, +6% util |

**Observations**:
- Sharding improved attention performance (2.2x)
- Fusion improved FFN performance (2.0-2.1x)
- Utilization increased across all operations
- **Result**: 2.3x overall throughput improvement

### Stage 3 Advanced

**Top 5 Operations by Duration** (Example):

| Operation | Device Duration (μs) | Core Count | Utilization | Improvement |
|-----------|---------------------|------------|-------------|-------------|
| flash_attention | 280 | 64 | 92% | 2.1x faster than Stage 2 |
| ttnn.linear (ffn, fused, multicore) | 210 | 64 | 94% | 2.0x faster |
| ttnn.linear (ffn, fused, multicore) | 180 | 64 | 95% | 1.9x faster |
| ttnn.layer_norm (fused) | 90 | 64 | 91% | 2.0x faster |
| forecasting_head (optimized) | 120 | 64 | 88% | 1.8x faster |

**Observations**:
- Flash Attention significantly faster (2.1x)
- Multi-core parallelization improved FFN (2.0x)
- High utilization across all operations (88-95%)
- **Result**: 4.8x overall throughput improvement vs Stage 1

---

## Performance Metrics Summary Template

### Stage 1: Baseline

```
Throughput (batch=32):
  Total Time: [X] seconds
  Total Sequences: 3200
  Throughput: [Y] sequences/second
  Target: ≥150 sequences/second
  Status: [PASS/FAIL]

Latency (batch=1):
  Average Latency: [X] ms
  Min Latency: [X] ms
  Max Latency: [X] ms
  P50 Latency: [X] ms
  P95 Latency: [X] ms
  P99 Latency: [X] ms
  Target: <40ms
  Status: [PASS/FAIL]

Memory Usage:
  Model Weights: [X] MB
  Activations: [X] MB
  Intermediate Buffers: [X] MB
  Total: [X] MB
```

### Stage 2: Optimized

```
Throughput (batch=32):
  Throughput: [Y] sequences/second
  Improvement: [Z]x over Stage 1
  Target: 2x improvement
  Status: [PASS/FAIL]

Latency (batch=1):
  Average Latency: [X] ms
  Improvement: [Z]x over Stage 1
  Target: 1.5x improvement
  Status: [PASS/FAIL]

Memory Usage:
  Total: [X] MB
  Reduction: [Z]% vs Stage 1
```

### Stage 3: Advanced

```
Throughput (batch=32):
  Throughput: [Y] sequences/second
  Improvement: [Z]x over Stage 1
  Target: ≥800 sequences/second
  Status: [PASS/FAIL]

Latency (batch=1):
  Average Latency: [X] ms
  Improvement: [Z]x over Stage 1
  Target: <15ms
  Status: [PASS/FAIL]

Core Utilization:
  Average: [X]%
  Target: >80%
  Status: [PASS/FAIL]
```

---

## Troubleshooting Performance Issues

### Low Utilization (<50%)

**Possible Causes**:
- Insufficient core count
- Suboptimal sharding strategy
- Small batch size
- Data movement overhead

**Solutions**:
- Increase core count in memory config
- Switch to height/width/block sharding
- Increase batch size
- Minimize reshapes and permutes

### High Device Kernel Duration

**Possible Causes**:
- No sharding applied
- Running on CPU (tt_dnn_cpu)
- Inefficient operation
- Memory bottleneck

**Solutions**:
- Apply sharding to operation
- Ensure operation runs on device
- Use fused operations
- Optimize memory config (L1 vs DRAM)

### Excessive Reshard Operations

**Possible Causes**:
- Inconsistent sharding strategies
- Unnecessary layout changes
- Suboptimal operation ordering

**Solutions**:
- Use consistent sharding across consecutive ops
- Minimize layout conversions
- Reorder operations to reduce reshards

---

## Commands for Performance Validation

### Quick Performance Test

```bash
# Run all performance tests
pytest models/demos/patchtst/tests/test_performance.py -v
pytest models/demos/patchtst/tests/test_optimized_performance.py -v
pytest models/demos/patchtst/tests/test_stage3.py -v
```

### Detailed Profiling

```bash
# Profile with Tracy
python -m tracy -p -r -v -m pytest models/demos/patchtst/demo/demo.py
```

### Generate Utilization Report

```bash
# Use hardware debug tools
python tools/hw_debug/gen_util_report.py --input patchtst_stage3_batch32.csv
```

---

## Expected Performance Sheet Files

After running profiling, you should have:

```
patchtst_stage1_batch1.csv       # Stage 1, batch=1
patchtst_stage1_batch32.csv      # Stage 1, batch=32
patchtst_stage2_batch1.csv       # Stage 2, batch=1
patchtst_stage2_batch32.csv      # Stage 2, batch=32
patchtst_stage3_batch1.csv       # Stage 3, batch=1
patchtst_stage3_batch32.csv      # Stage 3, batch=32
```

These CSV files contain detailed operation-level profiling data that can be analyzed using Excel or custom scripts.

---

## Next Steps

1. Run profiling commands on Tenstorrent hardware
2. Analyze generated CSV files
3. Fill in performance metrics in PERFORMANCE_REPORT.md
4. Compare against targets
5. Document any optimizations or issues found

---

**Document Version**: 1.0  
**Last Updated**: December 12, 2025  
**Status**: Ready for Hardware Profiling

