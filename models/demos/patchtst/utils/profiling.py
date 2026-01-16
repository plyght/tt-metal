# SPDX-FileCopyrightText: © 2025 Tenstorrent Inc.

# SPDX-License-Identifier: Apache-2.0

import time
import torch
import ttnn
import json
from pathlib import Path


class PerformanceProfiler:
    def __init__(self, device):
        self.device = device
        self.timings = {}
        self.current_section = None
        self.section_start = None

    def start_section(self, name):
        if self.current_section is not None:
            self.end_section()

        self.current_section = name
        self.section_start = time.perf_counter()

    def end_section(self):
        if self.current_section is None:
            return

        elapsed = time.perf_counter() - self.section_start

        if self.current_section not in self.timings:
            self.timings[self.current_section] = []

        self.timings[self.current_section].append(elapsed)

        self.current_section = None
        self.section_start = None

    def get_statistics(self):
        stats = {}

        for name, times in self.timings.items():
            if len(times) == 0:
                continue

            stats[name] = {
                "count": len(times),
                "total_ms": sum(times) * 1000,
                "mean_ms": (sum(times) / len(times)) * 1000,
                "min_ms": min(times) * 1000,
                "max_ms": max(times) * 1000,
            }

        return stats

    def print_statistics(self):
        stats = self.get_statistics()

        print("\n" + "=" * 80)
        print("Performance Profiling Results")
        print("=" * 80)

        for name, stat in sorted(stats.items()):
            print(f"\n{name}:")
            print(f"  Count:      {stat['count']}")
            print(f"  Total:      {stat['total_ms']:.2f} ms")
            print(f"  Mean:       {stat['mean_ms']:.2f} ms")
            print(f"  Min:        {stat['min_ms']:.2f} ms")
            print(f"  Max:        {stat['max_ms']:.2f} ms")

        print("\n" + "=" * 80)

    def save_to_file(self, filepath):
        stats = self.get_statistics()

        with open(filepath, "w") as f:
            json.dump(stats, f, indent=2)

        print(f"Profiling results saved to {filepath}")

    def reset(self):
        self.timings = {}
        self.current_section = None
        self.section_start = None


def benchmark_model(
    model_fn,
    input_data,
    device,
    num_warmup=10,
    num_iterations=100,
    batch_sizes=[1, 8, 16, 32],
):
    results = {}

    for batch_size in batch_sizes:
        print(f"\nBenchmarking batch size: {batch_size}")

        if isinstance(input_data, torch.Tensor):
            input_batch = input_data[:batch_size] if input_data.shape[0] >= batch_size else input_data
        else:
            input_batch = input_data

        for _ in range(num_warmup):
            _ = model_fn(input_batch)

        latencies = []
        for _ in range(num_iterations):
            start_time = time.perf_counter()
            _ = model_fn(input_batch)
            end_time = time.perf_counter()

            latencies.append((end_time - start_time) * 1000)

        avg_latency = sum(latencies) / len(latencies)
        throughput = (batch_size * num_iterations) / (sum(latencies) / 1000)

        results[batch_size] = {
            "avg_latency_ms": avg_latency,
            "min_latency_ms": min(latencies),
            "max_latency_ms": max(latencies),
            "throughput_seq_per_sec": throughput,
        }

        print(f"  Average latency: {avg_latency:.2f} ms")
        print(f"  Throughput: {throughput:.2f} sequences/second")

    return results


def compare_models(
    model1_fn,
    model2_fn,
    input_data,
    device,
    model1_name="Model 1",
    model2_name="Model 2",
    num_iterations=100,
):
    print(f"\nComparing {model1_name} vs {model2_name}")
    print("=" * 80)

    for _ in range(10):
        _ = model1_fn(input_data)
        _ = model2_fn(input_data)

    latencies1 = []
    for _ in range(num_iterations):
        start_time = time.perf_counter()
        output1 = model1_fn(input_data)
        end_time = time.perf_counter()
        latencies1.append((end_time - start_time) * 1000)

    latencies2 = []
    for _ in range(num_iterations):
        start_time = time.perf_counter()
        output2 = model2_fn(input_data)
        end_time = time.perf_counter()
        latencies2.append((end_time - start_time) * 1000)

    avg_latency1 = sum(latencies1) / len(latencies1)
    avg_latency2 = sum(latencies2) / len(latencies2)

    speedup = avg_latency1 / avg_latency2

    print(f"\n{model1_name}:")
    print(f"  Average latency: {avg_latency1:.2f} ms")
    print(f"  Min latency: {min(latencies1):.2f} ms")
    print(f"  Max latency: {max(latencies1):.2f} ms")

    print(f"\n{model2_name}:")
    print(f"  Average latency: {avg_latency2:.2f} ms")
    print(f"  Min latency: {min(latencies2):.2f} ms")
    print(f"  Max latency: {max(latencies2):.2f} ms")

    print(f"\nSpeedup: {speedup:.2f}x")

    if speedup > 1:
        print(f"{model2_name} is {speedup:.2f}x faster than {model1_name}")
    else:
        print(f"{model1_name} is {1/speedup:.2f}x faster than {model2_name}")

    return {
        model1_name: {"avg_latency_ms": avg_latency1, "latencies": latencies1},
        model2_name: {"avg_latency_ms": avg_latency2, "latencies": latencies2},
        "speedup": speedup,
    }


def generate_performance_report(
    config,
    baseline_results,
    optimized_results,
    output_path="performance_report.md",
):
    report = []

    report.append("# PatchTST Performance Report")
    report.append("")
    report.append("## Model Configuration")
    report.append(f"- Context length: {config.context_length}")
    report.append(f"- Patch length: {config.patch_length}")
    report.append(f"- Patch stride: {config.patch_stride}")
    report.append(f"- Model dimension: {config.d_model}")
    report.append(f"- Attention heads: {config.num_attention_heads}")
    report.append(f"- Encoder layers: {config.num_hidden_layers}")
    report.append(f"- Prediction length: {config.prediction_length}")
    report.append("")

    report.append("## Performance Results")
    report.append("")
    report.append("### Baseline Implementation")
    report.append("")
    report.append("| Batch Size | Avg Latency (ms) | Throughput (seq/s) |")
    report.append("|------------|------------------|---------------------|")

    for batch_size, results in baseline_results.items():
        report.append(
            f"| {batch_size} | {results['avg_latency_ms']:.2f} | {results['throughput_seq_per_sec']:.2f} |"
        )

    report.append("")
    report.append("### Optimized Implementation")
    report.append("")
    report.append("| Batch Size | Avg Latency (ms) | Throughput (seq/s) | Speedup |")
    report.append("|------------|------------------|---------------------|---------|")

    for batch_size, results in optimized_results.items():
        baseline = baseline_results[batch_size]
        speedup = baseline["avg_latency_ms"] / results["avg_latency_ms"]
        report.append(
            f"| {batch_size} | {results['avg_latency_ms']:.2f} | "
            f"{results['throughput_seq_per_sec']:.2f} | {speedup:.2f}x |"
        )

    report.append("")
    report.append("## Optimizations Applied")
    report.append("")
    report.append("- Memory sharding strategies")
    report.append("- Fused QKV projections")
    report.append("- Fused FFN operations")
    report.append("- Optimized memory configs (L1 vs DRAM)")
    report.append("- Compute kernel optimizations (HiFi4, FP32 dest acc)")
    report.append("")

    with open(output_path, "w") as f:
        f.write("\n".join(report))

    print(f"Performance report saved to {output_path}")
