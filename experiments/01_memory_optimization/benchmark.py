#!/usr/bin/env python3
"""
PyTorch Memory Optimization Benchmark Suite

Demonstrates memory efficiency gains from combining Automatic Mixed Precision (AMP)
and Gradient Checkpointing, enabling 4x batch size increase with similar GPU memory footprint.
"""

import json
import time
import warnings
from dataclasses import dataclass, asdict
from typing import Optional, Dict, Any, List, Tuple

import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.checkpoint import checkpoint
from torchvision.models import resnet50, ResNet50_Weights

try:
    from rich.console import Console
    from rich.table import Table
    HAS_RICH = True
except ImportError:
    HAS_RICH = False


@dataclass
class BenchmarkConfig:
    """Configuration for a single benchmark run."""
    name: str
    use_amp: bool
    use_checkpointing: bool
    batch_size: int
    num_steps: int = 5
    warmup_steps: int = 2


@dataclass
class BenchmarkResult:
    """Results from a single benchmark configuration."""
    name: str
    batch_size: int
    peak_memory_mb: float
    avg_step_time_ms: float
    throughput_samples_per_sec: float
    oom: bool = False
    error: Optional[str] = None


class CheckpointedResNet50(nn.Module):
    """ResNet50 with gradient checkpointing applied to layer blocks."""
    
    def __init__(self, num_classes: int = 1000):
        super().__init__()
        base_model = resnet50(weights=ResNet50_Weights.DEFAULT)
        self.conv1 = base_model.conv1
        self.bn1 = base_model.bn1
        self.relu = base_model.relu
        self.maxpool = base_model.maxpool
        self.layer1 = base_model.layer1
        self.layer2 = base_model.layer2
        self.layer3 = base_model.layer3
        self.layer4 = base_model.layer4
        self.avgpool = base_model.avgpool
        self.fc = base_model.fc
        
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = self.conv1(x)
        x = self.bn1(x)
        x = self.relu(x)
        x = self.maxpool(x)
        
        x = checkpoint(self.layer1, x, use_reentrant=False)
        x = checkpoint(self.layer2, x, use_reentrant=False)
        x = checkpoint(self.layer3, x, use_reentrant=False)
        x = checkpoint(self.layer4, x, use_reentrant=False)
        
        x = self.avgpool(x)
        x = torch.flatten(x, 1)
        x = self.fc(x)
        return x


def get_model(use_checkpointing: bool, device: torch.device) -> nn.Module:
    """Get model instance based on checkpointing configuration."""
    if use_checkpointing:
        model = CheckpointedResNet50()
    else:
        model = resnet50(weights=ResNet50_Weights.DEFAULT)
    return model.to(device)


def get_synthetic_data(batch_size: int, device: torch.device) -> Tuple[torch.Tensor, torch.Tensor]:
    """Generate synthetic input data and labels."""
    images = torch.randn(batch_size, 3, 224, 224, device=device)
    labels = torch.randint(0, 1000, (batch_size,), device=device)
    return images, labels


def run_benchmark(
    config: BenchmarkConfig,
    device: torch.device,
    base_batch_size: int
) -> BenchmarkResult:
    """Run a single benchmark configuration."""
    
    if not torch.cuda.is_available() and config.use_amp:
        return BenchmarkResult(
            name=config.name,
            batch_size=config.batch_size,
            peak_memory_mb=0.0,
            avg_step_time_ms=0.0,
            throughput_samples_per_sec=0.0,
            oom=False,
            error="AMP requires CUDA"
        )
    
    model = get_model(config.use_checkpointing, device)
    optimizer = optim.SGD(model.parameters(), lr=0.01, momentum=0.9)
    criterion = nn.CrossEntropyLoss()
    
    scaler = torch.amp.GradScaler('cuda') if config.use_amp and device.type == 'cuda' else None
    
    model.train()
    
    try:
        if device.type == 'cuda':
            torch.cuda.reset_peak_memory_stats(device)
            torch.cuda.synchronize(device)
        
        step_times: List[float] = []
        
        for step in range(config.num_steps + config.warmup_steps):
            images, labels = get_synthetic_data(config.batch_size, device)
            
            optimizer.zero_grad(set_to_none=True)
            
            start_time = time.perf_counter()
            
            if config.use_amp and device.type == 'cuda':
                with torch.amp.autocast('cuda'):
                    outputs = model(images)
                    loss = criterion(outputs, labels)
                scaler.scale(loss).backward()
                scaler.step(optimizer)
                scaler.update()
            else:
                outputs = model(images)
                loss = criterion(outputs, labels)
                loss.backward()
                optimizer.step()
            
            if device.type == 'cuda':
                torch.cuda.synchronize(device)
            
            step_time = (time.perf_counter() - start_time) * 1000  # ms
            
            if step >= config.warmup_steps:
                step_times.append(step_time)
        
        if device.type == 'cuda':
            peak_memory_bytes = torch.cuda.max_memory_allocated(device)
            peak_memory_mb = peak_memory_bytes / (1024 ** 2)
        else:
            peak_memory_mb = 0.0
        
        avg_step_time = sum(step_times) / len(step_times) if step_times else 0.0
        throughput = (config.batch_size * 1000) / avg_step_time if avg_step_time > 0 else 0.0
        
        return BenchmarkResult(
            name=config.name,
            batch_size=config.batch_size,
            peak_memory_mb=peak_memory_mb,
            avg_step_time_ms=avg_step_time,
            throughput_samples_per_sec=throughput,
            oom=False
        )
        
    except torch.cuda.OutOfMemoryError as e:
        if device.type == 'cuda':
            torch.cuda.empty_cache()
        return BenchmarkResult(
            name=config.name,
            batch_size=config.batch_size,
            peak_memory_mb=0.0,
            avg_step_time_ms=0.0,
            throughput_samples_per_sec=0.0,
            oom=True,
            error=str(e)
        )
    except Exception as e:
        return BenchmarkResult(
            name=config.name,
            batch_size=config.batch_size,
            peak_memory_mb=0.0,
            avg_step_time_ms=0.0,
            throughput_samples_per_sec=0.0,
            oom=False,
            error=str(e)
        )


def print_results_table(results: List[BenchmarkResult], device: torch.device) -> None:
    """Print formatted results table to console."""
    
    if HAS_RICH:
        console = Console()
        table = Table(title=f"Memory Optimization Benchmark Results ({device.type.upper()})")
        
        table.add_column("Configuration", style="cyan", no_wrap=True)
        table.add_column("Batch Size", justify="right", style="magenta")
        table.add_column("Peak VRAM (MB)", justify="right", style="green")
        table.add_column("Avg Step Time (ms)", justify="right", style="yellow")
        table.add_column("Throughput (samples/s)", justify="right", style="blue")
        table.add_column("Status", justify="center", style="red")
        
        for r in results:
            status = "OOM" if r.oom else ("ERROR" if r.error else "OK")
            vram = f"{r.peak_memory_mb:.1f}" if r.peak_memory_mb > 0 else "N/A (CPU)"
            step_time = f"{r.avg_step_time_ms:.1f}" if r.avg_step_time_ms > 0 else "N/A"
            throughput = f"{r.throughput_samples_per_sec:.1f}" if r.throughput_samples_per_sec > 0 else "N/A"
            
            table.add_row(
                r.name,
                str(r.batch_size),
                vram,
                step_time,
                throughput,
                status
            )
        
        console.print(table)
    else:
        # Fallback to simple text table
        print(f"\n{'='*100}")
        print(f"Memory Optimization Benchmark Results ({device.type.upper()})")
        print(f"{'='*100}")
        print(f"{'Configuration':<25} {'Batch Size':>10} {'Peak VRAM (MB)':>15} {'Avg Step (ms)':>15} {'Throughput (s/s)':>18} {'Status':>8}")
        print(f"{'-'*100}")
        
        for r in results:
            status = "OOM" if r.oom else ("ERROR" if r.error else "OK")
            vram = f"{r.peak_memory_mb:.1f}" if r.peak_memory_mb > 0 else "N/A (CPU)"
            step_time = f"{r.avg_step_time_ms:.1f}" if r.avg_step_time_ms > 0 else "N/A"
            throughput = f"{r.throughput_samples_per_sec:.1f}" if r.throughput_samples_per_sec > 0 else "N/A"
            
            print(f"{r.name:<25} {r.batch_size:>10} {vram:>15} {step_time:>15} {throughput:>18} {status:>8}")
        print(f"{'='*100}")


def save_results_json(results: List[BenchmarkResult], output_path: str) -> None:
    """Save raw results to JSON file."""
    data = {
        "results": [asdict(r) for r in results],
        "metadata": {
            "cuda_available": torch.cuda.is_available(),
            "device_name": torch.cuda.get_device_name(0) if torch.cuda.is_available() else "CPU",
            "pytorch_version": torch.__version__,
        }
    }
    with open(output_path, 'w') as f:
        json.dump(data, f, indent=2)
    print(f"\nResults saved to {output_path}")


def main() -> None:
    """Main benchmark entry point."""
    
    # Configuration
    BASE_BATCH_SIZE = 32
    NUM_STEPS = 5
    WARMUP_STEPS = 2
    
    # Device setup
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    
    if device.type == 'cpu':
        warnings.warn(
            "CUDA not available. Running on CPU. VRAM peak metrics require CUDA. "
            "Falling back to CPU mode for logic verification only.",
            UserWarning
        )
    
    print(f"Device: {device}")
    if device.type == 'cuda':
        print(f"GPU: {torch.cuda.get_device_name(0)}")
        print(f"PyTorch: {torch.__version__}")
        print(f"CUDA: {torch.version.cuda}")
    
    # Define experimental configurations
    configs = [
        BenchmarkConfig(
            name="Baseline (FP32)",
            use_amp=False,
            use_checkpointing=False,
            batch_size=BASE_BATCH_SIZE,
            num_steps=NUM_STEPS,
            warmup_steps=WARMUP_STEPS
        ),
        BenchmarkConfig(
            name="AMP Only",
            use_amp=True,
            use_checkpointing=False,
            batch_size=BASE_BATCH_SIZE,
            num_steps=NUM_STEPS,
            warmup_steps=WARMUP_STEPS
        ),
        BenchmarkConfig(
            name="Checkpointing Only",
            use_amp=False,
            use_checkpointing=True,
            batch_size=BASE_BATCH_SIZE,
            num_steps=NUM_STEPS,
            warmup_steps=WARMUP_STEPS
        ),
        BenchmarkConfig(
            name="Combined (AMP + Checkpointing, 4x BS)",
            use_amp=True,
            use_checkpointing=True,
            batch_size=BASE_BATCH_SIZE * 4,
            num_steps=NUM_STEPS,
            warmup_steps=WARMUP_STEPS
        ),
    ]
    
    print(f"\nRunning {len(configs)} configurations...")
    print(f"Base batch size: {BASE_BATCH_SIZE}")
    print(f"Steps per config: {NUM_STEPS} (warmup: {WARMUP_STEPS})")
    print("-" * 60)
    
    # Run benchmarks
    results: List[BenchmarkResult] = []
    
    for config in configs:
        print(f"Running: {config.name} (batch_size={config.batch_size})...")
        result = run_benchmark(config, device, BASE_BATCH_SIZE)
        results.append(result)
        
        if result.oom:
            print(f"  -> OOM")
        elif result.error:
            print(f"  -> Error: {result.error}")
        else:
            print(f"  -> Peak VRAM: {result.peak_memory_mb:.1f} MB, "
                  f"Step: {result.avg_step_time_ms:.1f} ms, "
                  f"Throughput: {result.throughput_samples_per_sec:.1f} samples/s")
    
    # Print summary table
    print_results_table(results, device)
    
    # Save results
    save_results_json(results, "results.json")
    
    # Summary analysis
    print("\n" + "="*60)
    print("ANALYSIS")
    print("="*60)
    
    baseline = next((r for r in results if r.name == "Baseline (FP32)"), None)
    combined = next((r for r in results if "Combined" in r.name), None)
    
    if baseline and combined and not baseline.oom and not combined.oom and baseline.peak_memory_mb > 0:
        memory_ratio = combined.peak_memory_mb / baseline.peak_memory_mb
        batch_ratio = combined.batch_size / baseline.batch_size
        print(f"Baseline Peak VRAM: {baseline.peak_memory_mb:.1f} MB @ batch={baseline.batch_size}")
        print(f"Combined Peak VRAM: {combined.peak_memory_mb:.1f} MB @ batch={combined.batch_size}")
        print(f"Memory Ratio (Combined/Baseline): {memory_ratio:.2f}x")
        print(f"Batch Size Ratio: {batch_ratio:.0f}x")
        print(f"Memory per Sample - Baseline: {baseline.peak_memory_mb/baseline.batch_size:.2f} MB")
        print(f"Memory per Sample - Combined: {combined.peak_memory_mb/combined.batch_size:.2f} MB")
        
        if memory_ratio < 1.5:
            print("\n✓ SUCCESS: Combined approach achieves ~4x batch size with <1.5x memory!")
        else:
            print(f"\n⚠ PARTIAL: Memory increased {memory_ratio:.2f}x for {batch_ratio:.0f}x batch size")


if __name__ == "__main__":
    main()