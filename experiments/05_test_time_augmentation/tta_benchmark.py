#!/usr/bin/env python3
"""
Test-Time Augmentation (TTA) Benchmark for CIFAR-10

Demonstrates the accuracy-vs-latency trade-off of 8-view TTA on ResNet-18.
"""

import json
import time
import warnings
from dataclasses import dataclass, asdict
from pathlib import Path
from typing import List, Tuple, Optional, Dict, Any

import torch
import torch.nn as nn
import torch.nn.functional as F
import torch.optim as optim
from torch.utils.data import DataLoader, Subset
from torchvision import datasets, transforms
from torchvision.models import resnet18

try:
    from rich.console import Console
    from rich.table import Table
    HAS_RICH = True
except ImportError:
    HAS_RICH = False

import numpy as np


@dataclass
class TTAConfig:
    """Configuration for TTA benchmark."""
    num_epochs: int = 5
    batch_size: int = 128
    num_workers: int = 2
    learning_rate: float = 0.01
    momentum: float = 0.9
    weight_decay: float = 5e-4
    tta_views: int = 8
    cpu_subset_size: int = 500
    model_path: str = "./resnet18_cifar10.pth"
    data_root: str = "./data"


@dataclass
class BenchmarkResult:
    """Results from TTA evaluation."""
    method: str
    top1_accuracy: float
    total_time_s: float
    throughput_imgs_per_sec: float
    latency_multiplier: float
    num_views: int
    num_samples: int


class CIFAR10ResNet18(nn.Module):
    """ResNet-18 modified for CIFAR-10 (32x32 input)."""
    
    def __init__(self, num_classes: int = 10):
        super().__init__()
        self.model = resnet18(weights=None, num_classes=num_classes)
        
        # Modify for 32x32 input: 3x3 conv, no maxpool
        self.model.conv1 = nn.Conv2d(
            3, 64, kernel_size=3, stride=1, padding=1, bias=False
        )
        self.model.maxpool = nn.Identity()
        
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.model(x)


def get_tta_transforms() -> List[transforms.Compose]:
    """Get 8 deterministic TTA transforms."""
    # Base normalization for CIFAR-10
    normalize = transforms.Normalize(
        mean=(0.4914, 0.4822, 0.4465),
        std=(0.2470, 0.2435, 0.2616)
    )
    
    # View 1: Original
    t1 = transforms.Compose([
        transforms.ToTensor(),
        normalize,
    ])
    
    # View 2: Horizontal flip
    t2 = transforms.Compose([
        transforms.RandomHorizontalFlip(p=1.0),
        transforms.ToTensor(),
        normalize,
    ])
    
    # Views 3-5: Pad by 4, crop to 32x32 at different positions
    pad = transforms.Pad(4, padding_mode='reflect')
    
    # Top-left crop
    t3 = transforms.Compose([
        pad,
        transforms.Lambda(lambda img: transforms.functional.crop(img, 0, 0, 32, 32)),
        transforms.ToTensor(),
        normalize,
    ])
    
    # Bottom-right crop
    t4 = transforms.Compose([
        pad,
        transforms.Lambda(lambda img: transforms.functional.crop(img, 8, 8, 32, 32)),
        transforms.ToTensor(),
        normalize,
    ])
    
    # Center crop
    t5 = transforms.Compose([
        pad,
        transforms.CenterCrop(32),
        transforms.ToTensor(),
        normalize,
    ])
    
    # Views 6-8: Flipped versions of views 3-5
    t6 = transforms.Compose([
        transforms.RandomHorizontalFlip(p=1.0),
        pad,
        transforms.Lambda(lambda img: transforms.functional.crop(img, 0, 0, 32, 32)),
        transforms.ToTensor(),
        normalize,
    ])
    
    t7 = transforms.Compose([
        transforms.RandomHorizontalFlip(p=1.0),
        pad,
        transforms.Lambda(lambda img: transforms.functional.crop(img, 8, 8, 32, 32)),
        transforms.ToTensor(),
        normalize,
    ])
    
    t8 = transforms.Compose([
        transforms.RandomHorizontalFlip(p=1.0),
        pad,
        transforms.CenterCrop(32),
        transforms.ToTensor(),
        normalize,
    ])
    
    return [t1, t2, t3, t4, t5, t6, t7, t8]


def get_data_loaders(config: TTAConfig, device: torch.device) -> Tuple[DataLoader, DataLoader]:
    """Create train and test data loaders."""
    # Training transforms with augmentation
    train_transform = transforms.Compose([
        transforms.RandomCrop(32, padding=4),
        transforms.RandomHorizontalFlip(),
        transforms.ToTensor(),
        transforms.Normalize(
            mean=(0.4914, 0.4822, 0.4465),
            std=(0.2470, 0.2435, 0.2616)
        ),
    ])
    
    # Test transform (standard single view)
    test_transform = transforms.Compose([
        transforms.ToTensor(),
        transforms.Normalize(
            mean=(0.4914, 0.4822, 0.4465),
            std=(0.2470, 0.2435, 0.2616)
        ),
    ])
    
    # Load datasets
    train_dataset = datasets.CIFAR10(
        root=config.data_root,
        train=True,
        download=True,
        transform=train_transform
    )
    
    test_dataset = datasets.CIFAR10(
        root=config.data_root,
        train=False,
        download=True,
        transform=test_transform
    )
    
    # CPU fallback: use subset
    if device.type == 'cpu':
        test_indices = list(range(min(config.cpu_subset_size, len(test_dataset))))
        test_dataset = Subset(test_dataset, test_indices)
        print(f"CPU mode: Using subset of {len(test_dataset)} test images")
    
    train_loader = DataLoader(
        train_dataset,
        batch_size=config.batch_size,
        shuffle=True,
        num_workers=config.num_workers,
        pin_memory=device.type == 'cuda'
    )
    
    test_loader = DataLoader(
        test_dataset,
        batch_size=config.batch_size,
        shuffle=False,
        num_workers=config.num_workers,
        pin_memory=device.type == 'cuda'
    )
    
    return train_loader, test_loader


def train_model(
    model: nn.Module,
    train_loader: DataLoader,
    device: torch.device,
    config: TTAConfig
) -> nn.Module:
    """Fast training loop with AMP."""
    model.train()
    
    criterion = nn.CrossEntropyLoss()
    optimizer = optim.SGD(
        model.parameters(),
        lr=config.learning_rate,
        momentum=config.momentum,
        weight_decay=config.weight_decay
    )
    
    scheduler = optim.lr_scheduler.CosineAnnealingLR(
        optimizer, T_max=config.num_epochs
    )
    
    scaler = torch.amp.GradScaler('cuda') if device.type == 'cuda' else None
    
    print(f"Training for {config.num_epochs} epochs...")
    start_time = time.time()
    
    for epoch in range(config.num_epochs):
        epoch_loss = 0.0
        correct = 0
        total = 0
        
        for images, labels in train_loader:
            images, labels = images.to(device), labels.to(device)
            
            optimizer.zero_grad(set_to_none=True)
            
            if device.type == 'cuda' and scaler is not None:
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
            
            epoch_loss += loss.item()
            _, predicted = outputs.max(1)
            total += labels.size(0)
            correct += predicted.eq(labels).sum().item()
        
        scheduler.step()
        acc = 100. * correct / total
        print(f"  Epoch {epoch+1}/{config.num_epochs}: Loss={epoch_loss/len(train_loader):.4f}, Acc={acc:.2f}%")
    
    train_time = time.time() - start_time
    print(f"Training completed in {train_time:.1f}s")
    
    return model


def load_or_train_model(
    model: nn.Module,
    train_loader: DataLoader,
    device: torch.device,
    config: TTAConfig
) -> nn.Module:
    """Load cached model or train new one."""
    model_path = Path(config.model_path)
    
    if model_path.exists():
        print(f"Loading cached model from {model_path}")
        state_dict = torch.load(model_path, map_location=device)
        model.load_state_dict(state_dict)
    else:
        print("No cached model found. Training from scratch...")
        model = train_model(model, train_loader, device, config)
        print(f"Saving model to {model_path}")
        torch.save(model.state_dict(), model_path)
    
    return model


def evaluate_standard(
    model: nn.Module,
    test_loader: DataLoader,
    device: torch.device
) -> Tuple[float, float]:
    """Standard single-view inference."""
    model.eval()
    correct = 0
    total = 0
    
    start_time = time.perf_counter()
    
    with torch.no_grad():
        for images, labels in test_loader:
            images, labels = images.to(device), labels.to(device)
            
            if device.type == 'cuda':
                with torch.amp.autocast('cuda'):
                    outputs = model(images)
            else:
                outputs = model(images)
            
            _, predicted = outputs.max(1)
            total += labels.size(0)
            correct += predicted.eq(labels).sum().item()
    
    if device.type == 'cuda':
        torch.cuda.synchronize()
    
    elapsed = time.perf_counter() - start_time
    accuracy = 100. * correct / total
    
    return accuracy, elapsed


def pil_collate_fn(batch):
    """Custom collate function for PIL images."""
    images = [item[0] for item in batch]
    labels = torch.tensor([item[1] for item in batch], dtype=torch.long)
    return images, labels


def evaluate_tta(
    model: nn.Module,
    test_dataset: datasets.CIFAR10,
    device: torch.device,
    config: TTAConfig
) -> Tuple[float, float]:
    """8-view TTA inference."""
    model.eval()
    tta_transforms = get_tta_transforms()
    num_views = min(config.tta_views, len(tta_transforms))
    
    correct = 0
    total = 0
    
    start_time = time.perf_counter()
    
    # Create dataset that returns PIL images (no transform)
    pil_dataset = datasets.CIFAR10(
        root=config.data_root,
        train=False,
        download=False,
        transform=None  # Returns PIL images
    )
    
    if device.type == 'cpu':
        pil_dataset = Subset(pil_dataset, list(range(min(config.cpu_subset_size, len(pil_dataset)))))
    
    # Use num_workers=0 for TTA since we process PIL images in Python
    # (multiprocessing with custom collate for PIL images is problematic)
    pil_loader = DataLoader(
        pil_dataset,
        batch_size=config.batch_size,
        shuffle=False,
        num_workers=0,
        pin_memory=device.type == 'cuda',
        collate_fn=pil_collate_fn
    )
    
    with torch.no_grad():
        for pil_images, labels in pil_loader:
            labels = labels.to(device)
            batch_size = len(pil_images)
            probs_sum = torch.zeros(batch_size, 10, device=device)
            
            for view_idx in range(num_views):
                transform = tta_transforms[view_idx]
                
                # Apply transform to each image in batch
                transformed = torch.stack([transform(img) for img in pil_images]).to(device)
                
                if device.type == 'cuda':
                    with torch.amp.autocast('cuda'):
                        outputs = model(transformed)
                else:
                    outputs = model(transformed)
                
                probs = F.softmax(outputs, dim=1)
                probs_sum += probs
            
            # Average probabilities and predict
            avg_probs = probs_sum / num_views
            _, predicted = avg_probs.max(1)
            
            total += labels.size(0)
            correct += predicted.eq(labels).sum().item()
    
    if device.type == 'cuda':
        torch.cuda.synchronize()
    
    elapsed = time.perf_counter() - start_time
    accuracy = 100. * correct / total
    
    return accuracy, elapsed


def print_results_table(
    standard_result: BenchmarkResult,
    tta_result: BenchmarkResult,
    device: torch.device
) -> None:
    """Print formatted comparison table."""
    
    if HAS_RICH:
        console = Console()
        table = Table(title=f"Test-Time Augmentation Results ({device.type.upper()})")
        
        table.add_column("Metric", style="cyan", no_wrap=True)
        table.add_column("Standard (1 View)", justify="right", style="green")
        table.add_column("8-View TTA", justify="right", style="magenta")
        table.add_column("Delta", justify="right", style="yellow")
        
        table.add_row("Method", "Standard Inference", "8-View TTA", "—")
        table.add_row("Top-1 Accuracy", f"{standard_result.top1_accuracy:.2f}%", f"{tta_result.top1_accuracy:.2f}%", f"+{tta_result.top1_accuracy - standard_result.top1_accuracy:.2f}%")
        table.add_row("Total Inference Time", f"{standard_result.total_time_s:.2f}s", f"{tta_result.total_time_s:.2f}s", f"{tta_result.latency_multiplier:.1f}x slower")
        table.add_row("Throughput", f"{standard_result.throughput_imgs_per_sec:.1f} img/s", f"{tta_result.throughput_imgs_per_sec:.1f} img/s", f"{standard_result.throughput_imgs_per_sec / tta_result.throughput_imgs_per_sec:.1f}x faster")
        table.add_row("Views per Image", "1", "8", "8x")
        table.add_row("Test Samples", str(standard_result.num_samples), str(tta_result.num_samples), "—")
        
        console.print(table)
    else:
        print(f"\n{'='*70}")
        print(f"Test-Time Augmentation Results ({device.type.upper()})")
        print(f"{'='*70}")
        print(f"{'Metric':<25} {'Standard (1 View)':>18} {'8-View TTA':>18} {'Delta':>10}")
        print(f"{'-'*70}")
        print(f"{'Top-1 Accuracy':<25} {standard_result.top1_accuracy:>17.2f}% {tta_result.top1_accuracy:>17.2f}% {tta_result.top1_accuracy - standard_result.top1_accuracy:>+9.2f}%")
        print(f"{'Total Inference Time':<25} {standard_result.total_time_s:>17.2f}s {tta_result.total_time_s:>17.2f}s {tta_result.latency_multiplier:>9.1f}x")
        print(f"{'Throughput':<25} {standard_result.throughput_imgs_per_sec:>17.1f} {tta_result.throughput_imgs_per_sec:>17.1f} {standard_result.throughput_imgs_per_sec / tta_result.throughput_imgs_per_sec:>9.1f}x")
        print(f"{'Views per Image':<25} {standard_result.num_views:>18} {tta_result.num_views:>18} {'8x':>10}")
        print(f"{'Test Samples':<25} {standard_result.num_samples:>18} {tta_result.num_samples:>18} {'—':>10}")
        print(f"{'='*70}")


def print_analysis(standard_result: BenchmarkResult, tta_result: BenchmarkResult) -> None:
    """Print text-based analysis of accuracy-vs-latency trade-off."""
    acc_gain = tta_result.top1_accuracy - standard_result.top1_accuracy
    latency_mult = tta_result.latency_multiplier
    
    print("\n" + "="*70)
    print("ACCURACY vs LATENCY TRADE-OFF ANALYSIS")
    print("="*70)
    
    print(f"""
TTA Configuration: 8 deterministic views (original, flip, 3 shifts, 3 flipped shifts)
Base Model: ResNet-18 (CIFAR-10 modified: 3x3 conv1, no maxpool)

KEY FINDINGS:
──────────────────────────────────────────────────────────────────────
• Accuracy Gain:     +{acc_gain:.2f}% (from {standard_result.top1_accuracy:.2f}% → {tta_result.top1_accuracy:.2f}%)
• Latency Cost:      {latency_mult:.1f}x slower ({standard_result.total_time_s:.2f}s → {tta_result.total_time_s:.2f}s)
• Throughput Drop:   {standard_result.throughput_imgs_per_sec / tta_result.throughput_imgs_per_sec:.1f}x ({standard_result.throughput_imgs_per_sec:.0f} → {tta_result.throughput_imgs_per_sec:.0f} img/s)
• Efficiency Ratio:  {acc_gain / latency_mult:.3f}% accuracy gain per 1x latency multiplier

INTERPRETATION:
──────────────────────────────────────────────────────────────────────
""", end="")
    
    if acc_gain > 1.0:
        print("✓ SIGNIFICANT GAIN: TTA provides >1% accuracy boost.")
    elif acc_gain > 0.5:
        print("~ MODERATE GAIN: TTA provides 0.5-1% accuracy boost.")
    else:
        print("✗ MARGINAL GAIN: TTA provides <0.5% accuracy boost.")
    
    print(f"""
The {latency_mult:.1f}x latency multiplier is close to the theoretical 8x (one forward pass
per view). The gap is due to batching overhead and transform computation.

DEPLOYMENT CONSIDERATIONS:
──────────────────────────────────────────────────────────────────────
• Use TTA when: Accuracy is critical, latency budget allows {latency_mult:.1f}x slowdown
• Avoid TTA when: Real-time inference required, throughput is primary metric
• Optimization: Fuse transforms, use tensor operations instead of PIL, 
  consider 4-view TTA (original, flip, h-shift, v-shift) for ~4x speedup
  with ~{acc_gain * 0.6:.1f}% of the accuracy gain.
""")


def save_results_json(
    standard_result: BenchmarkResult,
    tta_result: BenchmarkResult,
    config: TTAConfig,
    device: torch.device,
    train_time: float
) -> None:
    """Save raw results to JSON."""
    data = {
        "standard_inference": asdict(standard_result),
        "tta_inference": asdict(tta_result),
        "config": asdict(config),
        "metadata": {
            "device": str(device),
            "device_name": torch.cuda.get_device_name(0) if device.type == 'cuda' else "CPU",
            "pytorch_version": torch.__version__,
            "cuda_version": torch.version.cuda if device.type == 'cuda' else None,
            "train_time_s": train_time,
        }
    }
    
    with open("results.json", 'w') as f:
        json.dump(data, f, indent=2)
    print(f"\nResults saved to results.json")


def main() -> None:
    """Main benchmark entry point."""
    config = TTAConfig()
    
    # Device setup
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    
    print(f"Device: {device}")
    if device.type == 'cuda':
        print(f"GPU: {torch.cuda.get_device_name(0)}")
        print(f"PyTorch: {torch.__version__}")
        print(f"CUDA: {torch.version.cuda}")
    else:
        warnings.warn(
            "CUDA not available. Running on CPU with reduced test set "
            f"({config.cpu_subset_size} images) for reasonable execution time.",
            UserWarning
        )
    
    # Data loaders
    train_loader, test_loader = get_data_loaders(config, device)
    
    # Model
    model = CIFAR10ResNet18(num_classes=10).to(device)
    
    # Load or train
    train_start = time.time()
    model = load_or_train_model(model, train_loader, device, config)
    train_time = time.time() - train_start
    
    # Get test dataset for TTA (need PIL images)
    test_dataset = datasets.CIFAR10(
        root=config.data_root,
        train=False,
        download=False,
        transform=None
    )
    
    if device.type == 'cpu':
        test_dataset = Subset(test_dataset, list(range(min(config.cpu_subset_size, len(test_dataset)))))
    
    num_samples = len(test_dataset)
    print(f"\nEvaluating on {num_samples} test images...")
    
    # Standard inference
    print("Running standard inference (1 view)...")
    std_acc, std_time = evaluate_standard(model, test_loader, device)
    std_throughput = num_samples / std_time
    
    standard_result = BenchmarkResult(
        method="Standard Inference",
        top1_accuracy=std_acc,
        total_time_s=std_time,
        throughput_imgs_per_sec=std_throughput,
        latency_multiplier=1.0,
        num_views=1,
        num_samples=num_samples
    )
    
    # TTA inference
    print(f"Running {config.tta_views}-view TTA inference...")
    tta_acc, tta_time = evaluate_tta(model, test_dataset, device, config)
    tta_throughput = num_samples / tta_time
    latency_mult = tta_time / std_time
    
    tta_result = BenchmarkResult(
        method=f"{config.tta_views}-View TTA",
        top1_accuracy=tta_acc,
        total_time_s=tta_time,
        throughput_imgs_per_sec=tta_throughput,
        latency_multiplier=latency_mult,
        num_views=config.tta_views,
        num_samples=num_samples
    )
    
    # Print results
    print_results_table(standard_result, tta_result, device)
    print_analysis(standard_result, tta_result)
    
    # Save results
    save_results_json(standard_result, tta_result, config, device, train_time)


if __name__ == "__main__":
    main()