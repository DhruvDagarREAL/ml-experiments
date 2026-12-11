#!/usr/bin/env python3
"""
Knowledge Distillation + 4-bit Quantization Experiment

Demonstrates synergy between KD and INT4 quantization:
- Distilled student retains 95%+ of teacher accuracy
- INT4 quantization further compresses model with minimal accuracy loss
"""

import json
import time
import warnings
from dataclasses import dataclass, asdict
from pathlib import Path
from typing import List, Tuple, Optional, Dict, Any, Callable

import torch
import torch.nn as nn
import torch.nn.functional as F
import torch.optim as optim
from torch.utils.data import DataLoader, Subset
from torchvision import datasets, transforms
from torchvision.models import resnet34, resnet18

try:
    from rich.console import Console
    from rich.table import Table
    HAS_RICH = True
except ImportError:
    HAS_RICH = False

import numpy as np


@dataclass
class ExperimentConfig:
    """Configuration for the distillation + quantization experiment."""
    num_epochs_teacher: int = 8
    num_epochs_student: int = 6
    batch_size: int = 128
    num_workers: int = 2
    learning_rate: float = 0.01
    momentum: float = 0.9
    weight_decay: float = 5e-4
    temperature: float = 4.0
    alpha: float = 0.7  # Weight for soft targets
    group_size: int = 32  # Quantization group size
    teacher_path: str = "./teacher_resnet34.pth"
    student_baseline_path: str = "./student_baseline.pth"
    student_distilled_path: str = "./student_distilled.pth"
    data_root: str = "./data"
    cpu_subset_size: int = 2000


@dataclass
class ModelMetrics:
    """Metrics for a model configuration."""
    name: str
    top1_accuracy: float
    accuracy_retention_pct: float
    model_size_mb: float
    compression_ratio: float
    latency_ms_per_batch: float
    num_parameters: int


class CIFAR10ResNet34(nn.Module):
    """ResNet-34 modified for CIFAR-10 (32x32 input)."""
    
    def __init__(self, num_classes: int = 10):
        super().__init__()
        self.model = resnet34(weights=None, num_classes=num_classes)
        
        # Modify for 32x32 input: 3x3 conv, no maxpool
        self.model.conv1 = nn.Conv2d(
            3, 64, kernel_size=3, stride=1, padding=1, bias=False
        )
        self.model.maxpool = nn.Identity()
        
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.model(x)


class CIFAR10ResNet18Small(nn.Module):
    """ResNet-18 with halved channel widths for CIFAR-10."""
    
    def __init__(self, num_classes: int = 10):
        super().__init__()
        # Channel widths: [32, 64, 128, 256] instead of [64, 128, 256, 512]
        self.model = resnet18(weights=None, num_classes=num_classes)
        
        # Modify for 32x32 input: 3x3 conv, no maxpool
        self.model.conv1 = nn.Conv2d(
            3, 32, kernel_size=3, stride=1, padding=1, bias=False
        )
        self.model.bn1 = nn.BatchNorm2d(32)
        self.model.maxpool = nn.Identity()
        
        # Rebuild layers with halved channels
        # Layer 1: 32 -> 32
        self.model.layer1 = self._make_layer(32, 32, 2, stride=1)
        # Layer 2: 32 -> 64
        self.model.layer2 = self._make_layer(32, 64, 2, stride=2)
        # Layer 3: 64 -> 128
        self.model.layer3 = self._make_layer(64, 128, 2, stride=2)
        # Layer 4: 128 -> 256
        self.model.layer4 = self._make_layer(128, 256, 2, stride=2)
        
        # Update final FC
        self.model.fc = nn.Linear(256, num_classes)
        
    def _make_layer(self, in_channels: int, out_channels: int, blocks: int, stride: int) -> nn.Sequential:
        layers = []
        layers.append(BasicBlockSmall(in_channels, out_channels, stride))
        for _ in range(1, blocks):
            layers.append(BasicBlockSmall(out_channels, out_channels, 1))
        return nn.Sequential(*layers)
    
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.model(x)


class BasicBlockSmall(nn.Module):
    """Basic residual block for small ResNet."""
    expansion = 1
    
    def __init__(self, in_channels: int, out_channels: int, stride: int = 1):
        super().__init__()
        self.conv1 = nn.Conv2d(in_channels, out_channels, kernel_size=3, stride=stride, padding=1, bias=False)
        self.bn1 = nn.BatchNorm2d(out_channels)
        self.conv2 = nn.Conv2d(out_channels, out_channels, kernel_size=3, stride=1, padding=1, bias=False)
        self.bn2 = nn.BatchNorm2d(out_channels)
        
        self.shortcut = nn.Sequential()
        if stride != 1 or in_channels != out_channels:
            self.shortcut = nn.Sequential(
                nn.Conv2d(in_channels, out_channels, kernel_size=1, stride=stride, bias=False),
                nn.BatchNorm2d(out_channels)
            )
    
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        out = F.relu(self.bn1(self.conv1(x)))
        out = self.bn2(self.conv2(out))
        out += self.shortcut(x)
        out = F.relu(out)
        return out


class QuantizedLinear(nn.Module):
    """Linear layer with 4-bit group-wise quantized weights (W4A16)."""
    
    def __init__(self, in_features: int, out_features: int, group_size: int = 32, bias: bool = True):
        super().__init__()
        self.in_features = in_features
        self.out_features = out_features
        self.group_size = group_size
        
        # Quantized weight storage (int8)
        self.register_buffer('qweight', torch.zeros(out_features, in_features, dtype=torch.int8))
        # Per-group scales (fp16)
        num_groups = (in_features + group_size - 1) // group_size
        self.register_buffer('scales', torch.zeros(out_features, num_groups, dtype=torch.float16))
        
        self.bias = nn.Parameter(torch.zeros(out_features)) if bias else None
        
    @classmethod
    def from_float(cls, module: nn.Linear, group_size: int = 32) -> 'QuantizedLinear':
        """Create quantized linear from a float linear module."""
        qlinear = cls(module.in_features, module.out_features, group_size, module.bias is not None)
        qlinear.quantize_weights(module.weight.data, module.bias.data if module.bias is not None else None)
        return qlinear
    
    def quantize_weights(self, weight: torch.Tensor, bias: Optional[torch.Tensor] = None):
        """Quantize FP32/FP16 weights to INT4 with group-wise scales."""
        out_features, in_features = weight.shape
        group_size = self.group_size
        num_groups = (in_features + group_size - 1) // group_size
        
        # Reshape for group-wise quantization
        weight_reshaped = weight.view(out_features, num_groups, group_size)
        
        # Compute per-group max absolute value for symmetric quantization
        w_max = weight_reshaped.abs().max(dim=-1)[0].clamp(min=1e-8)
        
        # Scale to [-8, 7] range (signed 4-bit)
        scales = w_max / 7.0  # 7 is max positive for signed 4-bit
        scales_fp16 = scales.to(torch.float16)
        
        # Quantize
        qweight = (weight_reshaped / scales.unsqueeze(-1)).round().clamp(-8, 7).to(torch.int8)
        
        self.qweight.copy_(qweight.view(out_features, in_features))
        self.scales.copy_(scales_fp16)
        
        if bias is not None:
            self.bias.data.copy_(bias)
    
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # Dequantize weights on-the-fly
        out_features, in_features = self.qweight.shape
        group_size = self.group_size
        num_groups = (in_features + group_size - 1) // group_size
        
        qweight = self.qweight.view(out_features, num_groups, group_size)
        scales = self.scales.to(x.dtype).unsqueeze(-1)  # [out_features, num_groups, 1]
        
        # Dequantize
        weight = (qweight.to(x.dtype) * scales).view(out_features, in_features)
        
        return F.linear(x, weight, self.bias)


class QuantizedConv2d(nn.Module):
    """Conv2d layer with 4-bit group-wise quantized weights (W4A16)."""
    
    def __init__(self, in_channels: int, out_channels: int, kernel_size: int, 
                 stride: int = 1, padding: int = 0, groups: int = 1, 
                 group_size: int = 32, bias: bool = True):
        super().__init__()
        self.in_channels = in_channels
        self.out_channels = out_channels
        self.kernel_size = kernel_size if isinstance(kernel_size, tuple) else (kernel_size, kernel_size)
        self.stride = stride if isinstance(stride, tuple) else (stride, stride)
        self.padding = padding if isinstance(padding, tuple) else (padding, padding)
        self.groups = groups
        self.group_size = group_size
        
        # Weight shape: [out_channels, in_channels/groups, kH, kW]
        weight_elements = in_channels // groups * self.kernel_size[0] * self.kernel_size[1]
        num_groups = (weight_elements + group_size - 1) // group_size
        
        self.register_buffer('qweight', torch.zeros(out_channels, weight_elements, dtype=torch.int8))
        self.register_buffer('scales', torch.zeros(out_channels, num_groups, dtype=torch.float16))
        
        self.bias = nn.Parameter(torch.zeros(out_channels)) if bias else None
        
    @classmethod
    def from_float(cls, module: nn.Conv2d, group_size: int = 32) -> 'QuantizedConv2d':
        """Create quantized conv from a float conv module."""
        qconv = cls(
            module.in_channels, module.out_channels, module.kernel_size,
            module.stride, module.padding, module.groups, group_size, module.bias is not None
        )
        qconv.quantize_weights(module.weight.data, module.bias.data if module.bias is not None else None)
        return qconv
    
    def quantize_weights(self, weight: torch.Tensor, bias: Optional[torch.Tensor] = None):
        """Quantize FP32/FP16 weights to INT4 with group-wise scales."""
        out_channels, in_channels, kH, kW = weight.shape
        group_size = self.group_size
        weight_elements = in_channels // self.groups * kH * kW
        num_groups = (weight_elements + group_size - 1) // group_size
        
        # Pad weight_elements to be divisible by group_size
        padded_elements = num_groups * group_size
        pad_amount = padded_elements - weight_elements
        
        # Reshape: [out_channels, weight_elements]
        weight_flat = weight.view(out_channels, weight_elements)
        if pad_amount > 0:
            weight_flat = F.pad(weight_flat, (0, pad_amount), value=0)
        
        weight_reshaped = weight_flat.view(out_channels, num_groups, group_size)
        
        # Compute per-group max absolute value
        w_max = weight_reshaped.abs().max(dim=-1)[0].clamp(min=1e-8)
        
        # Scale to [-8, 7]
        scales = w_max / 7.0
        scales_fp16 = scales.to(torch.float16)
        
        # Quantize
        qweight = (weight_reshaped / scales.unsqueeze(-1)).round().clamp(-8, 7).to(torch.int8)
        
        # Store only the original (unpadded) quantized weights
        self.qweight.copy_(qweight.view(out_channels, padded_elements)[:, :weight_elements])
        self.scales.copy_(scales_fp16)
        
        if bias is not None:
            self.bias.data.copy_(bias)
    
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # Dequantize weights on-the-fly
        out_channels, weight_elements = self.qweight.shape
        group_size = self.group_size
        num_groups = (weight_elements + group_size - 1) // group_size
        padded_elements = num_groups * group_size
        pad_amount = padded_elements - weight_elements
        
        qweight = self.qweight
        if pad_amount > 0:
            qweight = F.pad(qweight, (0, pad_amount), value=0)
        qweight = qweight.view(out_channels, num_groups, group_size)
        scales = self.scales.to(x.dtype).unsqueeze(-1)
        
        weight = (qweight.to(x.dtype) * scales).view(out_channels, padded_elements)
        weight = weight[:, :weight_elements].view(out_channels, self.in_channels // self.groups, *self.kernel_size)
        
        return F.conv2d(x, weight, self.bias, self.stride, self.padding, groups=self.groups)


def quantize_model(model: nn.Module, group_size: int = 32) -> nn.Module:
    """Recursively replace Linear and Conv2d layers with quantized versions."""
    for name, module in model.named_children():
        if isinstance(module, nn.Linear):
            quantized = QuantizedLinear.from_float(module, group_size)
            setattr(model, name, quantized)
        elif isinstance(module, nn.Conv2d):
            quantized = QuantizedConv2d.from_float(module, group_size)
            setattr(model, name, quantized)
        else:
            quantize_model(module, group_size)
    return model


def get_data_loaders(config: ExperimentConfig, device: torch.device) -> Tuple[DataLoader, DataLoader]:
    """Create train and test data loaders for CIFAR-10."""
    train_transform = transforms.Compose([
        transforms.RandomCrop(32, padding=4),
        transforms.RandomHorizontalFlip(),
        transforms.ToTensor(),
        transforms.Normalize(
            mean=(0.4914, 0.4822, 0.4465),
            std=(0.2470, 0.2435, 0.2616)
        ),
    ])
    
    test_transform = transforms.Compose([
        transforms.ToTensor(),
        transforms.Normalize(
            mean=(0.4914, 0.4822, 0.4465),
            std=(0.2470, 0.2435, 0.2616)
        ),
    ])
    
    train_dataset = datasets.CIFAR10(
        root=config.data_root, train=True, download=True, transform=train_transform
    )
    
    test_dataset = datasets.CIFAR10(
        root=config.data_root, train=False, download=True, transform=test_transform
    )
    
    if device.type == 'cpu':
        test_indices = list(range(min(config.cpu_subset_size, len(test_dataset))))
        test_dataset = Subset(test_dataset, test_indices)
        print(f"CPU mode: Using subset of {len(test_dataset)} test images")
    
    train_loader = DataLoader(
        train_dataset, batch_size=config.batch_size, shuffle=True,
        num_workers=config.num_workers, pin_memory=device.type in ('cuda', 'mps')
    )
    
    test_loader = DataLoader(
        test_dataset, batch_size=config.batch_size, shuffle=False,
        num_workers=config.num_workers, pin_memory=device.type in ('cuda', 'mps')
    )
    
    return train_loader, test_loader


def distillation_loss(student_logits: torch.Tensor, teacher_logits: torch.Tensor, 
                      labels: torch.Tensor, temperature: float, alpha: float) -> torch.Tensor:
    """Knowledge distillation loss: α * KL_Div(soft) + (1-α) * CE(hard)."""
    # Soft targets
    soft_teacher = F.softmax(teacher_logits / temperature, dim=1)
    soft_student = F.log_softmax(student_logits / temperature, dim=1)
    kl_loss = F.kl_div(soft_student, soft_teacher, reduction='batchmean') * (temperature ** 2)
    
    # Hard targets
    ce_loss = F.cross_entropy(student_logits, labels)
    
    return alpha * kl_loss + (1 - alpha) * ce_loss


def train_model(
    model: nn.Module,
    train_loader: DataLoader,
    device: torch.device,
    config: ExperimentConfig,
    teacher: Optional[nn.Module] = None,
    use_distillation: bool = False,
    num_epochs: Optional[int] = None
) -> nn.Module:
    """Training loop with optional knowledge distillation."""
    model.train()
    epochs = num_epochs or config.num_epochs_student
    
    criterion = nn.CrossEntropyLoss()
    optimizer = optim.SGD(
        model.parameters(), lr=config.learning_rate,
        momentum=config.momentum, weight_decay=config.weight_decay
    )
    scheduler = optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=epochs)
    
    scaler = torch.amp.GradScaler('cuda') if device.type == 'cuda' else None
    
    print(f"Training {'(Distillation)' if use_distillation else '(Baseline)'} for {epochs} epochs...")
    start_time = time.time()
    
    if teacher is not None:
        teacher.eval()
    
    for epoch in range(epochs):
        epoch_loss = 0.0
        correct = 0
        total = 0
        
        for images, labels in train_loader:
            images, labels = images.to(device), labels.to(device)
            
            optimizer.zero_grad(set_to_none=True)
            
            if device.type == 'cuda' and scaler is not None:
                with torch.amp.autocast('cuda'):
                    outputs = model(images)
                    if use_distillation and teacher is not None:
                        with torch.no_grad():
                            teacher_outputs = teacher(images)
                        loss = distillation_loss(outputs, teacher_outputs, labels, 
                                               config.temperature, config.alpha)
                    else:
                        loss = criterion(outputs, labels)
                scaler.scale(loss).backward()
                scaler.step(optimizer)
                scaler.update()
            else:
                outputs = model(images)
                if use_distillation and teacher is not None:
                    with torch.no_grad():
                        teacher_outputs = teacher(images)
                    loss = distillation_loss(outputs, teacher_outputs, labels, 
                                           config.temperature, config.alpha)
                else:
                    loss = criterion(outputs, labels)
                loss.backward()
                optimizer.step()
            
            epoch_loss += loss.item()
            _, predicted = outputs.max(1)
            total += labels.size(0)
            correct += predicted.eq(labels).sum().item()
        
        scheduler.step()
        acc = 100. * correct / total
        print(f"  Epoch {epoch+1}/{epochs}: Loss={epoch_loss/len(train_loader):.4f}, Acc={acc:.2f}%")
    
    train_time = time.time() - start_time
    print(f"Training completed in {train_time:.1f}s")
    
    return model


def load_or_train_teacher(
    model: nn.Module,
    train_loader: DataLoader,
    device: torch.device,
    config: ExperimentConfig
) -> nn.Module:
    """Load cached teacher or train new one."""
    model_path = Path(config.teacher_path)
    
    if model_path.exists():
        print(f"Loading cached teacher from {model_path}")
        state_dict = torch.load(model_path, map_location=device)
        model.load_state_dict(state_dict)
    else:
        print("No cached teacher found. Training from scratch...")
        model = train_model(model, train_loader, device, config, 
                           num_epochs=config.num_epochs_teacher)
        print(f"Saving teacher to {model_path}")
        torch.save(model.state_dict(), model_path)
    
    return model


def load_or_train_student(
    model: nn.Module,
    train_loader: DataLoader,
    device: torch.device,
    config: ExperimentConfig,
    teacher: Optional[nn.Module],
    use_distillation: bool,
    model_path: str
) -> nn.Module:
    """Load cached student or train new one."""
    path = Path(model_path)
    
    if path.exists():
        print(f"Loading cached student from {path}")
        state_dict = torch.load(path, map_location=device)
        model.load_state_dict(state_dict)
    else:
        print(f"Training student {'with' if use_distillation else 'without'} distillation...")
        model = train_model(model, train_loader, device, config, 
                           teacher=teacher, use_distillation=use_distillation)
        print(f"Saving student to {path}")
        torch.save(model.state_dict(), path)
    
    return model


def evaluate_model(
    model: nn.Module,
    test_loader: DataLoader,
    device: torch.device
) -> Tuple[float, float]:
    """Evaluate model accuracy and latency."""
    model.eval()
    correct = 0
    total = 0
    
    # Warmup
    with torch.no_grad():
        for images, _ in test_loader:
            images = images.to(device)
            _ = model(images)
            break
    
    if device.type == 'cuda':
        torch.cuda.synchronize()
    elif device.type == 'mps':
        torch.mps.synchronize()
    
    # Timed evaluation
    start_time = time.perf_counter()
    
    with torch.no_grad():
        for images, labels in test_loader:
            images, labels = images.to(device), labels.to(device)
            outputs = model(images)
            _, predicted = outputs.max(1)
            total += labels.size(0)
            correct += predicted.eq(labels).sum().item()
    
    if device.type == 'cuda':
        torch.cuda.synchronize()
    elif device.type == 'mps':
        torch.mps.synchronize()
    
    elapsed = time.perf_counter() - start_time
    accuracy = 100. * correct / total
    latency_per_batch = (elapsed / len(test_loader)) * 1000  # ms
    
    return accuracy, latency_per_batch


def calculate_model_size(model: nn.Module, is_quantized: bool = False, group_size: int = 32) -> float:
    """Calculate model size in MB."""
    total_params = 0
    quant_params = 0
    
    for name, module in model.named_modules():
        if isinstance(module, (nn.Linear, nn.Conv2d, QuantizedLinear, QuantizedConv2d)):
            if is_quantized and (isinstance(module, (QuantizedLinear, QuantizedConv2d))):
                # Quantized: 4-bit weights + FP16 scales
                weight_params = module.qweight.numel()
                scale_params = module.scales.numel()
                quant_params += weight_params + scale_params * 2  # scales are FP16 (2 bytes)
                if module.bias is not None:
                    quant_params += module.bias.numel() * 4  # bias stays FP32
            else:
                # FP32 weights
                total_params += sum(p.numel() for p in module.parameters())
        elif not is_quantized:
            total_params += sum(p.numel() for p in module.parameters() if p.requires_grad)
    
    if is_quantized:
        # 4-bit = 0.5 bytes per weight, FP16 scales = 2 bytes each
        size_bytes = quant_params
    else:
        size_bytes = total_params * 4  # FP32 = 4 bytes
    
    return size_bytes / (1024 ** 2)


def count_parameters(model: nn.Module) -> int:
    """Count total trainable parameters."""
    total = 0
    for module in model.modules():
        if isinstance(module, (QuantizedLinear, QuantizedConv2d)):
            # Quantized: count qweight + scales + bias
            total += module.qweight.numel() + module.scales.numel()
            if module.bias is not None:
                total += module.bias.numel()
        elif isinstance(module, (nn.Linear, nn.Conv2d)):
            total += sum(p.numel() for p in module.parameters())
    return total


def print_results_table(results: List[ModelMetrics], teacher_acc: float, device: torch.device) -> None:
    """Print formatted comparison table."""
    
    if HAS_RICH:
        console = Console()
        table = Table(title=f"KD + INT4 Quantization Results ({device.type.upper()})")
        
        table.add_column("Configuration", style="cyan", no_wrap=True)
        table.add_column("Top-1 Acc (%)", justify="right", style="green")
        table.add_column("Retention vs Teacher (%)", justify="right", style="yellow")
        table.add_column("Model Size (MB)", justify="right", style="magenta")
        table.add_column("Compression Ratio", justify="right", style="blue")
        table.add_column("Latency (ms/batch)", justify="right", style="red")
        table.add_column("Parameters", justify="right", style="white")
        
        for m in results:
            table.add_row(
                m.name,
                f"{m.top1_accuracy:.2f}",
                f"{m.accuracy_retention_pct:.1f}",
                f"{m.model_size_mb:.2f}",
                f"{m.compression_ratio:.1f}x",
                f"{m.latency_ms_per_batch:.2f}",
                f"{m.num_parameters:,}"
            )
        
        console.print(table)
    else:
        print(f"\n{'='*100}")
        print(f"KD + INT4 Quantization Results ({device.type.upper()})")
        print(f"{'='*100}")
        print(f"{'Configuration':<30} {'Acc%':>8} {'Ret%':>8} {'Size(MB)':>10} {'Comp':>8} {'Lat(ms)':>10} {'Params':>12}")
        print(f"{'-'*100}")
        for m in results:
            print(f"{m.name:<30} {m.top1_accuracy:>8.2f} {m.accuracy_retention_pct:>8.1f} {m.model_size_mb:>10.2f} {m.compression_ratio:>7.1f}x {m.latency_ms_per_batch:>10.2f} {m.num_parameters:>12,}")
        print(f"{'='*100}")


def print_analysis(results: List[ModelMetrics], teacher_acc: float) -> None:
    """Print programmatic analysis of results."""
    print("\n" + "="*70)
    print("DISTILLATION + QUANTIZATION ANALYSIS")
    print("="*70)
    
    teacher = next(m for m in results if m.name == "Teacher (FP32)")
    baseline = next(m for m in results if m.name == "Student Baseline (FP32)")
    distilled = next(m for m in results if m.name == "Student Distilled (FP32)")
    quantized = next(m for m in results if m.name == "Student Distilled + INT4 Quantized")
    
    kd_gain = distilled.top1_accuracy - baseline.top1_accuracy
    quant_loss = distilled.top1_accuracy - quantized.top1_accuracy
    retention = quantized.accuracy_retention_pct
    
    print(f"""
Teacher Accuracy (FP32):         {teacher.top1_accuracy:.2f}%
Student Baseline (FP32):         {baseline.top1_accuracy:.2f}%
Student Distilled (FP32):        {distilled.top1_accuracy:.2f}%
Student Distilled + INT4:        {quantized.top1_accuracy:.2f}%

KEY FINDINGS:
──────────────────────────────────────────────────────────────────────
• Knowledge Distillation Gain:  +{kd_gain:.2f}% (Baseline → Distilled)
• INT4 Quantization Loss:       -{quant_loss:.2f}% (Distilled FP32 → INT4)
• Final Retention vs Teacher:   {retention:.1f}% ({quantized.top1_accuracy:.2f}% / {teacher.top1_accuracy:.2f}%)

COMPRESSION ANALYSIS:
──────────────────────────────────────────────────────────────────────
• Teacher Size:                 {teacher.model_size_mb:.2f} MB
• Distilled Student (FP32):     {distilled.model_size_mb:.2f} MB ({distilled.compression_ratio:.1f}x smaller)
• Distilled Student (INT4):     {quantized.model_size_mb:.2f} MB ({quantized.compression_ratio:.1f}x smaller than teacher)
• INT4 Size Reduction:          {distilled.model_size_mb / quantized.model_size_mb:.1f}x vs FP32 student

LATENCY ANALYSIS:
──────────────────────────────────────────────────────────────────────
• Teacher Latency:              {teacher.latency_ms_per_batch:.2f} ms/batch
• Distilled FP32 Latency:       {distilled.latency_ms_per_batch:.2f} ms/batch
• Distilled INT4 Latency:       {quantized.latency_ms_per_batch:.2f} ms/batch
• INT4 Overhead (dequant):      {quantized.latency_ms_per_batch / distilled.latency_ms_per_batch:.2f}x vs FP32 student

HYPOTHESIS VERIFICATION:
──────────────────────────────────────────────────────────────────────
""", end="")
    
    if retention >= 95.0:
        print(f"✓ SUCCESS: Retention {retention:.1f}% ≥ 95% target!")
        print("  The distilled student retains teacher accuracy after INT4 quantization.")
    elif retention >= 90.0:
        print(f"~ PARTIAL: Retention {retention:.1f}% ≥ 90% but < 95% target.")
        print("  Consider: longer distillation, lower temperature, or mixed precision.")
    else:
        print(f"✗ FAILED: Retention {retention:.1f}% < 90%.")
        print("  The student capacity may be too low, or quantization too aggressive.")
    
    print(f"""
DEPLOYMENT RECOMMENDATION:
──────────────────────────────────────────────────────────────────────
• Use KD + INT4 when: Model size critical, {retention:.1f}% retention acceptable
• Compression: {quantized.compression_ratio:.1f}x smaller than teacher
• Accuracy: {quantized.top1_accuracy:.2f}% (vs {teacher.top1_accuracy:.2f}% teacher)
• Trade-off: {quant_loss:.2f}% accuracy for {distilled.model_size_mb / quantized.model_size_mb:.1f}x size reduction
""")


def save_results_json(results: List[ModelMetrics], config: ExperimentConfig, device: torch.device) -> None:
    """Save raw results to JSON."""
    data = {
        "results": [asdict(m) for m in results],
        "config": asdict(config),
        "metadata": {
            "device": str(device),
            "device_name": (
                torch.cuda.get_device_name(0) if device.type == 'cuda' else
                "Apple MPS" if device.type == 'mps' else "CPU"
            ),
            "pytorch_version": torch.__version__,
            "cuda_version": torch.version.cuda if device.type == 'cuda' else None,
        }
    }
    
    with open("results.json", 'w') as f:
        json.dump(data, f, indent=2)
    print(f"\nResults saved to results.json")


def main() -> None:
    """Main experiment entry point."""
    config = ExperimentConfig()
    
    # Device setup: CUDA > MPS > CPU
    if torch.cuda.is_available():
        device = torch.device('cuda')
    elif torch.backends.mps.is_available():
        device = torch.device('mps')
    else:
        device = torch.device('cpu')
    
    print(f"Device: {device}")
    if device.type == 'cuda':
        print(f"GPU: {torch.cuda.get_device_name(0)}")
        print(f"PyTorch: {torch.__version__}")
        print(f"CUDA: {torch.version.cuda}")
    elif device.type == 'mps':
        print(f"Apple Silicon MPS")
        print(f"PyTorch: {torch.__version__}")
    else:
        warnings.warn(
            "CUDA/MPS not available. Running on CPU with reduced test set "
            f"({config.cpu_subset_size} images) for reasonable execution time.",
            UserWarning
        )
    
    # Data loaders
    train_loader, test_loader = get_data_loaders(config, device)
    
    # 1. Teacher Model (ResNet-34)
    print("\n" + "="*60)
    print("1. TEACHER MODEL (ResNet-34)")
    print("="*60)
    teacher = CIFAR10ResNet34(num_classes=10).to(device)
    teacher = load_or_train_teacher(teacher, train_loader, device, config)
    
    teacher_acc, teacher_latency = evaluate_model(teacher, test_loader, device)
    teacher_size = calculate_model_size(teacher, is_quantized=False)
    teacher_params = count_parameters(teacher)
    
    print(f"Teacher Accuracy: {teacher_acc:.2f}%")
    print(f"Teacher Size: {teacher_size:.2f} MB")
    print(f"Teacher Params: {teacher_params:,}")
    
    # 2. Student Baseline (FP32)
    print("\n" + "="*60)
    print("2. STUDENT BASELINE (ResNet-18 Small, FP32)")
    print("="*60)
    student_baseline = CIFAR10ResNet18Small(num_classes=10).to(device)
    student_baseline = load_or_train_student(
        student_baseline, train_loader, device, config, 
        teacher=None, use_distillation=False, model_path=config.student_baseline_path
    )
    
    baseline_acc, baseline_latency = evaluate_model(student_baseline, test_loader, device)
    baseline_size = calculate_model_size(student_baseline, is_quantized=False)
    baseline_params = count_parameters(student_baseline)
    
    print(f"Baseline Accuracy: {baseline_acc:.2f}%")
    print(f"Baseline Size: {baseline_size:.2f} MB")
    print(f"Baseline Params: {baseline_params:,}")
    
    # 3. Student Distilled (FP32)
    print("\n" + "="*60)
    print("3. STUDENT DISTILLED (ResNet-18 Small, FP32)")
    print("="*60)
    student_distilled = CIFAR10ResNet18Small(num_classes=10).to(device)
    student_distilled = load_or_train_student(
        student_distilled, train_loader, device, config,
        teacher=teacher, use_distillation=True, model_path=config.student_distilled_path
    )
    
    distilled_acc, distilled_latency = evaluate_model(student_distilled, test_loader, device)
    distilled_size = calculate_model_size(student_distilled, is_quantized=False)
    distilled_params = count_parameters(student_distilled)
    
    print(f"Distilled Accuracy: {distilled_acc:.2f}%")
    print(f"Distilled Size: {distilled_size:.2f} MB")
    print(f"Distilled Params: {distilled_params:,}")
    
    # 4. Student Distilled + INT4 Quantized
    print("\n" + "="*60)
    print("4. STUDENT DISTILLED + INT4 QUANTIZED")
    print("="*60)
    student_quantized = quantize_model(student_distilled, config.group_size)
    student_quantized = student_quantized.to(device)
    
    quantized_acc, quantized_latency = evaluate_model(student_quantized, test_loader, device)
    quantized_size = calculate_model_size(student_quantized, is_quantized=True, group_size=config.group_size)
    quantized_params = count_parameters(student_quantized)
    
    print(f"Quantized Accuracy: {quantized_acc:.2f}%")
    print(f"Quantized Size: {quantized_size:.2f} MB")
    print(f"Quantized Params: {quantized_params:,}")
    
    # Collect results
    results = [
        ModelMetrics(
            name="Teacher (FP32)",
            top1_accuracy=teacher_acc,
            accuracy_retention_pct=100.0,
            model_size_mb=teacher_size,
            compression_ratio=1.0,
            latency_ms_per_batch=teacher_latency,
            num_parameters=teacher_params
        ),
        ModelMetrics(
            name="Student Baseline (FP32)",
            top1_accuracy=baseline_acc,
            accuracy_retention_pct=(baseline_acc / teacher_acc) * 100,
            model_size_mb=baseline_size,
            compression_ratio=teacher_size / baseline_size,
            latency_ms_per_batch=baseline_latency,
            num_parameters=baseline_params
        ),
        ModelMetrics(
            name="Student Distilled (FP32)",
            top1_accuracy=distilled_acc,
            accuracy_retention_pct=(distilled_acc / teacher_acc) * 100,
            model_size_mb=distilled_size,
            compression_ratio=teacher_size / distilled_size,
            latency_ms_per_batch=distilled_latency,
            num_parameters=distilled_params
        ),
        ModelMetrics(
            name="Student Distilled + INT4 Quantized",
            top1_accuracy=quantized_acc,
            accuracy_retention_pct=(quantized_acc / teacher_acc) * 100,
            model_size_mb=quantized_size,
            compression_ratio=teacher_size / quantized_size,
            latency_ms_per_batch=quantized_latency,
            num_parameters=quantized_params
        ),
    ]
    
    # Print results
    print_results_table(results, teacher_acc, device)
    print_analysis(results, teacher_acc)
    
    # Save results
    save_results_json(results, config, device)


if __name__ == "__main__":
    main()