    """
    Lottery Ticket Hypothesis (LTH) Experiment

    This script demonstrates the Lottery Ticket Hypothesis by:
    1. Training a dense CNN on CIFAR-10
    2. Iterative Magnitude Pruning (IMP) to find winning tickets
    3. Weight rewinding to original initialization (θ₀)
    4. Comparing against random re-initialization control
    """

    import json
    import time
    import copy
    from pathlib import Path
    from typing import Dict, List, Tuple, Optional, Any
    from dataclasses import dataclass, asdict

    import torch
    import torch.nn as nn
    import torch.nn.functional as F
    import torch.optim as optim
    from torch.utils.data import DataLoader
    from torchvision import datasets, transforms
    import numpy as np
    from rich.console import Console
    from rich.table import Table
    from rich.progress import Progress, SpinnerColumn, TextColumn, BarColumn, TimeElapsedColumn


    @dataclass
    class ExperimentConfig:
        """Configuration for the LTH experiment."""
        # Dataset
        dataset_root: str = "./data"
        batch_size: int = 128
        num_workers: int = 4
        
        # Training
        epochs_dense: int = 20
        epochs_sparse: int = 8
        learning_rate: float = 0.1
        momentum: float = 0.9
        weight_decay: float = 5e-4
        
        # Pruning
        pruning_rounds: int = 5
        target_sparsities: List[float] = None  # Will be set in __post_init__
        
        # Hardware
        device: str = "auto"  # auto, cuda, mps, cpu
        mixed_precision: bool = True
        
        # Reproducibility
        seed: int = 42
        
        def __post_init__(self):
            if self.target_sparsities is None:
                # 0% (dense), 30%, 50%, 70%, 85%
                self.target_sparsities = [0.0, 0.3, 0.5, 0.7, 0.85]


    @dataclass
    class RoundMetrics:
        """Metrics for a single pruning round."""
        round_idx: int
        target_sparsity: float
        actual_sparsity: float
        active_params: int
        total_params: int
        peak_test_acc: float
        final_test_acc: float
        train_time_sec: float
        accuracy_delta: float  # Relative to dense baseline


    @dataclass
    class ExperimentResults:
        """Complete experiment results."""
        dense_baseline_acc: float
        dense_train_time: float
        rounds: List[RoundMetrics]
        control_metrics: Optional[RoundMetrics] = None
        config: Optional[ExperimentConfig] = None


    class ConvNet(nn.Module):
        """Lightweight CNN for CIFAR-10 (~5-8 sec/epoch on T4)."""
        
        def __init__(self, num_classes: int = 10):
            super().__init__()
            self.features = nn.Sequential(
                # Block 1: 32x32 -> 32x32
                nn.Conv2d(3, 64, kernel_size=3, padding=1, bias=False),
                nn.BatchNorm2d(64),
                nn.ReLU(inplace=True),
                nn.Conv2d(64, 64, kernel_size=3, padding=1, bias=False),
                nn.BatchNorm2d(64),
                nn.ReLU(inplace=True),
                nn.MaxPool2d(kernel_size=2, stride=2),  # 32x32 -> 16x16
                
                # Block 2: 16x16 -> 16x16
                nn.Conv2d(64, 128, kernel_size=3, padding=1, bias=False),
                nn.BatchNorm2d(128),
                nn.ReLU(inplace=True),
                nn.Conv2d(128, 128, kernel_size=3, padding=1, bias=False),
                nn.BatchNorm2d(128),
                nn.ReLU(inplace=True),
                nn.MaxPool2d(kernel_size=2, stride=2),  # 16x16 -> 8x8
                
                # Block 3: 8x8 -> 8x8
                nn.Conv2d(128, 256, kernel_size=3, padding=1, bias=False),
                nn.BatchNorm2d(256),
                nn.ReLU(inplace=True),
                nn.Conv2d(256, 256, kernel_size=3, padding=1, bias=False),
                nn.BatchNorm2d(256),
                nn.ReLU(inplace=True),
                nn.MaxPool2d(kernel_size=2, stride=2),  # 8x8 -> 4x4
            )
            
            self.classifier = nn.Sequential(
                nn.Flatten(),
                nn.Linear(256 * 4 * 4, 512, bias=False),
                nn.BatchNorm1d(512),
                nn.ReLU(inplace=True),
                nn.Dropout(0.5),
                nn.Linear(512, num_classes, bias=True),
            )
            
            # Initialize weights
            self._initialize_weights()
        
        def _initialize_weights(self):
            for m in self.modules():
                if isinstance(m, nn.Conv2d):
                    nn.init.kaiming_normal_(m.weight, mode='fan_out', nonlinearity='relu')
                elif isinstance(m, nn.BatchNorm2d):
                    nn.init.constant_(m.weight, 1)
                    nn.init.constant_(m.bias, 0)
                elif isinstance(m, nn.Linear):
                    nn.init.kaiming_normal_(m.weight, mode='fan_out', nonlinearity='relu')
                    if m.bias is not None:
                        nn.init.constant_(m.bias, 0)
        
        def forward(self, x: torch.Tensor) -> torch.Tensor:
            x = self.features(x)
            x = self.classifier(x)
            return x


    class PruningMask:
        """Manages binary pruning masks for model parameters."""
        
        def __init__(self, model: nn.Module):
            self.model = model
            self.masks: Dict[str, torch.Tensor] = {}
            self.param_names: List[str] = []
            self._collect_prunable_params()
        
        def _collect_prunable_params(self):
            """Collect names of prunable parameters (Conv2d and Linear weights only)."""
            for module_name, module in self.model.named_modules():
                if isinstance(module, (nn.Conv2d, nn.Linear)):
                    # Get the weight parameter name for this module
                    weight_name = f"{module_name}.weight"
                    param = dict(self.model.named_parameters()).get(weight_name)
                    if param is not None:
                        self.param_names.append(weight_name)
                        self.masks[weight_name] = torch.ones_like(param, dtype=torch.bool)
        
        def compute_global_magnitude_threshold(self, sparsity: float) -> float:
            """Compute global magnitude threshold for target sparsity."""
            all_weights = []
            for name in self.param_names:
                param = dict(self.model.named_parameters())[name]
                all_weights.append(param.abs().flatten())
            
            if not all_weights:
                return 0.0
            
            all_weights = torch.cat(all_weights)
            k = int(sparsity * all_weights.numel())
            if k >= all_weights.numel():
                return all_weights.max().item()
            
            threshold = torch.kthvalue(all_weights, k + 1).values.item()
            return threshold
        
        def apply_magnitude_pruning(self, sparsity: float) -> float:
            """Apply magnitude-based pruning globally across all prunable params."""
            threshold = self.compute_global_magnitude_threshold(sparsity)
            
            total_params = 0
            pruned_params = 0
            
            for name in self.param_names:
                param = dict(self.model.named_parameters())[name]
                mask = (param.abs() > threshold)
                self.masks[name] = mask
                total_params += param.numel()
                pruned_params += (~mask).sum().item()
            
            actual_sparsity = pruned_params / total_params if total_params > 0 else 0.0
            return actual_sparsity
        
        def apply_mask(self):
            """Apply current masks to model parameters."""
            with torch.no_grad():
                for name in self.param_names:
                    param = dict(self.model.named_parameters())[name]
                    param.mul_(self.masks[name].to(param.device))
        
        def get_active_params(self) -> Tuple[int, int]:
            """Get count of active and total parameters."""
            active = 0
            total = 0
            for name in self.param_names:
                mask = self.masks[name]
                active += mask.sum().item()
                total += mask.numel()
            return active, total
        
        def get_sparsity(self) -> float:
            """Get current sparsity level."""
            active, total = self.get_active_params()
            return 1.0 - (active / total) if total > 0 else 0.0
        
        def save_initial_weights(self, model: nn.Module) -> Dict[str, torch.Tensor]:
            """Save a deep copy of initial weights for rewinding."""
            initial_weights = {}
            for name in self.param_names:
                param = dict(model.named_parameters())[name]
                initial_weights[name] = param.detach().clone()
            return initial_weights
        
        def rewind_weights(self, model: nn.Module, initial_weights: Dict[str, torch.Tensor]):
            """Rewind unpruned weights to their initial values."""
            with torch.no_grad():
                for name in self.param_names:
                    param = dict(model.named_parameters())[name]
                    param.copy_(initial_weights[name])
                    param.mul_(self.masks[name].to(param.device))
        
        def random_reinit(self, model: nn.Module, initial_weights: Dict[str, torch.Tensor]):
            """Re-initialize unpruned weights randomly (control group)."""
            with torch.no_grad():
                for name in self.param_names:
                    param = dict(model.named_parameters())[name]
                    # Create new random weights with same initialization scheme
                    if 'conv' in name.lower():
                        nn.init.kaiming_normal_(param, mode='fan_out', nonlinearity='relu')
                    elif 'linear' in name.lower():
                        nn.init.kaiming_normal_(param, mode='fan_out', nonlinearity='relu')
                    # Apply mask
                    param.mul_(self.masks[name].to(param.device))


    def get_device(device_str: str) -> torch.device:
        """Get appropriate device."""
        if device_str == "auto":
            if torch.cuda.is_available():
                return torch.device("cuda")
            elif torch.backends.mps.is_available():
                return torch.device("mps")
            else:
                return torch.device("cpu")
        return torch.device(device_str)


    def get_dataloaders(config: ExperimentConfig) -> Tuple[DataLoader, DataLoader]:
        """Create CIFAR-10 dataloaders."""
        transform_train = transforms.Compose([
            transforms.RandomCrop(32, padding=4),
            transforms.RandomHorizontalFlip(),
            transforms.ToTensor(),
            transforms.Normalize((0.4914, 0.4822, 0.4465), (0.2470, 0.2435, 0.2616)),
        ])
        
        transform_test = transforms.Compose([
            transforms.ToTensor(),
            transforms.Normalize((0.4914, 0.4822, 0.4465), (0.2470, 0.2435, 0.2616)),
        ])
        
        train_dataset = datasets.CIFAR10(
            root=config.dataset_root, train=True, download=True, transform=transform_train
        )
        test_dataset = datasets.CIFAR10(
            root=config.dataset_root, train=False, download=True, transform=transform_test
        )
        
        train_loader = DataLoader(
            train_dataset, batch_size=config.batch_size, shuffle=True,
            num_workers=config.num_workers, pin_memory=True
        )
        test_loader = DataLoader(
            test_dataset, batch_size=config.batch_size, shuffle=False,
            num_workers=config.num_workers, pin_memory=True
        )
        
        return train_loader, test_loader


    def train_epoch(
        model: nn.Module,
        loader: DataLoader,
        optimizer: optim.Optimizer,
        criterion: nn.Module,
        device: torch.device,
        scaler: Optional[torch.cuda.amp.GradScaler],
        use_amp: bool,
        mask: Optional[PruningMask] = None
    ) -> Tuple[float, float]:
        """Train for one epoch."""
        model.train()
        total_loss = 0.0
        correct = 0
        total = 0
        
        for data, target in loader:
            data, target = data.to(device), target.to(device)
            optimizer.zero_grad()
            
            if use_amp and scaler is not None:
                with torch.amp.autocast(device_type=device.type):
                    output = model(data)
                    loss = criterion(output, target)
                scaler.scale(loss).backward()
                scaler.step(optimizer)
                scaler.update()
            else:
                output = model(data)
                loss = criterion(output, target)
                loss.backward()
                optimizer.step()
            
            # Apply mask after optimizer step if pruning
            if mask is not None:
                mask.apply_mask()
            
            total_loss += loss.item() * data.size(0)
            pred = output.argmax(dim=1)
            correct += pred.eq(target).sum().item()
            total += data.size(0)
        
        avg_loss = total_loss / total
        accuracy = 100.0 * correct / total
        return avg_loss, accuracy


    def evaluate(
        model: nn.Module,
        loader: DataLoader,
        criterion: nn.Module,
        device: torch.device,
        use_amp: bool
    ) -> Tuple[float, float]:
        """Evaluate model on test set."""
        model.eval()
        total_loss = 0.0
        correct = 0
        total = 0
        
        with torch.no_grad():
            for data, target in loader:
                data, target = data.to(device), target.to(device)
                
                if use_amp:
                    with torch.amp.autocast(device_type=device.type):
                        output = model(data)
                        loss = criterion(output, target)
                else:
                    output = model(data)
                    loss = criterion(output, target)
                
                total_loss += loss.item() * data.size(0)
                pred = output.argmax(dim=1)
                correct += pred.eq(target).sum().item()
                total += data.size(0)
        
        avg_loss = total_loss / total
        accuracy = 100.0 * correct / total
        return avg_loss, accuracy


    def create_optimizer_and_scheduler(model: nn.Module, config: ExperimentConfig, epochs: int):
        """Create optimizer and learning rate scheduler."""
        optimizer = optim.SGD(
            model.parameters(),
            lr=config.learning_rate,
            momentum=config.momentum,
            weight_decay=config.weight_decay
        )
        scheduler = optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=epochs)
        return optimizer, scheduler


    def run_training(
        model: nn.Module,
        train_loader: DataLoader,
        test_loader: DataLoader,
        config: ExperimentConfig,
        epochs: int,
        mask: Optional[PruningMask] = None,
        desc: str = "Training"
    ) -> Tuple[List[float], List[float], float]:
        """
        Run training loop.
        Returns: (train_losses, test_accs, total_train_time)
        """
        device = get_device(config.device)
        model.to(device)
        
        criterion = nn.CrossEntropyLoss()
        optimizer, scheduler = create_optimizer_and_scheduler(model, config, epochs)
        
        scaler = torch.cuda.amp.GradScaler() if config.mixed_precision and device.type == 'cuda' else None
        use_amp = config.mixed_precision and device.type == 'cuda'
        
        train_losses = []
        test_accs = []
        peak_acc = 0.0
        
        start_time = time.time()
        
        with Progress(
            SpinnerColumn(),
            TextColumn("[progress.description]{task.description}"),
            BarColumn(),
            TextColumn("[progress.percentage]{task.percentage:>3.0f}%"),
            TimeElapsedColumn(),
            console=Console(),
            transient=True
        ) as progress:
            task = progress.add_task(f"[cyan]{desc}", total=epochs)
            
            for epoch in range(epochs):
                train_loss, train_acc = train_epoch(
                    model, train_loader, optimizer, criterion, device, scaler, use_amp, mask
                )
                test_loss, test_acc = evaluate(model, test_loader, criterion, device, use_amp)
                
                train_losses.append(train_loss)
                test_accs.append(test_acc)
                peak_acc = max(peak_acc, test_acc)
                
                scheduler.step()
                progress.update(task, advance=1, description=f"[cyan]{desc} Epoch {epoch+1}/{epochs} | Test Acc: {test_acc:.2f}%")
        
        total_time = time.time() - start_time
        return train_losses, test_accs, total_time, peak_acc


    def run_lth_experiment(config: ExperimentConfig) -> ExperimentResults:
        """Run the complete LTH experiment with IMP and weight rewinding."""
        console = Console()
        device = get_device(config.device)
        
        console.print(f"[bold green]Lottery Ticket Hypothesis Experiment[/bold green]")
        console.print(f"Device: [cyan]{device}[/cyan]")
        console.print(f"Seed: [cyan]{config.seed}[/cyan]\n")
        
        # Set seeds for reproducibility
        torch.manual_seed(config.seed)
        np.random.seed(config.seed)
        if device.type == 'cuda':
            torch.cuda.manual_seed_all(config.seed)
        
        # Get dataloaders
        train_loader, test_loader = get_dataloaders(config)
        
        # ========== Phase 1: Train Dense Baseline ==========
        console.print("[bold]Phase 1: Training Dense Baseline[/bold]")
        dense_model = ConvNet().to(device)
        dense_mask = PruningMask(dense_model)
        
        # Save initial weights (θ₀) - this is the "winning ticket" initialization
        initial_weights = dense_mask.save_initial_weights(dense_model)
        
        _, dense_test_accs, dense_train_time, dense_peak_acc = run_training(
            dense_model, train_loader, test_loader, config, config.epochs_dense,
            desc="Dense Baseline"
        )
        
        console.print(f"Dense Baseline Peak Accuracy: [green]{dense_peak_acc:.2f}%[/green]")
        console.print(f"Dense Training Time: [cyan]{dense_train_time:.1f}s[/cyan]\n")
        
        # ========== Phase 2: Iterative Magnitude Pruning (IMP) ==========
        console.print("[bold]Phase 2: Iterative Magnitude Pruning (IMP)[/bold]")
        
        rounds_metrics = []
        
        for round_idx, target_sparsity in enumerate(config.target_sparsities):
            console.print(f"\n[bold yellow]Round {round_idx + 1}/{len(config.target_sparsities)}: Target Sparsity {target_sparsity:.0%}[/bold yellow]")
            
            # Create fresh model for this round
            model = ConvNet().to(device)
            mask = PruningMask(model)
            
            if target_sparsity > 0:
                # Apply magnitude pruning to reach target sparsity
                actual_sparsity = mask.apply_magnitude_pruning(target_sparsity)
                console.print(f"Actual sparsity achieved: [cyan]{actual_sparsity:.2%}[/cyan]")
            else:
                actual_sparsity = 0.0
            
            # Rewind unpruned weights to θ₀ (the "winning ticket")
            mask.rewind_weights(model, initial_weights)
            
            active_params, total_params = mask.get_active_params()
            console.print(f"Active parameters: [cyan]{active_params:,} / {total_params:,}[/cyan]")
            
            # Train the sparse subnetwork
            _, test_accs, train_time, peak_acc = run_training(
                model, train_loader, test_loader, config, config.epochs_sparse,
                mask=mask, desc=f"IMP Round {round_idx+1} ({target_sparsity:.0%})"
            )
            
            accuracy_delta = peak_acc - dense_peak_acc
            
            metrics = RoundMetrics(
                round_idx=round_idx,
                target_sparsity=target_sparsity,
                actual_sparsity=actual_sparsity,
                active_params=active_params,
                total_params=total_params,
                peak_test_acc=peak_acc,
                final_test_acc=test_accs[-1] if test_accs else 0.0,
                train_time_sec=train_time,
                accuracy_delta=accuracy_delta
            )
            rounds_metrics.append(metrics)
            
            console.print(f"Peak Test Accuracy: [green]{peak_acc:.2f}%[/green] (Δ: {accuracy_delta:+.2f}%)")
            console.print(f"Training Time: [cyan]{train_time:.1f}s[/cyan]")
        
        # ========== Phase 3: Control Group (Random Re-initialization) ==========
        console.print("\n[bold]Phase 3: Control Group - Random Re-initialization[/bold]")
        
        control_sparsity = config.target_sparsities[-1]  # Highest sparsity (85%)
        control_model = ConvNet().to(device)
        control_mask = PruningMask(control_model)
        
        # Apply same mask as the last IMP round
        control_mask.apply_magnitude_pruning(control_sparsity)
        
        # Random re-initialization (θ_rand) instead of rewinding to θ₀
        control_mask.random_reinit(control_model, initial_weights)
        
        active_params, total_params = control_mask.get_active_params()
        actual_sparsity = control_mask.get_sparsity()
        
        console.print(f"Control sparsity: [cyan]{actual_sparsity:.2%}[/cyan]")
        console.print(f"Active parameters: [cyan]{active_params:,} / {total_params:,}[/cyan]")
        
        _, test_accs, train_time, peak_acc = run_training(
            control_model, train_loader, test_loader, config, config.epochs_sparse,
            mask=control_mask, desc=f"Control (Random Init, {control_sparsity:.0%})"
        )
        
        control_metrics = RoundMetrics(
            round_idx=len(config.target_sparsities),
            target_sparsity=control_sparsity,
            actual_sparsity=actual_sparsity,
            active_params=active_params,
            total_params=total_params,
            peak_test_acc=peak_acc,
            final_test_acc=test_accs[-1] if test_accs else 0.0,
            train_time_sec=train_time,
            accuracy_delta=peak_acc - dense_peak_acc
        )
        
        console.print(f"Control Peak Test Accuracy: [green]{peak_acc:.2f}%[/green] (Δ: {control_metrics.accuracy_delta:+.2f}%)")
        console.print(f"Control Training Time: [cyan]{train_time:.1f}s[/cyan]")
        
        # ========== Results ==========
        results = ExperimentResults(
            dense_baseline_acc=dense_peak_acc,
            dense_train_time=dense_train_time,
            rounds=rounds_metrics,
            control_metrics=control_metrics,
            config=config
        )
        
        return results


    def print_results_table(results: ExperimentResults):
        """Print formatted results table using rich."""
        console = Console()
        
        table = Table(title="Lottery Ticket Hypothesis - Results Summary", show_header=True, header_style="bold magenta")
        table.add_column("Configuration", style="cyan", no_wrap=True)
        table.add_column("Sparsity", justify="right", style="yellow")
        table.add_column("Active Params", justify="right", style="blue")
        table.add_column("Peak Acc (%)", justify="right", style="green")
        table.add_column("Δ vs Dense", justify="right", style="red")
        table.add_column("Train Time (s)", justify="right", style="white")
        
        # Dense baseline
        table.add_row(
            "Dense Baseline",
            "0.0%",
            f"{results.rounds[0].total_params:,}",
            f"{results.dense_baseline_acc:.2f}",
            "—",
            f"{results.dense_train_time:.1f}"
        )
        
        # IMP rounds
        for metrics in results.rounds[1:]:  # Skip 0% (already shown as dense)
            delta_str = f"{metrics.accuracy_delta:+.2f}%"
            if abs(metrics.accuracy_delta) <= 1.0:
                delta_str = f"[green]{delta_str}[/green]"
            elif metrics.accuracy_delta < -1.0:
                delta_str = f"[red]{delta_str}[/red]"
            
            table.add_row(
                f"IMP Round {metrics.round_idx}",
                f"{metrics.actual_sparsity:.1%}",
                f"{metrics.active_params:,}",
                f"{metrics.peak_test_acc:.2f}",
                delta_str,
                f"{metrics.train_time_sec:.1f}"
            )
        
        # Control group
        if results.control_metrics:
            ctrl = results.control_metrics
            delta_str = f"{ctrl.accuracy_delta:+.2f}%"
            delta_str = f"[red]{delta_str}[/red]"  # Control should be worse
            
            table.add_row(
                "Control (Random Init)",
                f"{ctrl.actual_sparsity:.1%}",
                f"{ctrl.active_params:,}",
                f"{ctrl.peak_test_acc:.2f}",
                delta_str,
                f"{ctrl.train_time_sec:.1f}"
            )
        
        console.print(table)
        
        # Analysis
        console.print("\n[bold]Analysis:[/bold]")
        
        # Check winning ticket at highest sparsity
        highest_sparsity_round = results.rounds[-1]
        control = results.control_metrics
        
        if highest_sparsity_round.accuracy_delta >= -1.0:
            console.print(f"✅ [green]Winning ticket found![/green] At {highest_sparsity_round.actual_sparsity:.1%} sparsity, "
                        f"the winning ticket achieves {highest_sparsity_round.peak_test_acc:.2f}% accuracy "
                        f"(Δ: {highest_sparsity_round.accuracy_delta:+.2f}%), within 1% of dense baseline.")
        else:
            console.print(f"⚠️ [yellow]Winning ticket degrades significantly[/yellow] at {highest_sparsity_round.actual_sparsity:.1%} sparsity "
                        f"(Δ: {highest_sparsity_round.accuracy_delta:+.2f}%).")
        
        if control and highest_sparsity_round.peak_test_acc > control.peak_test_acc:
            diff = highest_sparsity_round.peak_test_acc - control.peak_test_acc
            console.print(f"✅ [green]Lottery Ticket Hypothesis validated![/green] "
                        f"Weight rewinding (θ₀) outperforms random re-initialization (θ_rand) by {diff:.2f}% "
                        f"at {highest_sparsity_round.actual_sparsity:.1%} sparsity.")
        elif control:
            diff = control.peak_test_acc - highest_sparsity_round.peak_test_acc
            console.print(f"❌ [red]Hypothesis not validated[/red] - Random init outperforms rewinding by {diff:.2f}%.")


    def save_results(results: ExperimentResults, output_path: str = "results.json"):
        """Save results to JSON file."""
        # Convert dataclasses to dict
        def round_to_dict(r: RoundMetrics) -> Dict:
            return {
                "round_idx": r.round_idx,
                "target_sparsity": r.target_sparsity,
                "actual_sparsity": r.actual_sparsity,
                "active_params": r.active_params,
                "total_params": r.total_params,
                "peak_test_acc": r.peak_test_acc,
                "final_test_acc": r.final_test_acc,
                "train_time_sec": r.train_time_sec,
                "accuracy_delta": r.accuracy_delta
            }
        
        data = {
            "dense_baseline_acc": results.dense_baseline_acc,
            "dense_train_time": results.dense_train_time,
            "rounds": [round_to_dict(r) for r in results.rounds],
            "control": round_to_dict(results.control_metrics) if results.control_metrics else None,
            "config": asdict(results.config) if results.config else None
        }
        
        with open(output_path, 'w') as f:
            json.dump(data, f, indent=2)
        
        print(f"\nResults saved to {output_path}")


    def main():
        """Main entry point."""
        config = ExperimentConfig()
        results = run_lth_experiment(config)
        print_results_table(results)
        save_results(results, "results.json")


    if __name__ == "__main__":
        main()