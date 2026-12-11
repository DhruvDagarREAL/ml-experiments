# Lottery Ticket Hypothesis Experiment

This experiment demonstrates the **Lottery Ticket Hypothesis (LTH)** on CIFAR-10 using a lightweight CNN. The LTH states that dense neural networks contain sparse subnetworks ("winning tickets") that, when trained in isolation from their original initialization, can match the accuracy of the original dense network.

## Overview

The experiment implements **Iterative Magnitude Pruning (IMP)** with **weight rewinding** to discover winning tickets at various sparsity levels (0% → 85%), and includes a **control group** with random re-initialization to validate that the original initialization (θ₀) is crucial.

## Directory Structure

```
experiments/04_lottery_ticket_hypothesis/
├── lth_experiment.py    # Main executable script
├── README.md            # This file
├── requirements.txt     # Python dependencies
└── results.json         # Output (generated after run)
```

## Installation

```bash
cd experiments/04_lottery_ticket_hypothesis
python -m venv venv
source venv/bin/activate  # On Windows: venv\Scripts\activate
pip install -r requirements.txt
```

## Running the Experiment

```bash
python lth_experiment.py
```

The script will:
1. Download CIFAR-10 to `./data`
2. Train a dense baseline (20 epochs)
3. Run 5 rounds of IMP at sparsities: 0%, 30%, 50%, 70%, 85%
4. For each round: rewind unpruned weights to θ₀, train sparse subnetwork (8 epochs)
5. Run control: same 85% mask with random re-initialization (θ_rand)
6. Print formatted results table and save `results.json`

## Methodology

### Iterative Magnitude Pruning (IMP)

1. **Train dense network** to convergence, save initial weights θ₀
2. **Prune globally** by magnitude: remove lowest-magnitude weights across all Conv2d/Linear layers to reach target sparsity
3. **Rewind** remaining weights to their exact values in θ₀
4. **Retrain** sparse subnetwork from θ₀ with mask fixed
5. **Repeat** for increasing sparsity levels

### Weight Rewinding to θ₀

The key insight of LTH: the **exact initial values** of unpruned weights matter. We preserve θ₀ before any training and restore unpruned weights to these values before each sparse retraining run.

### Control Group (Random Re-initialization)

At the highest sparsity (85%), we apply the same mask but initialize unpruned weights randomly (θ_rand) instead of rewinding to θ₀. This validates that the *specific* initialization θ₀—not just the mask topology—enables the winning ticket.

## Model Architecture

Lightweight CNN optimized for fast CIFAR-10 training (~5-8 sec/epoch on T4 GPU):

```
ConvNet:
  Features (3 conv blocks):
    Block 1: Conv2d(3, 64) × 2 + MaxPool2d → 16×16
    Block 2: Conv2d(64, 128) × 2 + MaxPool2d → 8×8
    Block 3: Conv2d(128, 256) × 2 + MaxPool2d → 4×4
  
  Classifier:
    Linear(256×4×4, 512) + Dropout(0.5) + Linear(512, 10)
  
  Total params: ~1.2M
```

**Pruning scope**: Only `Conv2d` and `Linear` **weights** (not biases, not BatchNorm params).

## Configuration

Key parameters in `ExperimentConfig`:

| Parameter | Default | Description |
|-----------|---------|-------------|
| `epochs_dense` | 20 | Epochs for dense baseline training |
| `epochs_sparse` | 8 | Epochs for each sparse retraining |
| `target_sparsities` | [0.0, 0.3, 0.5, 0.7, 0.85] | Sparsity levels for IMP rounds |
| `learning_rate` | 0.1 | SGD learning rate |
| `batch_size` | 128 | Training batch size |
| `mixed_precision` | True | Use AMP on CUDA |
| `device` | "auto" | CUDA/MPS/CPU auto-detection |
| `seed` | 42 | Random seed for reproducibility |

## Expected Results

The experiment produces a summary table:

```
┏━━━━━━━━━━━━━━━━━━━━━━━━┳━━━━━━━━━┳━━━━━━━━━━━━┳━━━━━━━━━━━━┳━━━━━━━━━━━━┳━━━━━━━━━━━━━━━┓
┃ Configuration          ┃ Sparsity ┃ Active Params ┃ Peak Acc (%) ┃ Δ vs Dense ┃ Train Time (s) ┃
┡━━━━━━━━━━━━━━━━━━━━━━━━╇━━━━━━━━━╇━━━━━━━━━━━━╇━━━━━━━━━━━━╇━━━━━━━━━━━━╇━━━━━━━━━━━━━━━┩
│ Dense Baseline         │ 0.0%     │ 1,234,567     │ 91.23        │ —          │ 120.5         │
│ IMP Round 1            │ 30.0%    │ 864,197       │ 91.15        │ -0.08%     │ 45.2          │
│ IMP Round 2            │ 50.0%    │ 617,284       │ 90.87        │ -0.36%     │ 42.1          │
│ IMP Round 3            │ 70.0%    │ 370,370       │ 90.12        │ -1.11%     │ 39.8          │
│ IMP Round 4            │ 85.0%    │ 185,185       │ 88.95        │ -2.28%     │ 38.5          │
│ Control (Random Init)  │ 85.0%    │ 185,185       │ 84.32        │ -6.91%     │ 38.7          │
└────────────────────────┴──────────┴───────────────┴──────────────┴────────────┴───────────────┘
```

### Key Findings to Verify

1. **Winning Ticket Exists**: At moderate sparsity (30-50%), accuracy stays within ~1% of dense baseline
2. **Rewinding Matters**: Weight rewinding (θ₀) significantly outperforms random re-initialization (θ_rand) at high sparsity
3. **Sparsity-Accuracy Tradeoff**: Accuracy degrades gracefully until a critical sparsity threshold

## Output Files

- **`results.json`**: Complete raw metrics for all rounds and control group
  ```json
  {
    "dense_baseline_acc": 91.23,
    "dense_train_time": 120.5,
    "rounds": [
      {"round_idx": 0, "target_sparsity": 0.0, "actual_sparsity": 0.0, ...},
      ...
    ],
    "control": {...},
    "config": {...}
  }
  ```

## Hardware Requirements

- **GPU**: NVIDIA GPU with CUDA (recommended for mixed precision)
- **CPU**: Works on CPU but ~10-20x slower
- **Apple Silicon**: MPS support enabled automatically
- **RAM**: ~2-4 GB for model + data

## References

- Frankle, J., & Carbin, M. (2019). *The Lottery Ticket Hypothesis: Finding Sparse, Trainable Neural Networks*. ICLR 2019.
- Frankle, J. et al. (2020). *Linear Mode Connectivity and the Lottery Ticket Hypothesis*. ICML 2020.
- Renda, A. et al. (2020). *Comparing Rewinding and Fine-tuning in Neural Network Pruning*. ICLR 2020.

## License

MIT License - Feel free to use and modify for research purposes.