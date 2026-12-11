# ML Experiments - Built by a 14-Year-Old! 🚀

## Hey there! I'm Dhruv, a 14-year-old AI/ML enthusiast. I built this collection of experiments to learn and explore different machine learning concepts. Hope you find it useful! 👋

---

## 🎯 Why I Built This

I created these experiments for three main reasons:

1. **To learn by doing** - Nothing beats actually running code and seeing results. Each experiment lets me experiment with different ML techniques and see the theory in action.

2. **To understand real-world trade-offs** - From memory optimization to model compression, these experiments show the practical challenges and solutions in modern ML development.

3. **To have a personal reference** - This repo serves as my growing library of ML experiments I can come back to anytime. Each one has taught me something new!

---

## 📊 Experiment Collection

Here's what's inside:

### 📁 01_memory_optimization
**Memory Optimization Benchmark Suite** - Demonstrates memory efficiency gains of combining Automatic Mixed Precision (AMP) and Gradient Checkpointing in PyTorch. Achieves 4x increase in batch size while maintaining similar GPU memory footprint.

*Key concepts: PyTorch AMP, Gradient Checkpointing, Memory optimization*

### 📁 02_distillation_quantization
**Knowledge Distillation + 4-bit Quantization** - Shows that a distilled student model can retain 95%+ of a teacher's accuracy while significantly reducing model size through 4-bit quantization.

*Key concepts: Knowledge Distillation, INT4 Quantization, Model compression*

### 📁 04_lottery_ticket_hypothesis
**Lottery Ticket Hypothesis Experiment** - Implements Iterative Magnitude Pruning (IMP) with weight rewinding to discover sparse "winning tickets" that can match the accuracy of the original dense network.

*Key concepts: Lottery Ticket Hypothesis, Iterative Magnitude Pruning, Weight rewinding*

### 📁 05_test_time_augmentation
**Test-Time Augmentation Benchmark** - Demonstrates the accuracy-vs-latency trade-off of Test-Time Augmentation on CIFAR-10. 8-view TTA provides +1.22% accuracy boost at 7.9x latency cost.

*Key concepts: Test-Time Augmentation, Model ensembling, Accuracy-latency trade-off*

---

## 🛠️ Tech Stack

- **Python** - Main programming language
- **PyTorch** - Deep learning framework
- **torchvision** - Model and dataset utilities
- **numpy** - Numerical computations
- **rich** - Beautiful console output

---

## 🚀 Getting Started

Each experiment has its own README with detailed instructions. Generally:

```bash
# Clone the repo
git clone https://github.com/DhruvDagarREAL/ml-experiments.git

# Navigate to an experiment
cd experiments/01_memory_optimization

# Install dependencies
pip install -r requirements.txt

# Run the experiment
python benchmark.py
```

---

## 📜 License

MIT License - Feel free to use and modify for your own learning! ✨

---

*Built with ❤️ by a 14-year-old ML enthusiast. Keep learning and experimenting!*