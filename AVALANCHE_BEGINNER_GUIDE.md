# Avalanche Beginner's Guide

A step-by-step guide to using Avalanche for Continual Learning, based on the official documentation and your project.

## Table of Contents
1. [Understanding the Core Concepts](#1-understanding-the-core-concepts)
2. [Installation](#2-installation)
3. [Step 1: Prepare Your Data](#step-1-prepare-your-data)
4. [Step 2: Create a Benchmark (Scenario)](#step-2-create-a-benchmark-scenario)
5. [Step 3: Define Your Model](#step-3-define-your-model)
6. [Step 4: Set Up Evaluation Metrics](#step-4-set-up-evaluation-metrics)
7. [Step 5: Choose a Training Strategy](#step-5-choose-a-training-strategy)
8. [Step 6: Train the Model](#step-6-train-the-model)
9. [Step 7: Evaluate Results](#step-7-evaluate-results)
10. [Common Patterns and Tips](#common-patterns-and-tips)

---

## 1. Understanding the Core Concepts

### What is Continual Learning?
Continual Learning (CL) is about training models on a **stream of data** where:
- New tasks/classes arrive over time
- The model must learn new information **without forgetting** old knowledge
- This is called **catastrophic forgetting** - the main problem CL solves

### Key Avalanche Concepts

1. **Benchmark/Scenario**: Defines how your data is split into incremental "experiences" (tasks)
2. **Experience**: A single task in the continual learning stream (e.g., learning classes 0-1, then 2-3, etc.)
3. **Strategy**: The training algorithm (e.g., EWC, iCaRL, Naive) that prevents forgetting
4. **Stream**: A sequence of experiences (train_stream, test_stream)
5. **Metrics**: Evaluation measures like accuracy, forgetting, backward transfer

---

## 2. Installation

```bash
# Using uv (recommended for this project)
uv add avalanche-lib torch torchvision

# Or with pip
pip install avalanche-lib torch torchvision
```

---

## Step 1: Prepare Your Data

Avalanche works with PyTorch datasets. Convert your data to `TensorDataset` or use Avalanche's dataset utilities.

### Example from your project:

```python
import torch
from torch.utils.data import TensorDataset
import numpy as np
from sklearn.preprocessing import StandardScaler

# Load your data
train = np.load('CICIDS2017/train.npy')  # Shape: [samples, features+1]
test = np.load('CICIDS2017/test.npy')

# Separate features and labels
train_x = train[:, :-1]  # Features
train_y = train[:, -1].astype(np.int64)  # Labels

test_x = test[:, :-1]
test_y = test[:, -1].astype(np.int64)

# Optional: Standardize features
scaler = StandardScaler().fit(train_x)
train_x = scaler.transform(train_x)
test_x = scaler.transform(test_x)

# Create PyTorch datasets
train_dataset = TensorDataset(
    torch.from_numpy(train_x).float(),
    torch.from_numpy(train_y)
)
test_dataset = TensorDataset(
    torch.from_numpy(test_x).float(),
    torch.from_numpy(test_y)
)
```

---

## Step 2: Create a Benchmark (Scenario)

A benchmark splits your data into incremental experiences. For **class-incremental learning**, use `nc_benchmark`:

```python
from avalanche.benchmarks import nc_benchmark

# Create a class-incremental benchmark
benchmark = nc_benchmark(
    train_dataset=train_dataset,
    test_dataset=test_dataset,
    n_experiences=4,  # Split into 4 tasks
    task_labels=False,  # Class-incremental (no task IDs)
    shuffle=True,
    seed=1234,
    fixed_class_order=[0, 1, 2, 3, 4, 5, 6, 7]  # Order of classes
)

# Access the streams
train_stream = benchmark.train_stream
test_stream = benchmark.test_stream

# Inspect the benchmark
print(f"Number of classes: {benchmark.n_classes}")
print(f"Number of experiences: {len(train_stream)}")

# Check what's in each experience
for i, experience in enumerate(train_stream):
    print(f"Experience {i}:")
    print(f"  Classes: {experience.classes_in_this_experience}")
    print(f"  Samples: {len(experience.dataset)}")
```

### Key Parameters:
- `n_experiences`: Number of tasks to split data into
- `task_labels`: 
  - `False` = Class-incremental (harder, no task ID given)
  - `True` = Task-incremental (easier, task ID provided)
- `fixed_class_order`: Controls which classes appear in which experience

---

## Step 3: Define Your Model

Define a standard PyTorch model. It should output logits for all classes:

```python
import torch.nn as nn

class SimpleClassifier(nn.Module):
    def __init__(self, input_dim, num_classes):
        super().__init__()
        self.fc1 = nn.Linear(input_dim, 128)
        self.fc2 = nn.Linear(128, 64)
        self.fc3 = nn.Linear(64, num_classes)
        self.relu = nn.ReLU()
        
    def forward(self, x):
        x = self.relu(self.fc1(x))
        x = self.relu(self.fc2(x))
        x = self.fc3(x)
        return x

# Create model
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
model = SimpleClassifier(
    input_dim=train_x.shape[1],
    num_classes=benchmark.n_classes
).to(device)
```

---

## Step 4: Set Up Evaluation Metrics

Avalanche provides comprehensive metrics. Set up an `EvaluationPlugin`:

```python
from avalanche.evaluation.metrics import (
    accuracy_metrics,
    loss_metrics,
    forgetting_metrics,
    bwt_metrics,
    class_accuracy_metrics,
    StreamConfusionMatrix
)
from avalanche.training.plugins import EvaluationPlugin
from avalanche.logging import InteractiveLogger, TextLogger

# Set up loggers
loggers = [
    InteractiveLogger(),  # Prints to console
    TextLogger(open('training_log.txt', 'w'))  # Saves to file
]

# Create evaluation plugin
eval_plugin = EvaluationPlugin(
    # Accuracy metrics
    accuracy_metrics(epoch=True, experience=True, stream=True),
    
    # Loss metrics
    loss_metrics(epoch=True, experience=True, stream=True),
    
    # Continual learning specific metrics
    forgetting_metrics(experience=True, stream=True),
    bwt_metrics(experience=True, stream=True),  # Backward Transfer
    
    # Per-class accuracy
    class_accuracy_metrics(experience=True),
    
    # Confusion matrix
    StreamConfusionMatrix(num_classes=benchmark.n_classes),
    
    # Loggers
    loggers=loggers
)
```

### Key Metrics:
- **Accuracy**: Standard classification accuracy
- **Forgetting**: How much performance drops on previous tasks
- **Backward Transfer (BWT)**: Improvement on previous tasks after learning new ones
- **Confusion Matrix**: Detailed per-class performance

---

## Step 5: Choose a Training Strategy

Avalanche provides many strategies. Here are the most common:

### Option A: Naive (Baseline - No Forgetting Protection)
```python
from avalanche.training import Naive

strategy = Naive(
    model=model,
    optimizer=torch.optim.Adam(model.parameters(), lr=0.001),
    criterion=nn.CrossEntropyLoss(),
    train_mb_size=32,
    train_epochs=5,
    eval_mb_size=128,
    device=device,
    evaluator=eval_plugin
)
```

### Option B: EWC (Elastic Weight Consolidation)
```python
from avalanche.training import EWC

strategy = EWC(
    model=model,
    optimizer=torch.optim.Adam(model.parameters(), lr=0.001),
    criterion=nn.CrossEntropyLoss(),
    ewc_lambda=500,  # Strength of EWC penalty (higher = less forgetting)
    mode="online",  # or "separate"
    train_mb_size=32,
    train_epochs=5,
    eval_mb_size=128,
    device=device,
    evaluator=eval_plugin
)
```

### Option C: iCaRL (Incremental Classifier and Representation Learning)
```python
from avalanche.training import ICaRL

strategy = ICaRL(
    model=model,
    optimizer=torch.optim.Adam(model.parameters(), lr=0.001),
    criterion=nn.CrossEntropyLoss(),
    memory_size=200,  # Number of exemplars to store
    train_mb_size=32,
    train_epochs=5,
    eval_mb_size=128,
    device=device,
    evaluator=eval_plugin
)
```

### Strategy Parameters:
- `train_mb_size`: Mini-batch size for training
- `train_epochs`: Number of epochs per experience
- `eval_mb_size`: Mini-batch size for evaluation
- `device`: CPU or GPU

---

## Step 6: Train the Model

Training happens experience by experience:

```python
print("Starting training...")

# Train on each experience in the stream
for i, experience in enumerate(benchmark.train_stream):
    print(f"\nExperience {i}")
    print(f"Classes: {experience.classes_in_this_experience}")
    print(f"Training samples: {len(experience.dataset)}")
    
    # Train on current experience
    strategy.train(experience)
    
    # Evaluate on all seen experiences so far
    strategy.eval(benchmark.test_stream[:i+1])
```

### What Happens During Training:
1. **Dataset Adaptation**: Strategy may modify the data (e.g., add replay samples)
2. **Model Adaptation**: Dynamic models update their structure
3. **Training Loop**: Standard forward/backward pass with CL-specific modifications
4. **Evaluation**: After each experience, evaluate on all test experiences seen so far

---

## Step 7: Evaluate Results

After training, check the metrics:

```python
# Final evaluation on all test experiences
results = strategy.eval(benchmark.test_stream)

# Access metrics
print("\n=== Final Results ===")
print(f"Final Accuracy: {results['Top1_Acc_Stream/eval_phase/test_stream']}")
print(f"Average Forgetting: {results['Forgetting/eval_phase/test_stream']}")
print(f"Backward Transfer: {results['BWT/eval_phase/test_stream']}")

# Per-experience accuracy
for i in range(len(benchmark.test_stream)):
    acc_key = f'Top1_Acc_Exp/eval_phase/test_stream/Task{i:03d}'
    if acc_key in results:
        print(f"Experience {i} Accuracy: {results[acc_key]}")
```

---

## Common Patterns and Tips

### 1. Adding a Validation Stream

```python
from avalanche.benchmarks.scenarios.validation_scenario import benchmark_with_validation_stream
from avalanche.benchmarks.scenarios.dataset_scenario import split_validation_class_balanced

# Split validation from training
balanced_split = lambda ds: split_validation_class_balanced(0.1, ds)  # 10% validation

benchmark = benchmark_with_validation_stream(
    benchmark,
    split_strategy=balanced_split
)

# Now you have: train_stream, valid_stream, test_stream
```

### 2. Using Learning Rate Scheduling

```python
from avalanche.training.plugins import LRSchedulerPlugin
from torch.optim.lr_scheduler import ReduceLROnPlateau

scheduler = ReduceLROnPlateau(optimizer, 'min', patience=3, factor=0.1)
lr_plugin = LRSchedulerPlugin(
    scheduler=scheduler,
    metric="val_loss",
    step_granularity="epoch"
)

strategy = EWC(
    # ... other parameters ...
    plugins=[lr_plugin]
)
```

### 3. Early Stopping

```python
from avalanche.training.plugins import EarlyStoppingPlugin

early_stop = EarlyStoppingPlugin(
    patience=10,
    val_stream_name='valid_stream'  # Monitor validation stream
)

strategy = EWC(
    # ... other parameters ...
    plugins=[early_stop]
)
```

### 4. Weights & Biases Logging

```python
from avalanche.logging import WandBLogger

wandb_logger = WandBLogger(
    project_name="my-cl-project",
    run_name="experiment-1",
    params={"ewc_lambda": 500}
)

eval_plugin = EvaluationPlugin(
    # ... metrics ...
    loggers=[InteractiveLogger(), wandb_logger]
)
```

### 5. Combining Multiple Strategies

```python
from avalanche.training.plugins import ReplayPlugin, EWCPlugin

# Combine replay + EWC
replay = ReplayPlugin(mem_size=1000)
ewc = EWCPlugin(ewc_lambda=0.001)

from avalanche.training.strategies import BaseStrategy

strategy = BaseStrategy(
    model=model,
    optimizer=optimizer,
    criterion=criterion,
    plugins=[replay, ewc],
    evaluator=eval_plugin
)
```

---

## Complete Minimal Example

```python
import torch
import torch.nn as nn
from torch.utils.data import TensorDataset
from avalanche.benchmarks import nc_benchmark
from avalanche.training import Naive
from avalanche.evaluation.metrics import accuracy_metrics, loss_metrics
from avalanche.training.plugins import EvaluationPlugin
from avalanche.logging import InteractiveLogger

# 1. Data (dummy example)
train_x = torch.randn(1000, 10)
train_y = torch.randint(0, 5, (1000,))
test_x = torch.randn(200, 10)
test_y = torch.randint(0, 5, (200,))
train_dataset = TensorDataset(train_x, train_y)
test_dataset = TensorDataset(test_x, test_y)

# 2. Benchmark
benchmark = nc_benchmark(
    train_dataset, test_dataset,
    n_experiences=3,
    task_labels=False,
    seed=42
)

# 3. Model
model = nn.Sequential(
    nn.Linear(10, 64),
    nn.ReLU(),
    nn.Linear(64, 5)
)

# 4. Strategy
strategy = Naive(
    model=model,
    optimizer=torch.optim.Adam(model.parameters(), lr=0.01),
    criterion=nn.CrossEntropyLoss(),
    evaluator=EvaluationPlugin(
        accuracy_metrics(stream=True),
        loss_metrics(stream=True),
        loggers=[InteractiveLogger()]
    )
)

# 5. Train
for experience in benchmark.train_stream:
    strategy.train(experience)
    strategy.eval(benchmark.test_stream)

# 6. Results
results = strategy.eval(benchmark.test_stream)
print(f"Final Accuracy: {results['Top1_Acc_Stream/eval_phase/test_stream']}")
```

---

## Next Steps

1. **Read the 5-minute guide**: https://avalanche.continualai.org/avalanche-v0.1.0/getting-started/learn-avalanche-in-5-minutes
2. **Explore examples**: Check the Avalanche examples repository
3. **Try different strategies**: Compare Naive, EWC, iCaRL, Replay
4. **Experiment with hyperparameters**: Tune `ewc_lambda`, `memory_size`, learning rates
5. **Read the full tutorial**: https://avalanche.continualai.org/avalanche-v0.1.0/from-zero-to-hero-tutorial

---

## References

- **Official Docs**: https://avalanche.continualai.org
- **5-Minute Guide**: https://avalanche.continualai.org/avalanche-v0.1.0/getting-started/learn-avalanche-in-5-minutes
- **Full Tutorial**: https://avalanche.continualai.org/avalanche-v0.1.0/from-zero-to-hero-tutorial
- **API Reference**: https://avalanche-api.continualai.org

---

## Troubleshooting

**Q: Model accuracy is very low**
- Check if classes are balanced across experiences
- Try different learning rates
- Increase training epochs

**Q: High forgetting**
- Increase `ewc_lambda` (for EWC)
- Increase `memory_size` (for replay-based methods)
- Try different strategies

**Q: Out of memory errors**
- Reduce `train_mb_size` and `eval_mb_size`
- Use smaller models
- Reduce `memory_size` for replay strategies
