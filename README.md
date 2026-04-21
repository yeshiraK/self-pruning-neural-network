#  Self-Pruning Neural Network on CIFAR-10

**Tredence AI Engineering Internship — Case Study**

---

##  Overview

This project implements a **self-pruning neural network** that learns to identify and remove redundant weights during training using **learnable sigmoid gates** and an **L1 sparsity penalty**.

The model is evaluated on the **CIFAR-10 dataset**, demonstrating that extremely high sparsity can be achieved with controlled impact on accuracy.

---

##  Problem Statement

Standard neural networks:

* Treat all parameters equally
* Lack mechanisms to eliminate redundant connections

This project introduces a **prunable architecture** where each weight is paired with a learnable gate that determines whether it should remain active or be suppressed.

---

##  Architecture

A 4-layer feedforward network built using custom `PrunableLinear` layers:

```
Input (32×32×3)
↓
Flatten → 3072
↓
PrunableLinear(3072 → 512) + ReLU
↓
PrunableLinear(512 → 256) + ReLU
↓
PrunableLinear(256 → 128) + ReLU
↓
PrunableLinear(128 → 10)
↓
Output (Logits)
```

### Layer Parameters

Each `PrunableLinear` layer contains:

| Parameter   | Shape     | Description                  |
| ----------- | --------- | ---------------------------- |
| weight      | (out, in) | Standard learnable weights   |
| gate_scores | (out, in) | Raw values controlling gates |
| bias        | (out,)    | Bias term                    |

---

##  Mathematical Formulation

### Standard Linear Layer

```
y = Wxᵀ + b
```

### Prunable Layer

1. **Gate Activation**

```
G = sigmoid(S)
```

2. **Gated Weights**

```
W̃ = W ⊙ G
```

3. **Forward Pass**

```
y = x(W ⊙ sigmoid(S))ᵀ + b
```

---

## ⚡ Loss Function

```
L_total = L_classification + λ · L_sparsity
```

* **Classification Loss**: Label-smoothed cross entropy
* **Sparsity Loss**: L1 norm of gate values

---

##  Why L1 Penalty Encourages Sparsity

The sparsity term is defined as:

```
L_sparsity = Σ |G_ij|
```

### Key Reasoning

* The gradient of **L1 penalty is constant** (≈ λ), regardless of the magnitude of the gate.
* Even very small gate values continue to receive a **non-zero gradient pushing them toward 0**.
* This results in many gates reaching **exact zero**, rather than just becoming small.

### Comparison with L2

| Penalty | Gradient Behavior      | Effect                                |
| ------- | ---------------------- | ------------------------------------- |
| L2      | Decreases as value → 0 | Weights shrink but rarely become zero |
| **L1**  | Constant               | Drives weights to exact zero          |

 Therefore, L1 produces **true sparsity**, making it ideal for pruning.

---

##  Results

| Lambda (λ) | Test Accuracy | Sparsity Level (%) |
| ---------- | ------------- | ------------------ |
| 0.0003     | **54.15%**    | 97.90%             |
| 0.001      | 48.77%        | 95.27%             |
| 0.002      | 46.66%        | 98.56%             |

### Observations

* All configurations achieve **>95% sparsity**
* λ = 0.0003 provides the **best balance** between accuracy and pruning
* Increasing λ increases sparsity but reduces accuracy

---

## 📉 Gate Distribution (Best Model)

![Gate Distribution](outputs/gate_dist_lambda_low.png)

### Interpretation

* A **large spike near 0** → majority of weights are pruned
* A **secondary cluster away from 0** → important weights retained
* This **bimodal distribution** confirms successful self-pruning

---

## 📈 Additional Performance Metrics

### Learning Curves

![Learning Curves](outputs/learning_curves.png)

Shows training accuracy and loss across epochs.
A sharp transition indicates the onset of pruning.

---

### Sparsity vs Accuracy Trade-off

![Sparsity vs Accuracy](outputs/sparsity_vs_accuracy.png)

Illustrates how increasing λ increases sparsity with moderate impact on accuracy.

---

### ROC Curves (λ = 0.001)

![ROC Curves](outputs/roc_curves_lambda_mid.png)

Evaluates class-wise separability performance.

---

### Confusion Matrix (λ = 0.001)

![Confusion Matrix](outputs/confusion_matrix_lambda_mid.png)

Highlights common misclassification patterns:

* cat ↔ dog
* deer ↔ horse
* automobile ↔ truck

---

### Gate Distributions (All Models)

![Low Lambda](outputs/gate_dist_lambda_low.png)
![Mid Lambda](outputs/gate_dist_lambda_mid.png)
![High Lambda](outputs/gate_dist_lambda_high.png)

---

## 📦 Effective Parameter Count

| Layer     | Total Weights | Active Weights | Sparsity  |
| --------- | ------------- | -------------- | --------- |
| fc1       | 1,572,864     | ~32,990        | 97.9%     |
| fc2       | 131,072       | ~2,751         | 97.9%     |
| fc3       | 32,768        | ~687           | 97.9%     |
| fc4       | 1,280         | ~27            | 97.9%     |
| **Total** | **1,737,984** | **~36,455**    | **97.9%** |

👉 Achieves **~47.7× compression**

---

## 🧠 Analysis and Conclusions

### Key Findings

* L1 + sigmoid gating produces **clear sparsity patterns**
* Gradual warm-up enables stable pruning
* High sparsity achieved without catastrophic accuracy loss
* The method is **model-agnostic**

---

## ⚖️ Trade-off Summary

* **λ = 0.0003** → Best balance (accuracy vs sparsity)
* **λ = 0.002** → Maximum pruning but lower accuracy

---



## 👩‍💻 Author

**Yeshwanthy**
