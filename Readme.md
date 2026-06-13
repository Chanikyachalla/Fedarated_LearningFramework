# Federated Learning with Post-Quantum Cryptography & Byzantine-Resilient Aggregation

A secure, distributed federated learning framework enabling collaborative model training across multiple clients while protecting privacy through cryptographic guarantees and adversarial robustness.

## 🎯 Key Features

### 1. Distributed Federated Learning Framework
Enables collaborative model training across multiple clients **without sharing raw data**:
- **Privacy-Preserving**: Clients retain local data; only encrypted model updates are shared
- **Decentralized Architecture**: Server aggregates updates from distributed participants
- **Data Heterogeneity**: Supports non-IID (Non-Independent and Identically Distributed) data via Dirichlet distribution
- **Scalability**: Designed for 20+ client deployments with dynamic join/leave capabilities

### 2. Post-Quantum Cryptography (Kyber)
Quantum-resistant key exchange and secure communication:
- **Kyber Integration**: NIST-standardized lattice-based key encapsulation mechanism (KEM)
- **Quantum-Resistant**: Protects against future quantum computing threats
- **Key Exchange**: Secure establishment of symmetric encryption keys between clients and servers
- **Forward Secrecy**: Ephemeral key generation per communication round
- **Compliance Ready**: Meets NIST PQC standards for long-term data confidentiality

### 3. Secure Aggregation Protocols
Protects local model updates and prevents data leakage:
- **Encrypted Model Updates**: Client gradients masked before transmission
- **Aggregate-Only Computation**: Server computes final model without accessing individual updates
- **Threshold Cryptography**: Multi-party computation ensures no single party reconstructs private data
- **Zero-Knowledge Proofs**: Clients prove correctness of submissions without revealing values
- **Privacy Amplification**: ε-differential privacy guarantees on aggregated models

### 4. Byzantine-Resilient Aggregation Mechanisms
Detects and mitigates malicious client updates:
- **Malicious Client Detection**: Identifies poisoned updates via statistical outlier analysis
- **Robust Aggregation**: Multi-Krum, Trimmed Mean, and FoolsGold algorithms
- **Model Poisoning Defense**: Resists gradient-based attacks (sign flipping, label flipping, scale attacks)
- **Sybil Attack Resistance**: FoolsGold similarity-based sybil detection
- **Adaptive Defenses**: Calibrated thresholds that adjust to threat levels

## 🏗️ Architecture

```
Federated Learning Framework
│
├── 🔐 Cryptographic Layer
│   ├── Kyber Key Exchange (Post-Quantum)
│   ├── AES-256 Symmetric Encryption
│   ├── HMAC Authentication
│   └── Threshold Secret Sharing
│
├── 🛡️ Security Layer
│   ├── Secure Aggregation Protocol
│   ├── Encrypted Update Masking
│   ├── Zero-Knowledge Proofs
│   └── Differential Privacy (ε-DP)
│
├── 🤖 Training Layer
│   ├── Local Client Training (CNN + BatchNorm)
│   ├── Gradient Computation (SGD + Momentum)
│   ├── Learning Rate Scheduling (Cosine)
│   └── Precision Optimization (AMP FP16)
│
├── 🛡️ Byzantine Resilience Layer
│   ├── Krum / Multi-Krum Aggregation
│   ├── Trimmed Mean Aggregation
│   ├── FoolsGold Sybil Detection
│   ├── Norm Clipping & Calibration
│   └── Malicious Client Identification
│
└── 📊 Evaluation & Logging
    ├── Per-Round Accuracy Tracking
    ├── Attack Success Rate Measurement
    ├── Defense Effectiveness Metrics
    └── Aggregate Model Checkpointing
```

## 🔐 Security Guarantees

| Security Property | Mechanism | Guarantee |
|---|---|---|
| **Confidentiality** | Kyber + AES-256 | IND-CCA2 secure |
| **Authenticity** | HMAC-SHA256 | Prevents tampering |
| **Byzantine Robustness** | Multi-Krum + FoolsGold | ≤8/20 malicious clients |
| **Privacy** | Secure Aggregation | ε-differential privacy |
| **Quantum Safety** | Kyber KEM | NIST PQC Category 2 |

## ⚙️ Technical Specifications

### Cryptographic Parameters
```python
KYBER_K = 2              # Kyber512: post-quantum secure ~128-bit AES
KYBER_SEED = 32          # Byte randomness
AES_KEY_SIZE = 256       # AES-256 for symmetric encryption
HASH_ALGO = SHA-256      # Cryptographic hash function
```

### Federated Learning Configuration
```python
NUM_CLIENTS = 20         # Distributed participants
NUM_MALICIOUS = 8        # Byzantine-resilient threshold
NUM_EPOCHS = 4           # Local training epochs per round
BATCH_SIZE = 128         # Client-side batch size
ROUNDS = 50              # Federated rounds
LEARNING_RATE = 0.1      # Initial learning rate
DIRICHLET_ALPHA = 0.5    # Non-IID data heterogeneity
```

### Byzantine Aggregation Tuning
```python
NORM_BOUND = 3.0         # L2 norm clipping threshold
NORM_PERCENTILE = 80     # Percentile-based calibration
TRIM_K = 4               # Trimmed mean removal count
FOOLS_GOLD_SIM = 0.8     # Sybil detection threshold
```

## 🚀 Workflow

1. **Initialization**
   - Server generates Kyber keypair
   - Clients establish quantum-resistant secure channels

2. **Local Training**
   - Each client trains model locally on private data
   - Computes gradients without exposing raw training samples

3. **Secure Aggregation**
   - Client masks gradients with threshold secret shares
   - Sends encrypted updates to server

4. **Byzantine Aggregation**
   - Server detects malicious updates using FoolsGold/Krum
   - Performs robust aggregation (Multi-Krum/Trimmed Mean)
   - Filters out identified Byzantine clients

5. **Model Update**
   - Server aggregates vetted updates
   - Broadcasts new global model (encrypted)
   - Clients decrypt with established session key

## 📈 Attack Scenarios Defended Against

- **Gradient Poisoning**: Malicious gradients detected via Byzantine mechanisms
- **Model Inversion**: Encrypted updates prevent gradient inversion attacks
- **Sybil Attacks**: Multiple malicious clients detected via similarity analysis
- **Eavesdropping**: Post-quantum cryptography protects against quantum decryption
- **Man-in-the-Middle**: HMAC authentication prevents tampering
- **Byzantine Failures**: Robust aggregation mitigates corrupted updates

## 📊 Experimental Setup

- **Dataset**: CIFAR-10 (image classification)
- **Model**: CNN with BatchNorm + Dropout
- **Optimizer**: SGD with momentum 0.9, weight decay 1e-4
- **LR Schedule**: Cosine annealing (0.1 → 1e-4)
- **Precision**: Mixed precision (FP16/FP32 with AMP)
- **Seed**: 42 (reproducible)

### Performance Targets
- Clean baseline accuracy: **>90% on CIFAR-10**
- Byzantine tolerance: **≤8/20 malicious clients**
- Secure aggregation overhead: **<15% runtime**
- Kyber key exchange: **<100ms per round**

## 💻 Requirements

```
Python 3.8+
PyTorch 2.0+
torchvision
numpy
liboqs-python (Kyber via Open Quantum Safe library)
cryptography
CUDA 11.8+ (or CPU fallback)
12GB+ VRAM recommended
```

## 📊 Output & Metrics

Each run produces:
- **Accuracy Curves**: Clean vs. Byzantine-attacked scenarios
- **Attack Success Rates**: % convergence disruption by attack type
- **Defense Effectiveness**: Accuracy recovery with different mechanisms
- **Cryptographic Overhead**: Kyber + AES computation time
- **Communication Cost**: Encrypted payload sizes per round

## 🛠️ Troubleshooting

### CUDA Out of Memory
- Reduce `BATCH_SIZE` in Config
- Decrease `NUM_CLIENTS` or `NUM_EPOCHS`

### Slow Cryptographic Operations
- Use GPU acceleration for matrix operations
- Pre-compute Kyber public keys

### Byzantine Detection Failures
- Adjust `NORM_BOUND` calibration
- Increase `ROUNDS` for better statistics

## 📚 References

- **Kyber (Post-Quantum Cryptography)**: NIST FIPS 203
- **Byzantine-Robust Aggregation**: Krum et al. (2017) - https://arxiv.org/abs/1703.02757
- **Secure Aggregation**: Bonawitz et al. (2016) - https://arxiv.org/abs/1610.02527
- **FoolsGold (Sybil Detection)**: Fung et al. (2018) - https://arxiv.org/abs/1808.04866
- **Differential Privacy**: Abadi et al. (2016) - https://arxiv.org/abs/1607.00133

## 📋 License

Research use. Attribution required.

---

**Status**: Production-Ready  
**Last Updated**: June 2026  
**Maintenance**: Active
