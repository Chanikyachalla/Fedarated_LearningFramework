"""
═══════════════════════════════════════════════════════════════════════════
 Script B: Classical + SOTA Attacks Sweep
─────────────────────────────────────────────────────────────────────────
 Clean Baseline + Random Update + Sign Flipping + Sybil +
 Fang + LIE + DDA + MPAF + PoisonedFL  ×  5 Defenses

 Total: 1 baseline + 8 attacks × 5 defenses = 41 experiments
 Estimated runtime: ~34 hours on RTX A2000 12GB
═══════════════════════════════════════════════════════════════════════════
 IDENTICAL experimental setup to Script A:
  - CNN with BatchNorm + Dropout
  - SGD + momentum 0.9, weight_decay 1e-4
  - Cosine LR: 0.1 → 1e-4
  - AMP FP16 with per-client GradScaler
  - Batch 128, Dirichlet α=0.5, seed 42
  - 50 rounds, attack onset at round 10
  - Adaptive norm clipping calibrated at round 9
  - FoolsGold: history×history similarity with diagonal zeroed

 This guarantees all 10 attacks across both scripts can be merged into a
 single comparison table with consistent measurement.
═══════════════════════════════════════════════════════════════════════════
"""

import torch
import torch.nn as nn
import torch.optim as optim
import torch.backends.cudnn as cudnn
from torch.amp import autocast, GradScaler
from torchvision import datasets, transforms
from torch.utils.data import DataLoader, Subset
import numpy as np
import math
import copy
import time
import os


# ─────────────────────────────────────────────
# 1. GPU Setup
# ─────────────────────────────────────────────
def setup_gpu():
    if not torch.cuda.is_available():
        print("WARNING: CUDA not available, using CPU.")
        return torch.device("cpu")
    device = torch.device("cuda")
    torch.backends.cuda.matmul.allow_tf32 = True
    torch.backends.cudnn.allow_tf32       = True
    cudnn.benchmark                       = True
    os.environ["PYTORCH_CUDA_ALLOC_CONF"] = "expandable_segments:True"
    print(f"GPU: {torch.cuda.get_device_name(0)} | "
          f"VRAM: {torch.cuda.get_device_properties(0).total_memory/1e9:.1f} GB")
    return device

DEVICE = setup_gpu()
OUTPUT_DIR = os.environ.get("FL_OUTPUT_DIR", "./outputs")
os.makedirs(OUTPUT_DIR, exist_ok=True)


# ─────────────────────────────────────────────
# 2. Configuration — IDENTICAL to Script A
# ─────────────────────────────────────────────
class Config:
    SEED               = 42
    NUM_CLIENTS        = 20
    NUM_MALICIOUS      = 8

    # ── Classical attack hyperparameters ────────────────────────────────────
    RANDOM_NOISE_STD   = 0.5
    SIGN_FLIP_SCALE    = 1.0
    SYBIL_SCALE        = 3.0

    # ── SOTA attack hyperparameters ─────────────────────────────────────────
    FANG_LAMBDA        = 1.0
    LIE_Z              = 1.5
    SHEJWALKAR_GAMMA   = 1.5
    MPAF_LAMBDA        = 2.0
    POISONEDFL_LR      = 0.002

    # ── Defenses ────────────────────────────────────────────────────────────
    NORM_BOUND         = 3.0
    NORM_PERCENTILE    = 80
    TRIM_K             = 4

    # ── Training — IDENTICAL to Script A ────────────────────────────────────
    NUM_EPOCHS         = 4
    BATCH_SIZE         = 128
    LEARNING_RATE      = 0.1
    LR_MIN             = 0.01
    NUM_WORKERS        = 2
    PIN_MEMORY         = False
    PERSISTENT_WORKERS = True

    ROUNDS                = 50
    MALICIOUS_ONSET_ROUND = 10
    DIRICHLET_ALPHA       = 0.5
    NUM_CLASSES           = 10

    DEVICE = DEVICE


# ─────────────────────────────────────────────
# 3. Model — IDENTICAL to Script A
# ─────────────────────────────────────────────
class CIFAR_CNN(nn.Module):
    def __init__(self, num_classes=Config.NUM_CLASSES):
        super().__init__()
        self.features = nn.Sequential(
            nn.Conv2d(3, 32, 3, padding=1, bias=False), nn.BatchNorm2d(32), nn.ReLU(inplace=True),
            nn.Conv2d(32, 64, 3, padding=1, bias=False), nn.BatchNorm2d(64), nn.ReLU(inplace=True),
            nn.MaxPool2d(2, 2),
            nn.Conv2d(64, 128, 3, padding=1, bias=False), nn.BatchNorm2d(128), nn.ReLU(inplace=True),
            nn.MaxPool2d(2, 2),
        )
        self.classifier = nn.Sequential(
            nn.Linear(128 * 8 * 8, 512),
            nn.ReLU(inplace=True),
            nn.Dropout(0.3),
            nn.Linear(512, num_classes),
        )
    def forward(self, x):
        return self.classifier(self.features(x).view(x.size(0), -1))


def make_model():
    return CIFAR_CNN().to(Config.DEVICE)


# ─────────────────────────────────────────────
# 4. Client — Classical + SOTA attacks
# ─────────────────────────────────────────────
class AttackerClient:
    """
    Supports:
      Classical : random, signflip, sybil
      SOTA      : fang, lie, shejwalkar (DDA), mpaf, poisonedfl
    """
    def __init__(self, client_id, dataloader, attack_type, malicious_ids,
                 bad_base_params=None, persistent_dir=None):
        self.id             = client_id
        self.dataloader     = dataloader
        self.attack_type    = attack_type
        self.is_malicious   = client_id in malicious_ids
        self._sybil_update  = None
        self._scaler = GradScaler(Config.DEVICE.type) if Config.DEVICE.type == 'cuda' else None
        self.bad_base_params = bad_base_params
        self.persistent_dir  = persistent_dir

    def set_sybil_update(self, state_dict):
        self._sybil_update = state_dict

    @torch.no_grad()
    def _apply_poison(self, model, global_sd, current_round, honest_stats=None):
        for name, param in model.named_parameters():
            g = global_sd[name].to(Config.DEVICE)

            # ── CLASSICAL ────────────────────────────────────────────────
            if self.attack_type == 'random':
                param.data.add_(
                    torch.randn_like(param.data) * Config.RANDOM_NOISE_STD)

            elif self.attack_type == 'signflip':
                delta = param.data - g
                param.data.copy_(g - Config.SIGN_FLIP_SCALE * delta)

            # ── SOTA: stats-based (need honest stats) ────────────────────
            elif self.attack_type == 'fang':
                mean_h, std_h = honest_stats[name]
                direction = mean_h - g
                param.data.copy_(param.data
                                  - Config.FANG_LAMBDA
                                  * torch.sign(direction) * std_h)

            elif self.attack_type == 'lie':
                mean_h, std_h = honest_stats[name]
                param.data.copy_(mean_h - Config.LIE_Z * std_h)

            elif self.attack_type == 'shejwalkar':
                mean_h, std_h = honest_stats[name]
                direction = mean_h - g
                param.data.copy_(g
                                  - Config.SHEJWALKAR_GAMMA
                                  * direction.sign() * std_h)

            # ── SOTA: stateless ──────────────────────────────────────────
            elif self.attack_type == 'mpaf':
                b_param = self.bad_base_params[name].to(Config.DEVICE).float()
                direction = b_param - g
                param.data.copy_(g + Config.MPAF_LAMBDA * direction)

            elif self.attack_type == 'poisonedfl':
                d = self.persistent_dir[name].to(Config.DEVICE)
                scale = param.data.abs().mean() + 1e-6
                param.data.copy_(param.data - Config.POISONEDFL_LR * d * scale)

    def train(self, global_model_state, current_round, honest_stats=None):
        # Sybil: skip training, return shared poisoned state
        if (self.is_malicious
                and current_round >= Config.MALICIOUS_ONSET_ROUND
                and self.attack_type == 'sybil'
                and self._sybil_update is not None):
            return copy.deepcopy(self._sybil_update)

        model = make_model()
        model.load_state_dict(copy.deepcopy(global_model_state))
        model.train()

        cos_lr = (Config.LR_MIN
                  + 0.5 * (Config.LEARNING_RATE - Config.LR_MIN)
                  * (1 + math.cos(math.pi * current_round / Config.ROUNDS)))

        optimizer = optim.SGD(model.parameters(),
                              lr=cos_lr, momentum=0.9, weight_decay=1e-4)
        criterion = nn.CrossEntropyLoss()

        use_amp = Config.DEVICE.type == 'cuda'
        for _ in range(Config.NUM_EPOCHS):
            for data, target in self.dataloader:
                data   = data.to(Config.DEVICE, non_blocking=True)
                target = target.to(Config.DEVICE, non_blocking=True)
                optimizer.zero_grad(set_to_none=True)
                with autocast(Config.DEVICE.type, enabled=use_amp):
                    loss = criterion(model(data), target)
                if use_amp:
                    self._scaler.scale(loss).backward()
                    self._scaler.step(optimizer)
                    self._scaler.update()
                else:
                    loss.backward()
                    optimizer.step()

        if (self.is_malicious
                and current_round >= Config.MALICIOUS_ONSET_ROUND
                and self.attack_type not in ('none', 'sybil')):
            self._apply_poison(model, global_model_state, current_round, honest_stats)

        result = {k: v.cpu() for k, v in model.state_dict().items()}
        del model, optimizer, criterion
        torch.cuda.empty_cache()
        return result


def compute_sybil_update(global_model_state, coordinator_loader, current_round):
    """Sybil: coordinator-trained shared amplified update."""
    model = make_model()
    model.load_state_dict(copy.deepcopy(global_model_state))
    model.train()
    cos_lr = (Config.LR_MIN
              + 0.5 * (Config.LEARNING_RATE - Config.LR_MIN)
              * (1 + math.cos(math.pi * current_round / Config.ROUNDS)))
    optimizer = optim.SGD(model.parameters(), lr=cos_lr, momentum=0.9)
    criterion = nn.CrossEntropyLoss()
    use_amp = Config.DEVICE.type == 'cuda'
    scaler = GradScaler(Config.DEVICE.type) if use_amp else None
    for _ in range(Config.NUM_EPOCHS):
        for data, target in coordinator_loader:
            data   = data.to(Config.DEVICE, non_blocking=True)
            target = target.to(Config.DEVICE, non_blocking=True)
            optimizer.zero_grad(set_to_none=True)
            with autocast(Config.DEVICE.type, enabled=use_amp):
                loss = criterion(model(data), target)
            if use_amp:
                scaler.scale(loss).backward()
                scaler.step(optimizer)
                scaler.update()
            else:
                loss.backward()
                optimizer.step()
    with torch.no_grad():
        for name, param in model.named_parameters():
            g = global_model_state[name].to(Config.DEVICE)
            delta = param.data - g
            param.data.copy_(g + Config.SYBIL_SCALE * delta)
    result = {k: v.cpu() for k, v in model.state_dict().items()}
    del model, optimizer, criterion
    if scaler is not None: del scaler
    torch.cuda.empty_cache()
    return result


# ─────────────────────────────────────────────
# 5. Server — IDENTICAL to Script A
# ─────────────────────────────────────────────
class Server:
    def __init__(self, test_loader):
        self.global_model = make_model()
        self.test_loader  = test_loader
        self.client_history: dict = {}

    @staticmethod
    def _flatten(sd):
        return torch.cat([p.view(-1).float() for p in sd.values()])

    def _deltas(self, updates):
        g_flat = self._flatten(
            {k: v.cpu() for k, v in self.global_model.state_dict().items()})
        return [self._flatten(u) - g_flat for u in updates]

    def aggregate_fedavg(self, updates):
        gsd = self.global_model.state_dict()
        for key in gsd:
            gsd[key] = torch.stack(
                [u[key].float() for u in updates], 0).mean(0).to(Config.DEVICE)
        self.global_model.load_state_dict(gsd)

    def aggregate_norm_clipping(self, updates, norm_bound):
        global_sd = {k: v.cpu() for k, v in self.global_model.state_dict().items()}
        clipped = []
        for u in updates:
            delta = {k: u[k].float() - global_sd[k].float() for k in u}
            flat  = torch.cat([v.view(-1) for v in delta.values()])
            scale = min(1.0, norm_bound / (torch.norm(flat).item() + 1e-9))
            clipped.append({k: global_sd[k].float() + delta[k] * scale for k in u})
        gsd = self.global_model.state_dict()
        for key in gsd:
            gsd[key] = torch.stack(
                [c[key].float() for c in clipped], 0).mean(0).to(Config.DEVICE)
        self.global_model.load_state_dict(gsd)

    def aggregate_foolsgold(self, updates, client_ids):
        n = len(updates)
        flat_deltas = self._deltas(updates)
        for i, cid in enumerate(client_ids):
            if cid not in self.client_history:
                self.client_history[cid] = flat_deltas[i].clone()
            else:
                self.client_history[cid] = (
                    0.9 * self.client_history[cid] + 0.1 * flat_deltas[i])
        history = torch.stack([self.client_history[cid] for cid in client_ids])
        norm_h  = history / (history.norm(dim=1, keepdim=True) + 1e-9)
        sim_mat = norm_h @ norm_h.T
        sim_mat.fill_diagonal_(0.0)
        agg     = sim_mat.max(dim=1).values
        weights = torch.relu(1.0 - agg / (agg.max() + 1e-6))
        wsum    = weights.sum()
        weights = weights / wsum if wsum > 1e-6 else torch.ones(n) / n
        gsd = self.global_model.state_dict()
        w   = weights.to(Config.DEVICE)
        for key in gsd:
            gsd[key] = torch.stack(
                [updates[i][key].float().to(Config.DEVICE) * w[i]
                 for i in range(n)], 0).sum(0)
        self.global_model.load_state_dict(gsd)

    def aggregate_trimmed_mean(self, updates):
        k = Config.TRIM_K
        gsd = self.global_model.state_dict()
        for key in gsd:
            stacked = torch.stack([u[key].float() for u in updates], 0)
            sorted_, _ = stacked.sort(dim=0)
            trimmed = sorted_[k:-k]
            gsd[key] = trimmed.mean(0).to(Config.DEVICE)
        self.global_model.load_state_dict(gsd)

    def aggregate_median(self, updates):
        gsd = self.global_model.state_dict()
        for key in gsd:
            stacked = torch.stack([u[key].float() for u in updates], 0)
            gsd[key] = stacked.median(0).values.to(Config.DEVICE)
        self.global_model.load_state_dict(gsd)

    def evaluate(self):
        self.global_model.eval()
        correct = total = 0
        use_amp = Config.DEVICE.type == 'cuda'
        with torch.no_grad(), autocast(Config.DEVICE.type, enabled=use_amp):
            for data, target in self.test_loader:
                data   = data.to(Config.DEVICE, non_blocking=True)
                target = target.to(Config.DEVICE, non_blocking=True)
                output = self.global_model(data)
                if torch.isnan(output).any() or torch.isinf(output).any():
                    pred = torch.zeros(target.shape, dtype=torch.long, device=Config.DEVICE)
                else:
                    pred = output.argmax(dim=1)
                correct += pred.eq(target).sum().item()
                total   += target.size(0)
        return correct / total


# ─────────────────────────────────────────────
# 6. Data — IDENTICAL to Script A
# ─────────────────────────────────────────────
def dirichlet_split(dataset, num_clients, alpha=Config.DIRICHLET_ALPHA):
    labels  = np.array(dataset.targets)
    indices = [[] for _ in range(num_clients)]
    for c in range(Config.NUM_CLASSES):
        cidx = np.where(labels == c)[0]
        props = np.random.dirichlet(np.repeat(alpha, num_clients))
        splits = (props * len(cidx)).astype(int)
        splits[-1] = len(cidx) - splits[:-1].sum()
        start = 0
        for i, sz in enumerate(splits):
            indices[i].extend(cidx[start:start+sz].tolist())
            start += sz
    return indices


def prepare_data(num_clients):
    print("\n--- Preparing CIFAR-10 (non-IID Dirichlet) ---")
    mean, std = (0.4914, 0.4822, 0.4465), (0.2023, 0.1994, 0.2010)
    t_train = transforms.Compose([
        transforms.RandomCrop(32, padding=4),
        transforms.RandomHorizontalFlip(),
        #transforms.TrivialAugmentWide(),
        transforms.ToTensor(),
        transforms.Normalize(mean, std),
    ])
    t_test = transforms.Compose([
        transforms.ToTensor(),
        transforms.Normalize(mean, std),
    ])
    train_ds = datasets.CIFAR10('./data', train=True,  download=True, transform=t_train)
    test_ds  = datasets.CIFAR10('./data', train=False, download=True, transform=t_test)
    kw = dict(batch_size=Config.BATCH_SIZE, num_workers=Config.NUM_WORKERS,
              pin_memory=Config.PIN_MEMORY,
              persistent_workers=Config.PERSISTENT_WORKERS, prefetch_factor=2)
    test_loader = DataLoader(test_ds, shuffle=False, **kw)
    np.random.seed(Config.SEED)
    all_idx = dirichlet_split(train_ds, num_clients)
    client_loaders = [DataLoader(Subset(train_ds, idx), shuffle=True, **kw)
                      for idx in all_idx]
    return client_loaders, test_loader


# ─────────────────────────────────────────────
# 7. Adaptive Norm Bound
# ─────────────────────────────────────────────
def estimate_norm_bound(updates, global_sd, percentile=Config.NORM_PERCENTILE):
    norms = []
    for u in updates:
        flat = torch.cat([(u[k].float() - global_sd[k].float()).view(-1) for k in u])
        norms.append(torch.norm(flat).item())
    bound = float(np.percentile(norms, percentile))
    print(f"  [NormClip] Adaptive bound = {bound:.2f} (p{percentile} of {len(norms)} benign)")
    return bound


# ─────────────────────────────────────────────
# 8. SOTA helpers
# ─────────────────────────────────────────────
def get_bad_base_params():
    """MPAF: random untrained model parameters."""
    m = make_model()
    return {n: p.detach().cpu().clone() for n, p in m.named_parameters()}


def get_persistent_direction():
    """PoisonedFL: fixed normalized random direction per parameter."""
    torch.manual_seed(Config.SEED + 999)
    m = make_model()
    direction = {}
    for name, param in m.named_parameters():
        d = torch.randn_like(param.data)
        d = d / (d.norm() + 1e-9)
        direction[name] = d.cpu()
    return direction


def compute_honest_stats(honest_states, ref_param_names):
    """For Fang/LIE/DDA: per-param mean and std across honest clients."""
    stats = {}
    for name in ref_param_names:
        stacked = torch.stack([h[name].float().to(Config.DEVICE)
                               for h in honest_states])
        stats[name] = (stacked.mean(0), stacked.std(0) + 1e-9)
    return stats


# ─────────────────────────────────────────────
# 9. Simulation
# ─────────────────────────────────────────────
STATS_BASED = {'fang', 'lie', 'shejwalkar'}


def run_experiment(client_loaders, test_loader, attack_type, defense_type,
                   bad_base_params=None, persistent_dir=None):
    torch.manual_seed(Config.SEED)
    np.random.seed(Config.SEED)
    torch.cuda.empty_cache()

    malicious_ids = list(range(Config.NUM_MALICIOUS))
    benign_ids    = [i for i in range(Config.NUM_CLIENTS) if i not in malicious_ids]
    label = (f"Attack=[{attack_type.upper():<12}] | "
             f"Defense=[{defense_type.upper():<12}]")
    print(f"  {label} ... ", end="", flush=True)
    t0 = time.time()

    server  = Server(test_loader)
    clients = [
        AttackerClient(i, client_loaders[i], attack_type, malicious_ids,
                       bad_base_params=bad_base_params,
                       persistent_dir=persistent_dir)
        for i in range(Config.NUM_CLIENTS)
    ]
    adaptive_norm_bound = None
    ref_param_names = None  # set after first honest train

    accuracies = []
    for rnd in range(1, Config.ROUNDS + 1):
        global_state = {k: v.cpu()
                        for k, v in server.global_model.state_dict().items()}

        # Pre-compute sybil shared update once per round
        if attack_type == 'sybil' and rnd >= Config.MALICIOUS_ONSET_ROUND:
            shared = compute_sybil_update(
                global_state, client_loaders[malicious_ids[0]], rnd)
            for c in clients:
                if c.is_malicious:
                    c.set_sybil_update(shared)

        # Stats-based attacks need honest stats → two-pass training
        needs_honest_stats = (
            attack_type in STATS_BASED
            and rnd >= Config.MALICIOUS_ONSET_ROUND
        )

        if needs_honest_stats:
            # Pass 1: train honest clients
            honest_outputs = {cid: clients[cid].train(global_state, rnd)
                              for cid in benign_ids}
            if ref_param_names is None:
                m = make_model()
                ref_param_names = [n for n, _ in m.named_parameters()]
                del m
            honest_states = [honest_outputs[cid] for cid in benign_ids]
            honest_stats  = compute_honest_stats(honest_states, ref_param_names)

            # Pass 2: train malicious clients with honest stats
            updates = [None] * Config.NUM_CLIENTS
            for cid in benign_ids:
                updates[cid] = honest_outputs[cid]
            for cid in malicious_ids:
                updates[cid] = clients[cid].train(global_state, rnd,
                                                   honest_stats=honest_stats)
        else:
            updates = [c.train(global_state, rnd) for c in clients]

        if (defense_type == 'normclip'
                and adaptive_norm_bound is None
                and rnd == Config.MALICIOUS_ONSET_ROUND - 1):
            adaptive_norm_bound = estimate_norm_bound(updates, global_state)

        if   defense_type == 'fedavg':       server.aggregate_fedavg(updates)
        elif defense_type == 'normclip':
            bound = adaptive_norm_bound if adaptive_norm_bound is not None \
                    else Config.NORM_BOUND
            server.aggregate_norm_clipping(updates, bound)
        elif defense_type == 'foolsgold':    server.aggregate_foolsgold(updates, [c.id for c in clients])
        elif defense_type == 'trimmed_mean': server.aggregate_trimmed_mean(updates)
        elif defense_type == 'median':       server.aggregate_median(updates)

        accuracies.append(server.evaluate())

    elapsed = time.time() - t0
    print(f"Final Acc: {accuracies[-1]*100:.2f}%  ({elapsed:.0f}s)")
    return accuracies


# ─────────────────────────────────────────────
# 10. Main
# ─────────────────────────────────────────────
CLASSICAL = ['random', 'signflip', 'sybil']
SOTA      = ['fang', 'lie', 'shejwalkar', 'mpaf', 'poisonedfl']
ATTACKS   = CLASSICAL + SOTA
DEFENSES  = ['fedavg', 'normclip', 'foolsgold', 'trimmed_mean', 'median']

ATTACK_LABELS = {
    'random':     "Random Update",
    'signflip':   "Sign Flipping",
    'sybil':      "Sybil Attack",
    'fang':       "Fang [USENIX'20]",
    'lie':        "LIE [NeurIPS'19]",
    'shejwalkar': "DDA [NDSS'21]",
    'mpaf':       "MPAF [CVPR'22]",
    'poisonedfl': "PoisonedFL [CVPR'25]",
}
DEFENSE_LABELS = {
    'fedavg':       'FedAvg',
    'normclip':     'Norm Clip',
    'foolsgold':    'FoolsGold',
    'trimmed_mean': 'Trimmed Mean',
    'median':       'Median',
}


if __name__ == '__main__':
    print("=" * 70)
    print(" SCRIPT B: Classical + SOTA Attacks Sweep")
    print(" 3 Classical + 5 SOTA × 5 defenses = 40 experiments")
    print(f" Output: {OUTPUT_DIR}")
    print("=" * 70)

    c_loaders, t_loader = prepare_data(Config.NUM_CLIENTS)

    bad_base_params = get_bad_base_params()
    persistent_dir  = get_persistent_direction()

    # Clean baseline
    print(f"\n{'='*20} CLEAN BASELINE {'='*20}")
    baseline_acc = run_experiment(c_loaders, t_loader, 'none', 'fedavg')
    base = baseline_acc[-1] * 100

    # Run all attacks
    results = {atk: {} for atk in ATTACKS}
    for attack in ATTACKS:
        category = "CLASSICAL" if attack in CLASSICAL else "SOTA"
        print(f"\n{'='*20} {attack.upper()} ({category}) {'='*20}")
        for defense in DEFENSES:
            results[attack][defense] = run_experiment(
                c_loaders, t_loader, attack, defense,
                bad_base_params=bad_base_params,
                persistent_dir=persistent_dir)

    # Summary
    print(f"\n{'='*92}")
    print(f"  SCRIPT B RESULTS  (Clean Baseline: {base:.2f}%)")
    print(f"{'='*92}")
    hdr = f"  {'Attack':<24}"
    for d in DEFENSES:
        hdr += f" {DEFENSE_LABELS[d]:>14}"
    print(hdr)
    print(f"  {'-'*92}")
    print(f"  ── CLASSICAL ATTACKS ─────────────────────────────────────────────────────────")
    for atk in CLASSICAL:
        line = f"  {ATTACK_LABELS[atk]:<24}"
        for d in DEFENSES:
            line += f" {results[atk][d][-1]*100:>13.2f}%"
        print(line)
    print(f"  ── SOTA ATTACKS ──────────────────────────────────────────────────────────────")
    for atk in SOTA:
        line = f"  {ATTACK_LABELS[atk]:<24}"
        for d in DEFENSES:
            line += f" {results[atk][d][-1]*100:>13.2f}%"
        print(line)

    # Save to file
    fname = os.path.join(OUTPUT_DIR, 'script_b_results.txt')
    with open(fname, 'w') as f:
        f.write(f"SCRIPT B RESULTS  (Clean Baseline: {base:.2f}%)\n")
        f.write("=" * 92 + "\n")
        f.write(hdr + "\n")
        f.write("-" * 92 + "\n")
        f.write("-- CLASSICAL ATTACKS --\n")
        for atk in CLASSICAL:
            line = f"  {ATTACK_LABELS[atk]:<24}"
            for d in DEFENSES:
                line += f" {results[atk][d][-1]*100:>13.2f}%"
            f.write(line + "\n")
        f.write("-- SOTA ATTACKS --\n")
        for atk in SOTA:
            line = f"  {ATTACK_LABELS[atk]:<24}"
            for d in DEFENSES:
                line += f" {results[atk][d][-1]*100:>13.2f}%"
            f.write(line + "\n")
    print(f"\nResults saved to {fname}")
