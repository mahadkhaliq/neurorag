# ╔══════════════════════════════════════════════════════════════════════════╗
# ║   N-MNIST — RecurrentSNN  Baseline Surrogate Comparison               ║
# ║   3 Baseline Conditions (sigmoid | fast_sigmoid | gaussian)            ║
# ║   3 Seeds × 30 Epochs                                                  ║
# ║                                                                          ║
# ║   Adapted from mnist_experiment_2_dr_ali for Hellbender HPC            ║
# ║   - Disk cache redirected to /tmp (node-local, avoids NFS quota)       ║
# ║   - Output: ./output_nmnist_baseline/ (separate from CIFAR10-DVS runs) ║
# ║   - Headless matplotlib (Agg backend)                                   ║
# ╚══════════════════════════════════════════════════════════════════════════╝

import torch
import torch.nn as nn
import torch.optim as optim
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import tonic
import tonic.transforms as transforms
from torch.utils.data import DataLoader, random_split
from pathlib import Path
from dataclasses import dataclass
from typing import Dict, List
import time, json

OUTPUT_PATH = Path('./output_nmnist_baseline')
OUTPUT_PATH.mkdir(exist_ok=True)
(OUTPUT_PATH / 'results').mkdir(exist_ok=True)

DEVICE = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
print(f"Device: {DEVICE}")


class Config:
    DATA_DIR       = Path('./data/NMNIST')
    DISK_CACHE_DIR = Path('/tmp/nmnist_cache')   # node-local, avoids NFS quota
    OUTPUT_DIR     = OUTPUT_PATH
    RESULTS_DIR    = OUTPUT_DIR / 'results'

    # N-MNIST frame parameters
    N_TIME_BINS = 50           # time steps per sample
    SENSOR_SIZE = (34, 34, 2)  # (H, W, polarities)
    INPUT_SIZE  = 34 * 34 * 2  # flattened: 2312
    NUM_CLASSES = 10

    HIDDEN_SIZE = 256
    BETA        = 0.9
    DROPOUT     = 0.2

    NUM_EPOCHS   = 30
    BATCH_SIZE   = 64
    GRAD_CLIP    = 1.0
    NUM_WORKERS  = 4

    SEEDS = [0, 1, 2]

    LR_DEFAULT   = 5e-3
    WEIGHT_DECAY = 1e-5


print("[i] Config loaded")
print(f"    Input size : {Config.INPUT_SIZE}  (34x34x2 flattened)")
print(f"    Classes    : {Config.NUM_CLASSES}")
print(f"    Time bins  : {Config.N_TIME_BINS}")
print(f"    Epochs     : {Config.NUM_EPOCHS}  x {len(Config.SEEDS)} seeds x 3 conditions")
print(f"    Disk cache : {Config.DISK_CACHE_DIR}")


# =============================================================================
# N-MNIST Dataset
# =============================================================================

def collate_nmnist(batch):
    """Convert tonic numpy frames to float32 tensors and flatten spatial dims."""
    xs, ys = zip(*batch)
    x = torch.stack([
        torch.from_numpy(xi).float().reshape(xi.shape[0], -1)
        if not isinstance(xi, torch.Tensor)
        else xi.float()
        for xi in xs
    ])
    y = torch.tensor(ys, dtype=torch.long)
    return x, y


def get_nmnist_loaders():
    frame_transform = tonic.transforms.ToFrame(
        sensor_size = Config.SENSOR_SIZE,
        n_time_bins = Config.N_TIME_BINS,
    )

    train_ds_raw = tonic.datasets.NMNIST(
        save_to   = str(Config.DATA_DIR),
        train     = True,
        transform = frame_transform,
    )
    test_ds_raw = tonic.datasets.NMNIST(
        save_to   = str(Config.DATA_DIR),
        train     = False,
        transform = frame_transform,
    )

    # Cache to /tmp (node-local SSD, 161GB free — avoids NFS quota)
    cache_dir = Config.DISK_CACHE_DIR
    train_cached = tonic.DiskCachedDataset(
        train_ds_raw,
        cache_path = str(cache_dir / 'train'),
    )
    test_cached = tonic.DiskCachedDataset(
        test_ds_raw,
        cache_path = str(cache_dir / 'test'),
    )

    val_size   = int(0.10 * len(train_cached))
    train_size = len(train_cached) - val_size
    train_subset, val_subset = random_split(
        train_cached, [train_size, val_size],
        generator=torch.Generator().manual_seed(42)
    )

    kw = dict(batch_size=Config.BATCH_SIZE,
              num_workers=Config.NUM_WORKERS,
              pin_memory=torch.cuda.is_available(),
              collate_fn=collate_nmnist)
    train_loader = DataLoader(train_subset, shuffle=True,  **kw)
    val_loader   = DataLoader(val_subset,   shuffle=False, **kw)
    test_loader  = DataLoader(test_cached,  shuffle=False, **kw)

    print(f"    Train : {len(train_subset):,}  |  Val : {len(val_subset):,}  |  Test : {len(test_cached):,}")
    return train_loader, val_loader, test_loader


# =============================================================================
# Surrogate Gradient Functions  (3 baselines only)
# =============================================================================

class _SigmoidSG(torch.autograd.Function):
    @staticmethod
    def forward(ctx, x, alpha):
        ctx.save_for_backward(x); ctx.alpha = alpha
        return (x >= 0).float()
    @staticmethod
    def backward(ctx, grad):
        x, = ctx.saved_tensors
        s = torch.sigmoid(ctx.alpha * x)
        return grad * s * (1 - s) * ctx.alpha, None

def surrogate_sigmoid(alpha=2.0):
    return lambda x: _SigmoidSG.apply(x, alpha)


class _FastSigmoidSG(torch.autograd.Function):
    @staticmethod
    def forward(ctx, x, alpha):
        ctx.save_for_backward(x); ctx.alpha = alpha
        return (x >= 0).float()
    @staticmethod
    def backward(ctx, grad):
        x, = ctx.saved_tensors
        return grad / (1 + ctx.alpha * x.abs()) ** 2, None

def surrogate_fast_sigmoid(alpha=2.0):
    return lambda x: _FastSigmoidSG.apply(x, alpha)


class _GaussianSG(torch.autograd.Function):
    @staticmethod
    def forward(ctx, x, sigma):
        ctx.save_for_backward(x); ctx.sigma = sigma
        return (x >= 0).float()
    @staticmethod
    def backward(ctx, grad):
        x, = ctx.saved_tensors
        return grad * torch.exp(-x ** 2 / (2 * ctx.sigma ** 2)), None

def surrogate_gaussian(sigma=0.5):
    return lambda x: _GaussianSG.apply(x, sigma)


def build_surrogate(name: str):
    return {
        'sigmoid':      surrogate_sigmoid(alpha=2.0),
        'fast_sigmoid': surrogate_fast_sigmoid(alpha=2.0),
        'gaussian':     surrogate_gaussian(sigma=0.5),
    }[name]

print("[i] Surrogate gradient functions defined: sigmoid | fast_sigmoid | gaussian")


# =============================================================================
# Recurrent SNN Model
# =============================================================================

class RecurrentSNN(nn.Module):
    def __init__(self, input_size=Config.INPUT_SIZE, hidden_size=Config.HIDDEN_SIZE,
                 output_size=Config.NUM_CLASSES, beta=Config.BETA,
                 dropout=Config.DROPOUT, surrogate_fn=None):
        super().__init__()
        self.beta        = beta
        self.hidden_size = hidden_size
        self.surrogate   = surrogate_fn or surrogate_sigmoid()

        self.fc1     = nn.Linear(input_size, hidden_size)
        self.rec     = nn.Linear(hidden_size, hidden_size, bias=False)
        self.fc2     = nn.Linear(hidden_size, output_size)
        self.dropout = nn.Dropout(dropout)

        nn.init.xavier_uniform_(self.fc1.weight)
        nn.init.orthogonal_(self.rec.weight, gain=0.9)
        nn.init.xavier_uniform_(self.fc2.weight)
        nn.init.zeros_(self.fc1.bias)
        nn.init.zeros_(self.fc2.bias)

    def forward(self, x, return_spikes=True):
        # x: (T, B, input_size)
        T, B, _ = x.shape
        mem   = torch.zeros(B, self.hidden_size, device=x.device)
        spike = torch.zeros(B, self.hidden_size, device=x.device)
        out_spikes   = []
        total_spikes = 0

        for t in range(T):
            h     = self.fc1(x[t]) + self.rec(spike)
            mem   = self.beta * mem + h
            spike = self.surrogate(mem - 1.0)
            mem   = mem - spike.detach()
            total_spikes += spike.sum().item()
            spike = self.dropout(spike)
            out_spikes.append(self.fc2(spike))

        output = torch.stack(out_spikes).sum(dim=0)
        if return_spikes:
            return output, total_spikes / (B * T * self.hidden_size)
        return output


# =============================================================================
# Training Infrastructure
# =============================================================================

@dataclass
class TrainingMetrics:
    candidate_name:        str
    seed:                  int
    epochs_trained:        int
    best_val_accuracy:     float
    final_accuracy:        float
    final_loss:            float
    convergence_epoch:     int
    total_spikes:          float
    spike_efficiency:      float
    gradient_health:       Dict[str, float]
    grad_magnitude_cv:     float
    training_time_seconds: float
    nan_detected:          bool

    def to_dict(self):
        return self.__dict__.copy()


class Trainer:
    def __init__(self, model, device=DEVICE):
        self.model     = model
        self.device    = device
        self.criterion = nn.CrossEntropyLoss()

    def _grad_summary(self):
        norms = [p.grad.norm().item() for p in self.model.parameters()
                 if p.grad is not None and np.isfinite(p.grad.norm().item())]
        if not norms:
            return {'mean_gradient_norm': 0.0, 'std_gradient_norm': 0.0}
        return {'mean_gradient_norm': float(np.mean(norms)),
                'std_gradient_norm':  float(np.std(norms))}

    def train_epoch(self, loader, optimizer):
        self.model.train()
        total_loss, correct, total = 0.0, 0, 0
        for data, target in loader:
            data, target = data.to(self.device), target.to(self.device)
            data = data.transpose(0, 1)   # (B,T,F) -> (T,B,F)
            optimizer.zero_grad()
            output, _ = self.model(data, return_spikes=True)
            loss = self.criterion(output, target)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(self.model.parameters(), Config.GRAD_CLIP)
            optimizer.step()
            total_loss += loss.item() * data.size(1)
            correct    += output.argmax(1).eq(target).sum().item()
            total      += target.size(0)
        return total_loss / total, 100. * correct / total, self._grad_summary()

    @torch.no_grad()
    def evaluate(self, loader):
        self.model.eval()
        total_loss, correct, total, total_spikes = 0.0, 0, 0, 0.0
        for data, target in loader:
            data, target = data.to(self.device), target.to(self.device)
            data = data.transpose(0, 1)
            output, spikes = self.model(data, return_spikes=True)
            loss = self.criterion(output, target)
            total_loss   += loss.item() * data.size(1)
            correct      += output.argmax(1).eq(target).sum().item()
            total        += target.size(0)
            total_spikes += spikes * data.size(1)
        return total_loss / total, 100. * correct / total, total_spikes / len(loader.dataset)

    def train(self, train_loader, val_loader, test_loader, seed, condition, lr):
        torch.manual_seed(seed)
        if torch.cuda.is_available():
            torch.cuda.manual_seed_all(seed)

        optimizer = optim.AdamW(self.model.parameters(),
                                lr=lr, weight_decay=Config.WEIGHT_DECAY)
        scheduler = optim.lr_scheduler.CosineAnnealingLR(optimizer, Config.NUM_EPOCHS)

        print(f"\n{'='*70}")
        print(f"[TRAIN] {condition}  seed={seed}  lr={lr}")
        print(f"{'='*70}")

        best_val_acc = 0.0
        best_epoch   = 0
        nan_detected = False
        val_history  = []
        grad_h       = {'mean_gradient_norm': 0.0, 'std_gradient_norm': 0.0}
        start_time   = time.time()

        for epoch in range(Config.NUM_EPOCHS):
            t0 = time.time()
            train_loss, train_acc, grad_h = self.train_epoch(train_loader, optimizer)
            val_loss, val_acc, _          = self.evaluate(val_loader)
            val_history.append(val_acc)
            epoch_time = time.time() - t0

            if val_acc > best_val_acc:
                best_val_acc = val_acc
                best_epoch   = epoch

            bad_params = [n for n, p in self.model.named_parameters()
                          if torch.isnan(p).any() or torch.isinf(p).any()]
            if bad_params:
                nan_detected = True
                print(f"[!] NaN/Inf at epoch {epoch}: {bad_params}")
                break

            if epoch % 5 == 0 or epoch == Config.NUM_EPOCHS - 1:
                print(f"  Ep {epoch:2d}/{Config.NUM_EPOCHS} "
                      f"train={train_acc:.2f}% val={val_acc:.2f}% "
                      f"best={best_val_acc:.2f}% grad={grad_h['mean_gradient_norm']:.4f} "
                      f"t={epoch_time:.1f}s")

            scheduler.step()

        threshold         = 0.95 * best_val_acc
        convergence_epoch = next(
            (i for i, a in enumerate(val_history) if a >= threshold),
            len(val_history) - 1
        )

        test_loss, test_acc, test_spikes = self.evaluate(test_loader)
        total_time = time.time() - start_time

        metrics = TrainingMetrics(
            candidate_name        = condition,
            seed                  = seed,
            epochs_trained        = epoch + 1,
            best_val_accuracy     = best_val_acc,
            final_accuracy        = test_acc,
            final_loss            = test_loss,
            convergence_epoch     = convergence_epoch,
            total_spikes          = float(test_spikes),
            spike_efficiency      = test_acc / (float(test_spikes) + 1e-10),
            gradient_health       = grad_h,
            grad_magnitude_cv     = grad_h['std_gradient_norm'] /
                                    (grad_h['mean_gradient_norm'] + 1e-10),
            training_time_seconds = total_time,
            nan_detected          = nan_detected,
        )

        print(f"\n[OK] Best Val: {best_val_acc:.2f}% (ep {best_epoch}) | "
              f"Test: {test_acc:.2f}% | Conv ep: {convergence_epoch} | {total_time:.1f}s")
        return metrics


# =============================================================================
# Baseline Conditions (3 only)
# =============================================================================

CONDITION_SPECS = [
    dict(label='sigmoid',      surrogate='sigmoid',      lr=5e-3),
    dict(label='fast_sigmoid', surrogate='fast_sigmoid', lr=5e-3),
    dict(label='gaussian',     surrogate='gaussian',     lr=5e-3),
]


# =============================================================================
# Main
# =============================================================================

def main():
    print("\n[*] Setting up N-MNIST with disk cache (first run builds cache)...")
    train_loader, val_loader, test_loader = get_nmnist_loaders()

    x, y = next(iter(train_loader))
    print(f"    Batch shape : {x.shape}  (B={x.shape[0]}, T={x.shape[1]}, F={x.shape[2]})")
    print(f"    Label shape : {y.shape}  labels: {y[:5].tolist()}")

    print("\n" + "=" * 70)
    print("N-MNIST BASELINE — Surrogate Gradient Comparison")
    print("Conditions : sigmoid | fast_sigmoid | gaussian")
    print(f"Seeds      : {Config.SEEDS}")
    print(f"Epochs     : {Config.NUM_EPOCHS}")
    print("=" * 70)

    all_results = {}

    for spec in CONDITION_SPECS:
        label = spec['label']
        print(f"\n{'='*70}\n[>] CONDITION: {label}\n{'='*70}")
        seed_results = []

        for seed in Config.SEEDS:
            save_path = Config.RESULTS_DIR / f"{label}_seed{seed}.json"
            if save_path.exists():
                try:
                    with open(save_path) as f:
                        d = json.load(f)
                    from dataclasses import fields
                    metrics = TrainingMetrics(**{k: d[k] for k in d if k in {fi.name for fi in fields(TrainingMetrics)}})
                    print(f"    [skip] {save_path.name} already done")
                    seed_results.append(metrics)
                    continue
                except Exception:
                    pass
            model   = RecurrentSNN(surrogate_fn=build_surrogate(spec['surrogate'])).to(DEVICE)
            trainer = Trainer(model, DEVICE)
            metrics = trainer.train(
                train_loader, val_loader, test_loader,
                seed=seed, condition=label, lr=spec['lr'],
            )
            with open(save_path, 'w') as f:
                json.dump(metrics.to_dict(), f, indent=2)
            print(f"    [saved] {save_path}")
            del model, trainer
            if torch.cuda.is_available():
                torch.cuda.empty_cache()
            seed_results.append(metrics)

        val_accs  = [m.best_val_accuracy for m in seed_results]
        test_accs = [m.final_accuracy    for m in seed_results]
        conv      = [m.convergence_epoch for m in seed_results]
        eff       = [m.spike_efficiency  for m in seed_results]
        all_results[label] = {
            'val_mean': float(np.mean(val_accs)),  'val_std': float(np.std(val_accs)),
            'mean':     float(np.mean(test_accs)), 'std':     float(np.std(test_accs)),
            'convergence': conv,
            'eff_mean': float(np.mean(eff)),       'eff_std': float(np.std(eff)),
            'metrics':  seed_results,
        }
        agg = all_results[label]
        print(f"\n[>>] {label} | Val: {agg['val_mean']:.2f}%+/-{agg['val_std']:.2f}% | "
              f"Test: {agg['mean']:.2f}%+/-{agg['std']:.2f}% | "
              f"Conv: {np.mean(agg['convergence']):.1f} ep")

    # ── Results Plot ──────────────────────────────────────────────────────────
    fig, axes = plt.subplots(1, 3, figsize=(18, 5))
    names  = list(all_results.keys())
    x_pos  = np.arange(len(names))
    colors = ['#3498db', '#2ecc71', '#e74c3c']

    def _bar(ax, means, stds, ylabel, title):
        ax.bar(x_pos, means, yerr=stds, capsize=5, color=colors, alpha=0.85)
        ax.set_xticks(x_pos)
        ax.set_xticklabels(names, rotation=15, ha='right', fontsize=10)
        ax.set_ylabel(ylabel)
        ax.set_title(title)
        ax.axhline(y=90, color='r', linestyle='--', label='90% threshold')
        ax.legend(fontsize=8)
        ax.grid(axis='y', alpha=0.3)

    _bar(axes[0],
         [all_results[n]['val_mean'] for n in names],
         [all_results[n]['val_std']  for n in names],
         'Validation Accuracy (%)', 'Validation Accuracy')
    _bar(axes[1],
         [all_results[n]['mean'] for n in names],
         [all_results[n]['std']  for n in names],
         'Test Accuracy (%)', 'Test Accuracy')
    axes[2].bar(x_pos,
                [np.mean(all_results[n]['convergence']) for n in names],
                yerr=[np.std(all_results[n]['convergence']) for n in names],
                capsize=5, color=colors, alpha=0.85)
    axes[2].set_xticks(x_pos)
    axes[2].set_xticklabels(names, rotation=15, ha='right', fontsize=10)
    axes[2].set_ylabel('Epoch')
    axes[2].set_title('Convergence Speed')
    axes[2].grid(axis='y', alpha=0.3)

    plt.suptitle("N-MNIST Baseline — Surrogate Gradient Comparison",
                 fontsize=13, fontweight='bold')
    plt.tight_layout()
    out = Config.OUTPUT_DIR / 'nmnist_baseline_results.png'
    plt.savefig(out, dpi=150, bbox_inches='tight')
    plt.close()
    print(f"\n[saved] Plot: {out}")

    # ── Final Summary ─────────────────────────────────────────────────────────
    print("\n" + "=" * 70)
    print("FINAL SUMMARY  (mean +/- std across 3 seeds)  —  Dataset: N-MNIST")
    print(f"{'Condition':<22} {'Val Acc':>15} {'Test Acc':>15} {'Conv Ep':>9}  Status")
    print("-" * 70)
    for name, stats in all_results.items():
        val_str  = f"{stats['val_mean']:6.2f}%+/-{stats['val_std']:4.2f}%"
        test_str = f"{stats['mean']:6.2f}%+/-{stats['std']:4.2f}%"
        conv_str = f"{np.mean(stats['convergence']):5.1f}"
        nan_any  = any(m.nan_detected for m in stats['metrics'])
        status   = ("[NaN]" if nan_any else
                    "[PASS]" if stats['val_mean'] >= 90 else "[<90%]")
        print(f"{name:<22} {val_str:>15} {test_str:>15} {conv_str:>9}   {status}")

    print(f"\n[DONE] All results saved to: {Config.RESULTS_DIR}")


if __name__ == '__main__':
    main()
