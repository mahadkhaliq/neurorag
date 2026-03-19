import matplotlib
matplotlib.use('Agg')

import torch
import torch.nn as nn
import torch.optim as optim
import numpy as np
import matplotlib.pyplot as plt
import tonic
import tonic.transforms as transforms
from torch.utils.data import DataLoader, random_split, Dataset
from pathlib import Path
from dataclasses import dataclass
from typing import Dict, List
import time, json


class Config:
    DATA_DIR    = Path('./data/NMNIST')
    OUTPUT_DIR  = Path('./output_nmnist_experiment1')
    RESULTS_DIR = OUTPUT_DIR / 'results'

    # N-MNIST frame parameters
    N_TIME_BINS = 50          # time steps per sample
    SENSOR_SIZE = (34, 34, 2) # (H, W, polarities)
    INPUT_SIZE  = 34 * 34 * 2 # flattened: 2312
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
    LR_LLM2      = 1e-3
    WEIGHT_DECAY = 1e-5
    LLM2_SURROGATE_SCALE = 0.081

    BASELINES = {
        'sigmoid':      {'alpha': 2.0},
        'fast_sigmoid': {'alpha': 2.0},
        'gaussian':     {'sigma': 0.5},
    }


# ── N-MNIST Dataset ───────────────────────────────────────────────────────────

def collate_nmnist(batch):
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

    # Cache to /tmp (node-local, no NFS quota impact)
    cache_dir = Path('/tmp/nmnist_cache')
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

    kw = dict(batch_size=Config.BATCH_SIZE, num_workers=Config.NUM_WORKERS,
              pin_memory=torch.cuda.is_available(),
              collate_fn=collate_nmnist)
    train_loader = DataLoader(train_subset, shuffle=True,  **kw)
    val_loader   = DataLoader(val_subset,   shuffle=False, **kw)
    test_loader  = DataLoader(test_cached,  shuffle=False, **kw)

    print(f"Train : {len(train_subset):,}  |  Val : {len(val_subset):,}  |  Test : {len(test_cached):,}")
    return train_loader, val_loader, test_loader


# ── Surrogate Gradient Functions ──────────────────────────────────────────────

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


class _TanhSG(torch.autograd.Function):
    @staticmethod
    def forward(ctx, x, alpha):
        ctx.save_for_backward(x); ctx.alpha = alpha
        return (x >= 0).float()
    @staticmethod
    def backward(ctx, grad):
        x, = ctx.saved_tensors
        a = ctx.alpha
        return grad * (1.0 / a) * (1 - torch.tanh(x / a) ** 2) / 4.0, None

def llm1_tanh(alpha=2.0):
    return lambda x: _TanhSG.apply(x, alpha)


class _BumpArctanSG(torch.autograd.Function):
    @staticmethod
    def forward(ctx, x, alpha, beta, scale):
        ctx.save_for_backward(x)
        ctx.alpha = alpha; ctx.beta = beta; ctx.scale = scale
        return (x >= 0).float()
    @staticmethod
    def backward(ctx, grad):
        x, = ctx.saved_tensors
        a, b, s = ctx.alpha, ctx.beta, ctx.scale
        bx2           = (b * x).pow(2)
        gaussian_term = torch.exp(-bx2.clamp(max=20.0))
        lorentz_term  = a / (1.0 + bx2 + 1e-8)
        sg = (gaussian_term + lorentz_term) * b * s
        sg = sg.clamp(-2.0, 2.0)
        return grad * sg, None, None, None

def llm2_bump_arctan(alpha=1.2, beta=0.7, scale=Config.LLM2_SURROGATE_SCALE):
    return lambda x: _BumpArctanSG.apply(x, alpha, beta, scale)


def build_surrogate(name: str):
    return {
        'sigmoid':          surrogate_sigmoid(Config.BASELINES['sigmoid']['alpha']),
        'fast_sigmoid':     surrogate_fast_sigmoid(Config.BASELINES['fast_sigmoid']['alpha']),
        'gaussian':         surrogate_gaussian(Config.BASELINES['gaussian']['sigma']),
        'llm1_tanh':        llm1_tanh(alpha=2.0),
        'llm2_bump_arctan': llm2_bump_arctan(alpha=1.2, beta=0.7,
                                              scale=Config.LLM2_SURROGATE_SCALE),
    }[name]


# ── Recurrent SNN Model ───────────────────────────────────────────────────────

class RecurrentSNN(nn.Module):
    def __init__(self, input_size=Config.INPUT_SIZE, hidden_size=Config.HIDDEN_SIZE,
                 output_size=Config.NUM_CLASSES, beta=Config.BETA,
                 dropout=Config.DROPOUT, surrogate_fn=None, conservative_init=False):
        super().__init__()
        self.beta        = beta
        self.hidden_size = hidden_size
        self.surrogate   = surrogate_fn or llm1_tanh()

        self.fc1     = nn.Linear(input_size, hidden_size)
        self.rec     = nn.Linear(hidden_size, hidden_size, bias=False)
        self.fc2     = nn.Linear(hidden_size, output_size)
        self.dropout = nn.Dropout(dropout)

        if conservative_init:
            nn.init.xavier_uniform_(self.fc1.weight, gain=0.5)
            nn.init.orthogonal_(self.rec.weight,     gain=0.5)
        else:
            nn.init.xavier_uniform_(self.fc1.weight)
            nn.init.orthogonal_(self.rec.weight, gain=0.9)

        nn.init.xavier_uniform_(self.fc2.weight)
        nn.init.zeros_(self.fc1.bias)
        nn.init.zeros_(self.fc2.bias)

    def forward(self, x, return_spikes=True):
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


# ── Training Infrastructure ───────────────────────────────────────────────────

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
    def __init__(self, model, device):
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
            data = data.transpose(0, 1)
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

    def train(self, train_loader, val_loader, test_loader,
              seed, condition, lr, log_every_epoch=False):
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
                print(f"[WARN] NaN/Inf at epoch {epoch}: {bad_params}")
                break

            if log_every_epoch or epoch % 5 == 0 or epoch == Config.NUM_EPOCHS - 1:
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


# ── Condition Specs ───────────────────────────────────────────────────────────

CONDITION_SPECS = [
    dict(label='sigmoid',          surrogate='sigmoid',          dropout=Config.DROPOUT,
         lr=Config.LR_DEFAULT, conservative_init=False, log_every_epoch=False),
    dict(label='fast_sigmoid',     surrogate='fast_sigmoid',     dropout=Config.DROPOUT,
         lr=Config.LR_DEFAULT, conservative_init=False, log_every_epoch=False),
    dict(label='gaussian',         surrogate='gaussian',         dropout=Config.DROPOUT,
         lr=Config.LR_DEFAULT, conservative_init=False, log_every_epoch=False),
    dict(label='LLM1_Tanh',        surrogate='llm1_tanh',        dropout=Config.DROPOUT,
         lr=Config.LR_DEFAULT, conservative_init=False, log_every_epoch=False),
    dict(label='LLM2_BumpArctan',  surrogate='llm2_bump_arctan', dropout=Config.DROPOUT,
         lr=Config.LR_LLM2,   conservative_init=True,  log_every_epoch=True),
    dict(label='Ablation_drop0.3', surrogate='llm1_tanh',        dropout=0.3,
         lr=Config.LR_DEFAULT, conservative_init=False, log_every_epoch=False),
]


# ── Experiment Runner ─────────────────────────────────────────────────────────

class ExperimentRunner:
    def __init__(self, train_loader, val_loader, test_loader):
        self.train_loader = train_loader
        self.val_loader   = val_loader
        self.test_loader  = test_loader

    @staticmethod
    def _aggregate(seed_results: List[TrainingMetrics]) -> dict:
        val_accs  = [m.best_val_accuracy for m in seed_results]
        test_accs = [m.final_accuracy    for m in seed_results]
        conv      = [m.convergence_epoch for m in seed_results]
        eff       = [m.spike_efficiency  for m in seed_results]
        times     = [m.training_time_seconds for m in seed_results]
        return {
            'val_mean':  float(np.mean(val_accs)),  'val_std': float(np.std(val_accs)),
            'mean':      float(np.mean(test_accs)), 'std':     float(np.std(test_accs)),
            'convergence': conv,
            'eff_mean':  float(np.mean(eff)),        'eff_std': float(np.std(eff)),
            'times':     times,
            'metrics':   seed_results,
        }

    def _build_model(self, spec, device) -> RecurrentSNN:
        return RecurrentSNN(
            surrogate_fn      = build_surrogate(spec['surrogate']),
            dropout           = spec['dropout'],
            conservative_init = spec['conservative_init'],
        ).to(device)

    def _run_one(self, spec, seed, device) -> TrainingMetrics:
        label = spec['label']
        save_path = Config.RESULTS_DIR / f"{label.lower().replace(' ', '_')}_seed{seed}.json"
        if save_path.exists():
            try:
                import dataclasses
                with open(save_path) as f:
                    d = json.load(f)
                metrics = TrainingMetrics(**{k: d[k] for k in d if k in {fi.name for fi in dataclasses.fields(TrainingMetrics)}})
                print(f"    [skip] {save_path.name} already done")
                return metrics
            except Exception:
                pass
        print(f"\n{'#'*70}")
        print(f"# {label}  seed={seed}  dropout={spec['dropout']}  lr={spec['lr']}")
        print(f"{'#'*70}")
        model   = self._build_model(spec, device)
        trainer = Trainer(model, device)
        metrics = trainer.train(
            self.train_loader, self.val_loader, self.test_loader,
            seed=seed, condition=label, lr=spec['lr'],
            log_every_epoch=spec['log_every_epoch'],
        )
        save_path = Config.RESULTS_DIR / f"{label.lower().replace(' ', '_')}_seed{seed}.json"
        with open(save_path, 'w') as f:
            json.dump(metrics.to_dict(), f, indent=2)
        print(f"    [saved] {save_path}")
        del model, trainer
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
        return metrics

    def run_all(self, device) -> dict:
        all_results = {}
        for spec in CONDITION_SPECS:
            label = spec['label']
            print(f"\n{'='*70}\n[COND] {label}\n{'='*70}")
            seed_results = [self._run_one(spec, s, device) for s in Config.SEEDS]
            agg = self._aggregate(seed_results)
            all_results[label] = agg
            print(f"\n[AGG] {label} | Val: {agg['val_mean']:.2f}%+-{agg['val_std']:.2f}% | "
                  f"Test: {agg['mean']:.2f}%+-{agg['std']:.2f}% | "
                  f"Conv: {np.mean(agg['convergence']):.1f} ep")
        return all_results


def plot_results(results_dict: dict):
    fig, axes = plt.subplots(1, 4, figsize=(24, 5))
    names  = list(results_dict.keys())
    x      = np.arange(len(names))
    colors = ['#3498db', '#2ecc71', '#e74c3c', '#f39c12', '#9b59b6', '#1abc9c']

    def _bar(ax, means, stds, ylabel, title, threshold=None):
        ax.bar(x, means, yerr=stds, capsize=5, color=colors[:len(names)], alpha=0.85)
        ax.set_xticks(x)
        ax.set_xticklabels(names, rotation=20, ha='right', fontsize=9)
        ax.set_ylabel(ylabel)
        ax.set_title(title)
        if threshold is not None:
            ax.axhline(y=threshold, color='r', linestyle='--',
                       label=f'{threshold}% threshold')
            ax.legend(fontsize=8)
        ax.grid(axis='y', alpha=0.3)

    _bar(axes[0],
         [results_dict[n]['val_mean'] for n in names],
         [results_dict[n]['val_std']  for n in names],
         'Validation Accuracy (%)',
         'Validation Accuracy\n(PRIMARY)', threshold=90)

    _bar(axes[1],
         [results_dict[n]['mean'] for n in names],
         [results_dict[n]['std']  for n in names],
         'Test Accuracy (%)',
         'Test Accuracy\n(held-out)', threshold=90)

    _bar(axes[2],
         [np.mean(results_dict[n]['convergence']) for n in names],
         [np.std(results_dict[n]['convergence'])  for n in names],
         'Epoch',
         'Convergence Speed\n(epochs to 95% of best val acc)')

    _bar(axes[3],
         [results_dict[n]['eff_mean'] for n in names],
         [results_dict[n]['eff_std']  for n in names],
         'Test Acc / Spike Rate',
         'Spike Efficiency\n(higher = more accurate per spike)')

    plt.suptitle("Experiment 1 — N-MNIST  |  Full Surrogate Gradient Comparison",
                 fontsize=13, fontweight='bold', y=1.02)
    plt.tight_layout()
    out = Config.OUTPUT_DIR / 'final_results_nmnist_exp1.png'
    plt.savefig(out, dpi=150, bbox_inches='tight')
    print(f"\n[PLOT] Saved to: {out}")


def main():
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    print(f"Device: {device}")

    Config.OUTPUT_DIR.mkdir(exist_ok=True)
    Config.RESULTS_DIR.mkdir(exist_ok=True)

    print(f"Input size : {Config.INPUT_SIZE}  (34x34x2 flattened)")
    print(f"Classes    : {Config.NUM_CLASSES}")
    print(f"Time bins  : {Config.N_TIME_BINS}")
    print(f"Epochs     : {Config.NUM_EPOCHS} x {len(Config.SEEDS)} seeds x {len(CONDITION_SPECS)} conditions")

    print("\nSetting up N-MNIST with disk cache (first run ~2 min if not cached)...")
    train_loader, val_loader, test_loader = get_nmnist_loaders()

    x, y = next(iter(train_loader))
    print(f"Batch shape : {x.shape}  (B={x.shape[0]}, T={x.shape[1]}, F={x.shape[2]})")

    print("=" * 70)
    print("EXPERIMENT 1 -- N-MNIST FULL SURROGATE COMPARISON")
    print("Conditions : sigmoid | fast_sigmoid | gaussian | LLM1_Tanh | LLM2_BumpArctan | Ablation_drop0.3")
    print(f"Seeds      : {Config.SEEDS}")
    print(f"Epochs     : {Config.NUM_EPOCHS}")
    print("=" * 70)

    runner = ExperimentRunner(train_loader, val_loader, test_loader)
    all_results = runner.run_all(device)

    plot_results(all_results)

    print("\n" + "=" * 78)
    print("FINAL SUMMARY  (mean +- std across 3 seeds)   --   Dataset: N-MNIST Exp1")
    print("  Val Acc  = PRIMARY metric | Test Acc = held-out (evaluated once)")
    print("=" * 78)
    print(f"{'Condition':<22} {'Val Acc':>15} {'Test Acc':>15} {'Conv Ep':>9} {'Spk Eff':>9}  Status")
    print("-" * 78)
    for name, stats in all_results.items():
        val_str  = f"{stats['val_mean']:6.2f}%+-{stats['val_std']:4.2f}%"
        test_str = f"{stats['mean']:6.2f}%+-{stats['std']:4.2f}%"
        conv_str = f"{np.mean(stats['convergence']):5.1f}"
        eff_str  = f"{stats['eff_mean']:7.1f}"
        nan_any  = any(m.nan_detected for m in stats['metrics'])
        status   = ("NaN"   if nan_any else
                    "PASS"  if stats['val_mean'] >= 90 else
                    "<90%")
        print(f"{name:<22} {val_str:>15} {test_str:>15} {conv_str:>9} {eff_str:>9}   {status}")

    print(f"\nAll results saved to: {Config.RESULTS_DIR}")


if __name__ == '__main__':
    main()
