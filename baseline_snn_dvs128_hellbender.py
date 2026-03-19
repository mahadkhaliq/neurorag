"""
baseline_snn_dvs128_hellbender.py
==================================
Baseline SNN on DVS128-Gesture — adapted for Hellbender HPC.
Changes from original:
  - matplotlib.use('Agg') for headless operation
  - All execution wrapped in main()
  - plt.show() removed
  - Output: ./output_dvs128_baseline/
"""

import os, time, json, math, argparse, warnings
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
from pathlib import Path

import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader, random_split

from spikingjelly.activation_based import neuron, functional, surrogate, layer
from spikingjelly.datasets.dvs128_gesture import DVS128Gesture

warnings.filterwarnings('ignore')

# ── CLI ───────────────────────────────────────────────────────────────────────
parser = argparse.ArgumentParser(description='Baseline SNN on DVS128-Gesture')
parser.add_argument('--epochs',   type=int,   default=100)
parser.add_argument('--T',        type=int,   default=16)
parser.add_argument('--seed',     type=int,   default=42)
parser.add_argument('--batch',    type=int,   default=16)
parser.add_argument('--lr',       type=float, default=1e-3)
parser.add_argument('--spatial',  type=int,   default=64)
parser.add_argument('--data_dir', type=str,   default='./data/DVS128Gesture')
parser.add_argument('--out_dir',  type=str,   default='./output_dvs128_baseline')
parser.add_argument('--config',   type=str,   default=None)
args = parser.parse_args()

# ── Baseline config ───────────────────────────────────────────────────────────
BASELINE_CONFIG = {
    'n_blocks'          : 4,
    'T'                 : args.T,
    'width_mult'        : 1.0,
    'kernel_size'       : 3,
    'ch_0': 16,  'bn_0': True, 'res_0': False,
    'ch_1': 32,  'bn_1': True, 'res_1': False,
    'ch_2': 64,  'bn_2': True, 'res_2': True,
    'ch_3': 128, 'bn_3': True, 'res_3': True,
    'v_threshold'       : 1.0,
    'tau'               : 4.0,
    'v_reset_mode'      : 'soft',
    'surrogate'         : 'sigmoid',
    'pooling'           : 'avg',
    'dropout'           : 0.3,
    'stochastic_depth_p': 0.1,
    'optimizer'         : 'adamw',
    'lr'                : args.lr,
    'weight_decay'      : 1e-3,
    'scheduler'         : 'cosine_warmup',
    'warmup_epochs'     : 5,
}

if args.config:
    with open(args.config) as f:
        loaded = json.load(f)
    BASELINE_CONFIG.update(loaded.get('config', loaded))
    print(f"Loaded config from: {args.config}")


# ── Data loading ──────────────────────────────────────────────────────────────
def get_dvs128_loaders(T, data_dir, batch_size, seed, spatial):
    train_set = DVS128Gesture(
        root=data_dir, train=True,
        data_type='frame', frames_number=T, split_by='number',
    )
    test_set = DVS128Gesture(
        root=data_dir, train=False,
        data_type='frame', frames_number=T, split_by='number',
    )
    val_n   = int(0.20 * len(train_set))
    train_n = len(train_set) - val_n
    train_subset, val_subset = random_split(
        train_set, [train_n, val_n],
        generator=torch.Generator().manual_seed(seed))
    kw = dict(batch_size=batch_size, num_workers=0, pin_memory=False)
    return (DataLoader(train_subset, shuffle=True,  **kw),
            DataLoader(val_subset,   shuffle=False, **kw),
            DataLoader(test_set,     shuffle=False, **kw))


# ── Surrogate ─────────────────────────────────────────────────────────────────
def get_surrogate_fn(name):
    return {
        'sigmoid'            : surrogate.Sigmoid(),
        'atan'               : surrogate.ATan(),
        'piecewise_quadratic': surrogate.PiecewiseQuadratic(),
        'leaky_k_relu'       : surrogate.LeakyKReLU(),
    }[name]


# ── Model ─────────────────────────────────────────────────────────────────────
class SNNConvBlock(nn.Module):
    def __init__(self, in_ch, out_ch, surrogate_fn, v_threshold, tau,
                 v_reset_mode, kernel_size=3, use_bn=True, residual=False,
                 pool='avg', drop_path_p=0.0, spatial_size=64):
        super().__init__()
        pad = kernel_size // 2
        self.residual    = residual and (in_ch == out_ch)
        self.drop_path_p = drop_path_p

        self.conv = layer.SeqToANNContainer(
            nn.Conv2d(in_ch, out_ch, kernel_size, padding=pad, bias=not use_bn))
        self.bn = layer.SeqToANNContainer(
            nn.BatchNorm2d(out_ch)) if use_bn else nn.Identity()

        v_reset = 0.0 if v_reset_mode == 'soft' else None
        self.lif = neuron.LIFNode(
            tau=tau, v_threshold=v_threshold, v_reset=v_reset,
            surrogate_function=surrogate_fn, detach_reset=True, step_mode='m')

        if spatial_size <= 2:
            self.down = nn.Identity(); self.do_down = False
        else:
            self.do_down = True
            if pool == 'avg':
                self.down = layer.SeqToANNContainer(nn.AvgPool2d(2, 2))
            elif pool == 'max':
                self.down = layer.SeqToANNContainer(nn.MaxPool2d(2, 2))
            else:
                self.down = layer.SeqToANNContainer(
                    nn.Conv2d(out_ch, out_ch, kernel_size=2, stride=2, bias=False))

        if residual and in_ch != out_ch:
            self.proj = layer.SeqToANNContainer(
                nn.Conv2d(in_ch, out_ch, kernel_size=1, bias=False))
            self.residual = True
        else:
            self.proj = None

    def drop_path(self, x):
        if not self.training or self.drop_path_p == 0.0:
            return x
        keep = 1.0 - self.drop_path_p
        mask = torch.rand(x.shape[0], x.shape[1], 1, 1, 1, device=x.device) < keep
        return x * mask.float() / keep

    def forward(self, x):
        identity = x
        out = self.conv(x)
        out = self.bn(out)
        if self.residual:
            res = self.proj(identity) if self.proj else identity
            out = out + self.drop_path(res)
        out = self.lif(out)
        out = self.down(out)
        return out


class SNNClassifier(nn.Module):
    def __init__(self, config, num_classes=11, in_channels=2,
                 raw_spatial=128, target_spatial=64):
        super().__init__()
        self.T = config['T']
        self.resize = layer.SeqToANNContainer(
            nn.AdaptiveAvgPool2d(target_spatial)
        ) if raw_spatial != target_spatial else nn.Identity()

        surr_fn = get_surrogate_fn(config['surrogate'])
        wmult   = config['width_mult']
        blocks, in_ch, spatial = [], in_channels, target_spatial
        for i in range(config['n_blocks']):
            raw_ch = config[f'ch_{i}']
            out_ch = max(16, int(raw_ch * wmult))
            out_ch = (out_ch // 8) * 8
            blk = SNNConvBlock(
                in_ch, out_ch,
                surrogate_fn = surr_fn,
                v_threshold  = config['v_threshold'],
                tau          = config['tau'],
                v_reset_mode = config['v_reset_mode'],
                kernel_size  = config['kernel_size'],
                use_bn       = config.get(f'bn_{i}', True),
                residual     = config.get(f'res_{i}', False),
                pool         = config['pooling'],
                drop_path_p  = config['stochastic_depth_p'],
                spatial_size = spatial,
            )
            blocks.append(blk)
            if blk.do_down:
                spatial = spatial // 2
            in_ch = out_ch
        self.blocks = nn.ModuleList(blocks)
        self.gap  = layer.SeqToANNContainer(nn.AdaptiveAvgPool2d(1), nn.Flatten())
        self.head = nn.Sequential(nn.Dropout(p=config['dropout']),
                                  nn.Linear(in_ch, num_classes))

    def forward(self, x):
        if x.dim() == 5:
            x = x.permute(1, 0, 2, 3, 4).contiguous()
        x = self.resize(x)
        for blk in self.blocks:
            x = blk(x)
        x = self.gap(x)
        x = x.mean(0)
        return self.head(x)


def count_params(model):
    return sum(p.numel() for p in model.parameters() if p.requires_grad)


def estimate_energy_proxy(model, T, in_channels=2, spatial=64, device='cpu'):
    model.eval()
    frs, hooks = [], []
    def _h(m, inp, out):
        if isinstance(out, torch.Tensor):
            frs.append(out.detach().float().mean().item())
    for m in model.modules():
        if isinstance(m, neuron.LIFNode):
            hooks.append(m.register_forward_hook(_h))
    dummy = torch.zeros(T, 1, in_channels, spatial, spatial, device=device)
    with torch.no_grad():
        functional.reset_net(model)
        model(dummy)
    for h in hooks:
        h.remove()
    mean_fr = float(np.mean(frs)) if frs else 0.1
    return mean_fr * count_params(model) * T, mean_fr


# ── Training utilities ────────────────────────────────────────────────────────
class WarmupCosineScheduler(optim.lr_scheduler._LRScheduler):
    def __init__(self, optimizer, warmup_epochs, total_epochs, min_lr=1e-6):
        self.warmup = warmup_epochs
        self.total  = total_epochs
        self.min_lr = min_lr
        super().__init__(optimizer)

    def get_lr(self):
        e = self.last_epoch
        if e < self.warmup:
            scale = (e + 1) / max(1, self.warmup)
        else:
            progress = (e - self.warmup) / max(1, self.total - self.warmup)
            scale = self.min_lr + 0.5 * (1 - self.min_lr) * (1 + math.cos(math.pi * progress))
        return [base_lr * scale for base_lr in self.base_lrs]


def build_optimizer_and_scheduler(model, config, n_epochs):
    if config['optimizer'] == 'adamw':
        opt = optim.AdamW(model.parameters(),
                          lr=config['lr'], weight_decay=config['weight_decay'])
    else:
        opt = optim.SGD(model.parameters(), lr=config['lr'],
                        weight_decay=config['weight_decay'], momentum=0.9, nesterov=True)
    if config['scheduler'] == 'cosine_warmup':
        sched = WarmupCosineScheduler(opt, config['warmup_epochs'], n_epochs)
    else:
        sched = optim.lr_scheduler.CosineAnnealingLR(opt, T_max=n_epochs)
    return opt, sched


def train_one_epoch(model, loader, optimizer, criterion, device):
    model.train()
    total_loss = correct = total = 0
    for imgs, labels in loader:
        imgs, labels = imgs.float().to(device), labels.to(device)
        optimizer.zero_grad(set_to_none=True)
        functional.reset_net(model)
        out  = model(imgs)
        loss = criterion(out, labels)
        loss.backward()
        nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        optimizer.step()
        total_loss += loss.item() * labels.size(0)
        correct    += out.detach().argmax(1).eq(labels).sum().item()
        total      += labels.size(0)
    return total_loss / total, 100. * correct / total


@torch.no_grad()
def evaluate(model, loader, criterion, device):
    model.eval()
    total_loss = correct = total = 0
    for imgs, labels in loader:
        imgs, labels = imgs.float().to(device), labels.to(device)
        functional.reset_net(model)
        out        = model(imgs)
        total_loss += criterion(out, labels).item() * labels.size(0)
        correct    += out.argmax(1).eq(labels).sum().item()
        total      += labels.size(0)
    return total_loss / total, 100. * correct / total


# ── Main ──────────────────────────────────────────────────────────────────────
def main():
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    print(f"Device  : {device}")
    print(f"PyTorch : {torch.__version__}")
    if torch.cuda.is_available():
        print(f"GPU     : {torch.cuda.get_device_name(0)}")

    torch.manual_seed(args.seed)
    np.random.seed(args.seed)

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    # Skip if already done
    json_path = out_dir / f'baseline_results_T{BASELINE_CONFIG["T"]}_seed{args.seed}.json'
    if json_path.exists():
        print(f"[skip] {json_path.name} already done")
        return

    print(f"\nLoading DVS128-Gesture  T={BASELINE_CONFIG['T']}  spatial={args.spatial}x{args.spatial} ...")
    print("(First run downloads ~1.5 GB and processes frames — takes a few minutes)")
    train_loader, val_loader, test_loader = get_dvs128_loaders(
        T=BASELINE_CONFIG['T'], data_dir=args.data_dir,
        batch_size=args.batch, seed=args.seed, spatial=args.spatial)

    x, y = next(iter(train_loader))
    _raw_spatial = x.shape[-1]
    print(f"Batch shape : {x.shape}  (B, T, C, H, W)")
    print(f"Train : {len(train_loader.dataset):,}  |  Val : {len(val_loader.dataset):,}  |  Test : {len(test_loader.dataset):,}")

    print("\n" + "="*60)
    print("  BASELINE SNN — DVS128-Gesture")
    print(f"  Epochs    : {args.epochs}")
    print(f"  T         : {BASELINE_CONFIG['T']}")
    print(f"  Spatial   : {_raw_spatial}x{_raw_spatial} -> {args.spatial}x{args.spatial}")
    print(f"  Surrogate : {BASELINE_CONFIG['surrogate']}")
    print(f"  Seed      : {args.seed}")
    print("="*60)

    model = SNNClassifier(
        BASELINE_CONFIG, num_classes=11, in_channels=2,
        raw_spatial=_raw_spatial, target_spatial=args.spatial,
    ).to(device)

    n_params = count_params(model)
    print(f"\nParameters : {n_params/1e6:.3f}M")

    opt, sched    = build_optimizer_and_scheduler(model, BASELINE_CONFIG, args.epochs)
    criterion     = nn.CrossEntropyLoss(label_smoothing=0.1)

    history      = dict(train_acc=[], val_acc=[], train_loss=[], val_loss=[])
    best_val_acc = 0.0
    best_state   = {k: v.clone() for k, v in model.state_dict().items()}
    start_time   = time.time()

    for epoch in range(1, args.epochs + 1):
        t0 = time.time()
        tr_loss, tr_acc = train_one_epoch(model, train_loader, opt, criterion, device)
        vl_loss, vl_acc = evaluate(model, val_loader, criterion, device)
        sched.step()

        history['train_acc'].append(tr_acc)
        history['val_acc'].append(vl_acc)
        history['train_loss'].append(tr_loss)
        history['val_loss'].append(vl_loss)

        if vl_acc > best_val_acc:
            best_val_acc = vl_acc
            best_state   = {k: v.clone() for k, v in model.state_dict().items()}

        if epoch % 10 == 0 or epoch == 1 or epoch == args.epochs:
            print(f"  Epoch {epoch:3d}/{args.epochs} | "
                  f"train={tr_acc:.2f}% | val={vl_acc:.2f}% | "
                  f"best_val={best_val_acc:.2f}% | {time.time()-t0:.1f}s")

    total_time = time.time() - start_time

    model.load_state_dict(best_state)
    _, test_acc = evaluate(model, test_loader, criterion, device)
    energy, mean_fr = estimate_energy_proxy(
        model, T=BASELINE_CONFIG['T'], in_channels=2,
        spatial=args.spatial, device=device)

    print(f"\n{'='*60}")
    print(f"  RESULTS")
    print(f"  Test accuracy  : {test_acc:.2f}%")
    print(f"  Best val acc   : {best_val_acc:.2f}%")
    print(f"  Parameters     : {n_params/1e6:.3f}M")
    print(f"  Energy proxy   : {energy:.3e} SynOps")
    print(f"  Mean fire rate : {mean_fr:.4f}  (target: <0.3)")
    print(f"  Training time  : {total_time/60:.1f} min")
    print(f"{'='*60}")

    results = dict(
        config=BASELINE_CONFIG, test_acc=float(test_acc),
        best_val_acc=float(best_val_acc), n_params=int(n_params),
        energy_proxy=float(energy), mean_fr=float(mean_fr),
        epochs=args.epochs, seed=args.seed, T=BASELINE_CONFIG['T'],
        spatial=args.spatial, training_time=float(total_time),
        dataset='DVS128-Gesture',
    )

    with open(json_path, 'w') as f:
        json.dump(results, f, indent=2)
    print(f"\nSaved JSON  -> {json_path}")

    torch.save(
        dict(model_state_dict=model.state_dict(),
             config=BASELINE_CONFIG, test_acc=test_acc),
        out_dir / f'baseline_model_T{BASELINE_CONFIG["T"]}_seed{args.seed}.pth'
    )
    print(f"Saved model -> {out_dir}/baseline_model_T{BASELINE_CONFIG['T']}_seed{args.seed}.pth")

    # Plot
    fig, axes = plt.subplots(1, 3, figsize=(18, 5))
    fig.suptitle(
        f'Baseline SNN — DVS128-Gesture  |  Test Acc: {test_acc:.2f}%  |  T={BASELINE_CONFIG["T"]}',
        fontweight='bold', fontsize=13)
    epochs_r = range(1, args.epochs + 1)

    ax = axes[0]
    ax.plot(epochs_r, history['train_acc'], label='Train', color='#3b82f6', lw=2)
    ax.plot(epochs_r, history['val_acc'],   label='Val',   color='#f97316', lw=2)
    ax.axhline(test_acc, color='#22c55e', ls='--', lw=1.5, label=f'Test {test_acc:.2f}%')
    ax.set_xlabel('Epoch'); ax.set_ylabel('Accuracy (%)'); ax.set_title('Accuracy')
    ax.legend(); ax.grid(True, alpha=0.3)

    ax = axes[1]
    ax.plot(epochs_r, history['train_loss'], label='Train', color='#3b82f6', lw=2)
    ax.plot(epochs_r, history['val_loss'],   label='Val',   color='#f97316', lw=2)
    ax.set_xlabel('Epoch'); ax.set_ylabel('Loss'); ax.set_title('Loss')
    ax.legend(); ax.grid(True, alpha=0.3)

    ax = axes[2]
    layer_names, layer_frs = [], []
    hooks = []
    for name, mod in model.named_modules():
        if isinstance(mod, neuron.LIFNode):
            def _h(m, inp, out, n=name):
                if isinstance(out, torch.Tensor):
                    layer_names.append(n)
                    layer_frs.append(out.detach().float().mean().item())
            hooks.append(mod.register_forward_hook(_h))
    with torch.no_grad():
        functional.reset_net(model)
        _dummy = torch.zeros(BASELINE_CONFIG['T'], 1, 2,
                             args.spatial, args.spatial).to(device)
        model(_dummy)
    for h in hooks:
        h.remove()

    colors_fr = ['#3b82f6' if f < 0.3 else '#f97316' if f < 0.6 else '#ef4444'
                 for f in layer_frs]
    ax.bar(range(len(layer_frs)), layer_frs, color=colors_fr, edgecolor='white', lw=0.5)
    ax.axhline(0.3, color='orange', ls='--', alpha=0.8, label='Target < 0.3')
    ax.set_ylim(0, 1); ax.set_ylabel('Mean Firing Rate')
    ax.set_title('Per-Layer LIF Firing Rates')
    patches = [mpatches.Patch(color='#3b82f6', label='Efficient (<0.3)'),
               mpatches.Patch(color='#f97316', label='Moderate (0.3-0.6)'),
               mpatches.Patch(color='#ef4444', label='High (>0.6)')]
    ax.legend(handles=patches, fontsize=8); ax.grid(True, alpha=0.3, axis='y')

    plt.tight_layout()
    plot_path = out_dir / f'baseline_curves_T{BASELINE_CONFIG["T"]}_seed{args.seed}.png'
    plt.savefig(plot_path, dpi=150, bbox_inches='tight')
    plt.close()
    print(f"Saved plot  -> {plot_path}")


if __name__ == '__main__':
    main()
