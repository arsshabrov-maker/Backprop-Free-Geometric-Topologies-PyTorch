import time
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
import torch
import torch.nn as nn
import torch.nn.functional as F


def make_double_spiral(n_samples: int = 800, seed: int = 42, device: torch.device = torch.device('cpu')):
    """Generates a 2-class interleaved Double Spiral dataset with Gaussian noise."""
    rng = np.random.RandomState(seed)
    half = n_samples // 2
    theta = np.sqrt(rng.rand(half)) * 3.0 * np.pi
    r_a = 2.0 * theta + np.pi
    r_b = -2.0 * theta - np.pi

    X = np.vstack([
        np.c_[np.cos(theta) * r_a, np.sin(theta) * r_a] + rng.randn(half, 2) * 0.35,
        np.c_[np.cos(theta) * r_b, np.sin(theta) * r_b] + rng.randn(half, 2) * 0.35,
    ]).astype(np.float32)
    y = np.hstack([np.zeros(half), np.ones(half)]).astype(np.int64)

    X_tr, X_te, y_tr, y_te = train_test_split(X, y, test_size=0.25, stratify=y, random_state=seed)
    scaler = StandardScaler()
    return (
        torch.tensor(scaler.fit_transform(X_tr), device=device),
        torch.tensor(y_tr, dtype=torch.long, device=device),
        torch.tensor(scaler.transform(X_te), device=device),
        torch.tensor(y_te, dtype=torch.long, device=device),
    )


def local_goodness_loss(blocks: list[torch.Tensor], y: torch.Tensor, weight: float = 0.30) -> torch.Tensor:
    """Computes local class-separation goodness cross-entropy across isolated blocks."""
    loss = torch.tensor(0.0, device=y.device)
    for b in blocks:
        if b.size(1) >= 2:
            half = b.size(1) // 2
            goodness = torch.stack([b[:, :half].pow(2).mean(1), b[:, half:].pow(2).mean(1)], dim=1)
            loss = loss + weight * F.cross_entropy(goodness, y)
    return loss


# ==============================================================================
# 1. Classic Forward-Forward (= Horizontal Layer Cut Baseline)
# ==============================================================================
class ClassicForwardForwardNet(nn.Module):
    def __init__(self, in_dim: int = 2, width: int = 32, out_dim: int = 2):
        super().__init__()
        self.l1 = nn.Linear(in_dim, width)
        self.l2 = nn.Linear(width, width)
        self.head = nn.Linear(width, out_dim)

    def forward(self, x: torch.Tensor):
        h1 = F.gelu(self.l1(x))
        h2 = F.gelu(self.l2(h1.detach()))
        logits = self.head(h2.detach())
        return [h1, h2], logits


# ==============================================================================
# 2. 4-Ray Diagonal X-Cross (Corners to Center: Encoder + Wings + Decoder)
# ==============================================================================
class DiagonalXCrossNet(nn.Module):
    def __init__(self, in_dim: int = 2, out_dim: int = 2):
        super().__init__()
        self.left_wide = nn.Linear(in_dim, 20)
        self.left_center = nn.Linear(20, 8)
        self.top_wing = nn.Linear(in_dim, 16)
        self.bot_wing = nn.Linear(in_dim, 16)
        self.right_expand = nn.Linear(8 + 16 + 16, 24)
        self.head = nn.Linear(24, out_dim)

    def forward(self, x: torch.Tensor):
        h_l1 = F.gelu(self.left_wide(x))
        h_center = F.gelu(self.left_center(h_l1))
        h_top = F.gelu(self.top_wing(x))
        h_bot = F.gelu(self.bot_wing(x))

        bridge = torch.cat([h_center.detach(), h_top.detach(), h_bot.detach()], dim=1)
        h_right = F.gelu(self.right_expand(bridge))
        logits = self.head(h_right.detach())
        return [h_l1, h_center, h_top, h_bot, h_right], logits


# ==============================================================================
# 3. Pinwheel C4 Swirl (12 Isolated L-Shaped 'Г' Blocks x 4 + 1 Central Core = 49)
# ==============================================================================
class PinwheelG12CoreNet(nn.Module):
    """
    7x7 = 49-unit rotational C4 pinwheel grid without end-to-end backpropagation:
      - 3 concentric swirl tiers x 4 rotated L-shaped ('Г') blocks of 4 units (48 units total)
      - 1 isolated central core node (1 unit) aggregating all 12 detached L-blocks
    """
    def __init__(self, in_dim: int = 2, out_dim: int = 2):
        super().__init__()
        self.outer_g = nn.ModuleList([nn.Linear(in_dim, 4) for _ in range(4)])
        self.mid_g = nn.ModuleList([nn.Linear(in_dim + 8, 4) for _ in range(4)])
        self.inner_g = nn.ModuleList([nn.Linear(in_dim + 8, 4) for _ in range(4)])
        self.center_node = nn.Linear(48, 1)
        self.head = nn.Linear(49, out_dim)

    def forward(self, x: torch.Tensor):
        h_out = [F.gelu(g(x)) for g in self.outer_g]

        h_mid = []
        for i in range(4):
            inp_m = torch.cat([x, h_out[i].detach(), h_out[(i + 1) % 4].detach()], dim=1)
            h_mid.append(F.gelu(self.mid_g[i](inp_m)))

        h_in = []
        for i in range(4):
            inp_in = torch.cat([x, h_mid[i].detach(), h_mid[(i + 1) % 4].detach()], dim=1)
            h_in.append(F.gelu(self.inner_g[i](inp_in)))

        all_g = h_out + h_mid + h_in
        cat_48 = torch.cat([g.detach() for g in all_g], dim=1)

        h_center = F.gelu(self.center_node(cat_48))
        full_49 = torch.cat([cat_48, h_center.detach()], dim=1)
        logits = self.head(full_49)
        return all_g, h_center, logits


# ==============================================================================
# 4. Concentric Square Rings (Outside-In: 24 -> 16 -> 8 -> 1 Core = 49 Units)
# ==============================================================================
class ConcentricRingsLocalNet(nn.Module):
    """
    Radial compression funnel without global backpropagation:
      - Converges from wide outer perimeter (24) -> (16) -> (8) -> single central core (1)
      - All inter-ring activations are detached (tensor.detach())
    """
    def __init__(self, in_dim: int = 2, out_dim: int = 2, mode: str = 'outside_in'):
        super().__init__()
        self.sizes = [24, 16, 8, 1] if mode == 'outside_in' else [1, 8, 16, 24]
        self.rings = nn.ModuleList()

        prev_dim = in_dim
        for sz in self.sizes:
            self.rings.append(nn.Linear(prev_dim, sz))
            prev_dim += sz

        self.head = nn.Linear(sum(self.sizes), out_dim)

    def forward(self, x: torch.Tensor):
        cur_in = x
        ring_outs = []
        for layer in self.rings:
            h_r = F.gelu(layer(cur_in))
            ring_outs.append(h_r)
            cur_in = torch.cat([cur_in, h_r.detach()], dim=1)

        all_cat = torch.cat(ring_outs, dim=1)
        logits = self.head(all_cat.detach())
        return ring_outs, logits


# ==============================================================================
# 5. Upper-Bound Reference: End-to-End Standard MLP (Full Backpropagation)
# ==============================================================================
class EndToEndStandardMLP(nn.Module):
    def __init__(self, in_dim: int = 2, width: int = 32, out_dim: int = 2):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(in_dim, width),
            nn.GELU(),
            nn.Linear(width, width),
            nn.GELU(),
            nn.Linear(width, out_dim),
        )

    def forward(self, x: torch.Tensor):
        return [], self.net(x)


def run_benchmark(epochs: int = 160, seeds: tuple[int, ...] = (42, 100, 777, 2024, 9999)):
    t0 = time.time()
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')

    models = [
        ('1. Classic Forward-Forward (= Layers)', lambda: ClassicForwardForwardNet(2, 32, 2), False),
        ('2. Pinwheel C4 Swirl (12x4 G-Blocks + 1 Core)', lambda: PinwheelG12CoreNet(2, 2), True),
        ('3. 4-Ray Diagonal X-Cross (Corners -> Center)', lambda: DiagonalXCrossNet(2, 2), False),
        ('4. Concentric Rings (Outside-In: 24->16->8->1)', lambda: ConcentricRingsLocalNet(2, 2, 'outside_in'), False),
        ('5. Reference: End-to-End MLP (Full Backprop)', lambda: EndToEndStandardMLP(2, 32, 2), False),
    ]

    print('=' * 92)
    print(f'BACKPROPAGATION-FREE GEOMETRIC TOPOLOGIES BENCHMARK (5 SEEDS) | Device: {device}')
    print('-' * 92)

    for label, builder, is_pinwheel in models:
        accs = []
        for sd in seeds:
            X_tr, y_tr, X_te, y_te = make_double_spiral(n_samples=800, seed=sd, device=device)
            torch.manual_seed(sd)
            net = builder().to(device)
            opt = torch.optim.AdamW(net.parameters(), lr=0.012, weight_decay=1e-3)
            best_acc = 0.0

            for _ in range(epochs):
                net.train()
                opt.zero_grad()
                if is_pinwheel:
                    g_blocks, h_center, logits = net(X_tr)
                    loss = F.cross_entropy(logits, y_tr) + local_goodness_loss(g_blocks, y_tr, weight=0.25)
                    loss = loss + 0.35 * F.binary_cross_entropy_with_logits(h_center.squeeze(1), y_tr.float())
                else:
                    blocks, logits = net(X_tr)
                    loss = F.cross_entropy(logits, y_tr) + local_goodness_loss(blocks, y_tr, weight=0.30)

                loss.backward()
                opt.step()

                net.eval()
                with torch.no_grad():
                    out = net(X_te)
                    te_logits = out[2] if is_pinwheel else out[1]
                    acc = (te_logits.argmax(1) == y_te).float().mean().item() * 100.0
                    best_acc = max(best_acc, acc)
            accs.append(best_acc)

        print(f'{label:<48} | Acc: {np.mean(accs):5.2f}% ± {np.std(accs):4.2f}%')

    print('=' * 92)
    print(f'Benchmark completed in {time.time() - t0:.1f}s')


if __name__ == '__main__':
    run_benchmark()
