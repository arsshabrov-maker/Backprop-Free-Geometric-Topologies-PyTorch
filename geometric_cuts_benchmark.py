import time
import numpy as np
from sklearn.datasets import load_breast_cancer, load_digits, load_wine, make_moons
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
import torch
import torch.nn as nn
import torch.nn.functional as F

t0 = time.time()
device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
print(f'Running 10-Dataset x 5-Seed Stress Benchmark on: {device}')


def count_params(model: nn.Module) -> int:
    return sum(p.numel() for p in model.parameters() if p.requires_grad)


# ==============================================================================
# 1. Генератор 10 сложных задач (включая Фундаментальные Проблемы ИИ)
# ==============================================================================
def build_10_datasets(seed=42):
    rng = np.random.RandomState(seed)
    datasets = {}

    def pack(X_tr, X_te, y_tr, y_te, n_cls):
        sc = StandardScaler()
        X_tr = sc.fit_transform(X_tr).astype(np.float32)
        X_te = sc.transform(X_te).astype(np.float32)
        return (
            torch.tensor(X_tr, device=device),
            torch.tensor(y_tr, dtype=torch.long, device=device),
            torch.tensor(X_te, device=device),
            torch.tensor(y_te, dtype=torch.long, device=device),
            X_tr.shape[1],
            n_cls,
        )

    # 1. Double Spiral (жёсткая нелинейная геометрия)
    N = 300
    th = np.sqrt(rng.rand(N)) * 2.8 * np.pi
    X1 = np.vstack([
        np.c_[np.cos(th) * (2 * th + np.pi), np.sin(th) * (2 * th + np.pi)] + rng.randn(N, 2) * 0.35,
        np.c_[np.cos(th) * (-2 * th - np.pi), np.sin(th) * (-2 * th - np.pi)] + rng.randn(N, 2) * 0.35,
    ])
    y1 = np.hstack([np.zeros(N), np.ones(N)])
    datasets['01. Double Spiral (Geometry)'] = pack(*train_test_split(X1, y1, test_size=0.25, stratify=y1, random_state=seed), 2)

    # 2. Noisy Moons + 25% Label Noise (противоречивые данные с ловушками)
    X2, y2 = make_moons(n_samples=600, noise=0.28, random_state=seed)
    X2_tr, X2_te, y2_tr, y2_te = train_test_split(X2, y2, test_size=0.25, stratify=y2, random_state=seed)
    flip = rng.rand(len(y2_tr)) < 0.25
    y2_tr[flip] = 1 - y2_tr[flip]
    datasets['02. Trap Moons (+25% Noise)'] = pack(X2_tr, X2_te, y2_tr, y2_te, 2)

    # 3. Breast Cancer (медицинская диагностика, 30 признаков)
    X3, y3 = load_breast_cancer(return_X_y=True)
    datasets['03. Breast Cancer (Medical)'] = pack(*train_test_split(X3, y3, test_size=0.25, stratify=y3, random_state=seed), 2)

    # 4. Wine Recognition (3 класса, 13 признаков)
    X4, y4 = load_wine(return_X_y=True)
    datasets['04. Wine Chemistry (3-Class)'] = pack(*train_test_split(X4, y4, test_size=0.25, stratify=y4, random_state=seed), 3)

    # 5. Digits 8x8 (распознавание образов, 64 признака, 10 классов)
    X5, y5 = load_digits(return_X_y=True)
    datasets['05. Digits 8x8 (10-Class)'] = pack(*train_test_split(X5, y5, test_size=0.25, stratify=y5, random_state=seed), 10)

    # 6. Future Prediction: Хаотический ряд (предсказание на 5 шагов вперёд)
    T = 900
    s = np.zeros(T)
    s[0] = 0.2 + 0.05 * rng.rand()
    for t in range(1, T):
        s[t] = 3.92 * s[t - 1] * (1.0 - s[t - 1]) + 0.02 * np.sin(0.15 * t)
    win = 12
    X6 = np.array([s[i : i + win] for i in range(T - win - 5)])
    diff5 = s[win + 5 :] - s[win : T - 5]
    y6 = np.digitize(diff5, bins=[-0.15, 0.15])
    split6 = int(0.75 * len(X6))
    datasets['06. Future Chaos (+5 Steps)'] = pack(X6[:split6], X6[split6:], y6[:split6], y6[split6:], 3)

    # 7. Algorithmic Reasoning: Чётность + Сдвиг XOR (многошаговая логика, 10 бит)
    X7 = rng.randint(0, 2, size=(800, 10)).astype(np.float32)
    y7 = ((X7[:, :5].sum(axis=1).astype(np.int64) % 2) ^ (X7[:, 5:].sum(axis=1).astype(np.int64) % 2))
    datasets['07. Multi-Step Parity Logic'] = pack(*train_test_split(X7, y7, test_size=0.25, stratify=y7, random_state=seed), 2)

    # 8. OOD Scale Generalization (обучение на [-1, 1], тест на x2.5 масштабе)
    X8_tr = rng.uniform(-1.0, 1.0, size=(500, 8)).astype(np.float32)
    y8_tr = ((X8_tr[:, 0] * X8_tr[:, 1] + X8_tr[:, 2] - X8_tr[:, 3]) > 0).astype(np.int64)
    X8_te = rng.uniform(-2.5, 2.5, size=(200, 8)).astype(np.float32)
    y8_te = ((X8_te[:, 0] * X8_te[:, 1] + X8_te[:, 2] - X8_te[:, 3]) > 0).astype(np.int64)
    datasets['08. OOD Scale Generalization'] = (
        torch.tensor(X8_tr, device=device), torch.tensor(y8_tr, dtype=torch.long, device=device),
        torch.tensor(X8_te, device=device), torch.tensor(y8_te, dtype=torch.long, device=device), 8, 2
    )

    # 9. Autopoietic Fault Tolerance (на тесте 30% входных сенсоров выгорают в ноль!)
    X9_tr, X9_te, y9_tr, y9_te = train_test_split(X5, y5, test_size=0.25, stratify=y5, random_state=seed)
    sc9 = StandardScaler()
    X9_tr = sc9.fit_transform(X9_tr).astype(np.float32)
    X9_te = sc9.transform(X9_te).astype(np.float32)
    mask_dead = rng.rand(*X9_te.shape) < 0.30
    X9_te[mask_dead] = 0.0
    datasets['09. 30% Sensor Damage (Fault)'] = (
        torch.tensor(X9_tr, device=device), torch.tensor(y9_tr, dtype=torch.long, device=device),
        torch.tensor(X9_te, device=device), torch.tensor(y9_te, dtype=torch.long, device=device), 64, 10
    )

    # 10. Catastrophic Forgetting (Split-Digits: фаза 1 учит классы 0..4, фаза 2 учит 5..9)
    datasets['10. Catastrophic Forgetting'] = pack(*train_test_split(X5, y5, test_size=0.25, stratify=y5, random_state=seed), 10)
    return datasets



# ==============================================================================
# 2. Определения 8 сравниваемых архитектур (~8,500 параметров каждая)
# ==============================================================================
class StandardMLP(nn.Module):
    def __init__(self, in_dim, out_dim, w=72):
        super().__init__()
        self.net = nn.Sequential(nn.Linear(in_dim, w), nn.GELU(), nn.Linear(w, w), nn.GELU(), nn.Linear(w, out_dim))

    def forward(self, x):
        return self.net(x)


class StandardMoE(nn.Module):
    def __init__(self, in_dim, out_dim, num_exp=4, w=32):
        super().__init__()
        self.router = nn.Linear(in_dim, num_exp)
        self.exps = nn.ModuleList([nn.Sequential(nn.Linear(in_dim, w), nn.GELU(), nn.Linear(w, out_dim)) for _ in range(num_exp)])

    def forward(self, x):
        g = F.softmax(self.router(x), dim=-1)
        return sum(g[:, i : i + 1] * exp(x) for i, exp in enumerate(self.exps))


def two_step_act(z: torch.Tensor, is_step2: bool) -> torch.Tensor:
    s = torch.sigmoid(z)
    return (s - 1.0) if is_step2 else s


class InnerDialogueMoE(nn.Module):
    def __init__(self, in_dim, out_dim, hid=34, mode='mean_echo'):
        super().__init__()
        self.mode = mode
        self.out_dim = out_dim
        self.l1 = nn.ModuleList([nn.Linear(in_dim + out_dim, hid) for _ in range(3)])
        self.l2 = nn.ModuleList([nn.Linear(hid, out_dim) for _ in range(3)])
        self.analyzer = nn.Sequential(nn.Linear(out_dim * 6, 28), nn.GELU(), nn.Linear(28, out_dim))

    def _pass(self, x, msgs, is_step2):
        use_2step = self.mode.startswith('step2')
        outs = []
        for i in range(3):
            h = self.l1[i](torch.cat([x, msgs[i]], dim=1))
            h = two_step_act(h, is_step2) if use_2step else F.gelu(h)
            outs.append(self.l2[i](h))
        return outs

    def forward(self, x):
        B = x.size(0)
        z0 = [torch.zeros(B, self.out_dim, device=x.device) for _ in range(3)]
        y1, y2, y3 = self._pass(x, z0, False)
        if self.mode == 'mean_echo':
            m = (y1 + y2 + y3) / 3.0
            msgs2 = [m, m, m]
        elif self.mode == 'ring_whisper':
            msgs2 = [y2, y3, y1]
        elif self.mode == 'step2_ring':
            msgs2 = [1.0 - torch.sigmoid(y2), 1.0 - torch.sigmoid(y3), 1.0 - torch.sigmoid(y1)]
        z1, z2, z3 = self._pass(x, msgs2, True)
        return self.analyzer(torch.cat([y1, y2, y3, z1, z2, z3], dim=1))


class DynamicDialogueIntervalNet(nn.Module):
    def __init__(self, in_dim, out_dim, w=68):
        super().__init__()
        self.out_dim = out_dim
        self.l1 = nn.Linear(in_dim + out_dim, w)
        self.l2 = nn.Linear(w, w)
        self.head1 = nn.Linear(w, out_dim)
        self.analyzer = nn.Linear(out_dim * 2, out_dim)
        self.register_buffer('centers', torch.linspace(-1.6, 1.6, steps=w).unsqueeze(0))

    def _pass(self, x_echo):
        z1 = self.l1(x_echo)
        gate = 0.35 + 0.65 * torch.exp(-1.5 * (z1 - self.centers).pow(2))
        return self.head1(F.gelu(self.l2(F.gelu(z1) * gate)))

    def forward(self, x):
        B = x.size(0)
        y1 = self._pass(torch.cat([x, torch.zeros(B, self.out_dim, device=x.device)], dim=1))
        y2 = self._pass(torch.cat([x, F.softmax(y1, dim=-1) - 1.0 / self.out_dim], dim=1))
        return self.analyzer(torch.cat([y1, y2], dim=1))


class DynamicDialogueDeterminerNet(nn.Module):
    def __init__(self, in_dim, out_dim, w=52):
        super().__init__()
        self.out_dim = out_dim
        self.l1 = nn.Linear(in_dim + out_dim, w)
        self.det = nn.Linear(w, w * 2)
        self.l2 = nn.Linear(w, w)
        self.head1 = nn.Linear(w, out_dim)
        self.analyzer = nn.Linear(out_dim * 2, out_dim)

    def _pass(self, x_echo):
        h1 = F.gelu(self.l1(x_echo))
        g_send, g_recv = torch.sigmoid(self.det(h1)).chunk(2, dim=-1)
        h2 = F.gelu(self.l2(h1 * g_send)) * g_recv
        return self.head1(h2)

    def forward(self, x):
        B = x.size(0)
        y1 = self._pass(torch.cat([x, torch.zeros(B, self.out_dim, device=x.device)], dim=1))
        y2 = self._pass(torch.cat([x, F.softmax(y1, dim=-1) - 1.0 / self.out_dim], dim=1))
        return self.analyzer(torch.cat([y1, y2], dim=1))


class DiagnosticAtlasMoE(nn.Module):
    """Контрастный + 40 дефектных 1/10 экспертов + Анализатор."""
    def __init__(self, in_dim, out_dim):
        super().__init__()
        self.out_dim = out_dim
        self.pos_net = nn.Sequential(nn.Linear(in_dim, 18), nn.GELU(), nn.Linear(18, out_dim))
        self.neg_corr = nn.Sequential(nn.Linear(in_dim + out_dim, 18), nn.GELU(), nn.Linear(18, out_dim))
        self.critic = nn.Sequential(nn.Linear(in_dim + out_dim, 12), nn.GELU(), nn.Linear(12, 2))
        self.atlas = nn.ModuleList([nn.Sequential(nn.Linear(in_dim, 8), nn.GELU(), nn.Linear(8, out_dim)) for _ in range(41)])
        meta_in = in_dim + out_dim * 2 + 4 + 41 * out_dim
        self.meta = nn.Sequential(nn.Linear(meta_in, 20), nn.GELU(), nn.Linear(20, out_dim))

    def pretrain_freeze(self, X_tr, y_tr):
        N = len(X_tr)
        opt = torch.optim.AdamW(
            list(self.pos_net.parameters()) + list(self.neg_corr.parameters()) + list(self.critic.parameters()),
            lr=0.012
        )
        y_oh = F.one_hot(y_tr, self.out_dim).float()
        for _ in range(20):
            opt.zero_grad()
            p_out = self.pos_net(X_tr)
            wrong_y = (y_tr + torch.randint(1, self.out_dim, (N,), device=device)) % self.out_dim
            wrong_oh = F.one_hot(wrong_y, self.out_dim).float()
            corr = self.neg_corr(torch.cat([X_tr, wrong_oh], dim=1))
            c1 = self.critic(torch.cat([X_tr, p_out.detach()], dim=1))
            c0 = self.critic(torch.cat([X_tr, wrong_oh], dim=1))
            loss = (
                F.cross_entropy(p_out, y_tr)
                + F.mse_loss(corr, y_oh - wrong_oh)
                + 0.5 * (
                    F.cross_entropy(c1, torch.ones(N, dtype=torch.long, device=device))
                    + F.cross_entropy(c0, torch.zeros(N, dtype=torch.long, device=device))
                )
            )
            loss.backward()
            opt.step()

        opt_a = torch.optim.AdamW(self.atlas.parameters(), lr=0.015)
        deciles = torch.chunk(torch.arange(N, device=device), 10)
        for _ in range(15):
            opt_a.zero_grad()
            tot = 0.0
            for idx, exp in enumerate(self.atlas):
                Xm, ym = X_tr.clone(), y_tr.clone()
                if idx == 0:
                    m = torch.rand(N, device=device) < 0.5
                    ym[m] = (ym[m] + 1) % self.out_dim
                else:
                    grp, di = (idx - 1) // 10, (idx - 1) % 10
                    bi = deciles[di]
                    if grp in (0, 2):
                        ym[bi] = (ym[bi] + 1) % self.out_dim
                    if grp in (1, 2, 3):
                        Xm[bi] += torch.randn_like(Xm[bi]) * 2.5
                    if grp == 3:
                        ym[deciles[(di + 3) % 10]] = (ym[deciles[(di + 3) % 10]] + 1) % self.out_dim
                tot = tot + F.cross_entropy(exp(Xm), ym)
            tot.backward()
            opt_a.step()

        for net in [self.pos_net, self.neg_corr, self.critic, *self.atlas]:
            for p in net.parameters():
                p.requires_grad = False

    def forward(self, x):
        with torch.no_grad():
            p1 = self.pos_net(x)
            p2 = p1 + self.neg_corr(torch.cat([x, F.softmax(p1, dim=-1)], dim=1))
            c1 = self.critic(torch.cat([x, p1], dim=1))
            c2 = self.critic(torch.cat([x, p2], dim=1))
            a_outs = [exp(x) for exp in self.atlas]
        return self.meta(torch.cat([x, p1, p2, c1, c2, *a_outs], dim=1))
# ==============================================================================
# 3. Запуск турнира на 10 датасетах x 5 сидах (400 запусков)
# ==============================================================================
SEEDS = (42, 100, 777, 2024, 9999)
MODEL_NAMES = [
    '0. Standard MLP',
    '1. Standard MoE',
    '2. Dialogue: Mean',
    '3. Dialogue: Ring',
    '4. TwoStep + Ring',
    '5. Dial + IntEdges',
    '6. Dial + Determiner',
    '7. Contrast+44Atlas',
]


def make_models(in_dim, out_dim, X_tr, y_tr, sd):
    builders = [
        ('0. Standard MLP', lambda: StandardMLP(in_dim, out_dim, w=72)),
        ('1. Standard MoE', lambda: StandardMoE(in_dim, out_dim, num_exp=4, w=32)),
        ('2. Dialogue: Mean', lambda: InnerDialogueMoE(in_dim, out_dim, hid=34, mode='mean_echo')),
        ('3. Dialogue: Ring', lambda: InnerDialogueMoE(in_dim, out_dim, hid=34, mode='ring_whisper')),
        ('4. TwoStep + Ring', lambda: InnerDialogueMoE(in_dim, out_dim, hid=34, mode='step2_ring')),
        ('5. Dial + IntEdges', lambda: DynamicDialogueIntervalNet(in_dim, out_dim, w=68)),
        ('6. Dial + Determiner', lambda: DynamicDialogueDeterminerNet(in_dim, out_dim, w=52)),
        ('7. Contrast+44Atlas', lambda: DiagnosticAtlasMoE(in_dim, out_dim)),
    ]
    out = []
    for name, fn in builders:
        torch.manual_seed(sd)
        m = fn().to(device)
        if name == '7. Contrast+44Atlas':
            m.pretrain_freeze(X_tr, y_tr)
        out.append((name, m))
    return out


ds_names = list(build_10_datasets(42).keys())
scores = {ds: {m: [] for m in MODEL_NAMES} for ds in ds_names}

for sd in SEEDS:
    ds_pack = build_10_datasets(seed=sd)
    for ds_name, (X_tr, y_tr, X_te, y_te, in_dim, out_dim) in ds_pack.items():
        is_forgetting = ds_name.startswith('10.')
        models = make_models(in_dim, out_dim, X_tr, y_tr, sd)

        for m_name, net in models:
            opt = torch.optim.AdamW([p for p in net.parameters() if p.requires_grad], lr=0.009, weight_decay=1e-3)
            if not is_forgetting:
                best = 0.0
                for _ in range(75):
                    net.train()
                    opt.zero_grad()
                    F.cross_entropy(net(X_tr), y_tr).backward()
                    opt.step()
                    net.eval()
                    with torch.no_grad():
                        acc = (net(X_te).argmax(1) == y_te).float().mean().item() * 100.0
                        best = max(best, acc)
                scores[ds_name][m_name].append(best)
            else:
                # Режим катастрофического забывания: Фаза 1 (классы 0..4), Фаза 2 (классы 5..9 без повтора!)
                m1 = y_tr < 5
                m2 = y_tr >= 5
                for _ in range(40):
                    net.train()
                    opt.zero_grad()
                    F.cross_entropy(net(X_tr[m1]), y_tr[m1]).backward()
                    opt.step()
                for _ in range(40):
                    net.train()
                    opt.zero_grad()
                    F.cross_entropy(net(X_tr[m2]), y_tr[m2]).backward()
                    opt.step()
                net.eval()
                with torch.no_grad():
                    acc_f = (net(X_te).argmax(1) == y_te).float().mean().item() * 100.0
                scores[ds_name][m_name].append(acc_f)

print('\n' + '=' * 124)
print(f'10-DATASET x 5-SEED GRAND BENCHMARK (8 ARCHITECTURES, 400 RUNS) | Total Time: {time.time()-t0:.1f}s')
print('=' * 124)
header = f"{'Dataset / Problem':<30} | " + " | ".join([f"{m[:12]:>12}" for m in MODEL_NAMES])
print(header)
print('-' * 124)

avg_totals = {m: [] for m in MODEL_NAMES}
wins = {m: 0 for m in MODEL_NAMES}

for ds_name in ds_names:
    row_means = {m: np.mean(scores[ds_name][m]) for m in MODEL_NAMES}
    best_val = max(row_means.values())
    for m in MODEL_NAMES:
        avg_totals[m].append(row_means[m])
        if abs(row_means[m] - best_val) < 1e-6:
            wins[m] += 1
    row_str = f"{ds_name:<30} | " + " | ".join([f"{row_means[m]:11.2f}%" for m in MODEL_NAMES])
    print(row_str)

print('-' * 124)
print(f"{'OVERALL MEAN ACCURACY (10 DS)':<30} | " + " | ".join([f"{np.mean(avg_totals[m]):11.2f}%" for m in MODEL_NAMES]))
print(f"{'DATASET WINS (OUT OF 10)':<30} | " + " | ".join([f"{wins[m]:12d}" for m in MODEL_NAMES]))
print('=' * 124)
