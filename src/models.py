"""PyTorch models: EEGNet-8,2, ShallowConvNet, EEG Conformer, and the hybrid CNN-Transformer
(port of the Keras model in transformer_block_final.py). Plus a generic trainer with
early stopping on an inner validation split.
"""
import math
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

DEV = torch.device('mps' if torch.backends.mps.is_available() else 'cpu')
torch.set_num_threads(8)


class EEGNet(nn.Module):
    """Lawhern et al. 2018, EEGNet-8,2 (F1=8, D=2, F2=16, kernLength=64, dropout 0.5, max-norm 0.25)."""
    def __init__(self, C=8, T=3875, F1=8, D=2, F2=16, kern=64, drop=0.5):
        super().__init__()
        self.b1 = nn.Sequential(
            nn.Conv2d(1, F1, (1, kern), padding=(0, kern // 2), bias=False), nn.BatchNorm2d(F1),
            nn.Conv2d(F1, F1 * D, (C, 1), groups=F1, bias=False), nn.BatchNorm2d(F1 * D), nn.ELU(),
            nn.AvgPool2d((1, 4)), nn.Dropout(drop))
        self.b2 = nn.Sequential(
            nn.Conv2d(F1 * D, F1 * D, (1, 16), padding=(0, 8), groups=F1 * D, bias=False),
            nn.Conv2d(F1 * D, F2, 1, bias=False), nn.BatchNorm2d(F2), nn.ELU(),
            nn.AvgPool2d((1, 8)), nn.Dropout(drop))
        with torch.no_grad():
            n = self.b2(self.b1(torch.zeros(1, 1, C, T))).numel()
        self.fc = nn.Linear(n, 1)

    def forward(self, x):  # x (B, C, T)
        x = self.b2(self.b1(x.unsqueeze(1)))
        return self.fc(x.flatten(1)).squeeze(1)

    def constrain(self):
        w = self.b1[2].weight.data
        self.b1[2].weight.data = torch.renorm(w, 2, 0, 1.0)
        self.fc.weight.data = torch.renorm(self.fc.weight.data, 2, 0, 0.25)


class ShallowConvNet(nn.Module):
    """Schirrmeister et al. 2017 (adapted to 250 Hz, 8 channels)."""
    def __init__(self, C=8, T=3875, nf=40, drop=0.5):
        super().__init__()
        self.temporal = nn.Conv2d(1, nf, (1, 25))
        self.spatial = nn.Conv2d(nf, nf, (C, 1), bias=False)
        self.bn = nn.BatchNorm2d(nf)
        self.pool = nn.AvgPool2d((1, 75), stride=(1, 15))
        self.drop = nn.Dropout(drop)
        with torch.no_grad():
            n = self._feat(torch.zeros(1, C, T)).numel()
        self.fc = nn.Linear(n, 1)

    def _feat(self, x):
        x = self.bn(self.spatial(self.temporal(x.unsqueeze(1))))
        x = torch.log(torch.clamp(self.pool(x * x), 1e-6))
        return self.drop(x).flatten(1)

    def forward(self, x):
        return self.fc(self._feat(x)).squeeze(1)

    def constrain(self):
        pass


class EEGConformer(nn.Module):
    """Song et al. 2023, IEEE TNSRE. Patch-embedding conv stem + transformer encoder."""
    def __init__(self, C=8, T=3875, emb=40, depth=6, heads=10, drop=0.5):
        super().__init__()
        self.stem = nn.Sequential(
            nn.Conv2d(1, emb, (1, 25)), nn.Conv2d(emb, emb, (C, 1)), nn.BatchNorm2d(emb), nn.ELU(),
            nn.AvgPool2d((1, 75), (1, 15)), nn.Dropout(drop), nn.Conv2d(emb, emb, 1))
        layer = nn.TransformerEncoderLayer(emb, heads, dim_feedforward=4 * emb, dropout=drop,
                                           activation='gelu', batch_first=True, norm_first=True)
        self.enc = nn.TransformerEncoder(layer, depth)
        self.head = nn.Sequential(nn.LayerNorm(emb), nn.Linear(emb, 32), nn.ELU(), nn.Dropout(drop),
                                  nn.Linear(32, 1))

    def forward(self, x):
        z = self.stem(x.unsqueeze(1)).squeeze(2).transpose(1, 2)  # (B, tokens, emb)
        z = self.enc(z).mean(1)
        return self.head(z).squeeze(1)

    def constrain(self):
        pass


class HybridCNNTransformer(nn.Module):
    """Port of create_transformer_model(): input (B, 13 windows, 112 features)."""
    def __init__(self, W=13, D=112, heads=4, ff=64, blocks=3, conv_drop=0.7, drop=0.5):
        super().__init__()
        self.ln_in = nn.LayerNorm(D)
        self.c1 = nn.Conv1d(D, 128, 3, padding=1); self.b1 = nn.BatchNorm1d(128)
        self.c2 = nn.Conv1d(128, 128, 5, padding=2); self.b2 = nn.BatchNorm1d(128)
        self.c3 = nn.Conv1d(128, 64, 3, padding=1); self.b3 = nn.BatchNorm1d(64)
        self.drop = nn.Dropout(conv_drop)
        self.pool = nn.MaxPool1d(2)
        self.blocks = nn.ModuleList()
        for _ in range(blocks):
            self.blocks.append(nn.ModuleDict(dict(
                ln1=nn.LayerNorm(64), att=nn.MultiheadAttention(64, heads, dropout=0.0, batch_first=True),
                d1=nn.Dropout(drop), ln2=nn.LayerNorm(64), f1=nn.Linear(64, ff), f2=nn.Linear(ff, 64),
                d2=nn.Dropout(drop))))
        self.fc = nn.Linear(64, 128); self.dfc = nn.Dropout(drop); self.out = nn.Linear(128, 1)

    def forward(self, x):
        x = self.ln_in(x).transpose(1, 2)
        x = self.b1(F.relu(self.c1(x))); x = self.b2(F.relu(self.c2(x))); x = self.b3(F.relu(self.c3(x)))
        x = self.pool(self.drop(x)).transpose(1, 2)
        for b in self.blocks:
            h = b['ln1'](x); a, _ = b['att'](h, h, h); x = x + b['d1'](a)
            h = b['ln2'](x); x = x + b['d2'](b['f2'](F.gelu(b['f1'](h))))
        x = x.mean(1)
        return self.out(self.dfc(F.relu(self.fc(x)))).squeeze(1)

    def constrain(self):
        pass

    def l2_penalty(self):
        return 0.05 * (self.fc.weight ** 2).sum()


MODEL_CFG = {
    'eegnet':   dict(cls=EEGNet, lr=1e-3, epochs=60, patience=10, input='raw'),
    'shallow':  dict(cls=ShallowConvNet, lr=1e-3, epochs=60, patience=10, input='raw'),
    'conformer': dict(cls=EEGConformer, lr=2e-4, epochs=60, patience=10, input='raw'),
    'hybrid':   dict(cls=HybridCNNTransformer, lr=5e-4, epochs=100, patience=10, input='win'),
    # original recipe of the submitted paper (EEG_net_import.py): full training fold, fixed 60 epochs,
    # no early stopping, no validation split
    'eegnet60': dict(cls=EEGNet, lr=1e-3, epochs=60, fixed=True, input='raw'),
    'conformer60': dict(cls=EEGConformer, lr=2e-4, epochs=60, fixed=True, input='raw'),
}


def n_params(m):
    return sum(p.numel() for p in m.parameters() if p.requires_grad)


def flops(model, x):
    """MACs*2 for conv/linear/attention via forward hooks (approximate)."""
    tot = [0]
    def hook(mod, inp, out):
        if isinstance(mod, nn.Conv2d):
            k = mod.kernel_size[0] * mod.kernel_size[1] * mod.in_channels // mod.groups
            tot[0] += 2 * k * out.numel()
        elif isinstance(mod, nn.Conv1d):
            tot[0] += 2 * mod.kernel_size[0] * mod.in_channels // mod.groups * out.numel()
        elif isinstance(mod, nn.Linear):
            tot[0] += 2 * mod.in_features * out.numel()
        elif isinstance(mod, nn.MultiheadAttention):
            q = inp[0]; L, E = q.shape[1], q.shape[2]
            tot[0] += 2 * (4 * L * E * E + 2 * L * L * E)
    hs = [m.register_forward_hook(hook) for m in model.modules()
          if isinstance(m, (nn.Conv2d, nn.Conv1d, nn.Linear, nn.MultiheadAttention))]
    # TransformerEncoderLayer uses fused MHA without hooks on Linear: add manually
    model.eval()
    with torch.no_grad():
        model(x)
    for h in hs:
        h.remove()
    for m in model.modules():
        if isinstance(m, nn.TransformerEncoderLayer):
            pass  # self_attn is nn.MultiheadAttention -> hooked; linear1/2 hooked
    return tot[0]


def standardize_fit(X):
    if X.ndim == 3 and X.shape[1] == 8:   # raw (n, C, T): per-channel stats
        mu = X.mean(axis=(0, 2), keepdims=True); sd = X.std(axis=(0, 2), keepdims=True) + 1e-6
    else:                                 # windows (n, W, D): per-feature stats
        mu = X.mean(axis=(0, 1), keepdims=True); sd = X.std(axis=(0, 1), keepdims=True) + 1e-8
    return mu[0:1], sd[0:1]


def train_model(name, Xtr, ytr, Xva, yva, seed=0, verbose=False, hp=None):
    """Train with early stopping on (Xva, yva). Normalisation stats fitted on Xtr only.
    hp: optional overrides {lr, epochs, patience, logc, model kwargs...}."""
    hp = dict(hp or {})
    cfg = {**MODEL_CFG[name], **{k: hp.pop(k) for k in list(hp) if k in ('lr', 'epochs', 'patience', 'logc', 'wd')}}
    if cfg.get('logc'):
        lc = lambda A: np.sign(A) * np.log1p(np.abs(A))
        Xtr, Xva = lc(Xtr), lc(Xva)
    torch.manual_seed(seed); np.random.seed(seed)
    mu, sd = standardize_fit(Xtr)
    norm = lambda X: torch.tensor((X - mu) / sd, dtype=torch.float32)
    Xt, Xv = norm(Xtr).to(DEV), norm(Xva).to(DEV)
    yt, yv = torch.tensor(ytr, dtype=torch.float32, device=DEV), torch.tensor(yva, dtype=torch.float32, device=DEV)
    if cfg['input'] == 'win':
        model = cfg['cls'](W=Xtr.shape[1], D=Xtr.shape[2], **hp)
    else:
        model = cfg['cls'](C=Xtr.shape[1], T=Xtr.shape[2])
    model = model.to(DEV)
    opt = torch.optim.AdamW(model.parameters(), lr=cfg['lr'], weight_decay=cfg['wd']) if cfg.get('wd') \
        else torch.optim.Adam(model.parameters(), lr=cfg['lr'])
    best, best_state, bad = 1e9, None, 0
    g = torch.Generator().manual_seed(seed)
    for ep in range(cfg['epochs']):
        model.train()
        perm = torch.randperm(len(Xt), generator=g).to(DEV)
        for i in range(0, len(Xt), 16):
            idx = perm[i:i + 16]
            if len(idx) < 2:
                continue
            opt.zero_grad()
            loss = F.binary_cross_entropy_with_logits(model(Xt[idx]), yt[idx])
            if hasattr(model, 'l2_penalty'):
                loss = loss + model.l2_penalty()
            loss.backward(); opt.step(); model.constrain()
        if cfg.get('fixed'):
            continue
        model.eval()
        with torch.no_grad():
            vl = F.binary_cross_entropy_with_logits(torch.cat([model(Xv[i:i + 64]) for i in range(0, len(Xv), 64)]), yv).item()
        if verbose:
            print(ep, round(vl, 4))
        if vl < best - 1e-4:
            best, bad = vl, 0
            best_state = {k: v.clone() for k, v in model.state_dict().items()}
        else:
            bad += 1
            if bad >= cfg['patience']:
                break
    if not cfg.get('fixed'):
        model.load_state_dict(best_state)
    model.eval()

    def predict(X):
        Xn = norm(np.sign(X) * np.log1p(np.abs(X)) if cfg.get('logc') else X).to(DEV)
        with torch.no_grad():
            return torch.sigmoid(torch.cat([model(Xn[i:i + 64]) for i in range(0, len(Xn), 64)])).cpu().numpy()
    predict.model = model
    return predict
