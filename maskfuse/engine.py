"""Training and inference."""
import time

import numpy as np
import torch
import torch.nn.functional as F
from sklearn.metrics import cohen_kappa_score

from .data import make_batch
from .models import VARIANTS

WINDOW, BATCH, LR, EPOCHS, AUX = 100, 16, 1e-3, 24, 0.3


def _autocast(device):
    return torch.autocast(device, dtype=torch.float16, enabled=device == "cuda")


@torch.no_grad()
def predict(net, data, nights, device="cuda", sensors=(1.0, 1.0), drop_second_eeg=False, window=WINDOW):
    """Class probabilities per night, averaged over windows with 50% overlap."""
    net.eval()
    result = {}
    for s in nights:
        n = len(data.y[s])
        starts = sorted(set(range(0, max(1, n - window + 1), window // 2)) | {max(0, n - window)})
        p = torch.zeros(n, 5, device=device)
        for j in range(0, len(starts), 16):
            windows = [(s, i) for i in starts[j: j + 16]]
            with _autocast(device):
                batch, _ = make_batch(data, windows, window, device, sensors=sensors, drop_second_eeg=drop_second_eeg)
                out = net(batch)["out"].float().softmax(-1)
            for q, (_, i) in zip(out, windows):
                p[i: i + window] += q[: n - i]
        result[s] = (p / p.sum(1, keepdim=True)).cpu().numpy().astype(np.float16)
    return result


@torch.no_grad()
def gate_values(net, data, nights, device="cuda", window=WINDOW):
    """Mean gate opening per epoch."""
    net.eval()
    result = {}
    for s in nights:
        n, parts = len(data.y[s]), []
        for i in range(0, n, window):
            with _autocast(device):
                batch, _ = make_batch(data, [(s, i)], window, device)
                parts.append(net(batch)["gate"][0].float().cpu().numpy())
        result[s] = np.concatenate(parts)[:n]
    return result


def pooled_kappa(data, probs):
    """Kappa over epochs with an expert label that the published model did not mark as artifact."""
    y = np.concatenate([data.meta[s]["y"] for s in probs])
    a = np.concatenate([data.meta[s]["ai"] for s in probs])
    p = np.concatenate([probs[s] for s in probs]).argmax(1)
    keep = (y >= 0) & (a >= 0)
    return cohen_kappa_score(y[keep], p[keep])


def train(variant, data, fold, seed, device="cuda", epochs=EPOCHS):
    """Train one network. The checkpoint is chosen on the validation participants only.

    Returns the network, validation probabilities, test probabilities and the validation kappa.
    """
    build, sensors, sensor_dropout = VARIANTS[variant]
    torch.manual_seed(seed)
    np.random.seed(seed)
    train_nights, val_nights, test_nights = data.split(fold)
    net = build().to(device)
    optimizer = torch.optim.AdamW(net.parameters(), LR, weight_decay=1e-2)
    steps = sum(len(data.y[s]) // WINDOW for s in train_nights) // BATCH * epochs
    scheduler = torch.optim.lr_scheduler.OneCycleLR(optimizer, LR, steps + epochs, pct_start=0.15)
    scaler = torch.amp.GradScaler(device, enabled=device == "cuda")
    best_kappa, best_state, t0 = -1.0, None, time.time()

    for epoch in range(epochs):
        net.train()
        windows = []
        for s in train_nights:                                  # random offset per night and pass
            offset = np.random.randint(WINDOW)
            windows += [(s, i) for i in range(offset, len(data.y[s]) - WINDOW, WINDOW)]
            if offset > WINDOW // 2:
                windows.append((s, 0))
        np.random.shuffle(windows)
        for j in range(0, len(windows) - BATCH + 1, BATCH):
            with _autocast(device):
                batch, y = make_batch(data, windows[j: j + BATCH], WINDOW, device, True, sensor_dropout, sensors)
                out = net(batch)

                def ce(logits):
                    return F.cross_entropy(logits.float().reshape(-1, 5), y.reshape(-1), ignore_index=-1,
                                           label_smoothing=0.05)

                loss = ce(out["out"])                           # Eq. 11
                if "eeg" in out:
                    loss = loss + AUX * ce(out["eeg"])
                if "side" in out:
                    loss = loss + AUX * ce(out["side"])
            optimizer.zero_grad()
            scaler.scale(loss).backward()
            scaler.unscale_(optimizer)
            torch.nn.utils.clip_grad_norm_(net.parameters(), 2.0)
            scaler.step(optimizer)
            scaler.update()
            if scheduler.last_epoch < steps + epochs - 1:
                scheduler.step()
        if epoch >= epochs // 3 or epoch == 0:
            kappa = pooled_kappa(data, predict(net, data, val_nights, device, sensors))
            if kappa > best_kappa:
                best_kappa = kappa
                best_state = {k: v.detach().clone() for k, v in net.state_dict().items()}
    net.load_state_dict(best_state)
    print(f"{variant} seed {seed} fold {fold}: validation kappa {best_kappa:.4f}, {time.time() - t0:.0f} s", flush=True)
    val = predict(net, data, val_nights, device, sensors)
    return net, val, predict(net, data, test_nights, device, sensors), best_kappa
