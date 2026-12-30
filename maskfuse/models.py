"""MaskFuse-Sleep, its EEG backbone and the comparison models.

Every model takes a batch with E (B, T, 3, 3000), M (B, T, 6, 960), H (B, T, 960),
FE (B, T, 22) and mask (B, T, 2), and returns a dict with the logits "out" (B, T, 5).
"""
import torch
import torch.nn as nn


def conv_block(c_in, c_out, kernel, stride=1):
    return nn.Sequential(nn.Conv1d(c_in, c_out, kernel, stride, kernel // 2, bias=False),
                         nn.BatchNorm1d(c_out), nn.GELU())


class EpochEncoder(nn.Module):
    """Five convolutions, then attention-weighted mean and maximum over time (Eqs. 3-4)."""

    def __init__(self, c_in, dim, kernel, stride, width=32, dropout=0.2):
        super().__init__()
        w = width
        self.conv = nn.Sequential(
            conv_block(c_in, w, kernel, stride), nn.MaxPool1d(4), nn.Dropout(dropout),
            conv_block(w, 2 * w, 7), conv_block(2 * w, 2 * w, 7), nn.MaxPool1d(4),
            conv_block(2 * w, 4 * w, 5), conv_block(4 * w, 4 * w, 5), nn.MaxPool1d(2))
        self.attention = nn.Conv1d(4 * w, 1, 1)
        self.project = nn.Sequential(nn.Linear(8 * w, dim), nn.LayerNorm(dim), nn.GELU(), nn.Dropout(dropout))

    def forward(self, x):
        h = self.conv(x)
        a = self.attention(h).softmax(-1)
        return self.project(torch.cat([(h * a).sum(-1), h.amax(-1)], 1))


class NightContext(nn.Module):
    """Two-layer BiLSTM with a shortcut connection (Eq. 5)."""

    def __init__(self, dim, hidden=128, dropout=0.3):
        super().__init__()
        self.lstm = nn.LSTM(dim, hidden, 2, batch_first=True, bidirectional=True, dropout=dropout)
        self.shortcut = nn.Linear(dim, 2 * hidden)
        self.norm = nn.LayerNorm(2 * hidden)
        self.dropout = nn.Dropout(dropout)

    def forward(self, x):
        return self.dropout(self.norm(self.lstm(x)[0] + self.shortcut(x)))


class EEGBranch(nn.Module):
    def __init__(self, hidden=128, width=32):
        super().__init__()
        self.encoder = EpochEncoder(3, 128, 49, 5, width)
        self.context = NightContext(128, hidden)
        self.head = nn.Linear(2 * hidden, 5)

    def forward(self, batch):
        b, t = batch["E"].shape[:2]
        tokens = self.encoder(batch["E"].flatten(0, 1).float()).view(b, t, -1)
        context = self.context(tokens)
        return tokens, context, self.head(context)


class SideBranch(nn.Module):
    """Motion, pulse and features. The mask removes the encoder output of an absent sensor (Eq. 6)."""

    def __init__(self):
        super().__init__()
        self.motion = EpochEncoder(6, 64, 15, 2, 16)
        self.pulse = EpochEncoder(1, 64, 15, 2, 16)
        self.features = nn.Sequential(nn.Linear(26, 64), nn.GELU(), nn.Dropout(0.2))
        self.context = NightContext(192, 64)
        self.head = nn.Linear(128, 5)

    def forward(self, batch):
        b, t = batch["M"].shape[:2]
        mask = batch["mask"]
        motion = self.motion(batch["M"].flatten(0, 1).float()).view(b, t, -1) * mask[..., :1]
        pulse = self.pulse(batch["H"].flatten(0, 1).float().unsqueeze(1)).view(b, t, -1) * mask[..., 1:]
        feats = self.features(torch.cat([batch["FE"], mask, 1 - mask], -1))
        tokens = torch.cat([motion, pulse, feats], -1)
        context = self.context(tokens)
        return tokens, context, self.head(context)


class EEGOnly(nn.Module):
    """EEG backbone."""

    def __init__(self, hidden=128, width=32):
        super().__init__()
        self.eeg = EEGBranch(hidden, width)

    def forward(self, batch):
        return {"out": self.eeg(batch)[2]}


class SideOnly(nn.Module):
    """Motion and pulse without EEG."""

    def __init__(self):
        super().__init__()
        self.side = SideBranch()

    def forward(self, batch):
        return {"out": self.side(batch)[2]}


class MaskFuse(nn.Module):
    """Proposed model: sensor-masked gated residual fusion (Eqs. 7-9)."""

    def __init__(self, use_gate=True):
        super().__init__()
        self.use_gate = use_gate
        self.eeg, self.side = EEGBranch(), SideBranch()
        self.gate = nn.Sequential(nn.Linear(386, 64), nn.GELU(), nn.Linear(64, 256))
        self.project = nn.Linear(128, 256)
        self.fused_context = NightContext(256, 64)
        self.correction = nn.Linear(128, 5)
        nn.init.constant_(self.gate[-1].bias, -1.0)             # mostly closed at the start

    def forward(self, batch):
        _, eeg, eeg_logits = self.eeg(batch)
        _, side, side_logits = self.side(batch)
        mask = batch["mask"]
        gate = torch.sigmoid(self.gate(torch.cat([eeg, side, mask], -1))) if self.use_gate else torch.ones_like(eeg)
        gate = gate * mask.amax(-1, keepdim=True)               # closed if both sensors are absent
        correction = self.correction(self.fused_context(eeg + gate * self.project(side)))
        return {"out": eeg_logits + correction, "eeg": eeg_logits, "side": side_logits, "gate": gate.mean(-1)}


class ConcatFusion(nn.Module):
    def __init__(self):
        super().__init__()
        self.eeg, self.side = EEGBranch(), SideBranch()
        self.head = nn.Sequential(nn.Linear(384, 128), nn.GELU(), nn.Dropout(0.3), nn.Linear(128, 5))

    def forward(self, batch):
        _, eeg, eeg_logits = self.eeg(batch)
        _, side, side_logits = self.side(batch)
        return {"out": self.head(torch.cat([eeg, side], -1)), "eeg": eeg_logits, "side": side_logits}


class EpochGateFusion(nn.Module):
    """Gate at the epoch level, then one shared BiLSTM."""

    def __init__(self):
        super().__init__()
        self.eeg, self.side = EEGBranch(), SideBranch()
        self.gate = nn.Sequential(nn.Linear(322, 64), nn.GELU(), nn.Linear(64, 128))
        self.project = nn.Linear(192, 128)
        self.context = NightContext(128)
        self.head = nn.Linear(256, 5)
        nn.init.constant_(self.gate[-1].bias, -1.0)

    def forward(self, batch):
        eeg, _, eeg_logits = self.eeg(batch)
        side, _, side_logits = self.side(batch)
        mask = batch["mask"]
        gate = torch.sigmoid(self.gate(torch.cat([eeg, side, mask], -1))) * mask.amax(-1, keepdim=True)
        return {"out": self.head(self.context(eeg + gate * self.project(side))), "eeg": eeg_logits, "side": side_logits}


class TinySleepNet(nn.Module):
    """Reimplementation of TinySleepNet (Supratak and Guo, 2020) for the three-channel input."""

    def __init__(self):
        super().__init__()

        def block(c_in, c_out, kernel, stride):
            return nn.Sequential(nn.Conv1d(c_in, c_out, kernel, stride, kernel // 2, bias=False),
                                 nn.BatchNorm1d(c_out), nn.ReLU())

        self.conv = nn.Sequential(block(3, 128, 50, 6), nn.MaxPool1d(8), nn.Dropout(0.5), block(128, 128, 8, 1),
                                  block(128, 128, 8, 1), block(128, 128, 8, 1), nn.MaxPool1d(4), nn.Dropout(0.5),
                                  nn.Flatten())
        self.lstm = nn.LSTM(128 * 16, 128, batch_first=True)
        self.dropout = nn.Dropout(0.5)
        self.head = nn.Linear(128, 5)

    def forward(self, batch):
        b, t = batch["E"].shape[:2]
        x = self.conv(batch["E"].flatten(0, 1).float()).view(b, t, -1)
        return {"out": self.head(self.dropout(self.lstm(x)[0]))}


def count_parameters(net):
    return sum(p.numel() for p in net.parameters())


def matched_eeg_only():
    """EEG-only network widened to the size of MaskFuse-Sleep."""
    target = count_parameters(MaskFuse())
    options = [dict(hidden=h, width=w) for w in (32, 40, 48) for h in range(128, 260, 4)]
    best = min(options, key=lambda o: abs(count_parameters(EEGOnly(**o)) - target) - (o["width"] - 32) * 1e3)
    return EEGOnly(**best)


# name: (constructor, available (motion, pulse), sensor dropout probability)
VARIANTS = {
    "eeg_only": (EEGOnly, (1.0, 1.0), 0.3),
    "maskfuse": (MaskFuse, (1.0, 1.0), 0.3),
    "concat": (ConcatFusion, (1.0, 1.0), 0.3),
    "epoch_gate": (EpochGateFusion, (1.0, 1.0), 0.3),
    "side_only": (SideOnly, (1.0, 1.0), 0.3),
    "eeg_motion": (MaskFuse, (1.0, 0.0), 0.3),
    "eeg_pulse": (MaskFuse, (0.0, 1.0), 0.3),
    "no_gate": (lambda: MaskFuse(use_gate=False), (1.0, 1.0), 0.3),
    "no_sensor_dropout": (MaskFuse, (1.0, 1.0), 0.0),
    "eeg_only_matched": (matched_eeg_only, (1.0, 1.0), 0.3),
    "tinysleepnet": (TinySleepNet, (1.0, 1.0), 0.3),
}
MAIN = ("eeg_only", "concat", "maskfuse", "epoch_gate")
ABLATION = ("eeg_only", "maskfuse", "side_only", "eeg_motion", "eeg_pulse", "no_gate", "no_sensor_dropout",
            "tinysleepnet", "eeg_only_matched")
