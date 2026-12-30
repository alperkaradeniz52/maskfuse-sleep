"""Quick checks without data: python tests/test_models.py"""
import os
import sys

import torch

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
from maskfuse.models import VARIANTS, EEGOnly, MaskFuse, count_parameters  # noqa: E402

B, T = 2, 6


def batch(mask):
    torch.manual_seed(0)
    return {"E": torch.randn(B, T, 3, 3000), "M": torch.randn(B, T, 6, 960), "H": torch.randn(B, T, 960),
            "FE": torch.zeros(B, T, 22), "mask": torch.tensor(mask).expand(B, T, 2)}


def test_shapes():
    for name, (build, _, _) in VARIANTS.items():
        assert build().eval()(batch([1.0, 1.0]))["out"].shape == (B, T, 5), name


def test_parameter_counts():
    assert count_parameters(MaskFuse()) == 1_632_514
    assert count_parameters(EEGOnly()) == 898_982
    assert count_parameters(VARIANTS["eeg_only_matched"][0]()) == 1_635_374
    assert count_parameters(VARIANTS["tinysleepnet"][0]()) == 1_529_221
    assert count_parameters(VARIANTS["side_only"][0]()) == 361_111


def test_absent_sensors_have_no_influence():
    net = MaskFuse().eval()
    a = batch([0.0, 0.0])
    b = dict(a, M=torch.randn(B, T, 6, 960) * 5, H=torch.randn(B, T, 960) * 5)
    out = net(a)
    assert torch.allclose(out["out"], net(b)["out"], atol=1e-5)
    assert out["gate"].abs().max() == 0


if __name__ == "__main__":
    for name, f in list(globals().items()):
        if name.startswith("test_"):
            f()
            print("ok", name)
