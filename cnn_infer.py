"""CNN pembanding untuk aplikasi, hanya dengan NumPy (tanpa torch, supaya aplikasi ringan).

Bobot dari cnn.export_numpy (cnn.pt -> cnn.npz). Forward pass sama dengan cnn.WheelScanCNN mode eval:
8 konvolusi 3x3 (BatchNorm sudah dilebur) + ReLU, max pool tiap 2 konvolusi, global average pool, linear.
"""
import numpy as np


def _conv3x3(x, w, b):
    """x (C,H,W), w (O,C,3,3), padding 1 -> (O,H,W)."""
    c, h, wd = x.shape
    p = np.pad(x, ((0, 0), (1, 1), (1, 1)))
    cols = np.lib.stride_tricks.sliding_window_view(p, (3, 3), axis=(1, 2))   # (C,H,W,3,3)
    cols = cols.transpose(1, 2, 0, 3, 4).reshape(h * wd, c * 9)
    return (cols @ w.reshape(len(w), -1).T + b).T.reshape(-1, h, wd)


class NumpyCNN:
    def __init__(self, path):
        z = np.load(path)
        self.classes = [str(c) for c in z["classes"]]
        self.mean, self.std = z["mean"], z["std"]
        self.convs = [(z[f"conv{i}_w"], z[f"conv{i}_b"]) for i in range(8)]
        self.fc_w, self.fc_b = z["fc_w"], z["fc_b"]

    def predict_proba(self, rgb_u8):
        x = ((rgb_u8.astype(np.float32) / 255.0 - self.mean) / self.std).transpose(2, 0, 1)
        for i, (w, b) in enumerate(self.convs):
            x = np.maximum(_conv3x3(x, w, b), 0)
            if i % 2 == 1:
                c, h, wd = x.shape
                x = x.reshape(c, h // 2, 2, wd // 2, 2).max(axis=(2, 4))
        logits = self.fc_w @ x.mean(axis=(1, 2)) + self.fc_b
        e = np.exp(logits - logits.max())
        return e / e.sum()
