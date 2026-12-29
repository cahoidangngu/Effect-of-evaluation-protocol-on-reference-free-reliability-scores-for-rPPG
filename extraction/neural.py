from __future__ import annotations

from typing import Any, Dict

import numpy as np

from core import config

from .face_detection import add_toolbox_to_path
from .postprocess import postprocess

FACTORIZATION = {
    "FRAME_NUM": 160,
    "MD_TYPE": "NMF",
    "MD_FSAM": True,
    "MD_R": 1,
    "MD_S": 1,
    "MD_STEPS": 3,
    "MD_RESIDUAL": True,
    "MD_INFERENCE": True,
}
VIDEO_ARCHITECTURES = ("FactorizePhys", "PhysNet", "iBVPNet")
NEEDS_EXTRA_FRAME = ("FactorizePhys", "iBVPNet")  # their trainers append the last frame


def normalise(crops: np.ndarray, kind: str) -> np.ndarray:
    if kind == "Raw":
        return crops
    if kind == "DiffNormalized":
        out = np.zeros_like(crops, dtype=np.float32)
        out[:-1] = (crops[1:] - crops[:-1]) / (crops[1:] + crops[:-1] + 1e-7)
        std = np.std(out[:-1])
        out[:-1] = out[:-1] / std if std > 0 else out[:-1]
    else:
        out = crops.copy()
        out = out - np.mean(out)
        std = np.std(out)
        out = out / std if std > 0 else out
    out[np.isnan(out)] = 0
    return out


def build(name: str, spec: Dict[str, Any], device: str) -> Any:
    import torch

    add_toolbox_to_path()
    architecture, chunk = spec["architecture"], spec["chunk"]
    if architecture == "FactorizePhys":
        from neural_methods.model.FactorizePhys.FactorizePhys import FactorizePhys

        net = FactorizePhys(frames=chunk, md_config=FACTORIZATION, in_channels=3, dropout=0.1, device=device)
    elif architecture == "PhysNet":
        from neural_methods.model.PhysNet import PhysNet_padding_Encoder_Decoder_MAX

        net = PhysNet_padding_Encoder_Decoder_MAX(frames=chunk)
    elif architecture == "iBVPNet":
        from neural_methods.model.iBVPNet import iBVPNet

        net = iBVPNet(frames=chunk, in_channels=3)
    elif architecture == "EfficientPhys":
        from neural_methods.model.EfficientPhys import EfficientPhys

        net = EfficientPhys(frame_depth=spec["frame_depth"], img_size=spec["size"])
    else:
        raise ValueError(f"unknown architecture {architecture}")
    checkpoint = config.TOOLBOX_DIR / spec["checkpoint"]
    state = torch.load(checkpoint, map_location="cpu", weights_only=True)
    state = {key.replace("module.", ""): value for key, value in state.items()}
    # the FactorizePhys checkpoints hold extra FSAM entries, so they are loaded without strict matching
    net.load_state_dict(state, strict=architecture != "FactorizePhys")
    return net.to(device).eval()


def _forward(net: Any, spec: Dict[str, Any], chunk: np.ndarray, device: str) -> np.ndarray:
    import torch

    architecture, length = spec["architecture"], chunk.shape[0]
    with torch.inference_mode():
        if architecture in VIDEO_ARCHITECTURES:
            x = torch.from_numpy(np.ascontiguousarray(chunk.transpose(3, 0, 1, 2)))[None].float().to(device)
            if architecture in NEEDS_EXTRA_FRAME:
                x = torch.cat((x, x[:, :, -1:, :, :]), dim=2)
        else:  # EfficientPhys takes frames as a batch, a multiple of frame_depth plus one
            x = torch.from_numpy(np.ascontiguousarray(chunk.transpose(0, 3, 1, 2))).float().to(device)
            x = x[: (x.shape[0] // spec["frame_depth"]) * spec["frame_depth"]]
            x = torch.cat((x, x[-1:, :, :, :]), 0)
        out = net(x)
        out = out[0] if isinstance(out, (tuple, list)) else out
        flat = out.detach().float().cpu().reshape(-1).numpy()
    if architecture in VIDEO_ARCHITECTURES:
        flat = flat[:length]
    return np.asarray(flat, dtype=np.float64)


def run_neural(net: Any, spec: Dict[str, Any], crops: np.ndarray, device: str) -> np.ndarray:
    data = np.concatenate([normalise(crops, kind) for kind in spec["inputs"]], axis=-1)
    chunk = spec["chunk"]
    outputs = [_forward(net, spec, data[i * chunk : (i + 1) * chunk], device) for i in range(len(data) // chunk)]
    raw = np.concatenate(outputs) if outputs else np.zeros(0)
    if len(raw) < 9:
        raise ValueError(f"recording shorter than one chunk of {chunk} frames")
    return postprocess(raw, spec["derivative"])
