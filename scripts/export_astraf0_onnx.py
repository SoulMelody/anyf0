"""Export the AstraF0 backbone (mel + network) to ONNX.

The exported model takes a 16 kHz mono waveform and emits 360 pitch-bin
logits per frame; the ±4-bin weighted centroid decode is intentionally done
on the inference side (see anyf0/astraf0.py).

Run with a torch-enabled environment, e.g.
    .export-venv/Scripts/python.exe scripts/export_astraf0_onnx.py out.onnx
"""
import sys
from pathlib import Path

import onnxruntime as ort
import torch
from torch import nn

from astraf0 import AstraF0

SAMPLE_RATE = 16000
N_FFT = 1024
HOP = 160


class AstraF0Onnx(nn.Module):
    def __init__(self, model: AstraF0) -> None:
        super().__init__()
        self.mel = model.mel
        self.network = model.network

    def forward(self, audio: torch.Tensor) -> torch.Tensor:
        # (B, T) @ 16k -> (B, frames, 360) logits
        spec = torch.stft(audio, N_FFT, HOP, window=self.mel.window, return_complex=True)
        magnitude = (spec.real.square() + spec.imag.square() + 1e-6).sqrt()
        mel = (magnitude.transpose(-2, -1) @ self.mel.filters).transpose(-2, -1)
        mel = mel.clamp_min(1e-5).log()
        return self.network(mel)


def export(out_path: Path) -> None:
    model = AstraF0().eval()
    model.requires_grad_(False)
    wrapper = AstraF0Onnx(model).eval()

    torch.onnx.export(
        wrapper,
        (torch.randn(1, SAMPLE_RATE * 10),),
        str(out_path),
        input_names=["audio"],
        output_names=["logits"],
        opset_version=18,
        external_data=False,
        dynamic_shapes={
            "audio": {0: torch.export.Dim("batch"), 1: torch.export.Dim("time")}
        },
    )
    print(f"exported {out_path} ({out_path.stat().st_size / 1e6:.2f} MB)")

    # sanity check against torch on a short clip
    torch.manual_seed(0)
    audio = torch.randn(1, SAMPLE_RATE * 5) * 0.1
    with torch.inference_mode():
        ref = wrapper(audio)
    got = ort.InferenceSession(str(out_path), providers=["CPUExecutionProvider"]).run(
        None, {"audio": audio.numpy()}
    )[0]
    diff = float((ref - got).abs().max())
    print(f"max |torch - onnx| logits: {diff:.3e}")
    if diff > 1e-3:
        raise SystemExit("export mismatch, aborting")


if __name__ == "__main__":
    export(Path(sys.argv[1] if len(sys.argv) > 1 else "astraf0_logits.onnx"))