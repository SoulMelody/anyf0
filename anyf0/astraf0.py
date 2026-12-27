# ONNX inference wrapper for AstraF0
#
# The exported graph (see scripts/export_astraf0_onnx.py) contains only the
# mel front end and the LynxNet2 backbone. The FCPE-style decoding (weighted
# centroid over +-4 bins around the argmax) is done here with NumPy: exporting
# it through torch.onnx produces incorrect GatherND indices for this pattern.
import pathlib

import numpy as np
import onnxruntime as ort
from jaxtyping import Float

CENTS = 2051.148681640625 + 19.777587890625 * np.arange(360)
OFFSETS = np.arange(-4, 5)


class AstraF0ONNX:
    def __init__(
        self,
        model_path: str | pathlib.Path | None = None,
        providers: list[str] | None = None,
    ):
        if model_path is None:
            model_path = pathlib.Path(__file__).resolve().parent.parent / "astraf0_logits.onnx"
        if providers is None:
            providers = ["CPUExecutionProvider"]
        self.session = ort.InferenceSession(str(model_path), providers=providers)

    def decode(self, logits: Float[np.ndarray, " F 360"]) -> tuple[Float[np.ndarray, " F"], Float[np.ndarray, " F"]]:
        prob = 1.0 / (1.0 + np.exp(-logits))
        confidence = prob.max(axis=-1)
        peak = prob.argmax(axis=-1)
        idx = np.clip(peak[..., None] + OFFSETS, 0, len(CENTS) - 1)
        weights = np.take_along_axis(prob, idx, axis=-1)
        cents = (weights * CENTS[idx]).sum(axis=-1) / np.maximum(weights.sum(axis=-1), 1e-8)
        f0 = 10.0 * np.exp2(cents / 1200.0)
        return f0, confidence

    def __call__(
        self,
        x: Float[np.ndarray, " T"],
        threshold: float = 0.06,
        hop_size: int | None = None,
    ) -> Float[np.ndarray, " F"]:
        raw = self.session.run(None, {"audio": np.asarray(x, dtype=np.float32)[None]})
        logits = np.asarray(raw[0])
        f0, confidence = self.decode(logits[0])
        f0 = np.where(confidence > threshold, f0, 0.0)
        if hop_size is not None and hop_size != 160:
            # AstraF0 emits one frame per 10 ms (hop 160 @ 16 kHz); resample to
            # the caller's frame grid (frame centres at (i + 0.5) * hop).
            n = x.shape[0] // hop_size
            src_t = (np.arange(len(f0)) + 0.5) * 0.01
            dst_t = (np.arange(n) + 0.5) * (hop_size / 16000.0)
            f0 = np.interp(dst_t, src_t, f0, left=0.0, right=0.0)
        return f0