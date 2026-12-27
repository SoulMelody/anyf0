# AstraF0 ONNX 导出与推理

astraf0 0.1.0 的 PyPI 包只随带 `astraf0.pt`（PyTorch 权重），不含 ONNX 模型。
由于项目只依赖 onnxruntime，需要把 PyTorch 图导出为 ONNX。

## 1. 导出

导出需要一个带 torch 的环境（本项目的运行环境不含 torch）：

```bash
uv venv .export-venv --python 3.12
uv pip install --python .export-venv/Scripts/python.exe \
    torch --index-url https://download.pytorch.org/whl/cpu
uv pip install --python .export-venv/Scripts/python.exe astraf0 onnx onnxscript
```

然后执行（脚本见 `scripts/export_astraf0_onnx.py`）：

```bash
.export-venv/Scripts/python.exe scripts/export_astraf0_onnx.py astraf0_logits.onnx
```

得到 `astraf0_logits.onnx`（4.97 MB，单文件，仅网络部分），输入 `(batch, time)` @16k，
输出 `(batch, frames, 360)` 的 logits。导出脚本已设 `external_data=False`，
不要用默认值——默认会把权重拆到 `.onnx.data`，分发时容易漏文件。

导出时要点：

- 必须把 `AstraF0.mel` 与 `network` 单独导出，`forward` 里按 16 秒分 chunk 的
  循环会让图失去动态时间轴；mel 前端用 `torch.stft`，其 `prepare` 里的
  `samples // HOP + 1` 会在动态导出时报 shape 推断冲突，因此这里直接展开
  `resample -> stft -> magnitude -> mel`。
- **不要**把 `_decode` 也一起导出。`torch.onnx` 导出器在把
  `cents[idx]` / `gather` 翻成 `GatherND` 时会生成错误的索引张量（把
  360 长度的 cents 展平成 9009 长度再 gather），导致 f0 错误而 confidence
  仍正确，很难查。logits 在 ONNX 与 torch 间最大误差约 1e-5，足够精确。
- 解码（±4 窗加权质心 + confidence）在推理侧用 NumPy 完成，代价可忽略。

## 2. 推理

`anyf0/astraf0.py` 提供 `AstraF0ONNX`，与 `F0Extractor` 其他 method 一致：

```python
from anyf0.f0_extractor import F0Extractor
f0 = F0Extractor(path, method="astraf0", f0_min=50, f0_max=1600).extract_f0()
```

返回的是 Hz（`extract_f0` 统一转 cents），未成帧置 0，置信度低于
`threshold`（默认 0.06）时为 0。注意模型原生支持 32.7–1975.5 Hz，
`f0_min/f0_max` 只是裁剪，不会改变模型输出范围。