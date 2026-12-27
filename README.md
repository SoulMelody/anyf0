

|model|author|download url|
|-|-|-|
|crepe\_full|ailia-ai|https://storage.googleapis.com/ailia-models/rvc/crepe.onnx|
|crepe\_tiny|ailia-ai|https://storage.googleapis.com/ailia-models/rvc/crepe_tiny.onnx|
|fcpe|CnChTu|https://github.com/open-ai-tuning/HachiTune/blob/master/models/fcpe.onnx|
|rmvpe|lj1995|https://huggingface.co/lj1995/VoiceConversionWebUI/blob/main/rmvpe.onnx|

## SwiftF0

The `swift` method loads `swift_f0.onnx` directly via ONNX Runtime (no `swift-f0` package required).
Download the weights and license from the official `swift-f0` PyPI wheel with:

```bash
uv run scripts/download_swift.py
```




