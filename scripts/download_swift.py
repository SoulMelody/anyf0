# /// script
# requires-python = ">=3.11"
# dependencies = []
# ///
"""Download the SwiftF0 ONNX weights from the official swift-f0 PyPI wheel.

Run with:
    uv run scripts/download_swift.py [output_path]
"""
import argparse
import hashlib
import io
import pathlib
import urllib.request
import zipfile

WHEEL_URL = (
    "https://files.pythonhosted.org/packages/07/21/ac6c76119a776e4281da61e22828f992bb2e34b74edfcd3987dca97a6180/"
    "swift_f0-0.3.0-py3-none-any.whl"
)
WHEEL_SHA256 = "d7240c7c94b1d3e8f0e0cd2701b79be89a0f23a19cd5f944895a6518ecad72f3"
MODEL_SHA256 = "6385e8c2ebc3872e82c9ff5946228de44cd3be77a750ea53698b7dbfe94b0a22"
DEFAULT_OUTPUT = pathlib.Path(__file__).resolve().parent.parent / "swift_f0.onnx"


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", nargs="?", type=pathlib.Path, default=DEFAULT_OUTPUT)
    args = parser.parse_args()
    output: pathlib.Path = args.output

    print(f"Downloading {WHEEL_URL} ...")
    with urllib.request.urlopen(WHEEL_URL, timeout=60) as response:
        wheel_data = response.read()
    digest = hashlib.sha256(wheel_data).hexdigest()
    if digest != WHEEL_SHA256:
        raise RuntimeError(f"Wheel SHA256 mismatch: expected {WHEEL_SHA256}, got {digest}")

    with zipfile.ZipFile(io.BytesIO(wheel_data)) as wheel:
        model_data = wheel.read("swift_f0/model.onnx")
        license_data = wheel.read("swift_f0-0.3.0.dist-info/licenses/LICENSE")
    model_digest = hashlib.sha256(model_data).hexdigest()
    if model_digest != MODEL_SHA256:
        raise RuntimeError(f"Model SHA256 mismatch: expected {MODEL_SHA256}, got {model_digest}")

    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_bytes(model_data)
    license_path = output.with_suffix(".LICENSE.txt")
    license_path.write_bytes(license_data)
    print(f"Saved model to {output.resolve()} (license: {license_path.resolve()})")


if __name__ == "__main__":
    main()
