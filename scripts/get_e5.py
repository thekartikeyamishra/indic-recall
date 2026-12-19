"""Download multilingual-e5-small (ONNX, 118 MB), the CPU stand-in model, and verify it."""

import hashlib
import io
import sys
import tarfile
from pathlib import Path

import httpx

URL = "https://registry.npmjs.org/dsh-plugin-discover-model/-/dsh-plugin-discover-model-0.1.0.tgz"
FILES = {
    "model_quantized.onnx": "f80102d3f2a1229f387d3c81909990d8945513e347b0eab049f7de3c6f98c193",
    "tokenizer.json": "0b44a9d7b51c3c62626640cda0e2c2f70fdacdc25bbbd68038369d14ebdf4c39",
}


def main() -> int:
    target = Path("models/e5-small")
    print("downloading, about 100 MB ...")
    reply = httpx.get(URL, timeout=300, follow_redirects=True)
    reply.raise_for_status()
    target.mkdir(parents=True, exist_ok=True)
    with tarfile.open(fileobj=io.BytesIO(reply.content)) as archive:
        for name, expected in FILES.items():
            member = archive.extractfile(f"package/{name}")
            data = member.read() if member else b""
            if hashlib.sha256(data).hexdigest() != expected:
                print(f"error: {name} does not match its checksum", file=sys.stderr)
                return 1
            (target / name).write_bytes(data)
    print(f"saved to {target}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
