"""Download the Tectonic LaTeX engine (single self-contained binary) into ./bin.

Usage: python scripts/install_tectonic.py
Tectonic fetches the LaTeX packages it needs on first compile (network required once).
"""
from __future__ import annotations

import io
import platform
import sys
import tarfile
import zipfile
from pathlib import Path

import requests

ROOT = Path(__file__).resolve().parent.parent
API = "https://api.github.com/repos/tectonic-typesetting/tectonic/releases"


def target() -> str:
    m = platform.machine().lower()
    arch = "aarch64" if m in {"arm64", "aarch64"} else "x86_64"
    if sys.platform.startswith("win"):
        return f"{arch}-pc-windows-msvc"
    if sys.platform == "darwin":
        return f"{arch}-apple-darwin"
    return f"{arch}-unknown-linux-musl"


def main() -> int:
    rels = requests.get(API, timeout=30, headers={"Accept": "application/vnd.github+json"}).json()
    want = target()
    for rel in rels:
        if not rel.get("tag_name", "").startswith("tectonic@"):
            continue
        for a in rel.get("assets", []):
            if want in a["name"] and a["name"].endswith((".zip", ".tar.gz")):
                print(f"Downloading {a['name']} ({rel['tag_name']})")
                data = requests.get(a["browser_download_url"], timeout=300).content
                out = ROOT / "bin"
                out.mkdir(exist_ok=True)
                if a["name"].endswith(".zip"):
                    zipfile.ZipFile(io.BytesIO(data)).extractall(out)
                else:
                    tarfile.open(fileobj=io.BytesIO(data), mode="r:gz").extractall(out, filter="data")
                exe = out / ("tectonic.exe" if sys.platform.startswith("win") else "tectonic")
                if not exe.exists():
                    print("binary not found after extraction", file=sys.stderr)
                    return 1
                exe.chmod(0o755)
                print(f"Installed {exe}")
                return 0
    print(f"No tectonic release asset found for {want}", file=sys.stderr)
    return 1


if __name__ == "__main__":
    sys.exit(main())
