"""Download the checksum-pinned experiment bundle without logging its signed URL."""
import hashlib
import os
from pathlib import Path
import shutil
import tarfile
from urllib.request import urlopen

secret_dir = Path(os.getenv("RIGGING_SECRETS_DIR", "/run/rigging/secrets"))
with urlopen((secret_dir / "INPUT_URL").read_text().strip(), timeout=120) as src, open("bundle.tar.gz", "wb") as dst:
    shutil.copyfileobj(src, dst)
with open("bundle.tar.gz", "rb") as src:
    assert hashlib.file_digest(src, "sha256").hexdigest() == os.environ["INPUT_SHA256"]
with tarfile.open("bundle.tar.gz") as archive:
    archive.extractall(filter="data")
