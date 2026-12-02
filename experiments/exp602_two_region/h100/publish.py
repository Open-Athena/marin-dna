"""Upload smoke artifacts and recover its midpoint archive."""
import hashlib
import os
from pathlib import Path
import sys
import tarfile

from storage import bucket, client, prefix, upload

if sys.argv[1] == "--fetch-resume":
    dest = Path(sys.argv[2])
    archive = dest / "checkpoint-9.tar"
    client.download_file(bucket, os.environ["RESUME_KEY"], str(archive))
    with archive.open("rb") as stream:
        if hashlib.file_digest(stream, "sha256").hexdigest() != os.environ["RESUME_SHA256"]:
            raise ValueError("Resume archive checksum mismatch")
    with tarfile.open(archive) as packed:
        packed.extractall(dest, filter="data")
    archive.unlink()
    sys.exit(0)

for filename in sys.argv[1:]:
    path = Path(filename)
    upload(path, f"{prefix}/{path.name}")
