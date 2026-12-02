"""Archive outputs to the experiment prefix, recording hashes for offline validation."""
from contextlib import closing
import hashlib
import json
import os
from pathlib import Path

import boto3
from botocore.config import Config

root = Path(os.getenv("RIGGING_SECRETS_DIR", "/run/rigging/secrets"))
client = boto3.client("s3", endpoint_url="http://cwlota.com", region_name="US-EAST-02A",
                      aws_access_key_id=(root / "CW_KEY_ID").read_text().strip(),
                      aws_secret_access_key=(root / "CW_KEY_SECRET").read_text().strip(),
                      config=Config(s3={"addressing_style": "virtual"}))
bucket = "marin-us-east-02a"
prefix = os.environ["OUTPUT_KEY"]


def upload(path: Path, key: str):
    with path.open("rb") as stream:
        digest = hashlib.file_digest(stream, "sha256").hexdigest()
    client.upload_file(str(path), bucket, key, ExtraArgs={"Metadata": {"sha256": digest}})
    head = client.head_object(Bucket=bucket, Key=key)
    if head["ContentLength"] != path.stat().st_size:
        raise IOError(f"Uploaded size mismatch for {key}")
    observed = head.get("Metadata", {}).get("sha256")
    if observed is None:
        # The worker's LOTA endpoint can omit user metadata on HEAD.
        with closing(client.get_object(Bucket=bucket, Key=key)["Body"]) as body:
            h = hashlib.sha256()
            for chunk in body.iter_chunks(8 * 1024 * 1024):
                h.update(chunk)
            observed = h.hexdigest()
    if observed != digest:
        raise IOError(f"Uploaded checksum mismatch for {key}")
    record = {"key": key, "bytes": path.stat().st_size, "sha256": digest}
    print(json.dumps(record), flush=True)
    return record
