"""Archive outputs to the experiment prefix, recording hashes for offline validation."""
import hashlib
import json
import os
from pathlib import Path
import sys

import boto3
from botocore.config import Config

root = Path(os.getenv("RIGGING_SECRETS_DIR", "/run/rigging/secrets"))
client = boto3.client("s3", endpoint_url="http://cwlota.com", region_name="US-EAST-02A",
                      aws_access_key_id=(root / "CW_KEY_ID").read_text().strip(),
                      aws_secret_access_key=(root / "CW_KEY_SECRET").read_text().strip(),
                      config=Config(s3={"addressing_style": "virtual"}))
bucket = "marin-us-east-02a"
prefix = os.environ["OUTPUT_KEY"]
for filename in sys.argv[1:]:
    path = Path(filename)
    with path.open("rb") as stream:
        digest = hashlib.file_digest(stream, "sha256").hexdigest()
    key = f"{prefix}/{path.name}"
    client.upload_file(str(path), bucket, key, ExtraArgs={"Metadata": {"sha256": digest}})
    head = client.head_object(Bucket=bucket, Key=key)
    assert head["ContentLength"] == path.stat().st_size and head["Metadata"]["sha256"] == digest
    print(json.dumps({"key": key, "bytes": path.stat().st_size, "sha256": digest}), flush=True)
