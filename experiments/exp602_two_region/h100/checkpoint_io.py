"""Archive completed training state and restore the last committed archive on eviction."""
import argparse
import hashlib
import json
from pathlib import Path
import tarfile
import shutil

from botocore.exceptions import ClientError
from storage import bucket, client, prefix, upload


def latest():
    try:
        obj = client.get_object(Bucket=bucket, Key=f"{prefix}/resume.json")
    except ClientError as exc:
        if exc.response["Error"]["Code"] in {"NoSuchKey", "404", "NotFound"}:
            return None
        raise
    return json.loads(obj["Body"].read())


def save(out, step):
    previous = latest()
    if previous and previous["step"] >= step:
        return
    native = Path("native", f"step-{step}")
    meta = json.loads((out / native / "metadata.json").read_text())
    if meta["step"] != step:
        raise ValueError("Checkpoint label mismatch")
    folders = [native]
    if not meta["is_temporary"]:
        hf = Path("hf", f"step-{step}")
        if not (out / hf / "config.json").is_file() or not list((out / hf).glob("*.safetensors")):
            raise FileNotFoundError(f"Missing HF model at {hf}")
        folders.append(hf)
        name = f"checkpoint-{step}.tar"
    else:
        # Rotate two recovery slots so an interrupted upload preserves the last committed archive.
        name = "recovery-b.tar" if previous and previous["key"].endswith("/recovery-a.tar") else "recovery-a.tar"
    archive = out / name
    with tarfile.open(archive, "w") as packed:
        for folder in folders:
            packed.add(out / folder, arcname=str(folder))
    record = upload(archive, f"{prefix}/{name}")
    record["step"] = step
    client.put_object(Bucket=bucket, Key=f"{prefix}/resume.json", Body=json.dumps(record).encode())
    archive.unlink()
    logs = sorted(out.glob("train-*.log"))
    if logs:
        snapshot = out / "progress.log"
        shutil.copyfile(logs[-1], snapshot)
        upload(snapshot, f"{prefix}/progress.log")


def restore(out):
    record = latest()
    if record is None:
        print("Starting fresh", flush=True)
        return
    archive = out / "restore.tar"
    client.download_file(bucket, record["key"], str(archive))
    with archive.open("rb") as handle:
        if hashlib.file_digest(handle, "sha256").hexdigest() != record["sha256"]:
            raise ValueError("Recovery archive checksum mismatch")
    with tarfile.open(archive) as packed:
        packed.extractall(out, filter="data")
    archive.unlink()
    print(f"Recovered {record['key']} at update {record['step'] + 1}", flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    parser.add_argument("--step", type=int)
    args = parser.parse_args()
    if args.step is None:
        restore(args.output)
    else:
        save(args.output, args.step)
