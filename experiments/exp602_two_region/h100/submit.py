"""Submit a batch-priority H100 smoke or four-device production arm."""
import argparse
import hashlib
import json
import os
from pathlib import Path
import subprocess

import boto3
from botocore.config import Config

IMAGE = "nvcr.io/nvidia/pytorch@sha256:36c950490fed05b87814bd831929ec7dbdd8282d9c21a2f6691836fbeb6054e2"
BUCKET = "marin-us-east-02a"


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("bundle", type=Path)
    parser.add_argument("--launcher", type=Path, required=True, help="Current Marin checkout with Iris installed")
    parser.add_argument("--job-name", required=True)
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--full-arm", choices=("balanced", "proportional", "upstream_only", "cds_only"))
    mode.add_argument("--evaluate-arm", choices=("balanced", "proportional", "upstream_only", "cds_only"))
    mode.add_argument("--resume-job", help="Resume from a prior balanced smoke job's update-10 archive")
    args = parser.parse_args()
    storage_args = dict(region_name="US-EAST-02A", aws_access_key_id=os.environ["CW_KEY_ID"],
                        aws_secret_access_key=os.environ["CW_KEY_SECRET"], config=Config(s3={"addressing_style": "virtual"}))
    remote = boto3.client("s3", endpoint_url="https://cwobject.com", **storage_args)
    with args.bundle.open("rb") as src:
        checksum = hashlib.file_digest(src, "sha256").hexdigest()
    key = f"marin/experiments/issue-602/inputs/{checksum}.tar.gz"
    from botocore.exceptions import ClientError
    try:
        staged = remote.head_object(Bucket=BUCKET, Key=key)
    except ClientError as exc:
        if exc.response["ResponseMetadata"]["HTTPStatusCode"] != 404:
            raise
        remote.upload_file(str(args.bundle), BUCKET, key, ExtraArgs={"Metadata": {"sha256": checksum}})
    else:
        if staged.get("Metadata", {}).get("sha256") != checksum:
            raise ValueError(f"Existing bundle metadata disagrees at {key}")
    assert remote.head_object(Bucket=BUCKET, Key=key)["ContentLength"] == args.bundle.stat().st_size
    internal = boto3.client("s3", endpoint_url="http://cwlota.com", **storage_args)
    env = dict(os.environ, INPUT_URL=internal.generate_presigned_url("get_object", Params={"Bucket": BUCKET, "Key": key}, ExpiresIn=604800))
    dest = f"marin/experiments/issue-602/{args.job_name}"
    receipt = dict(job="/jk/" + args.job_name, priority="batch", model_parameters=1120767360,
                   input_key=key, sha256=checksum, output=f"s3://{BUCKET}/{dest}", image=IMAGE)
    resume_env = []
    if args.resume_job:
        resume_key = f"marin/experiments/issue-602/{args.resume_job}/checkpoint-9.tar"
        digest = remote.head_object(Bucket=BUCKET, Key=resume_key)["Metadata"]["sha256"]
        receipt["resume_checkpoint"] = {"key": resume_key, "sha256": digest}
        resume_env = ["-e", "RESUME_KEY", resume_key, "-e", "RESUME_SHA256", digest]
    devices, cpu, memory, disk, script = 1, "12", "128GB", "200GB", "run.sh"
    if args.full_arm:
        devices, cpu, memory, disk, script = 4, "44", "384GB", "350GB", "run_full.sh"
        source = Path(__file__).resolve().parent
        receipt.update(arm=args.full_arm, h100s=devices, updates=11000, global_batch=8192,
                       per_device_microbatch=32, sequence_length=256, full_input_manifest_sha256=
                       hashlib.sha256((source / "shards.json").read_bytes()).hexdigest(),
                       experiment_commit=subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=source, text=True).strip())
        resume_env = ["-e", "ARM", args.full_arm]
    if args.evaluate_arm:
        script = "run_eval.sh"
        receipt.update(arm=args.evaluate_arm, model_parameters=1120772224, h100s=1, split="train", score="minus_llr_avg",
                       experiment_commit=subprocess.check_output(
                           ["git", "rev-parse", "HEAD"], cwd=Path(__file__).parent, text=True).strip())
        resume_env = ["-e", "ARM", args.evaluate_arm]
    cmd = [str(args.launcher/".venv/bin/iris"), "--config", str(args.launcher/"lib/iris/config/marin.yaml"),
           "job", "run", "--target-cluster", "cw-us-east-02a", "--priority", "batch", "--enable-extra-resources",
           "--gpu", f"H100x{devices}", "--cpu", cpu, "--memory", memory, "--disk", disk, "--task-image", IMAGE,
           "--no-sync", "--max-retries", "0", "--no-wait", "--user", "jk", "--job-name", args.job_name,
           "--secret-behavior", "isolate", "--secret", "INPUT_URL", "env:INPUT_URL",
           "--secret", "CW_KEY_ID", "env:CW_KEY_ID", "--secret", "CW_KEY_SECRET", "env:CW_KEY_SECRET",
           "-e", "INPUT_SHA256", checksum, "-e", "OUTPUT_KEY", dest, *resume_env, "--", "bash", script]
    subprocess.run(cmd, env=env, cwd=Path(__file__).resolve().parent, check=True)
    remote.put_object(Bucket=BUCKET, Key=f"{dest}/submission.json", Body=json.dumps(receipt, indent=2).encode())
    print(json.dumps(receipt, indent=2))


if __name__ == "__main__":
    main()
