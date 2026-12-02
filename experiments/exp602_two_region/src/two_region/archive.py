"""Publish native recovery state after the training hooks finish."""
import os
import subprocess


def publish(output, step):
    subprocess.run([os.environ["EXP602_UV"], "run", "--no-project", "--isolated", "--with", "boto3==1.44.1",
                    "--python", "3.12", "python", os.environ["EXP602_CHECKPOINT_IO"], str(output),
                    "--step", str(step)], check=True)
