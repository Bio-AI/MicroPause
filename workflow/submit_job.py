#!/usr/bin/env python

"""Submit a MicroPause workflow script through Slurm."""

import argparse
import os
import shlex
import subprocess
import sys
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
WORKFLOW = REPO / "workflow"

parser = argparse.ArgumentParser(description=__doc__)
parser.add_argument(
    "--submit",
    action="store_true",
    help="Submit the job instead of previewing the command.",
)
parser.add_argument("script")
parser.add_argument("args", nargs=argparse.REMAINDER)

args = parser.parse_args()

script = (REPO / args.script).resolve()

if WORKFLOW not in script.parents:
    sys.exit("ERROR: Script must be inside workflow/.")

if not script.is_file():
    sys.exit(f"ERROR: Missing script: {script}")

text = script.read_text()

if "sbatch --parsable" in text:
    sys.exit(
        "ERROR: Use the training script's own submission interface."
    )

options = []
output = None
required_env = None

for line in text.splitlines():

    if line.startswith("# Required Conda environment:"):
        required_env = line.split(":", 1)[1].strip()

    if not line.startswith("#SBATCH "):
        continue

    directive = line[len("#SBATCH "):].strip()

    if directive.startswith("--output="):
        output = directive.split("=", 1)[1]
    else:
        options.extend(shlex.split(directive))

if not options:
    sys.exit("ERROR: No Slurm resource settings found.")

if script.suffix == ".sh":

    species_dir = script.relative_to(WORKFLOW).parts[0]

    required_env = (
        "ruiyan"
        if species_dir in {"01_ecoli", "02_bsub"}
        else "ai"
    )

    command = ["bash", str(script)]

elif script.suffix == ".py":

    command = [sys.executable, "-B", str(script)]

else:
    sys.exit("ERROR: Unsupported script type.")

if required_env:

    prefix = os.environ.get("CONDA_PREFIX", "")

    if not prefix or Path(prefix).name != required_env:
        sys.exit(f"ERROR: Activate {required_env} first.")

if output is None:
    output = str(
        script.parent.parent
        / "00_logs"
        / f"{script.stem}_%j.log"
    )

log_path = (REPO / output).resolve()

if REPO not in log_path.parents:
    sys.exit("ERROR: Log path must be inside repository.")

command.extend(args.args)

sbatch = [
    "sbatch",
    *options,
    f"--chdir={REPO}",
    "--export=ALL",
    f"--output={log_path}",
    "--wrap=exec " + shlex.join(command),
]

env = os.environ.copy()
env["MICROPAUSE_ROOT"] = str(REPO)

print("Repository:", REPO)
print("Script:", script.relative_to(REPO))
print("Environment:", required_env or "current")
print("Partition:", env.get("SBATCH_PARTITION", "default"))
print("Log:", log_path)
print("Command:", shlex.join(sbatch))

if args.submit:

    log_path.parent.mkdir(parents=True, exist_ok=True)

    subprocess.run(
        sbatch,
        env=env,
        check=True,
    )

else:
    print("DRY RUN: No job submitted.")
