import subprocess
import sys

EPOCHS = "15"
EXPERIMENTS = [
    ("exp-baseline",    []),
    ("exp-hidden-32",   ["--hidden-size", "32"]),
    ("exp-hidden-128",  ["--hidden-size", "128"]),
    ("exp-layers-1",    ["--num-layers", "1"]),
    ("exp-layers-3",    ["--num-layers", "3"]),
    ("exp-dropout-0.1", ["--dropout", "0.1"]),
    ("exp-dropout-0.3", ["--dropout", "0.3"]),
    ("exp-lr-5e-4",     ["--lr", "5e-4"]),
    ("exp-lr-2e-3",     ["--lr", "2e-3"]),
]

for name, flags in EXPERIMENTS:
    print(f"\n===== {name} =====", flush=True)
    cmd = [sys.executable, "-m", "src.train", "--run-name", name, "--epochs", EPOCHS, *flags]
    result = subprocess.run(cmd)
    if result.returncode != 0:
        print(f"{name} failed (exit code {result.returncode}), continuing with the next run")