from __future__ import annotations

import shutil
import subprocess
import sys
from pathlib import Path


def run(cmd: list[str]) -> None:
    print("+", " ".join(cmd), flush=True)
    subprocess.run(cmd, check=True)


def main() -> None:
    cfg = Path("campaign_config.yaml")
    run([sys.executable, "campaign.py", "--config", str(cfg), "audit"])
    run([sys.executable, "campaign.py", "--config", str(cfg), "run"])
    run([sys.executable, "campaign.py", "--config", str(cfg), "blend"])
    run([sys.executable, "campaign.py", "--config", str(cfg), "stack"])
    run([sys.executable, "campaign.py", "--config", str(cfg), "report"])
    out = Path("outputs")
    if Path("artifacts.zip").exists():
        raise FileExistsError("artifacts.zip already exists")
    shutil.make_archive("artifacts", "zip", out)
    print("Wrote artifacts.zip", flush=True)


if __name__ == "__main__":
    main()
