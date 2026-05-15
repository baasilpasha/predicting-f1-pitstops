from __future__ import annotations

import shutil
import subprocess
import sys
from pathlib import Path


BASE_DIR = Path(__file__).resolve().parent
CAMPAIGN = BASE_DIR / "campaign.py"
CONFIG = BASE_DIR / "campaign_config.yaml"


def run(cmd: list[str]) -> None:
    print("+", " ".join(cmd), flush=True)
    subprocess.run(cmd, check=True)


def main() -> None:
    run([sys.executable, str(CAMPAIGN), "--config", str(CONFIG), "audit"])
    run([sys.executable, str(CAMPAIGN), "--config", str(CONFIG), "run"])
    run([sys.executable, str(CAMPAIGN), "--config", str(CONFIG), "blend"])
    run([sys.executable, str(CAMPAIGN), "--config", str(CONFIG), "stack"])
    run([sys.executable, str(CAMPAIGN), "--config", str(CONFIG), "report"])
    out = Path("outputs")
    if Path("artifacts.zip").exists():
        raise FileExistsError("artifacts.zip already exists")
    shutil.make_archive("artifacts", "zip", out)
    print("Wrote artifacts.zip", flush=True)


if __name__ == "__main__":
    main()
