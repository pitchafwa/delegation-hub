"""Bring the cloud's model data down to this PC (2026-12-01: the daily refresh moved off the laptop, refresh-model.yml).

The live model data now lives in Cloudflare R2 (bucket delegation-hub-data): cloud/data.tar.zst (all of ingest/research/data, about 1.3 GB unpacked,
carried day to day by the cloud refresh) and cloud/dfs.tar.gz (the DFF monitor's logs). The PC's own copy stops moving once the laptop task is off, so run
this BEFORE any local study, check-in or rebuild that reads ingest/research/data (blend_study.py, calibration_check.py, grade_dfs.py, grade_vegas.py ...).
Files in the archives replace the local ones; local files the archives do not hold are left alone. Uses the laptop's own wrangler login.
Run from ingest/:  .venv/Scripts/python research/cloud_data.py pull
"""
import subprocess
import sys
import tarfile
import tempfile
from datetime import datetime
from pathlib import Path

import zstandard

sys.stdout.reconfigure(encoding="utf-8")
R = Path(__file__).resolve().parent
BUCKET = "delegation-hub-data"


def get(key, dest):
    p = subprocess.run(f'npx --yes wrangler r2 object get {BUCKET}/{key} --file "{dest}" --remote', shell=True, capture_output=True, text=True,
                       encoding="utf-8", errors="replace", timeout=1800)
    if p.returncode != 0 or not Path(dest).exists():
        raise SystemExit(f"could not fetch {key}: {(p.stderr or p.stdout).strip()[-300:]}")
    print(f"fetched {key}: {Path(dest).stat().st_size / 1e6:.0f} MB")


def pull():
    with tempfile.TemporaryDirectory() as td:
        td = Path(td)
        get("cloud/data.tar.zst", td / "data.tar.zst")
        with open(td / "data.tar.zst", "rb") as fh, zstandard.ZstdDecompressor().stream_reader(fh) as zr, tarfile.open(fileobj=zr, mode="r|") as tf:
            n = 0
            for m in tf:
                if not (m.name == "data" or m.name.startswith("data/")) or ".." in m.name:
                    continue
                tf.extract(m, R, filter="data")
                n += 1
        print(f"unpacked {n} entries into {R / 'data'}")
        get("cloud/dfs.tar.gz", td / "dfs.tar.gz")
        with tarfile.open(td / "dfs.tar.gz", "r:gz") as tf:
            tf.extractall(R / "data", members=[m for m in tf.getmembers() if m.name.startswith("dfs") and ".." not in m.name], filter="data")
        print("unpacked the DFF logs")
    (R / "data" / "cloud_pull.txt").write_text(datetime.now().isoformat(timespec="seconds"), encoding="utf-8")


if __name__ == "__main__":
    if sys.argv[1:] != ["pull"]:
        raise SystemExit(__doc__)
    pull()
