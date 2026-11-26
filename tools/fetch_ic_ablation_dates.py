"""IFS-ENS perturbed analyses for the 4 ablation initialisations (revision 1).

The production IC store (`/capstor/store/cscs/swissai/ab016/IFS/ifs_analysis_perturbed_ic.zarr`) only
covers the production months. This runs the same MARS downloader
(`ab016/IFS/tools/repo-download-ifs/download_ic_perturbed.py`, type=pf step=0, 50 members, 13 pressure
levels + 8 surface fields, 0.25 deg) for the ablation inits 2023-05-15, 2023-08-15, 2024-02-15 and
2024-11-15 at 00 UTC plus 18 UTC the day before (input time of the two-step models), into a separate store.
Afterwards the variables are renamed to the CF long names of the production store; tools/fill_ic_perturbed_levels.py
then fills 150 and 600 hPa in log-pressure where they are missing (for these dates MARS returns all 13 levels,
so it writes nothing).

Usage (compute node, needs ~/.ecmwfapirc and SSL_CERT_FILE):
    python tools/fetch_ic_ablation_dates.py download --out-zarr <store>
    python tools/fetch_ic_ablation_dates.py rename --out-zarr <store>
"""

from __future__ import annotations

import importlib.util
import json
import sys
from datetime import datetime, timedelta
from pathlib import Path

DOWNLOADER = (
    "/capstor/store/cscs/swissai/ab016/IFS/tools/repo-download-ifs/download_ic_perturbed.py"
)
ABLATION_INITS = ["2023-05-15", "2023-08-15", "2024-02-15", "2024-11-15"]
CF = {
    "t": "temperature",
    "u": "u_component_of_wind",
    "v": "v_component_of_wind",
    "q": "specific_humidity",
    "z": "geopotential",
    "w": "vertical_velocity",
    "msl": "mean_sea_level_pressure",
    "2t": "2m_temperature",
    "10u": "10m_u_component_of_wind",
    "10v": "10m_v_component_of_wind",
    "100u": "100m_u_component_of_wind",
    "100v": "100m_v_component_of_wind",
    "sp": "surface_pressure",
    "tcwv": "total_column_water_vapour",
}


def init_times() -> list[datetime]:
    out = []
    for d in ABLATION_INITS:
        t0 = datetime.fromisoformat(d)
        out += [t0 - timedelta(hours=6), t0]
    return out


def download(argv: list[str]) -> int:
    spec = importlib.util.spec_from_file_location("download_ic_perturbed", DOWNLOADER)
    dl = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(dl)
    dl.build_init_times = init_times
    sys.argv = [DOWNLOADER, *argv]
    return dl.main()


def rename(store: Path) -> int:
    """Rename the GRIB short-name arrays to CF long names (directory rename in the zarr v3 store)."""
    for short, long in CF.items():
        src, dst = store / short, store / long
        if src.exists() and not dst.exists():
            src.rename(dst)
            meta = json.loads((dst / "zarr.json").read_text())
            meta.setdefault("attributes", {})["grib_short_name"] = short
            (dst / "zarr.json").write_text(json.dumps(meta, indent=2))
    missing = [v for v in CF.values() if not (store / v).exists()]
    print(f"renamed; missing: {missing}")
    return 1 if missing else 0


if __name__ == "__main__":
    cmd, rest = sys.argv[1], sys.argv[2:]
    if cmd == "download":
        sys.exit(download(rest))
    store = Path(rest[rest.index("--out-zarr") + 1])
    sys.exit(rename(store))
