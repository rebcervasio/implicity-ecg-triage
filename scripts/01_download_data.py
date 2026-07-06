#!/usr/bin/env python3
"""Download PhysioNet ECG databases used by this project.

Usage:
    python scripts/01_download_data.py --source mitbih_afdb
    python scripts/01_download_data.py --source ltafdb
    python scripts/01_download_data.py --source icentia11k --max-records 200

Notes
-----
* MIT-BIH AFDB (~25 records) and LTAFDB are small and download in minutes.
* Icentia11k is very large (11k patients). Use --max-records to grab a subset
  for a weekend run; the full set is best pulled with the PhysioNet client.
* If you skip this entirely, the pipeline falls back to synthetic data so the
  demo still runs (see configs: data.use_synthetic_if_missing).
"""
import argparse
from pathlib import Path

# PhysioNet slugs for wfdb.dl_database
PHYSIONET_SLUGS = {
    "mitbih_afdb": "afdb",                     # MIT-BIH Atrial Fibrillation DB
    "ltafdb": "ltafdb",                        # Long-Term AF DB
    "icentia11k": "icentia11k-continuous-ecg/1.0",
}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--source", required=True, choices=list(PHYSIONET_SLUGS))
    ap.add_argument("--root", default="data")
    ap.add_argument("--max-records", type=int, default=None,
                    help="Only fetch the first N records (Icentia11k is huge).")
    args = ap.parse_args()

    try:
        import wfdb
    except ImportError:
        raise SystemExit("Please `pip install wfdb` to download real data.")

    slug = PHYSIONET_SLUGS[args.source]
    dest = Path(args.root) / args.source
    dest.mkdir(parents=True, exist_ok=True)

    print(f"Downloading {args.source} ({slug}) -> {dest}")
    records = wfdb.get_record_list(slug)
    if args.max_records:
        records = records[: args.max_records]
        print(f"Limiting to first {len(records)} records.")

    wfdb.dl_database(slug, str(dest), records=records)
    # Write a RECORDS index so the loader can enumerate them.
    (dest / "RECORDS").write_text("\n".join(r.split("/")[-1] for r in records))
    print(f"Done. {len(records)} records in {dest}")


if __name__ == "__main__":
    main()
