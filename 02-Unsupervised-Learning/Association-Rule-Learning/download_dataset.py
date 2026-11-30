"""
Download the UCI Online Retail dataset and save it as data/online_retail.xlsx.

    python download_dataset.py

Source : https://archive.ics.uci.edu/dataset/352/online+retail
Licence: CC BY 4.0 (cite: Chen, D. (2015). Online Retail [Dataset]. UCI Machine Learning Repository.)

If the automatic download fails (firewall, offline, site change), download the zip in a
browser from the page above, extract 'Online Retail.xlsx' and save it as data/online_retail.xlsx.
No substitute data is ever created.
"""
import io
import sys
import urllib.request
import zipfile
from pathlib import Path

URL = "https://archive.ics.uci.edu/static/public/352/online+retail.zip"
PAGE = "https://archive.ics.uci.edu/dataset/352/online+retail"
TARGET = Path("data/online_retail.xlsx")


def main():
    TARGET.parent.mkdir(parents=True, exist_ok=True)
    if TARGET.exists():
        print(f"{TARGET} already exists - nothing to do.")
        return
    print(f"Downloading {URL} ...")
    try:
        with urllib.request.urlopen(URL, timeout=120) as resp:
            payload = resp.read()
        with zipfile.ZipFile(io.BytesIO(payload)) as z:
            names = [n for n in z.namelist() if n.lower().endswith((".xlsx", ".csv"))]
            if not names:
                raise RuntimeError(f"no .xlsx/.csv inside the zip: {z.namelist()}")
            member = names[0]
            suffix = Path(member).suffix.lower()
            target = TARGET.with_suffix(suffix)
            target.write_bytes(z.read(member))
        print(f"Saved {target} ({target.stat().st_size / 1e6:.1f} MB)")
    except Exception as exc:  # network errors, bad zip, ...
        sys.exit(f"\nAutomatic download failed: {exc}\n"
                 f"Please download manually from {PAGE}\n"
                 "and save the spreadsheet as data/online_retail.xlsx")


if __name__ == "__main__":
    main()
