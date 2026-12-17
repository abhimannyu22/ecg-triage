"""Get PTB-XL 1.0.3 into data/ptb-xl/ (used by `make data`).

Skips every step that is already done:
  1. data/ptb-xl/ptbxl_database.csv exists        -> nothing to do
  2. a PTB-XL zip is already on disk               -> unzip it (no download)
  3. otherwise download the zip from PhysioNet (about 1.8 GB), then unzip
"""
import shutil
import sys
import urllib.request
import zipfile
from pathlib import Path

URL = ("https://physionet.org/static/published-projects/ptb-xl/"
       "ptb-xl-a-large-publicly-available-electrocardiography-dataset-1.0.3.zip")
DATA = Path("data")
TARGET = DATA / "ptb-xl"
ZIP = DATA / "ptb-xl-1.0.3.zip"
# Zips you may already have, for example from downloading by hand.
KNOWN_ZIPS = [ZIP, Path("ptb-xl-1.0.3.zip"), DATA / Path(URL).name, Path(Path(URL).name)]


def download(url, target):
    part = target.with_name(target.name + ".part")
    print(f"Downloading PTB-XL (about 1.8 GB) from PhysioNet to {target} ...")
    with urllib.request.urlopen(url) as response, open(part, "wb") as out:
        total = int(response.headers.get("Content-Length") or 0)
        done = 0
        while chunk := response.read(1 << 20):
            out.write(chunk)
            done += len(chunk)
            if total:
                print(f"\r  {done / 1e9:.2f} of {total / 1e9:.2f} GB", end="", flush=True)
    print()
    part.replace(target)                                  # only a complete file gets the real name


def unzip(zip_path, target):
    print(f"Unzipping {zip_path} ...")
    with zipfile.ZipFile(zip_path) as z:
        names = [n for n in z.namelist() if n.endswith("ptbxl_database.csv")]
        if not names:
            sys.exit(f"{zip_path} does not look like PTB-XL (no ptbxl_database.csv inside)")
        prefix = names[0][: -len("ptbxl_database.csv")]  # the folder inside the zip
        tmp = target.with_name(target.name + ".tmp")
        shutil.rmtree(tmp, ignore_errors=True)
        z.extractall(tmp)
    shutil.rmtree(target, ignore_errors=True)
    (tmp / prefix).rename(target) if prefix else tmp.rename(target)
    shutil.rmtree(tmp, ignore_errors=True)


def main():
    if (TARGET / "ptbxl_database.csv").exists():
        print(f"PTB-XL is already in {TARGET}/")
        return
    DATA.mkdir(exist_ok=True)
    zip_path = next((p for p in KNOWN_ZIPS if p.exists()), None)
    if zip_path is None:
        download(URL, ZIP)
        zip_path = ZIP
    unzip(zip_path, TARGET)
    print(f"PTB-XL is ready in {TARGET}/")


if __name__ == "__main__":
    main()
