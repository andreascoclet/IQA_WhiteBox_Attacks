# Downloads the datasets from Yandex Disk into ./data and extracts them.
# Usage (from the repo root):  python utils/download_data.py
#
# Result:
#   data/COCO_train_9999/    UAP training images
#   data/NIPS_Adversarial/   test images
import os
import shutil
import zipfile
from urllib.parse import urlencode

import requests

DATA_DIR = "data"

# One public zip (~1.8 GB) with both folders inside
YADISK_URL = "https://disk.360.yandex.ru/d/s1q0i4zfzGlcdg"
FILENAME = "data_iqa_attacks.zip"
DATASET_DIRS = ("COCO_train_9999", "NIPS_Adversarial")


def download_from_yadisk(short_url, filename, target_dir):
    """Downloads a publicly shared Yandex Disk file to target_dir/filename and returns its path."""
    base_url = 'https://cloud-api.yandex.net/v1/disk/public/resources/download?'
    r = requests.get(base_url + urlencode(dict(public_key=short_url)), timeout=60)
    r.raise_for_status()
    href = r.json().get("href")
    if not href:
        raise RuntimeError("Yandex Disk response missing 'href' download link.")

    out_path = os.path.join(target_dir, filename)
    with requests.get(href, stream=True, timeout=600) as resp:
        resp.raise_for_status()
        with open(out_path, "wb") as f:
            for chunk in resp.iter_content(1 << 20):
                f.write(chunk)
    return out_path


def extract_zip(archive_path, out_dir):
    """Extracts a zip into out_dir (refusing paths outside it, skipping macOS metadata), then deletes it."""
    out_abs = os.path.abspath(out_dir)
    with zipfile.ZipFile(archive_path) as zf:
        for member in zf.infolist():
            if member.filename.startswith("__MACOSX") or os.path.basename(member.filename) == ".DS_Store":
                continue
            dest = os.path.abspath(os.path.join(out_dir, member.filename))
            if not dest.startswith(out_abs + os.sep):
                raise RuntimeError(f"Unsafe path in archive: {member.filename}")
            if member.is_dir():
                os.makedirs(dest, exist_ok=True)
            else:
                os.makedirs(os.path.dirname(dest), exist_ok=True)
                with zf.open(member) as src, open(dest, "wb") as dst:
                    shutil.copyfileobj(src, dst)
    os.remove(archive_path)


def move_missing(src_dir, data_dir):
    """Moves extracted folders into data_dir, keeping any that already exist there."""
    for name in os.listdir(src_dir):
        dest = os.path.join(data_dir, name)
        if not os.path.exists(dest):
            shutil.move(os.path.join(src_dir, name), dest)


if __name__ == "__main__":
    os.makedirs(DATA_DIR, exist_ok=True)
    if all(os.path.isdir(os.path.join(DATA_DIR, d)) for d in DATASET_DIRS):
        print(f"Data already in {DATA_DIR}: {', '.join(DATASET_DIRS)}. Nothing to download.")
        raise SystemExit(0)

    print(f"Downloading {FILENAME} ...")
    path = download_from_yadisk(YADISK_URL, FILENAME, DATA_DIR)
    print(f"Extracting {FILENAME} ...")
    # Extract to a temporary folder first, so existing folders in data/ are never touched
    tmp_dir = os.path.join(DATA_DIR, "_extract_tmp")
    extract_zip(path, tmp_dir)
    wrapper_dir = os.path.join(tmp_dir, os.path.splitext(FILENAME)[0])  # zip may have a top folder
    move_missing(wrapper_dir if os.path.isdir(wrapper_dir) else tmp_dir, DATA_DIR)
    shutil.rmtree(tmp_dir)

    missing = [d for d in DATASET_DIRS if not os.path.isdir(os.path.join(DATA_DIR, d))]
    if missing:
        raise RuntimeError(f"Missing after extraction: {missing}. Content of {DATA_DIR}: {os.listdir(DATA_DIR)}")
    print(f"Done: {', '.join(os.path.join(DATA_DIR, d) for d in DATASET_DIRS)}")
