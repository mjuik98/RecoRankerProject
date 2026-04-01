
from __future__ import annotations

import argparse
from pathlib import Path
import shutil
import urllib.request
import zipfile


DATASET_URL = "https://files.grouplens.org/datasets/movielens/ml-latest-small.zip"


def main():
    parser = argparse.ArgumentParser(description="MovieLens latest-small 데이터 다운로드")
    parser.add_argument("--output-dir", type=Path, default=Path("data"))
    args = parser.parse_args()

    output_dir = args.output_dir
    raw_zip = output_dir / "ml-latest-small.zip"
    extract_root = output_dir / "movielens"
    final_dir = extract_root / "ml-latest-small"

    output_dir.mkdir(parents=True, exist_ok=True)
    extract_root.mkdir(parents=True, exist_ok=True)

    print(f"downloading: {DATASET_URL}")
    urllib.request.urlretrieve(DATASET_URL, raw_zip)

    with zipfile.ZipFile(raw_zip, "r") as zf:
        zf.extractall(extract_root)

    extracted = extract_root / "ml-latest-small"
    if not extracted.exists():
        raise RuntimeError("압축 해제 후 ml-latest-small 폴더를 찾지 못했습니다.")

    print(f"done: {extracted}")
    print("train command example:")
    print(f"  python scripts/train.py --data-dir {extracted}")


if __name__ == "__main__":
    main()
