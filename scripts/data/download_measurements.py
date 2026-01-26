#!/usr/bin/env python3
"""Download loudspeaker measurement data from GitHub releases."""

from __future__ import annotations

import shutil
import urllib.request
import zipfile
from pathlib import Path

DOWNLOAD_URL = (
    "https://github.com/dtu-act/loudspeaker-measurements-data/releases/download/v1.0/loudspeaker-measurements.zip"
)
ZIP_FILENAME = "loudspeaker-measurements.zip"

# Files to keep (relative paths inside the zip)
KEEP_FILES = [
    "loudspeaker-measurements/purifi/processed/purifi_processed.asdf",
    "loudspeaker-measurements/libratone/processed/libratone_processed.asdf",
]


def get_project_root() -> Path:
    """Get the project root directory (two levels up from this script)."""
    return Path(__file__).resolve().parent.parent.parent


def download_file(url: str, dest: Path) -> None:
    """Download a file from a URL to the destination path with progress."""
    print(f"Downloading {url}...")
    dest.parent.mkdir(parents=True, exist_ok=True)

    def reporthook(block_num: int, block_size: int, total_size: int) -> None:
        if total_size > 0:
            downloaded = block_num * block_size
            percent = min(100, downloaded * 100 / total_size)
            downloaded_mb = downloaded / (1024 * 1024)
            total_mb = total_size / (1024 * 1024)
            print(f"\rProgress: {percent:5.1f}% ({downloaded_mb:.1f}/{total_mb:.1f} MB)", end="", flush=True)

    urllib.request.urlretrieve(url, dest, reporthook=reporthook)
    print()  # Newline after progress
    print(f"Downloaded to {dest}")


def extract_asdf_files(zip_path: Path, output_dir: Path) -> list[Path]:
    """Extract only the ASDF files we need from the zip."""
    output_dir.mkdir(parents=True, exist_ok=True)
    extracted_files: list[Path] = []

    with zipfile.ZipFile(zip_path, "r") as zf:
        for keep_file in KEEP_FILES:
            if keep_file in zf.namelist():
                parts = Path(keep_file).parts
                speaker_name = parts[1]
                dest_name = f"{speaker_name}.asdf"
                dest_path = output_dir / dest_name

                print(f"Extracting {keep_file} -> {dest_path}")
                with zf.open(keep_file) as src, open(dest_path, "wb") as dst:
                    dst.write(src.read())
                extracted_files.append(dest_path)
            else:
                print(f"Warning: {keep_file} not found in zip")

    return extracted_files


def cleanup(zip_path: Path) -> None:
    """Remove the downloaded zip file."""
    if zip_path.exists():
        print(f"Removing {zip_path}")
        zip_path.unlink()


def main() -> None:
    project_root = get_project_root()
    data_dir = project_root / "data"
    asdf_dir = data_dir / "asdf"
    zip_path = data_dir / ZIP_FILENAME

    # Download the zip file
    download_file(DOWNLOAD_URL, zip_path)

    # Extract only the ASDF files we need
    extracted = extract_asdf_files(zip_path, asdf_dir)
    print(f"\nExtracted {len(extracted)} ASDF files to {asdf_dir}:")
    for f in extracted:
        print(f"  - {f.name}")

    # Clean up
    cleanup(zip_path)

    print("\nDone! You can now convert the measurements using:")
    print("  python scripts/data/convert_measurements.py asdf --input data/asdf/purifi.asdf --output data/purifi.h5")
    print("  python scripts/data/convert_measurements.py asdf --input data/asdf/libratone.asdf --output data/libratone.h5")


if __name__ == "__main__":
    main()
