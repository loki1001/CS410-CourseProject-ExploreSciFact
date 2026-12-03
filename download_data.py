"""Download SciFact and extract the data files needed for this project."""

import tarfile
from pathlib import Path
from shutil import copyfileobj
from urllib.request import urlopen


SCIFACT_DATA_URL = (
    "https://scifact.s3-us-west-2.amazonaws.com/release/latest/data.tar.gz"
)

PROJECT_DIRECTORY = Path(__file__).resolve().parent
DATA_DIRECTORY = PROJECT_DIRECTORY / "data"
SCIFACT_DATA_DIRECTORY = DATA_DIRECTORY / "scifact"
SCIFACT_ARCHIVE_PATH = SCIFACT_DATA_DIRECTORY / "data.tar.gz"
SCIFACT_DATA_FILENAMES = (
    "corpus.jsonl",
    "claims_train.jsonl",
    "claims_dev.jsonl",
)


def download_scifact_archive():
    """Download the archive if it is not already present, then return its path."""
    SCIFACT_DATA_DIRECTORY.mkdir(parents=True, exist_ok=True)

    if SCIFACT_ARCHIVE_PATH.is_file():
        print(f"SciFact archive already exists: {SCIFACT_ARCHIVE_PATH}")
        return SCIFACT_ARCHIVE_PATH

    partial_archive_path = SCIFACT_ARCHIVE_PATH.with_name(SCIFACT_ARCHIVE_PATH.name + ".part")

    print(f"Downloading SciFact from {SCIFACT_DATA_URL}")
    with urlopen(SCIFACT_DATA_URL, timeout=60) as response:
        with partial_archive_path.open("wb") as archive_file:
            copyfileobj(response, archive_file)

    partial_archive_path.replace(SCIFACT_ARCHIVE_PATH)
    print(f"Saved SciFact archive: {SCIFACT_ARCHIVE_PATH}")
    return SCIFACT_ARCHIVE_PATH


def extract_scifact_data(archive_path):
    """Copy the required JSONL files from the archive into the SciFact folder."""
    SCIFACT_DATA_DIRECTORY.mkdir(parents=True, exist_ok=True)

    with tarfile.open(archive_path, "r:gz") as archive:
        for data_filename in SCIFACT_DATA_FILENAMES:
            destination_path = SCIFACT_DATA_DIRECTORY / data_filename

            if destination_path.is_file():
                print(f"SciFact data file already exists: {destination_path}")
                continue

            member = archive.getmember(f"data/{data_filename}")
            if not member.isfile():
                raise ValueError(f"Expected a regular file in the archive: {member.name}")

            source_file = archive.extractfile(member)
            if source_file is None:
                raise ValueError(f"Could not read the archive file: {member.name}")

            partial_file_path = destination_path.with_name(data_filename + ".part")
            with source_file, partial_file_path.open("wb") as destination_file:
                copyfileobj(source_file, destination_file)

            partial_file_path.replace(destination_path)
            print(f"Extracted SciFact data file: {destination_path}")


if __name__ == "__main__":
    scifact_archive_path = download_scifact_archive()
    extract_scifact_data(scifact_archive_path)
