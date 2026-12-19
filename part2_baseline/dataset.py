from pathlib import Path
from urllib.request import urlopen
from zipfile import ZipFile
import shutil
import tempfile


HPATCHES_URL = (
    "https://huggingface.co/datasets/vbalnt/hpatches/resolve/main/"
    "hpatches-sequences-release.zip"
)


def _find_sequence_root(directory):
    directory = Path(directory)
    candidates = [directory, *sorted(directory.rglob("*"))]
    for candidate in candidates:
        if not candidate.is_dir():
            continue
        if any(
            child.is_dir() and child.name.startswith(("i_", "v_"))
            for child in candidate.iterdir()
        ):
            return candidate
    return None


def download_hpatches(dataset_root="data/hpatches", url=HPATCHES_URL):
    """Download and extract HPatches full image sequences; return sequence root.

    The archive is approximately 1.3 GB. Existing extracted sequences are reused.
    """
    dataset_root = Path(dataset_root).expanduser().resolve()
    existing_root = _find_sequence_root(dataset_root) if dataset_root.exists() else None
    if existing_root is not None:
        return existing_root

    dataset_root.mkdir(parents=True, exist_ok=True)
    print(f"Downloading HPatches image sequences from {url}")
    print("The archive is approximately 1.3 GB; download time depends on your connection.")

    temporary_archive = None
    try:
        with tempfile.NamedTemporaryFile(
            prefix="hpatches-", suffix=".zip", dir=dataset_root.parent, delete=False
        ) as archive_file:
            temporary_archive = Path(archive_file.name)
            with urlopen(url) as response:
                shutil.copyfileobj(response, archive_file)

        root_resolved = dataset_root.resolve()
        with ZipFile(temporary_archive) as archive:
            for member in archive.infolist():
                destination = (dataset_root / member.filename).resolve()
                if destination != root_resolved and root_resolved not in destination.parents:
                    raise ValueError(f"Unsafe path in HPatches archive: {member.filename}")
            archive.extractall(dataset_root)
    finally:
        if temporary_archive is not None:
            temporary_archive.unlink(missing_ok=True)

    sequence_root = _find_sequence_root(dataset_root)
    if sequence_root is None:
        raise ValueError(
            f"Downloaded archive did not contain i_* or v_* sequence folders under {dataset_root}"
        )
    print(f"HPatches sequences are ready at {sequence_root}")
    return sequence_root