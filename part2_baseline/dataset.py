"""HPatches: folders i_* change in lighting, v_* in viewpoint, six images each."""
from pathlib import Path
from urllib.request import urlopen
from zipfile import ZipFile
import shutil
import tempfile

import numpy as np
from PIL import Image


HPATCHES_URL = (
    "https://huggingface.co/datasets/vbalnt/hpatches/resolve/main/"
    "hpatches-sequences-release.zip"
)
DATASET_DIR = Path(__file__).resolve().parent.parent / "data" / "hpatches"
SEQUENCES = "hpatches-sequences-release"
SELECTED_SCENES = (
    "i_ajuntament", "i_bologna", "i_books", "i_boutique", "i_brooklyn",
    "i_castle", "i_chestnuts", "i_fruits", "i_greenhouse", "i_lionday",
    "i_nescafe", "i_school", "i_ski", "i_village", "i_zion",
    "v_abstract", "v_bark", "v_bird", "v_boat", "v_bricks",
    "v_busstop", "v_circus", "v_graffiti", "v_laptop", "v_london",
    "v_posters", "v_soldiers", "v_tabletop", "v_war", "v_yard",
)


def download_hpatches(folder=DATASET_DIR):
    """Download and unpack the image sequences (about 1.3 GB) if they are missing."""
    if (folder / SEQUENCES).is_dir():
        return
    folder.mkdir(parents=True, exist_ok=True)
    print("Downloading HPatches (about 1.3 GB)...")
    with tempfile.TemporaryFile(dir=folder) as archive:
        with urlopen(HPATCHES_URL) as response:
            shutil.copyfileobj(response, archive)
        with ZipFile(archive) as packed:
            packed.extractall(folder)


def load_scenes(scenes=None, folder=DATASET_DIR):
    """List the six images of each scene (all 116 scenes by default)."""
    root = Path(folder) / SEQUENCES
    if scenes is None:
        scenes = sorted(path.name for path in root.iterdir() if path.name[:2] in ("i_", "v_"))
    images = []
    for scene in scenes:
        for number in range(1, 7):
            images.append({"scene_id": scene, "path": root / scene / f"{number}.ppm"})
    return images


def read_gray(path):
    return np.array(Image.open(path).convert("RGB").convert("L"))
