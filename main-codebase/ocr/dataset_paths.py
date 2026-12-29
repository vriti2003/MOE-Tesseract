"""Read split paths relative to their lists and adapt them for Tesseract."""

from contextlib import contextmanager
from os.path import relpath
from pathlib import Path
from tempfile import NamedTemporaryFile


def evaluation_manifest(splits_dir: Path) -> Path:
    """Prefer an explicit test split and accept the distributed eval manifest."""
    for name in ("test_manifest.txt", "eval_manifest.txt"):
        path = splits_dir / name
        if path.is_file():
            return path
    raise FileNotFoundError(f"No test_manifest.txt or eval_manifest.txt in {splits_dir}")


def resolve_split_path(value: str, split_file: Path) -> Path:
    path = Path(value)
    if path.is_absolute():
        return path
    return split_file.absolute().parent / path


def split_path(path: Path, split_file: Path) -> str:
    """Keep files under the benchmark directory portable."""
    path = path.absolute()
    parent = split_file.absolute().parent
    return relpath(path, parent) if path.is_relative_to(parent.parent) else str(path)


@contextmanager
def tesseract_list(split_file: Path):
    """Give Tesseract an absolute-path list for the lifetime of its subprocess."""
    with (
        split_file.open(encoding="utf-8") as source,
        NamedTemporaryFile(mode="w", encoding="utf-8", suffix=".txt") as target,
    ):
        for line in source:
            value = line.strip()
            if value:
                target.write(f"{resolve_split_path(value, split_file)}\n")
        target.flush()
        yield Path(target.name)


IMAGE_SUFFIXES = (".png", ".tif", ".tiff", ".jpg", ".jpeg")


def validation_pairs(splits_dir: Path) -> list:
    """(image, text) for every line in eval_files.txt, from the files beside it."""
    split_file = splits_dir / "eval_files.txt"
    pairs = []
    for line in split_file.read_text(encoding="utf-8").splitlines():
        if not line.strip():
            continue
        lstmf = resolve_split_path(line.strip(), split_file)
        stem = str(lstmf)[: -len(".lstmf")]
        image = next((Path(stem + s) for s in IMAGE_SUFFIXES if Path(stem + s).is_file()), None)
        text = Path(stem + ".gt.txt")
        if image is None or not text.is_file():
            raise FileNotFoundError(f"Missing image or .gt.txt beside {lstmf}")
        pairs.append((str(image), text.read_text(encoding="utf-8").strip()))
    return pairs
