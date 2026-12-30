"""Local NoMIRACL development splits, in evaluation order."""

from pathlib import Path

from datasets import load_dataset, load_from_disk


def load_dev(data_dir: Path, *, download: bool = False):
    splits = []
    for split in ("relevant", "non_relevant"):
        path = data_dir / f"nomiracl_fa_dev_{split}"
        if not path.exists():
            if not download:
                raise FileNotFoundError(f"Missing {path}. See notebook 01.")
            dataset = load_dataset(
                "miracl/nomiracl",
                "persian",
                split=f"dev.{split}",
                trust_remote_code=True,
            )
            dataset.save_to_disk(str(path))
        splits.append(load_from_disk(str(path)))
    return tuple(splits)
