"""model.txt, written next to the checkpoints at the end of training: what the studio's model menu shows (the dataset first, then
the codec, rate and memory of each of its models). One  key: value  per line; a person can edit it.

    name: objets_sonores            the dataset folder the model was trained on (the first level of the menu)
    codec: music2latent
    conditioning_rate: 10           Hz
    memory_ms: 500
    size: small
"""
import re
from pathlib import Path


def model_info(model_dir, dataset: str) -> dict:
    model_dir = Path(model_dir)
    gin = (model_dir / "checkpoints" / "inference.gin").read_text()
    codec = re.search(r'^codec\s*=\s*"([^"]+)"', gin, re.M).group(1)
    rate = float(re.search(r"^conditioning_rate\s*=\s*([0-9.]+)", gin, re.M).group(1))
    size, memory = re.match(r"^([a-z]+)_(\d+)ms$", model_dir.name).groups()        # the folder is <size>_<memory>ms
    return {"name": dataset, "codec": codec, "conditioning_rate": f"{rate:g}", "memory_ms": memory, "size": size}


def write_model_info(model_dir, dataset: str) -> Path:
    path = Path(model_dir) / "model.txt"
    path.write_text("".join(f"{k}: {v}\n" for k, v in model_info(model_dir, dataset).items()))
    return path
