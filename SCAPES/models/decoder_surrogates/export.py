"""Export: a training checkpoint to decoder.pt (the file SCAPES loads), with the join window stored in it."""
import argparse
import subprocess
from dataclasses import asdict
from pathlib import Path

import torch

from .codec import FORMAT
from .m2l_surrogate import build_model

WINDOWS = ("linear", "equal_power")


# the git commit of this code, or "unknown" when git is not there
def git_commit() -> str:
    try:
        out = subprocess.run(["git", "rev-parse", "HEAD"], cwd=Path(__file__).parent, capture_output=True,
                             text=True, check=True)
        return out.stdout.strip()
    except (OSError, subprocess.CalledProcessError):
        return "unknown"


# True when the file is a surrogate decoder (anything else, including foreign or unreadable files, is protected)
def is_surrogate_file(path) -> bool:
    try:
        d = torch.load(path, map_location="cpu", weights_only=True)
    except Exception:
        return False
    return isinstance(d, dict) and d.get("format") == FORMAT


# checkpoint (a training checkpoint with a "config" holding "model", or a bare model config) -> decoder.pt
def export_decoder(checkpoint_path, out_path, window="linear", extra_meta=None) -> Path:
    if window not in WINDOWS:
        raise ValueError(f"window must be one of {WINDOWS}, not {window!r}")
    out_path = Path(out_path)
    if out_path.exists() and not is_surrogate_file(out_path):
        raise FileExistsError(f"{out_path} is not a surrogate decoder file, not overwritten")
    ckpt = torch.load(checkpoint_path, map_location="cpu", weights_only=True)
    config = ckpt["config"]
    model_cfg = config["model"] if "model" in config else config
    model = build_model(model_cfg)
    model.load_state_dict(ckpt["model"])
    meta = {"codec": getattr(model, "codec", "music2latent"), "sample_rate": getattr(model, "sample_rate", 44100),
            "new_latents": model.spec.new_latents,
            "window": window, "step": int(ckpt.get("step", 0)), "source": str(checkpoint_path),
            "git_commit": git_commit()}
    meta.update(extra_meta or {})
    decoder = {"format": FORMAT, "config": asdict(model.cfg),
               "state_dict": {k: v.detach().float().clone() for k, v in model.state_dict().items()}, "meta": meta}
    # written under a temporary name, then renamed over the old file (which is a surrogate file)
    tmp = out_path.with_name(out_path.name + ".tmp")
    torch.save(decoder, tmp)
    tmp.replace(out_path)
    return out_path


def main():
    p = argparse.ArgumentParser(description="Export a surrogate checkpoint to decoder.pt.")
    p.add_argument("--ckpt", required=True)
    p.add_argument("--out", required=True)
    p.add_argument("--window", choices=WINDOWS, default="linear")
    p.add_argument("--install-into", nargs="+", default=[])
    args = p.parse_args()
    out = export_decoder(args.ckpt, args.out, window=args.window)
    print(f"wrote {out}", flush=True)
    for folder in args.install_into:
        target = export_decoder(args.ckpt, Path(folder) / "decoder.pt", window=args.window)
        print(f"installed {target}", flush=True)


if __name__ == "__main__":
    main()
