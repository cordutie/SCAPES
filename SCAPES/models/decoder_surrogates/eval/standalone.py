"""Standalone check: a decoder.pt loads and decodes with the codec packages blocked, and gives the in-process result."""
import argparse
import subprocess
import sys
import tempfile
from pathlib import Path

import torch

from ..codec import SurrogateCodec

BLOCKED = ("music2latent", "audio_codec_wrappers", "msclap", "transformers", "encodec")
DECODER_DIR = Path(__file__).resolve().parents[1]

# run in a subprocess: blocks the codec packages, loads the runtime files of the surrogate as a package of their
# own (the SCAPES package is not imported), decodes a seeded latent and saves the result with the blocked imports seen
PROBE = r'''
import importlib, importlib.abc, sys, types
import torch
BLOCKED = %r
attempted = []


class Blocker(importlib.abc.MetaPathFinder):
    def find_spec(self, name, path, target=None):
        if name.split(".")[0] in BLOCKED:
            attempted.append(name)
            raise ImportError("blocked: " + name)
        return None


sys.meta_path.insert(0, Blocker())
decoder_dir, decoder, out = sys.argv[1], sys.argv[2], sys.argv[3]
pkg = types.ModuleType("surrogate_standalone")
pkg.__path__ = [decoder_dir]
sys.modules["surrogate_standalone"] = pkg
codec_module = importlib.import_module("surrogate_standalone.codec")
codec = codec_module.SurrogateCodec(decoder, device="cpu")
shape = (1, 256, 12) if codec.streaming else (1, 128, codec.spec.atom_latents)
z = torch.randn(*shape, generator=torch.Generator().manual_seed(0))
y = codec.decode(z, None, 0)
torch.save({"y": y, "attempted": attempted}, out)
''' % (BLOCKED,)


# the seeded latent used by both sides
def probe_latent(codec):
    shape = (1, 256, 12) if codec.streaming else (1, 128, codec.spec.atom_latents)
    return torch.randn(*shape, generator=torch.Generator().manual_seed(0))


# {"ok", "forbidden_imported"}: ok when the subprocess decodes with the right shape and equals the in-process decode
def check(decoder_path, python=sys.executable) -> dict:
    codec = SurrogateCodec(decoder_path, device="cpu")
    expected = codec.decode(probe_latent(codec), None, 0)
    with tempfile.TemporaryDirectory() as tmp:
        out = Path(tmp) / "probe.pt"
        run = subprocess.run([python, "-c", PROBE, str(DECODER_DIR), str(decoder_path), str(out)],
                             capture_output=True, text=True)
        if run.returncode != 0 or not out.exists():
            return {"ok": False, "forbidden_imported": [], "error": run.stderr[-2000:]}
        got = torch.load(out, weights_only=True)
    forbidden = got["attempted"]
    same_shape = tuple(got["y"].shape) == tuple(expected.shape)
    diff = (got["y"] - expected).abs().max().item() if same_shape else float("inf")
    return {"ok": bool(same_shape and diff <= 1e-5 and not forbidden), "forbidden_imported": forbidden,
            "max_diff": diff}


# a new venv with torch and numpy only (CPU wheels), the same decode there; DIR stays
def fresh_venv_check(decoder_path, folder):
    folder = Path(folder)
    subprocess.run([sys.executable, "-m", "venv", str(folder)], check=True)
    pip = folder / "bin" / "pip"
    subprocess.run([str(pip), "install", "torch", "numpy", "--index-url", "https://download.pytorch.org/whl/cpu",
                    "--extra-index-url", "https://pypi.org/simple"], check=True)
    return check(decoder_path, python=str(folder / "bin" / "python"))


def main():
    p = argparse.ArgumentParser(description="Check that a decoder.pt runs without the codec packages.")
    p.add_argument("--decoder", required=True)
    p.add_argument("--fresh-venv", default=None)
    args = p.parse_args()
    result = fresh_venv_check(args.decoder, args.fresh_venv) if args.fresh_venv else check(args.decoder)
    print(result, flush=True)
    if not result["ok"]:
        sys.exit(1)


if __name__ == "__main__":
    main()
