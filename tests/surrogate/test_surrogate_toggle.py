"""The [surro] toggle of SCAPES-studio (the repository next to this one, or SCAPES_STUDIO): no model, no GPU."""
import os
import sys
from pathlib import Path
from types import SimpleNamespace

import pytest
import torch

REPO = Path(__file__).resolve().parents[2]
STUDIO = Path(os.environ.get("SCAPES_STUDIO", REPO.parent / "SCAPES-studio"))
sys.path.insert(0, str(STUDIO))
import studio.scapes_path  # noqa: F401,E402

from SCAPES.models.decoder_surrogates.codec import SurrogateCodec  # noqa: E402
from studio.live.live_api import make_functions  # noqa: E402
from studio.models import ModelManager  # noqa: E402
from studio.surrogate import apply_decoder, decoder_path  # noqa: E402

STOCK = object()                      # stands for an already loaded stock codec


def inference(codec=None, **geom):
    g = dict(codec="music2latent", mode="atoms", atom_samples=32768, hop_samples=8192, crossfade_samples=8192)
    g.update(geom)
    return SimpleNamespace(device="cpu", geom=SimpleNamespace(**g), _codec=codec)


def test_on_and_off(tmp_path, tiny_decoder):
    path, _, _ = tiny_decoder(tmp_path / "model")
    assert decoder_path(tmp_path / "model") == path
    inf, log = inference(), []
    assert apply_decoder(inf, tmp_path / "model", True, log=log.append) == "surrogate"
    assert isinstance(inf._codec, SurrogateCodec)
    assert "decoder: surrogate" in log[-1] and str(path) in log[-1]
    assert apply_decoder(inf, tmp_path / "model", False, log=log.append) == "stock"
    assert inf._codec is None and "decoder: stock codec" in log[-1]
    inf = inference(STOCK)
    assert apply_decoder(inf, tmp_path / "model", False, log=log.append) == "stock" and inf._codec is STOCK


@pytest.mark.parametrize("geom", [{"codec": "encodec24"}, {"mode": "autoregressive"}, {"hop_samples": 4096},
                                  {"atom_samples": 24576}, {"crossfade_samples": 4096}])
def test_other_geometry_keeps_the_stock_codec(tmp_path, tiny_decoder, geom):
    tiny_decoder(tmp_path)
    inf, log = inference(STOCK, **geom), []
    assert apply_decoder(inf, tmp_path, True, log=log.append) == "stock" and inf._codec is STOCK
    assert "decoder: stock codec (" in log[-1]


def test_no_file_or_broken_file(tmp_path):
    assert decoder_path(tmp_path) is None
    for content in (None, b"not a torch file"):
        if content is not None:
            (tmp_path / "decoder.pt").write_bytes(content)
        inf, log = inference(STOCK), []
        assert apply_decoder(inf, tmp_path, True, log=log.append) == "stock" and inf._codec is STOCK
        assert "decoder: stock codec (" in log[-1]


def model_folder(root, name):
    (root / name / "checkpoints").mkdir(parents=True)
    (root / name / "checkpoints" / "inference.gin").write_text('codec = "music2latent"\nconditioning_rate = 5.0\n')
    (root / name / "atlas.npz").write_bytes(b"")
    return root / name


def test_manager_carries_the_flag(tmp_path):
    made, toggled = [], []

    def factory(path, name, device, checkpoint, **extra):
        made.append(extra)
        return SimpleNamespace(path=Path(path), name=name, close=lambda: None, set_surrogate=toggled.append)

    model_folder(tmp_path, "one"), model_folder(tmp_path, "two")
    manager = ModelManager(tmp_path, factory)
    assert manager.surrogate is False
    manager.load("one")
    assert made[-1] == {}                                    # off: factories without the argument keep working
    manager.set_surrogate(True)
    assert manager.surrogate is True and toggled == [True]
    manager.load("two")
    assert made[-1] == {"surrogate": True}


def test_load_model_passes_the_toggle():
    calls = []
    manager = SimpleNamespace(set_surrogate=lambda on: calls.append(("surrogate", on)),
                              load=lambda name: calls.append(("load", name)))
    functions = make_functions(manager)
    assert len(functions) == 7
    load_model = functions[2]
    assert load_model({"name": "m", "surrogate": True}) == {"ok": True}
    assert calls == [("surrogate", True), ("load", "m")]
    calls.clear()
    assert load_model({"name": "m"}) == {"ok": True} and calls == [("load", "m")]
