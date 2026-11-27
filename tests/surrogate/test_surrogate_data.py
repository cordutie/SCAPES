"""Geometry, splits and the latent cache: every training pair must be a SCAPES atom and its own audible audio."""
from pathlib import Path

import numpy as np
import pytest
import torch
import torchaudio

from SCAPES.models.decoder_surrogates.data.cache import AtomCache, build_cache, encode_atoms
from SCAPES.models.decoder_surrogates.data.splits import atom_starts, split_files, split_regions, subset_items
from SCAPES.models.decoder_surrogates.geometry import AtomSpec

C, H, M, SR = 32768, 8192, 16384, 44100


@pytest.mark.parametrize("n, A, X, M_", [(1, 6, 4096, 8192), (2, 8, 8192, 16384), (5, 11, 8192, 28672)])
def test_geometry(n, A, X, M_):
    s = AtomSpec(new_latents=n)
    assert (s.atom_latents, s.overlapped_latents, s.crossfade_latents) == (A, 4, min(2, n))
    assert (s.atom_samples, s.hop_samples, s.crossfade_samples, s.audible_samples) == (4096 * A, 4096 * n, X, M_)


def test_splits():
    assert split_regions(1000) == {"train": (0, 800), "val": (800, 900), "test": (900, 1000)}
    names = [f"{i}.wav" for i in range(99)] + ["sub/wind.wav", "other.wav", "rain.wav"]
    a = split_files(names, seed=0, exclude=["rain.wav", "wind.wav"])
    parts = [a[k] for k in ("train", "val", "test", "reserve")]
    assert set(a["excluded"]) == {"rain.wav", "sub/wind.wav"}
    assert [len(p) for p in parts] == [80, 10, 5, 5]
    joined = [x for p in parts for x in p]
    assert len(joined) == len(set(joined)) and set(joined) == set(names) - set(a["excluded"])
    again = split_files(names[::-1], seed=0, exclude=["rain.wav", "wind.wav"])           # input order does not matter
    assert [list(again[k]) for k in ("train", "val", "test", "reserve")] == [list(p) for p in parts]
    assert set(split_files(names, seed=1)["train"]) != set(split_files(names, seed=0)["train"])


def test_atom_starts_and_subset():
    spec, lo = AtomSpec(), 1000
    hi = lo + C + 3 * H + 100
    d = atom_starts(lo, hi, spec, "dataset")
    assert d.dtype == np.int64 and d.tolist() == [lo + k * H for k in range(4)]
    assert atom_starts(lo, hi, spec, "dense").tolist() == [lo + k * H // 4 for k in range(13)]
    r = atom_starts(lo, hi, spec, "random", seed=3)
    assert len(r) == len(d) and r.dtype == np.int64 and np.all(np.diff(r) >= 0) and r[0] >= lo and r[-1] + C <= hi
    assert np.array_equal(r, atom_starts(lo, hi, spec, "random", seed=3)) and not np.array_equal(r, d)
    for mode in ("dataset", "dense", "random"):
        assert len(atom_starts(0, C - 1, spec, mode)) == 0

    s = subset_items(100, 10, seed=0)
    assert len(s) == 10 == len(set(s.tolist())) and np.all(np.diff(s) > 0) and s.min() >= 0 and s.max() < 100
    assert np.array_equal(s, subset_items(100, 10, seed=0))
    assert subset_items(5, 10).tolist() == subset_items(5, None).tolist() == [0, 1, 2, 3, 4]


def test_encode_atoms_packs_rows(fake_encode):
    seg = torch.arange(5, dtype=torch.float32)[:, None].expand(5, C).clone()          # segment k is the constant k
    z = encode_atoms(fake_encode, seg, batch=2)
    assert z.shape == (5, 64, 8)
    assert torch.equal(z, torch.arange(5.0)[:, None, None].expand(5, 64, 8))


def test_cache_alignment(tmp_path, fake_encode, write_wav, steps_audio):
    data, n = tmp_path / "audio", 10 * SR
    stereo, mono48 = steps_audio(2, n, 1), steps_audio(1, 10 * 48000, 2)
    write_wav(data / "a.wav", stereo)
    write_wav(data / "sub" / "b.wav", mono48, sr=48000)                      # resampled as a whole file, then cut
    out = build_cache(data, "toy", "train", "dataset", tmp_path / "cache", split_by="time", encode_fn=fake_encode)
    assert Path(out) == tmp_path / "cache" / "toy" / "train_dataset.pt"
    d = torch.load(out, map_location="cpu", weights_only=True)
    assert d["audio"].dtype == torch.float16 and d["latent"].dtype == torch.float16
    assert d["starts"].dtype == torch.int64 and d["stream"].dtype == torch.int64 and d["spec"] == {"new_latents": 2}
    streams = d["streams"]
    assert [(Path(s["file"]).name, s["channel"]) for s in streams] == [("a.wav", 0), ("a.wav", 1), ("b.wav", 0)]

    resampled = torchaudio.functional.resample(torch.from_numpy(mono48), 48000, SR)
    sources = [torch.from_numpy(stereo[0]), torch.from_numpy(stereo[1]), resampled[0]]
    for s, src in zip(streams, sources):
        assert s["length"] == len(src) * 8 // 10
        torch.testing.assert_close(d["audio"][s["offset"]:s["offset"] + s["length"]].float(), src[:s["length"]],
                                   atol=1e-3, rtol=0)
    per_stream = [1 + (s["length"] - C) // H for s in streams]
    K = sum(per_stream)
    assert d["latent"].shape == (K, 64, 8) and len(d["starts"]) == K
    assert d["stream"].tolist() == [i for i, k in enumerate(per_stream) for _ in range(k)]
    for i in range(K):
        a = int(d["starts"][i])
        blocks = d["audio"][a:a + C].float().reshape(8, 4096).mean(1)
        torch.testing.assert_close(d["latent"][i].float(), blocks.expand(64, 8), atol=2e-3, rtol=0)

    cache = AtomCache(out, device="cpu")
    items = torch.tensor([0, per_stream[0] + 3, K - 1])
    z, y = cache.batch(items)
    assert len(cache) == K and z.dtype == torch.float32 and y.dtype == torch.float32
    torch.testing.assert_close(z, d["latent"][items].float())
    for b, i in enumerate(items.tolist()):
        a = int(d["starts"][i])
        torch.testing.assert_close(y[b], d["audio"][a + C - M:a + C].float())
    second = per_stream[0] + 3                                   # channel 1, fourth atom of a.wav
    assert cache.channels_of(second) == [3, second] and cache.channels_of(3) == [3, second]
    assert cache.channels_of(K - 1) == [K - 1]
    assert Path(cache.file_of(second)).name == "a.wav" and Path(cache.file_of(K - 1)).name == "b.wav"


def test_cache_by_files_excludes_names(tmp_path, fake_encode, write_wav, steps_audio):
    data = tmp_path / "audio"
    for i in range(22):
        write_wav(data / f"f{i}.wav", steps_audio(1, SR, i))
    used = []
    for split in ("train", "val", "test", "reserve"):
        out = build_cache(data, "toy", split, "dataset", tmp_path / "cache", split_by="files", encode_fn=fake_encode,
                          exclude=["f0.wav", "f1.wav"])
        used += [Path(s["file"]).name for s in torch.load(out, weights_only=True)["streams"]]
    assert sorted(used) == sorted(f"f{i}.wav" for i in range(2, 22))          # disjoint, complete, without the two


@pytest.mark.skipif(not torch.cuda.is_available(), reason="needs the GPU and the codec weights")
def test_gpu_cached_latent_is_the_scapes_latent(tmp_path, write_wav, steps_audio):
    from SCAPES.codecs import get_codec
    audio = 0.5 * steps_audio(2, 5 * SR, 4)
    write_wav(tmp_path / "audio" / "a.wav", audio)
    out = build_cache(tmp_path / "audio", "toy", "train", "dataset", tmp_path / "cache", split_by="time")
    cache = AtomCache(out, device="cpu")
    d = torch.load(out, weights_only=True)
    codec = get_codec("music2latent", "cuda")
    x = codec.prepare(torch.from_numpy(audio), SR)[0]
    for item in (0, 5):
        channels = cache.channels_of(item)
        assert len(channels) == 2
        s = int(d["starts"][item]) - d["streams"][int(d["stream"][item])]["offset"]
        z = codec.encode(x[:, s:s + C][None], SR).z[0].float().cpu()          # [128, 8], as SCAPES dataprep does
        for c, i in enumerate(channels):
            torch.testing.assert_close(d["latent"][i].float(), z[64 * c:64 * (c + 1)], atol=1e-2, rtol=0)
