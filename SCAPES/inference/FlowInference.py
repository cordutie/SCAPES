import math
import tempfile
import soundfile as sf
import librosa
import torch
import torch.nn.functional as F
from typing import List, Dict, Any, Optional
from tqdm import tqdm
from IPython.display import Audio, display
from pathlib import Path
import matplotlib.pyplot as plt

from SCAPES.data.config_loader import parse_gin_config, _get_nested, _SIZE_TABLE, ConfigError, load_dataprep_config
from SCAPES.generation import print_resolution
from SCAPES.data.geometry import geometry_from_inference_gin, resolve_geometry
from SCAPES.data.representations import frames_to_samples_48k
from SCAPES.data.geometry import atom_count
from SCAPES.auxiliar.atlas import Atlas
from SCAPES.models.flow.FlowModel import FlowModel
from SCAPES.models.factorization.LocalEncoder import LocalEncoder
from SCAPES.inference.render import StreamRenderer, render_atoms
from SCAPES import codecs as scapes_codecs

# ==========================================
# PIPELINE HELPER FUNCTIONS
# ==========================================

def load_and_encode(engine, audio_path, max_duration=None):
    audio_tensor = engine.load_audio_to_tensor(audio_path)
    if max_duration != None and audio_tensor.shape[-1] > engine.load_sr * max_duration:
        audio_tensor = audio_tensor[:,:,:engine.load_sr*max_duration]
        
    print(f"--- Encoding audio: {audio_path}")
    atoms = engine.encode_audio_to_atoms(audio_tensor)
    
    print(f"--- Computing context for audio: {audio_path}")
    contexts = engine.compute_context_track(audio_tensor)
    return atoms, contexts

def run_resynthesis_pipeline(
    engine,
    audio_path,
    duration=None,
    play=True,
    save_path=None,
    TF=False, 
    NFE = 32,
    cfg_scale = 1.0,       
    context_static=False,  
    decode_method="ola_smooth"
):
    atoms_src, contexts_src = load_and_encode(engine, audio_path, max_duration=duration)

    atoms = atoms_src
    contexts = contexts_src

    if context_static:  
        contexts = [contexts_src[0] for _ in range(len(atoms))]    

    cold_start = True
    if TF != True and TF != False:
        cold_start = False
        TF = False

    timeline = engine.build_base_timeline(
        atoms_129D=atoms,
        context_embeddings=contexts,
        default_TF=TF
    )

    if not cold_start:
        for t in range(0, 5):
            timeline[t]["TF"] = True

    completed_timeline = engine.generate(timeline, NFE=NFE, cfg_scale=cfg_scale)
    final_wav = engine.decode_timeline(completed_timeline, output_path=None, method=decode_method)

    if play:
        filename = Path(audio_path).stem
        print("Resynthesis: ", filename)
        display(Audio(final_wav, rate=engine.sr))

    if save_path != None:
        sf_audio = final_wav.transpose(0, 1).numpy()
        sf.write(save_path, sf_audio, engine.sr)
        print(f"✅ Resynthesized audio saved to: {save_path}")
    return final_wav

def run_batch_resynthesis_pipeline(
    engine,
    input_dir,
    output_dir="reconstructed",
    duration=None,
    NFE=32,
    cfg_scale=1.0,
    TF=False,
    decode_method="ola_smooth",
    extensions=(".wav", ".flac", ".mp3"),
):
    input_path = Path(input_dir)
    output_path = Path(output_dir)
    output_path.mkdir(parents=True, exist_ok=True)

    audio_files = []
    for ext in extensions:
        audio_files.extend(sorted(input_path.rglob(f"*{ext}")))
    audio_files.sort(key=lambda p: p.name)

    if not audio_files:
        print(f"No audio files found in {input_dir} with extensions {extensions}")
        return []

    print(f"Found {len(audio_files)} audio file(s) in {input_dir}")
    saved_paths = []

    for audio_path in tqdm(audio_files, desc="Batch Resynthesis"):
        save_path = output_path / f"{audio_path.stem}_reconstructed.wav"
        atoms_src, contexts_src = load_and_encode(engine, str(audio_path), max_duration=duration)

        atoms = atoms_src
        contexts = contexts_src

        cold_start = True
        if TF is not True and TF is not False:
            cold_start = False
            tf_actual = False
        else:
            tf_actual = TF

        timeline = engine.build_base_timeline(
            atoms_129D=atoms,
            context_embeddings=contexts,
            default_TF=tf_actual
        )

        if not cold_start:
            for t in range(0, 5):
                timeline[t]["TF"] = True

        completed_timeline = engine.generate(timeline, NFE=NFE, cfg_scale=cfg_scale)
        final_wav = engine.decode_timeline(completed_timeline, output_path=None, method=decode_method)

        sf_audio = final_wav.transpose(0, 1).numpy()
        sf.write(str(save_path), sf_audio, engine.sr)
        saved_paths.append(str(save_path))

    print(f"\n✅ Batch resynthesis complete — {len(saved_paths)} file(s) saved to {output_dir}/")
    return saved_paths

def sticky_curve_torch(n_points=100, stickiness=1.0):
    if stickiness <= 0:
        raise ValueError("Stickiness must be a positive value greater than 0.")
    stickiness = 1/stickiness
    alpha_linear = torch.linspace(0, 1, n_points)
    eps = 1e-8
    alpha_linear = alpha_linear.clamp(eps, 1 - eps)
    alpha_sticky = alpha_linear.pow(stickiness) / (
        alpha_linear.pow(stickiness) + (1 - alpha_linear).pow(stickiness)
    )
    return alpha_sticky

def low_pass_filter(signal, alpha=0.5):
    filtered = torch.zeros_like(signal)
    filtered[0] = signal[0]
    for t in range(1, signal.shape[0]):
        filtered[t] = alpha * signal[t] + (1 - alpha) * filtered[t-1]
    for i in range(9):
        for t in range(1, signal.shape[0]):
            filtered[t] = alpha * filtered[t] + (1 - alpha) * filtered[t-1]
    return filtered

def slerp(v0, v1, alpha, eps=1e-7):
    v0 = v0 / v0.norm(p=2)
    v1 = v1 / v1.norm(p=2)
    dot = torch.clamp(torch.dot(v0, v1), -1.0 + eps, 1.0 - eps)
    theta = torch.acos(dot)
    if theta < eps:
        return (1 - alpha) * v0 + alpha * v1
    sin_theta = torch.sin(theta)
    w0 = torch.sin((1 - alpha) * theta) / sin_theta
    w1 = torch.sin(alpha * theta) / sin_theta
    return w0 * v0 + w1 * v1

def run_interpolation_pipeline(
    engine,
    audio_path_1,
    audio_path_2,
    timeline_size=300,
    stay_time=1,
    stickyness = 1.0,
    plot_stickyness_curve=False,
    play=True,
    save_path=None,
    NFE = 32,
    cfg_scale = 1.0,       
    context_static=True,  
    decode_method="ola_smooth",
    cache=True
):
    alpha_values      = sticky_curve_torch(n_points=timeline_size - 2 * stay_time, stickiness=stickyness)
    alpha_values_full = torch.cat([torch.zeros(stay_time), alpha_values, torch.ones(stay_time)])
    alpha_values_full = low_pass_filter(alpha_values_full, alpha=0.5)

    if plot_stickyness_curve:
        plt.figure(figsize=(10, 4))
        plt.plot(alpha_values_full.detach().cpu().numpy())
        plt.title(f'Interpolation Values with Stickiness={stickyness}')
        plt.grid()
        plt.show()

    cache_1_found = False
    cache_2_found = False
    
    filename_1 = Path(audio_path_1).stem
    filename_2 = Path(audio_path_2).stem
    
    atoms_1_path    = filename_1 + "_atoms.pt"
    contexts_1_path = filename_1 + "_contexts.pt"
    
    atoms_2_path    = filename_2 + "_atoms.pt"
    contexts_2_path = filename_2 + "_contexts.pt"

    if cache:
        if Path(atoms_1_path).exists() and Path(contexts_1_path).exists():
            print(f"Loading cached encodings for {audio_path_1}...")
            atoms_1    = torch.load(atoms_1_path)
            contexts_1 = torch.load(contexts_1_path)
            cache_1_found = True

        if Path(atoms_2_path).exists() and Path(contexts_2_path).exists():
            print(f"Loading cached encodings for {audio_path_2}...")
            atoms_2    = torch.load(atoms_2_path)
            contexts_2 = torch.load(contexts_2_path)
            cache_2_found = True

    if not cache_1_found:
        atoms_1, contexts_1 = load_and_encode(engine, audio_path_1, max_duration=31)
    if not cache_2_found:
        atoms_2, contexts_2 = load_and_encode(engine, audio_path_2, max_duration=31)

    if cache:
        if not cache_1_found:
            torch.save(atoms_1, atoms_1_path)
            torch.save(contexts_1, contexts_1_path)
        if not cache_2_found:
            torch.save(atoms_2, atoms_2_path)
            torch.save(contexts_2, contexts_2_path)

    if stay_time < 0 or not isinstance(stay_time, int):
        raise ValueError("Stay time must be a non-negative integer.")

    if not context_static:
        if len(contexts_1) < timeline_size or len(contexts_2) < timeline_size:
            raise ValueError("Audio does not have enough context embeddings for the timeline size.")
        contexts_1 = contexts_1[:timeline_size]
        contexts_2 = contexts_2[:timeline_size]

    c0 = contexts_1[0]
    c1 = contexts_2[0]

    atoms = [None] * timeline_size
    contexts = [] 

    alpha_values_full = alpha_values_full.to(c0.device)

    for t in range(timeline_size):
        alpha = alpha_values_full[t]
        
        # 1. Slerp CLAP Contexts
        if context_static:
            ctx = slerp(c0, c1, alpha)
        else:
            ctx = slerp(contexts_1[t], contexts_2[t], alpha)
        contexts.append(ctx)

    timeline = engine.build_base_timeline(
        atoms_129D=atoms,
        context_embeddings=contexts,
        default_TF=False
    )

    completed_timeline = engine.generate(timeline, NFE=NFE, cfg_scale=cfg_scale)
    final_wav = engine.decode_timeline(completed_timeline, output_path=None, method=decode_method)

    if play:
        print(f"Interpolation: {Path(audio_path_1).stem} -> {Path(audio_path_2).stem}")
        display(Audio(final_wav, rate=engine.sr))

    if save_path != None:
        sf_audio = final_wav.transpose(0, 1).numpy()
        sf.write(save_path, sf_audio, engine.sr)
        print(f"✅ Interpolated audio saved to: {save_path}")

    return final_wav

# ==========================================
# FLOW INFERENCE ENGINE
# ==========================================



def _gin_value(v):
    return f'"{v}"' if isinstance(v, str) else str(v)


class FlowInference:
    """
    Generation from a trained model directory, in both modes (design: Inference).
    The codec and the geometry come from <model_dir>/checkpoints/inference.gin. Latents inside the timeline are in model units (standardised if the model was).
    """

    def __init__(
        self,
        model_dir: str,
        device: Optional[str] = None,
        verbose: bool = False,
        checkpoint: str = "best",
    ):
        if device is None:
            device = "cuda" if torch.cuda.is_available() else "cpu"
        model_dir = Path(model_dir)
        gin_path = model_dir / "checkpoints" / "inference.gin"
        if not gin_path.exists():
            raise FileNotFoundError(
                f"Expected inference config at {gin_path}. "
                "Run training first to generate this file."
            )
        raw = parse_gin_config(gin_path)
        codec_name = raw.get("codec")
        if not isinstance(codec_name, str):
            raise ConfigError(f"{gin_path}: codec is required (this inference.gin was not written by this version)")
        info = scapes_codecs.get_codec_info(codec_name)
        geom = geometry_from_inference_gin(raw, info)

        arch = {
            "d_model": _get_nested(raw, ["model", "d_model"], None),
            "nhead": _get_nested(raw, ["model", "nhead"], None),
            "num_layers": _get_nested(raw, ["model", "num_layers"], None),
            "dim_feedforward": _get_nested(raw, ["model", "dim_feedforward"], None),
        }
        if any(v is None for v in arch.values()):
            size = _get_nested(raw, ["model", "size"], None)
            if size not in _SIZE_TABLE:
                raise ConfigError(f"{gin_path}: model architecture is missing (model.size or the four model.* lines)")
            arch = dict(_SIZE_TABLE[size])
        self._setup(raw, info, geom, arch, device, verbose)
        # trained with GUI = True: the CLAP embeddings of audio are rewritten with the atlas of the training data
        if (model_dir / "atlas.npz").exists():
            self.atlas = Atlas.load(model_dir / "atlas.npz")

        # ─── Load checkpoint weights ───
        flow_name, local_name = self._resolve_checkpoint_names(checkpoint, model_dir)
        for name, target_model, label in [(flow_name, self.model, "flow model"),
                                          (local_name, self.local_encoder, "local encoder")]:
            ckpt_path = model_dir / "checkpoints" / name
            if not ckpt_path.exists():
                raise FileNotFoundError(
                    f"Checkpoint not found at {ckpt_path}. "
                    f"Train a model first or point model_dir to a valid checkpoint directory."
                )
            state = torch.load(ckpt_path, map_location=self.device, weights_only=True)
            if isinstance(state, dict) and 'model_state_dict' in state:
                target_model.load_state_dict(state['model_state_dict'])
            else:
                target_model.load_state_dict(state)
            if self.verbose:
                print(f"  Loaded {label} from {ckpt_path.name}")

        # ─── Latent statistics of standardised models ───
        if self.standardize:
            stats_path = model_dir / "checkpoints" / "latent_stats.pt"
            if not stats_path.exists():
                raise FileNotFoundError(f"{stats_path} is missing but training.standardize_latents is True")
            stats = torch.load(stats_path, map_location=self.device, weights_only=True)
            self.mu, self.std = stats["mu"].float(), stats["std"].float()

    # Random-init engine with the default geometry of the codec (generation.py; S3 timing); weights are not loaded and the
    # codec is only loaded at the first decode. geometry: optional gin lines, e.g. {"conditioning_rate": 10} or the
    # model.* lines of size "custom".
    @classmethod
    def from_config(cls, codec: str, size: str = "large", geometry: Optional[dict] = None,
                    device: Optional[str] = None, seed: int = 0):
        if device is None:
            device = "cuda" if torch.cuda.is_available() else "cpu"
        lines = [f'codec = "{scapes_codecs.canonical(codec)}"']
        lines += [f"{k} = {_gin_value(v)}" for k, v in (geometry or {}).items()]
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "dataprep.gin"
            path.write_text("\n".join(lines) + "\n")
            raw = parse_gin_config(path)
            info = scapes_codecs.get_codec_info(codec)
            geom = resolve_geometry(load_dataprep_config(path), info)
        if size == "custom":
            arch = {k: _get_nested(raw, ["model", k], None) for k in ("d_model", "nhead", "num_layers", "dim_feedforward")}
            if any(v is None for v in arch.values()):
                raise ConfigError("size 'custom' needs model.d_model, nhead, num_layers and dim_feedforward in the gin lines")
        else:
            arch = dict(_SIZE_TABLE[size])
        torch.manual_seed(seed)
        obj = cls.__new__(cls)
        obj._setup(raw, info, geom, arch, device, False)
        return obj

    def _setup(self, raw, info, geom, arch, device, verbose):
        self.device = device
        self.verbose = verbose
        self.info = info
        self.geom = geom
        self.mode = geom.mode
        # print_resolution(geom.resolution)
        self.sr = info.sample_rate            # output rate (codec rate)
        self.load_sr = 48000                  # rate of the audio given to CLAP and the helper pipelines
        self.frame_rate = info.frame_rate
        self.latent_dim = geom.latent_dim
        self._codec = None
        self._context_model = None
        self.atlas = None   # set by __init__ for a model trained with GUI = True
        self.mu = self.std = None
        self.standardize = bool(_get_nested(raw, ["training", "standardize_latents"], False))

        # ─── Geometry in frames ───
        frame_dim = geom.frame_dim
        model_frames = geom.unit_frames + geom.prefix_frames
        self.unit_frames = geom.unit_frames
        self.segment_length = geom.memory_units
        self.context_seconds = geom.context_seconds
        self.context_samples = int(round(self.context_seconds * self.load_sr))
        self.semantic_random_extension = _get_nested(raw, ["dataset", "semantic_random_extension"], True)

        # ─── Models ───
        hidden = int(_get_nested(raw, ["local_encoder", "hidden_dim"], 256))
        entangle = _get_nested(raw, ["local_encoder", "time_entanglement"], True)
        compression = int(_get_nested(raw, ["local_encoder", "temporal_compression"], 1))
        if geom.mode == "autoregressive" and compression != 1:
            raise NotImplementedError("autoregressive mode needs local_encoder.temporal_compression = 1")
        self.local_encoder = LocalEncoder(
            in_channels=frame_dim,
            hidden_dim=hidden,
            out_channels=arch["d_model"],
            time_entanglement=entangle,
            temporal_compression=compression,
        ).to(device).eval()
        self.model = FlowModel(
            frame_dim=frame_dim,
            context_vector_dim=1024,
            num_past_atoms=geom.memory_units,
            frames_per_atom=model_frames,
            d_model=arch["d_model"],
            nhead=arch["nhead"],
            num_layers=arch["num_layers"],
            dim_feedforward=arch["dim_feedforward"],
            memory_frames=geom.memory_frames if geom.mode == "autoregressive" else None,
            device=device,
            past_mode=str(_get_nested(raw, ["model", "past_mode"], "null")),
        ).to(device).eval()
        if self.verbose:
            for m in [self.local_encoder, self.model]:
                n = sum(p.numel() for p in m.parameters() if p.requires_grad)
                print(f"  {m.__class__.__name__}: {n:,} params")

        self.timeline: List[Dict[str, Any]] = []

        # Generation options, read at every step. past_seconds: how much of the past is attended (None: all of the
        # memory the model was built for, 0: none); solver, schedule and cfg_mode: SCAPES.auxiliar.ode_solvers.
        self.past_seconds: Optional[float] = None
        self.solver, self.schedule, self.cfg_mode = "euler", "uniform", "all"
        self._enc_cache: Dict[int, Any] = {}      # atoms: encoded past of each atom of the timeline, by index

    # The codec and CLAP are loaded at first use
    @property
    def codec(self):
        if self._codec is None:
            self._codec = scapes_codecs.get_codec(self.info.name, self.device)
        return self._codec

    @property
    def context_model(self):
        if self._context_model is None:
            from SCAPES.auxiliar.clap_wrapper import CLAPWrapper
            self._context_model = CLAPWrapper(version="2023", use_cuda=(str(self.device).startswith("cuda")))
        return self._context_model

    # "best" falls back to "last" when training had no validation split (no best checkpoint is written then)
    @staticmethod
    def _resolve_checkpoint_names(checkpoint, model_dir):
        if checkpoint == "best":
            if not (Path(model_dir) / "checkpoints" / "best_flow_model.pt").exists():
                print("No best checkpoint (training had no validation split): using the last one.")
                return "last_flow_model.pt", "last_local_encoder.pt"
            return "best_flow_model.pt", "best_local_encoder.pt"
        elif checkpoint == "last":
            return "last_flow_model.pt", "last_local_encoder.pt"
        elif isinstance(checkpoint, int):
            return f"epoch_{checkpoint}_flow_model.pt", f"epoch_{checkpoint}_local_encoder.pt"
        elif isinstance(checkpoint, str) and checkpoint.isdigit():
            return f"epoch_{checkpoint}_flow_model.pt", f"epoch_{checkpoint}_local_encoder.pt"
        else:
            raise ValueError(f"checkpoint must be 'best', 'last', or an int (epoch number), got {checkpoint}")

    def load_audio_to_tensor(self, audio_path: str) -> torch.Tensor:
        audio_input, _ = librosa.load(audio_path, sr=self.load_sr, mono=False)
        audio_tensor = torch.tensor(audio_input).unsqueeze(0)

        if audio_tensor.dim() == 2 or audio_tensor.shape[1] == 1:
            if audio_tensor.dim() == 2:
                audio_tensor = audio_tensor.unsqueeze(1)
            audio_tensor = audio_tensor.repeat(1, 2, 1)

        elif audio_tensor.shape[1] > 2:
            audio_tensor = audio_tensor[:, :2, :]

        return audio_tensor.to(self.device).float()

    # Start samples (48 kHz) of the generation units that fit in `total_samples`, and the unit length in 48 kHz samples
    def _unit_starts(self, total_samples):
        g = self.geom
        if g.atom_type != "frames":
            # sample-level atoms: K atoms of C samples every H samples at the codec rate, positions mapped to 48 kHz
            N = int(total_samples * g.sample_rate // self.load_sr)
            K = atom_count(N, g.atom_samples, g.hop_samples)
            starts = [int(round(k * g.hop_samples * self.load_sr / g.sample_rate)) for k in range(K)]
            return starts, int(round(g.atom_samples * self.load_sr / g.sample_rate))
        seg = int(frames_to_samples_48k(g.unit_frames, g))
        starts = []
        k = 0
        while True:
            start = int(frames_to_samples_48k(k * g.unit_hop_frames, g))
            if start + seg > total_samples:
                break
            starts.append(start)
            k += 1
        return starts, seg

    @torch.no_grad()
    def encode_audio_to_atoms(self, audio_tensor: torch.Tensor) -> List[torch.Tensor]:
        """Units [1, frame_dim, U] in model units (standardised latents, plus the scale channel if the codec has one)."""
        g = self.geom
        audio_tensor = audio_tensor.to(self.device)
        if audio_tensor.dim() == 2:
            audio_tensor = audio_tensor.unsqueeze(0)
        starts, seg = self._unit_starts(audio_tensor.shape[-1])
        units = []
        if g.mode == "autoregressive":
            enc = self.codec.encode(audio_tensor, self.load_sr)
            z = self._standardise(enc.z)
            for k in range(len(starts)):
                units.append(z[:, :, k * g.unit_frames:(k + 1) * g.unit_frames])
            return units
        if g.atom_type != "frames":
            # segments are cut at the codec rate and encoded on their own, in batches of 64
            x = self.codec.prepare(audio_tensor, self.load_sr)
            C, H = g.atom_samples, g.hop_samples
            for b0 in range(0, len(starts), 64):
                segs = torch.stack([x[0, :, k * H:k * H + C] for k in range(b0, min(len(starts), b0 + 64))])
                enc = self.codec.encode(segs, g.sample_rate)
                z = self._standardise(enc.z)
                if g.has_scale:
                    z = torch.cat([z, enc.scale.reshape(-1, 1, 1).expand(-1, 1, z.shape[-1])], dim=1)
                units += [z[i:i + 1] for i in range(z.shape[0])]
            return units
        for start in starts:
            enc = self.codec.encode(audio_tensor[:, :, start:start + seg], self.load_sr)
            z = self._standardise(enc.z)[:, :, :g.unit_frames]
            if g.has_scale:
                scale = enc.scale.reshape(-1, 1, 1).expand(-1, 1, g.unit_frames)
                z = torch.cat([z, scale], dim=1)
            units.append(z)
        return units

    def _standardise(self, z):
        if self.mu is None:
            return z
        return (z - self.mu.view(1, -1, 1).to(z.device)) / self.std.view(1, -1, 1).to(z.device)

    @torch.no_grad()
    def compute_context_track(self, audio_tensor: torch.Tensor) -> List[torch.Tensor]:
        total_samples = audio_tensor.shape[-1]
        starts, _ = self._unit_starts(total_samples)
        context_embeddings = []
        last_valid_emb = None
        for start in starts:
            end = start + self.context_samples
            if end <= total_samples:
                emb = self.context_model.compute_embedding(
                    audio_tensor[:, :, start:end],
                    og_sr=self.load_sr,
                    random_extension=self.semantic_random_extension,
                ).squeeze(0)
                context_embeddings.append(emb)
                last_valid_emb = emb
            elif last_valid_emb is not None:
                context_embeddings.append(last_valid_emb)
            else:
                raise ValueError("Audio file is too short to compute even one context window!")
        if self.atlas is not None:
            context_embeddings = list(self.atlas.autoencode(torch.stack(context_embeddings)))
        return context_embeddings

    def build_base_timeline(self, atoms_129D, context_embeddings, default_TF=False):
        if len(atoms_129D) != len(context_embeddings):
            raise ValueError("Length mismatch!")

        timeline = []
        for t in range(len(atoms_129D)):
            step_dict = {
                "step": t,
                "atom_given": atoms_129D[t],
                "context_embedding": context_embeddings[t],
                "atom_generated": None,
                "TF": default_TF
            }
            timeline.append(step_dict)

        self.timeline = timeline
        return timeline

    def generate_soundscape(
        self,
        clap_embeddings: List[torch.Tensor],
        nfe: int = 16,
        cfg_scale: float = 1.0,
        output_path: Optional[str] = None,
        seed: Optional[int] = None,
    ) -> torch.Tensor:
        """
        Generate audio from a sequence of precomputed CLAP embeddings (one per unit), without an input audio file.
        The past is filled from the generated units (zeros, masked, before the first ones).
        seed: if given, seeds torch before the first solve and is the base seed of stochastic decoders; otherwise the
        global torch RNG is used as it is.

        Returns:
            audio tensor [C, N] at the codec rate
        """
        if seed is not None:
            torch.manual_seed(seed)
        self.decode_seed = 0 if seed is None else int(seed)
        timeline = self.build_base_timeline(
            atoms_129D=[None] * len(clap_embeddings),
            context_embeddings=clap_embeddings,
            default_TF=False,
        )
        timeline = self.generate(timeline, NFE=nfe, cfg_scale=cfg_scale)
        return self.decode_timeline(timeline, output_path=output_path)

    # Unit of the past at step i: the given one when teacher-forced, else the generated one ([1, frame_dim, U])
    def _unit_at(self, timeline, i):
        step = timeline[i]
        return (step["atom_given"] if step["TF"] else step["atom_generated"]).to(self.device)

    # Units of the past that the knob keeps: atoms (newest first) or, in AR mode, frames (a multiple of the block size).
    def past_kept(self, seconds: Optional[float]) -> int:
        g, res = self.geom, self.geom.resolution
        if res.mode == "atoms":
            full = g.memory_units
        else:
            full = g.memory_frames
        if seconds is None:
            return full
        if seconds <= 0:
            return 0
        m = math.ceil(seconds * res.latent_rate - 1e-9)                     # latents of past
        if res.mode == "atoms":
            return min(full, max(1, -(-(m - res.crossfade) // res.n)))
        B = g.unit_frames
        return min(full, -(-m // B) * B)

    def past_seconds_max(self) -> float:
        """Seconds of past the model attends when nothing is limited."""
        res = self.geom.resolution
        return res.memory_latents / res.latent_rate

    # Encoded atom i of the timeline (cached: the encoder acts on each atom alone, and an atom does not change once made)
    def _encoded_atom(self, timeline, i):
        a = self._unit_at(timeline, i)
        hit = self._enc_cache.get(i)
        if hit is not None and hit[0] is a:
            return hit[1]
        e = self.local_encoder(a.unsqueeze(0))[0, 0]                        # [T', d]
        self._enc_cache[i] = (a, e)
        for k in [k for k in self._enc_cache if k < i - 2 * self.geom.memory_units - 2]:
            del self._enc_cache[k]
        return e

    # Atoms: the M previous atoms -> encoded past [1, M, T', d]; the missing (before the start) and the ones the knob drops
    # (the oldest) are the null embedding, as in training.
    def _atoms_past(self, timeline, t, past_seconds=None):
        g = self.geom
        M = g.memory_units
        keep = self.past_kept(past_seconds)
        num_nulls = max(M - t, M - keep, 0)
        num_nulls = min(num_nulls, M)
        mask_mode = self.model.past_mode == "mask"
        if num_nulls == M:
            real = None
        else:
            real = torch.stack([self._encoded_atom(timeline, i) for i in range(t - M + num_nulls, t)], 0).unsqueeze(0)
        if num_nulls == 0:
            return (self._flagged(real, 0), None) if mask_mode else (real, None)
        if mask_mode:       # the dropped atoms are not attended: zeros stand in, the flag channel says so
            T = real.size(2) if real is not None else self.geom.unit_frames
            filler = torch.zeros(1, num_nulls, T, self.model.null_past_embed.size(-1), device=self.device)
            enc = filler if real is None else torch.cat([filler, real], 1)
            return self._flagged(enc, num_nulls), None
        nulls = self.model.null_past_embed.expand(1, num_nulls, -1, -1)
        return (nulls if real is None else torch.cat([nulls, real], 1)), None

    # mask mode: the encoded past [1, N, T, d] with the flag channel (1 for the first n_masked units)
    def _flagged(self, enc, n_masked):
        flag = torch.zeros(*enc.shape[:3], 1, device=enc.device, dtype=enc.dtype)
        flag[:, :n_masked] = 1
        return torch.cat([enc, flag], -1)

    # AR: one window of the last W frames. When fewer exist (t*B < W) the missing oldest frames are zeros and masked, as
    # in training (generation-start condition); the knob masks more of the oldest ones. The clean prefix is the last o frames
    # of that window (zeros if missing).
    def _ar_past(self, timeline, t, past_seconds=None):
        g = self.geom
        W, o = g.memory_frames, g.prefix_frames
        frames = [self._unit_at(timeline, i) for i in range(t)]
        past = torch.cat(frames, dim=-1)[..., -W:] if frames else torch.zeros(1, g.frame_dim, 0, device=self.device)
        missing = W - past.shape[-1]
        if missing > 0:
            past = F.pad(past, (missing, 0))
        masked_n = max(missing, W - self.past_kept(past_seconds))
        if masked_n > missing:
            past = past.clone()
            past[..., :masked_n] = 0
        encoded_past = self.local_encoder(past.unsqueeze(1))              # [1, 1, W, d_model]
        masked = (torch.arange(W, device=self.device) < masked_n).view(1, 1, W, 1)
        if self.model.past_mode == "mask":
            encoded_past = torch.cat([encoded_past, masked.to(encoded_past.dtype)], -1)
        elif masked_n > 0:
            encoded_past = torch.where(masked, self.model.null_past_embed[:, :, :W], encoded_past)
        prefix = past[..., -o:].transpose(1, 2).contiguous() if o > 0 else None
        return encoded_past, prefix

    # One step of generate: the unit of step t from the units before it and the step's context embedding. It is stored
    # in timeline[t]["atom_generated"] and returned ([1, frame_dim, U]). Real-time use: append a step to the timeline,
    # call this, decode the unit. The models must be in eval mode (generate sets it).
    @torch.no_grad()
    def generate_step(self, timeline: List[Dict[str, Any]], t: int, NFE: int = 32, cfg_scale: float = 1.0):
        g = self.geom
        if g.mode == "autoregressive":
            encoded_past, prefix = self._ar_past(timeline, t, self.past_seconds)
        else:
            encoded_past, prefix = self._atoms_past(timeline, t, self.past_seconds)

        context = timeline[t]["context_embedding"].to(self.device)
        if context.dim() == 1:
            context = context.unsqueeze(0)

        x0 = torch.randn(1, g.unit_frames, g.frame_dim, device=self.device)

        pred = self.model.generate(
            x0=x0,
            encoded_past=encoded_past,
            clap_context=context,
            max_nfe=NFE,
            cfg_scale=cfg_scale,
            prefix=prefix,
            solver=self.solver,
            schedule=self.schedule,
            cfg_mode=self.cfg_mode,
        )

        timeline[t]["atom_generated"] = pred.transpose(1, 2)
        return timeline[t]["atom_generated"]

    @torch.no_grad()
    def generate(self, timeline: List[Dict[str, Any]], NFE: int = 32, cfg_scale: float = 1.0) -> List[Dict[str, Any]]:
        self.model.eval()
        self.local_encoder.eval()

        if not timeline:
            raise ValueError("Timeline is empty!")

        g = self.geom
        total_steps = len(timeline)
        if self.verbose:
            print(f"\n--- Starting Generation over {total_steps} steps (NFE={NFE}, CFG={cfg_scale}) ---")

        for t in tqdm(range(total_steps), desc="Solving ODE", disable=not self.verbose):
            self.generate_step(timeline, t, NFE, cfg_scale)

        if self.verbose:
            print("✅ Generation Complete!")
        return timeline

    # Atoms: overlap-add (with V1's scale smoothing iff the codec has a scale). AR: the streaming decoder, once per block.
    @torch.no_grad()
    def decode_timeline(self, timeline: List[Dict[str, Any]], output_path: str = None, method: str = "ola_smooth"):
        if not timeline:
            raise ValueError("Timeline is empty!")
        if method != "ola_smooth":
            raise ValueError(f"Method '{method}' removed/unsupported. Please use 'ola_smooth'.")
        g = self.geom
        seed = getattr(self, "decode_seed", 0)

        units, generated = [], []
        for step in timeline:
            atom = step.get("atom_generated")
            is_generated = atom is not None
            if atom is None:
                atom = step.get("atom_given")
            if atom is None:
                atom = torch.zeros(1, g.frame_dim, g.unit_frames, device=self.device)
            units.append(atom.to(self.device))
            generated.append(is_generated)

        if g.mode == "autoregressive":
            renderer = StreamRenderer(self.codec)
            for atom in units:
                renderer.push(self._unstandardise(atom[:, :g.latent_dim, :]))
            audio = renderer.finish()
        else:
            if self.verbose:
                print("\n--- Rendering Audio Timeline (Smooth Mode) ---")
            audio = render_atoms(self.codec, units, g, self.mu, self.std, base_seed=seed, smooth=generated)
        final_audio_tensor = audio.cpu()

        if output_path:
            sf.write(str(output_path), final_audio_tensor.transpose(0, 1).numpy(), self.sr)
            if self.verbose:
                print(f"✅ Audio rendered and saved to: {output_path}")
        return final_audio_tensor

    def _unstandardise(self, z):
        if self.mu is None:
            return z
        return z * self.std.view(1, -1, 1).to(z.device) + self.mu.view(1, -1, 1).to(z.device)
