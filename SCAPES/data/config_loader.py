import ast
import difflib
from dataclasses import dataclass, field
from pathlib import Path
from typing import Optional, Union


from SCAPES.errors import ConfigError  # noqa: F401  (re-exported; defined in errors.py so generation.py stays torch-free)



@dataclass
class DataprepConfig:
    # The three generation keys: the codec (canonical name, required) and the two optional conditioning keys
    codec_name: Optional[str] = None
    conditioning_rate: Optional[float] = None
    conditioning_memory_seconds: Optional[float] = None
    semantic_context_seconds: float = 1.0
    semantic_random_extension: bool = True
    precompute_batch_size: int = 128
    val_split_ratio: float = 0.1
    test_split_ratio: float = 0.0
    train_split: Optional[str] = None
    val_split: Optional[str] = None
    hop_atoms: int = 1
    seed: int = 42
    device: str = "auto"
    cherry_picking: str = ""     # path to cherry_picking.csv; "" = none
    GUI: bool = True             # True (default): dataprep ends with the atlas step (SCAPES/auxiliar/atlas.py)
    atoms_rule: str = "fixed"    # the atom rule of atoms codecs: "fixed" (default, generation_fixed.py) or "old" (generation.py)


_GIN_MAP = [
    (["codec"], "codec_name"),
    (["conditioning_rate"], "conditioning_rate"),
    (["conditioning_memory_seconds"], "conditioning_memory_seconds"),
    (["semantic", "context_seconds"], "semantic_context_seconds"),
    (["semantic", "random_extension"], "semantic_random_extension"),
    (["precompute", "batch_size"], "precompute_batch_size"),
    (["splits", "val_split_ratio"], "val_split_ratio"),
    (["splits", "test_ratio"], "test_split_ratio"),
    (["splits", "train_split"], "train_split"),
    (["splits", "val_split"], "val_split"),
    (["dataset", "hop_atoms"], "hop_atoms"),
    (["seed"], "seed"),
    (["device"], "device"),
    (["cherry_picking"], "cherry_picking"),
    (["GUI"], "GUI"),
    (["atoms_rule"], "atoms_rule"),
]


def _set_nested(config, dotted_key, value):
    keys = [k for k in dotted_key.split(".") if k]
    current = config
    for key in keys[:-1]:
        if key not in current or not isinstance(current[key], dict):
            current[key] = {}
        current = current[key]
    if keys:
        current[keys[-1]] = value


def _parse_gin_value(raw_value):
    value = raw_value.strip()
    lowered = value.lower()
    if lowered == "true":
        return True
    if lowered == "false":
        return False
    if lowered in ["none", "null"]:
        return None
    try:
        return ast.literal_eval(value)
    except Exception:
        return value


def _strip_inline_comment(line):
    result = []
    in_single = False
    in_double = False
    escape = False
    for ch in line:
        if escape:
            result.append(ch)
            escape = False
            continue
        if ch == "\\":
            result.append(ch)
            escape = True
            continue
        if ch == "'" and not in_double:
            in_single = not in_single
        elif ch == '"' and not in_single:
            in_double = not in_double
        if ch == "#" and not in_single and not in_double:
            break
        result.append(ch)
    return "".join(result).strip()


def _is_value_complete(value):
    stack = []
    in_single = False
    in_double = False
    escape = False
    for ch in value:
        if escape:
            escape = False
            continue
        if ch == "\\":
            escape = True
            continue
        if ch == "'" and not in_double:
            in_single = not in_single
            continue
        if ch == '"' and not in_single:
            in_double = not in_double
            continue
        if in_single or in_double:
            continue
        if ch in "[({":
            stack.append(ch)
        elif ch in "])}":
            if stack:
                stack.pop()
    return not stack and not in_single and not in_double


# keys: a list that receives the dotted key of every assignment in file order (so a later line cannot hide an earlier one).
def parse_gin_config(path: Path, keys=None):
    config = {}
    current_key = None
    value_parts = []
    with open(path, "r") as f:
        for raw_line in f:
            line = _strip_inline_comment(raw_line)
            if not line:
                continue

            if current_key is None:
                if "=" not in line:
                    continue
                key, value = line.split("=", 1)
                key = key.strip()
                value = value.strip()
                if not key:
                    continue
                current_key = key
                value_parts = [value]
                if keys is not None:
                    keys.append(key)
            else:
                value_parts.append(line.strip())

            value_str = " ".join(value_parts)
            if _is_value_complete(value_str):
                _set_nested(config, current_key, _parse_gin_value(value_str))
                current_key = None
                value_parts = []

    if current_key is not None and value_parts:
        value_str = " ".join(value_parts)
        _set_nested(config, current_key, _parse_gin_value(value_str))

    return config


def load_config(gin_path: Path):
    if gin_path.is_dir():
        gin_path = gin_path / "dataprep.gin"
    if not gin_path.exists():
        return {}, None
    return parse_gin_config(gin_path), gin_path


def load_dataprep_config(gin_path: Path) -> DataprepConfig:
    path = Path(gin_path)
    if path.is_dir():
        candidate = path / "config" / "dataprep.gin"
        if candidate.exists():
            path = candidate
        else:
            path = path / "dataprep.gin"
    if not path.exists():
        raise FileNotFoundError(f"Gin config not found: {path}")

    written = []
    raw = parse_gin_config(path, written)
    _check_rejected_keys(written, path)
    _check_known_keys(written, path)
    cfg = DataprepConfig()
    for keys, attr in _GIN_MAP:
        val = _get_nested(raw, keys, None)
        if val is not None:
            setattr(cfg, attr, val)
    _check_required(cfg, path)
    if not isinstance(cfg.GUI, bool):
        raise ConfigError(f"{path}: GUI must be True or False")
    if not isinstance(cfg.cherry_picking, str):
        raise ConfigError(f"{path}: cherry_picking must be a quoted path, or \"\" for none")
    return cfg


# Dotted keys of a parsed gin dict (for files read without the list of written keys).
def _flatten_keys(raw, prefix=""):
    keys = []
    for k, v in raw.items():
        if isinstance(v, dict):
            keys += _flatten_keys(v, f"{prefix}{k}.")
        else:
            keys.append(f"{prefix}{k}")
    return keys


# Keys of the earlier designs: the geometry now follows from the three generation keys.
def _check_rejected_keys(written, path):
    for key in written:
        if key == "codec.name":
            raise ConfigError(f"{path}: 'codec.name' was renamed: write codec = \"<name>\" "
                              f"(encodec24, spectrostream, encodec48, music2latent)")
        if key == "generation.mode":
            raise ConfigError(f"{path}: 'generation.mode' is not a key any more: the mode follows from the codec and "
                              f"cannot be set")
        if key.startswith(("atoms.", "ar.")) or key == "dataset.memory_buffer_atoms":
            raise ConfigError(f"{path}: '{key}' is derived from conditioning_rate and conditioning_memory_seconds "
                              f"(docs/generation_modes.html)")


# Refused by the two loaders only: old model folders still write the line in inference.gin, and geometry reads that file.
def _check_known_keys(written, path):
    for key in written:
        if key in _REFUSED_KEYS:
            raise ConfigError(f"{path}: '{key}' {_REFUSED_KEYS[key]}")
        if key in KNOWN_KEYS:
            continue
        if key in _RENAMED_KEYS:
            raise ConfigError(f"{path}: '{key}' was renamed: write {_RENAMED_KEYS[key]}")
        close = difflib.get_close_matches(key, sorted(KNOWN_KEYS), n=1)
        hint = f"; did you mean '{close[0]}'?" if close else ""
        raise ConfigError(f"{path}: unknown key '{key}'{hint}")


def _check_required(cfg, path):
    from SCAPES.generation import CODECS, WRAPPER_TO_CANONICAL

    users = [k for k, v in CODECS.items() if v.user]
    if cfg.codec_name is None:
        raise ConfigError(f"{path}: 'codec' is required, one of {users}")
    if cfg.codec_name not in CODECS:
        if cfg.codec_name in WRAPPER_TO_CANONICAL:
            raise ConfigError(f"{path}: use the canonical name {WRAPPER_TO_CANONICAL[cfg.codec_name]} "
                              f"instead of {cfg.codec_name!r}")
        raise ConfigError(f"{path}: unknown codec {cfg.codec_name!r}, one of {users}")


def _get_nested(config, keys, default=None):
    current = config
    for key in keys:
        if not isinstance(current, dict) or key not in current:
            return default
        current = current[key]
    return current


# ─── Training Config ────────────────────────────────────────────────────────────

# Canonical names in size order: petite, tiny, small, medium, large, extra_large. Musical-dynamics aliases:
# pp = petite, p = tiny, mp = small, mf = medium, f = large, ff = extra_large. Explicit d_model/nhead/num_layers/ff keep working.
_SIZE_TABLE = {
    "petite":      {"d_model": 256,  "num_layers": 4,  "nhead": 4,  "dim_feedforward": 1024},
    "tiny":        {"d_model": 384,  "num_layers": 5,  "nhead": 6,  "dim_feedforward": 1536},
    "small":       {"d_model": 512,  "num_layers": 6,  "nhead": 8,  "dim_feedforward": 2048},
    "medium":      {"d_model": 768,  "num_layers": 8,  "nhead": 12, "dim_feedforward": 2048},
    "large":       {"d_model": 1024, "num_layers": 12, "nhead": 16, "dim_feedforward": 2048},
    "extra_large": {"d_model": 1280, "num_layers": 16, "nhead": 20, "dim_feedforward": 2048},
}
_SIZE_TABLE.update({"pp": _SIZE_TABLE["petite"], "p": _SIZE_TABLE["tiny"], "mp": _SIZE_TABLE["small"], "mf": _SIZE_TABLE["medium"],
                    "f": _SIZE_TABLE["large"], "ff": _SIZE_TABLE["extra_large"]})


@dataclass
class TrainingConfig:
    # Model size — picks from the size table (petite ... extra_large).
    # Either 'size' OR all of (d_model, nhead, num_layers, dim_feedforward) must be set.
    size: Optional[str] = None

    # FlowModel architecture (architecture only — data-derived params like
    # frame_dim, frames_per_atom, num_past_atoms etc. are
    # read from the dataset at runtime)
    d_model: Optional[int] = None
    nhead: Optional[int] = None
    num_layers: Optional[int] = None
    dim_feedforward: Optional[int] = None

    # LocalEncoder architecture
    local_encoder_hidden_dim: int = 256
    local_encoder_time_entanglement: bool = True
    local_encoder_temporal_compression: int = 1

    # Training loop
    epochs: int = 400   # training.max_epochs: the run stops earlier by patience (FlowTrainer.train, patience 10)
    batch_size: Union[int, str] = "auto"   # "auto": from the free GPU memory (on CPU: 128)
    learning_rate: float = 1e-4
    past_dropout: float = 0.5
    past_mode: str = "null"      # model.past_mode: "null" (dropped past = null embedding) or "mask" (not attended)
    conditioning_dropout: float = 0.2
    audio_val_freq: int = 15
    val_nfe: int = 16
    nfe: int = 16              # inference.nfe: ODE steps of the timing check in the notebook
    context_source: str = "clap"

    # Checkpointing
    checkpoint_freq: int = 15       # 0 = only best/last, no epoch checkpoints
    save_resume_states: bool = False  # whether to save optimizer/trainer states

    # Validation audio
    val_files: Optional[list] = None  # filenames, ["all"], or ["random=N"]; None = skip
    val_duration: float = 5.0

    # Inference defaults
    cfg_scale: float = 1.0      # classifier-free guidance: 1.0 = off; above 1 it applies to every step and codec

    # Adversarial discriminator (True = enable 2-stage training)
    use_discriminator: bool = False
    disc_epochs: int = 10
    stage2_epochs: int = 10

    # Regularizers: list of [name, weight] pairs, e.g. [["time_phase", 0.1], ["fft_phase", 0.05]]
    regularizers_and_weights: Optional[list] = None

    # V2: per-channel standardisation of the latents, noise on the past (gamma), step budget, logging, seed
    standardize_latents: Optional[bool] = None   # None: the codec's default (generation.py), filled by build_trainer
    past_noise: Optional[float] = None           # None: the codec's default
    max_steps: Optional[int] = None   # None -> epochs with V1 patience
    val_every_steps: Optional[int] = None   # None -> validate once per epoch; else every N steps, patience counts validations
    log_every: int = 50
    seed: Optional[int] = None


_TRAINING_GIN_MAP = [
    (["model", "size"], "size"),
    (["model", "d_model"], "d_model"),
    (["model", "nhead"], "nhead"),
    (["model", "past_mode"], "past_mode"),
    (["model", "num_layers"], "num_layers"),
    (["model", "dim_feedforward"], "dim_feedforward"),
    (["local_encoder", "hidden_dim"], "local_encoder_hidden_dim"),
    (["local_encoder", "time_entanglement"], "local_encoder_time_entanglement"),
    (["training", "max_epochs"], "epochs"),
    (["training", "batch_size"], "batch_size"),
    (["training", "learning_rate"], "learning_rate"),
    (["training", "past_dropout"], "past_dropout"),
    (["training", "conditioning_dropout"], "conditioning_dropout"),
    (["training", "audio_val_freq"], "audio_val_freq"),
    (["training", "val_nfe"], "val_nfe"),
    (["training", "context_source"], "context_source"),
    (["training", "checkpoint_freq"], "checkpoint_freq"),
    (["training", "save_resume_states"], "save_resume_states"),
    (["training", "val_files"], "val_files"),
    (["training", "val_duration"], "val_duration"),
    (["inference", "cfg_scale"], "cfg_scale"),
    (["training", "use_discriminator"], "use_discriminator"),
    (["training", "disc_epochs"], "disc_epochs"),
    (["training", "stage2_epochs"], "stage2_epochs"),
    (["training", "regularizers_and_weights"], "regularizers_and_weights"),
    (["training", "standardize_latents"], "standardize_latents"),
    (["training", "past_noise"], "past_noise"),
    (["training", "max_steps"], "max_steps"),
    (["training", "val_every_steps"], "val_every_steps"),
    (["training", "log_every"], "log_every"),
    (["training", "seed"], "seed"),
    (["inference", "nfe"], "nfe"),
]

# Every dotted key that the two loaders read: any other key in a config file is refused (A7).
KNOWN_KEYS = {".".join(keys) for keys, _ in _GIN_MAP + _TRAINING_GIN_MAP}

# Keys that were renamed: the message names the new key.
_RENAMED_KEYS = {"training.epochs": "training.max_epochs", "splits.reserve_ratio": "splits.test_ratio"}

# Keys that are no longer read at all: the message says why.
_REFUSED_KEYS = {"local_encoder.temporal_compression": "is not a key any more: the local encoder always uses temporal "
                                                        "compression 1"}


def _resolve_size_table(cfg: TrainingConfig) -> TrainingConfig:
    explicit = all(v is not None for v in [cfg.d_model, cfg.nhead, cfg.num_layers, cfg.dim_feedforward])

    if cfg.size is not None:
        if explicit:
            raise ValueError(
                "Provide either 'model.size' OR explicit arch params (d_model, nhead, num_layers, dim_feedforward), not both."
            )
        if cfg.size not in _SIZE_TABLE:
            raise ValueError(f"Invalid size '{cfg.size}'. Choose from: {list(_SIZE_TABLE.keys())}")
        table = _SIZE_TABLE[cfg.size]
        cfg.d_model = table["d_model"]
        cfg.nhead = table["nhead"]
        cfg.num_layers = table["num_layers"]
        cfg.dim_feedforward = table["dim_feedforward"]
    else:
        if not explicit:
            raise ValueError(
                "Either 'model.size' or all of (d_model, nhead, num_layers, dim_feedforward) must be provided."
            )

    return cfg


def load_training_config(gin_path: Path) -> TrainingConfig:
    path = Path(gin_path)
    if path.is_dir():
        candidate = path / "config" / "training.gin"
        if candidate.exists():
            path = candidate
        else:
            path = path / "training.gin"
    if not path.exists():
        raise FileNotFoundError(f"Gin config not found: {path}")

    written = []
    raw = parse_gin_config(path, written)
    _check_rejected_keys(written, path)
    _check_known_keys(written, path)
    cfg = TrainingConfig()
    for keys, attr in _TRAINING_GIN_MAP:
        val = _get_nested(raw, keys, None)
        if val is not None:
            setattr(cfg, attr, val)
    _resolve_size_table(cfg)
    # batch_size is "auto" or a positive integer
    if cfg.batch_size != "auto" and (not isinstance(cfg.batch_size, int) or cfg.batch_size < 1):
        raise ValueError(f'{path}: training.batch_size must be "auto" or a positive integer, got {cfg.batch_size!r}')
    return cfg
