"""The models: their files, tokens and chat templates, from configs/."""
from dataclasses import dataclass
from pathlib import Path
import tomllib

ROOT = Path(__file__).resolve().parent


@dataclass(frozen=True)
class Sampling:
    temperature: float
    top_k: int
    top_p: float = 1.0
    penalty: float = 1.0  # for tokens that are in the text already
    presence: float = 0.0  # subtracted from the logits of tokens that are in the answer already


@dataclass(frozen=True)
class Model:
    name: str
    folder: str  # in local/ and build/
    tokenizer: tuple  # URL and SHA-256
    weights: tuple = None  # None: convert.py makes them
    stops: tuple = None  # the tokens that end an answer
    think: int = None
    end_think: int = None
    start: str = None  # of the conversation
    thinking: str = None  # start of an answer with reasoning
    answering: str = None  # start of an answer without reasoning
    past: str = None  # start of the earlier answers. They stay in the context without their reasoning
    usual: Sampling = None
    direct: Sampling = None  # without reasoning
    prebuilt: tuple = None  # the archive with the kernels and engine.dll in the release, and its SHA-256
    draft: tuple = None  # URL and SHA-256 of the draft model
    guess: tuple = None  # the same for the layer of the model that guesses the next token
    vision: dict = None  # sizes: of the pictures that have instruction streams

    @property
    def local(self):
        return ROOT / "local" / self.folder

    @property
    def build(self):
        return ROOT / "build" / self.folder


def load(path):
    with path.open("rb") as f:
        config = tomllib.load(f)
    chat, files = config.get("chat", {}), {k: tuple(v) for k, v in config["files"].items()}
    if chat:
        chat |= {"stops": tuple(chat["stops"]), "usual": Sampling(**chat["usual"]), "direct": Sampling(**chat["direct"])}
    return Model(name=config["name"], folder="" if path.stem == DEFAULT else path.stem, vision=config.get("vision"), **files, **chat)


DEFAULT = "lfm3"
MODELS = {p.stem: load(p) for p in sorted((ROOT / "configs").glob("*.toml"))}
CHATS = {k: m for k, m in MODELS.items() if m.stops}  # for chat.py


def choose(arguments, *options, models=CHATS):
    """The model that a command line names, or LFM3-1.7B. options: what else it can have"""
    names = [a for a in arguments if a not in options] or [DEFAULT]
    if len(names) > 1 or names[0] not in models:
        raise SystemExit(f"unexpected arguments: {' '.join(names)}. The models are {', '.join(models)}")
    return names[0]
