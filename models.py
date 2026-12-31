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
    weights: tuple  # URL and SHA-256
    tokenizer: tuple
    stops: tuple  # the tokens that end an answer
    think: int
    end_think: int
    start: str  # of the conversation
    thinking: str  # start of an answer with reasoning
    answering: str  # start of an answer without reasoning
    past: str  # start of the earlier answers. They stay in the context without their reasoning
    usual: Sampling
    direct: Sampling  # without reasoning
    prebuilt: tuple = None  # the archive with the kernels and engine.dll in the release, and its SHA-256
    draft: tuple = None  # URL and SHA-256 of the draft model
    guess: tuple = None  # the same for the layer of the model that guesses the next token

    @property
    def local(self):
        return ROOT / "local" / self.folder

    @property
    def build(self):
        return ROOT / "build" / self.folder


def load(path):
    with path.open("rb") as f:
        config = tomllib.load(f)
    chat, files = config["chat"], {k: tuple(v) for k, v in config["files"].items()}
    chat |= {"stops": tuple(chat["stops"]), "usual": Sampling(**chat["usual"]), "direct": Sampling(**chat["direct"])}
    return Model(name=config["name"], folder="" if path.stem == DEFAULT else path.stem, **files, **chat)


DEFAULT = "lfm3"
MODELS = {p.stem: load(p) for p in sorted((ROOT / "configs").glob("*.toml"))}


def choose(arguments, *options):
    """The model that a command line names, or LFM3-1.7B. options: what else it can have"""
    names = [a for a in arguments if a not in options] or [DEFAULT]
    if len(names) > 1 or names[0] not in MODELS:
        raise SystemExit(f"unexpected arguments: {' '.join(names)}. The models are {', '.join(MODELS)}")
    return names[0]
