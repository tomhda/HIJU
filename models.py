"""The models: their files, tokens and chat templates."""
from dataclasses import dataclass
from pathlib import Path

ROOT = Path(__file__).resolve().parent


@dataclass(frozen=True)
class Sampling:
    temperature: float
    top_k: int
    top_p: float = 1.0
    penalty: float = 1.0  # for tokens that are in the text already


@dataclass(frozen=True)
class Model:
    folder: str  # in local/ and build/
    weights: tuple  # URL and SHA-256
    tokenizer: tuple
    prebuilt: tuple  # the archive with the kernels and engine.dll in the release, and its SHA-256
    stops: tuple  # the tokens that end an answer
    think: int
    end_think: int
    start: str  # of the conversation
    thinking: str  # start of an answer with reasoning
    answering: str  # start of an answer without reasoning
    past: str  # start of the earlier answers. They stay in the context without their reasoning
    usual: Sampling
    direct: Sampling  # without reasoning

    @property
    def local(self):
        return ROOT / "local" / self.folder

    @property
    def build(self):
        return ROOT / "build" / self.folder


LFM3 = Sampling(temperature=0.1, top_k=50, penalty=1.1)
MODELS = {
    "lfm3": Model(
        folder="",
        weights=("https://huggingface.co/LiquidAI/LFM3-1.7B-GGUF/resolve/cd0c74c575b5c416f3011b5b4c298077f26ca8c2/LFM3-1.7B-QAD-Q4_0.gguf",
                 "43a7d09a0e9cba91b63eb7052488b9564569bddfd65754d2e426465e572a7452"),
        tokenizer=("https://huggingface.co/LiquidAI/LFM3-1.7B/resolve/f72dfe953f534820b0cbbbff63b003fd2d43ced5/tokenizer.json",
                   "7e226e34bface23ccf6e495d157bf77186c1c30a7659880e1a8994db528c3701"),
        prebuilt=("HIJU-LFM3-1.7B-win-x64.zip", "0655dfbf00dfe006b920b0724c306b13ad22ef452918f616c9edf0ba731c1dbb"),
        stops=(124900,), think=124901, end_think=124902,
        start="<|startoftext|>", thinking="<think>", answering="<think></think>", past="<think></think>", usual=LFM3, direct=LFM3),
    "qwen3": Model(
        folder="qwen3",
        weights=("https://huggingface.co/unsloth/Qwen3-1.7B-GGUF/resolve/d7f544eead698dbd1f15126ef60b45a1e1933222/Qwen3-1.7B-Q4_0.gguf",
                 "c876f159707a4e4f70e045106c69db15bfc935a4981706fd4f65c6e7ea1e81c5"),
        tokenizer=("https://huggingface.co/Qwen/Qwen3-1.7B/resolve/70d244cc86ccca08cf5af4e1e306ecf908b1ad5e/tokenizer.json",
                   "aeb13307a71acd8fe81861d94ad54ab689df773318809eed3cbe794b4492dae4"),
        prebuilt=("HIJU-Qwen3-1.7B-win-x64.zip", "c316a0dc55ffb77b5714d9347c734d55fb4d3be8a589a0304c0135bf6dccfff4"),
        stops=(151645, 151643), think=151667, end_think=151668,
        start="", thinking="<think>\n", answering="<think>\n\n</think>\n\n", past="",
        usual=Sampling(temperature=0.6, top_k=20, top_p=0.95), direct=Sampling(temperature=0.7, top_k=20, top_p=0.8)),
}
# The draft model of LFM3-1.7B
DRAFT = ("https://huggingface.co/LiquidAI/LFM3-1.7B-DFlash2-GGUF/resolve/d061c25fbbc1c516a1e0ff077e0195bf860d2277/LFM3-1.7B-DFlash2-Q4_0.gguf",
         "21f902addbb3c402f022a63fc2b06f94393eccc091de3c9da7f61451ddd63707")
