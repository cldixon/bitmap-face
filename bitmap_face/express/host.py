"""
The host: a frozen language model the face head reads over the shoulder of.

The head never sees text. It sees, for each token, the hidden state of a few of
the host's layers, and everything it knows about the text it knows from those.
So a host has to answer exactly three questions, and `Host` is those three:

- how does it cut text into tokens, and which characters does each token cover
  (labels are spans over words; `teacher.spans_to_tokens` needs the offsets);
- what are the hidden states of chosen layers for a batch of token ids;
- how wide is a hidden state, and how many layers are there to choose from.

Layer numbering is Hugging Face's `hidden_states`: 0 is the embedding output and
`i` is the output of block `i`, so a host with `n_layers` blocks has
`n_layers + 1` layers to read and `-1` is the last. Hidden states at position t
must depend on tokens `<= t` only -- the head is causal only if the host is.

Two hosts:

`TinyHost` is a small causal transformer with random weights that are never
trained, and a tokenizer that needs no files. A random transformer is a poor
reader -- its states are a scrambled record of which tokens came by, with no
idea what they mean -- so it is for tests and for measuring the pipeline on a
CPU, not for finding out whether the idea works.

`HFHost` wraps a Hugging Face causal LM (the target is a ~2B Qwen). It imports
`transformers` when it is constructed and not before and takes the repo id as an
argument. It has been run with `Qwen/Qwen3.5-2B`; the tests use a tiny randomly
initialised model built locally (see tests/test_express_host.py). It can also
write: `chat_ids` and `generate` give a reply a token at a time, each with the
hidden states the head reads.
"""

from __future__ import annotations

import re
import zlib
from collections.abc import Iterator, Sequence
from dataclasses import dataclass
from typing import Any, Protocol, runtime_checkable

import torch
from torch import nn
from torch.nn import functional as F


@dataclass(frozen=True)
class Tokens:
    """A text as the host reads it: ids, and `text[start:end]` for each."""

    ids: tuple[int, ...]
    offsets: tuple[tuple[int, int], ...]

    def __len__(self) -> int:
        return len(self.ids)


@runtime_checkable
class Host(Protocol):
    #: Recorded in caches and checkpoints, so a head is never fed another host's states.
    name: str
    hidden_size: int
    #: Number of blocks. Readable layers are 0..n_layers (0 = embeddings).
    n_layers: int

    def tokenize(self, text: str) -> Tokens:
        """Ids and character offsets. No special tokens that have no characters."""
        ...

    def forward(
        self, ids: Sequence[Sequence[int]], layers: Sequence[int]
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """
        Hidden states of `layers` for a batch of id sequences.

        Returns `(states, mask)`: states is (B, T, len(layers), hidden) with T
        the longest sequence, padded on the right; mask is (B, T) bool, true on
        real tokens. No gradients.
        """
        ...


def resolve_layers(layers: Sequence[int], n_layers: int) -> tuple[int, ...]:
    """Layer indices as non-negative numbers in 0..n_layers; negatives count from the end."""
    if not layers:
        raise ValueError("choose at least one layer")
    out = []
    for layer in layers:
        i = layer + n_layers + 1 if layer < 0 else layer
        if not 0 <= i <= n_layers:
            raise ValueError(f"layer {layer} is outside 0..{n_layers} (or -{n_layers + 1}..-1)")
        out.append(i)
    if len(set(out)) != len(out):
        raise ValueError(f"layers repeat: {list(layers)}")
    return tuple(out)


def default_layers(n_layers: int, count: int = 3) -> tuple[int, ...]:
    """
    `count` layers spread over the upper two thirds of the stack, ending at the last.

    Emotion probes usually read best somewhere past the middle, and the last
    layer is bent toward next-token prediction; a learned mix over a spread
    lets the head choose without caching everything.
    """
    count = max(1, min(count, n_layers + 1))
    if count == 1:
        return (n_layers,)
    lo = n_layers / 3
    return tuple(sorted({round(lo + (n_layers - lo) * i / (count - 1)) for i in range(count)}))


def pad(ids: Sequence[Sequence[int]], pad_id: int = 0) -> tuple[torch.Tensor, torch.Tensor]:
    """Right-pad id sequences into (B, T) ids and a (B, T) bool mask."""
    if not ids:
        raise ValueError("an empty batch")
    longest = max(len(row) for row in ids)
    if longest == 0:
        raise ValueError("every sequence in the batch is empty")
    out = torch.full((len(ids), longest), pad_id, dtype=torch.long)
    mask = torch.zeros((len(ids), longest), dtype=torch.bool)
    for i, row in enumerate(ids):
        out[i, : len(row)] = torch.tensor(list(row), dtype=torch.long)
        mask[i, : len(row)] = True
    return out, mask


# -- TinyHost -----------------------------------------------------------------

_PIECE = re.compile(r"\w+|[^\w\s]")


class _Block(nn.Module):
    def __init__(self, hidden: int, heads: int) -> None:
        super().__init__()
        self.heads = heads
        self.norm1 = nn.LayerNorm(hidden)
        self.qkv = nn.Linear(hidden, 3 * hidden)
        self.out = nn.Linear(hidden, hidden)
        self.norm2 = nn.LayerNorm(hidden)
        self.up = nn.Linear(hidden, 4 * hidden)
        self.down = nn.Linear(4 * hidden, hidden)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        b, t, h = x.shape
        q, k, v = self.qkv(self.norm1(x)).view(b, t, 3, self.heads, h // self.heads).unbind(2)
        a = F.scaled_dot_product_attention(
            q.transpose(1, 2), k.transpose(1, 2), v.transpose(1, 2), is_causal=True
        )
        x = x + self.out(a.transpose(1, 2).reshape(b, t, h))
        return x + self.down(F.gelu(self.up(self.norm2(x))))


class TinyHost(nn.Module):
    """
    A random causal transformer and a tokenizer with no vocabulary file.

    **Tokenizer.** A token is a run of word characters or one punctuation mark,
    lowercased and hashed (CRC-32) into `vocab_size` buckets. It is
    deterministic across processes and machines, unlike Python's `hash`, and
    the offsets are exact. Distinct words can share a bucket; with the default
    16,384 buckets that is rare for common words and the price of having no
    file.

    **Model.** Pre-norm blocks, learned positions, causal attention; weights
    drawn once from `seed` and frozen. Positions past `max_len` reuse the last
    position embedding rather than failing, so long texts are readable (badly).
    """

    def __init__(
        self,
        hidden_size: int = 128,
        n_layers: int = 4,
        n_heads: int = 4,
        vocab_size: int = 16384,
        max_len: int = 256,
        seed: int = 0,
    ) -> None:
        super().__init__()
        if hidden_size % n_heads:
            raise ValueError("hidden_size must be a multiple of n_heads")
        self.hidden_size, self.n_layers, self.n_heads = hidden_size, n_layers, n_heads
        self.vocab_size, self.max_len, self.seed = vocab_size, max_len, seed
        heads = "" if n_heads == 4 else f"-a{n_heads}"
        self.name = f"tinyhost-h{hidden_size}-l{n_layers}{heads}-v{vocab_size}-s{seed}"
        # A private generator: building a host must not disturb the global seed,
        # and the weights must not depend on what was drawn before.
        g = torch.Generator().manual_seed(seed)
        self.embed = nn.Embedding(vocab_size, hidden_size)
        self.position = nn.Embedding(max_len, hidden_size)
        self.blocks = nn.ModuleList(_Block(hidden_size, n_heads) for _ in range(n_layers))
        # Every weight is drawn here, from `g`: torch's own initialisers used the
        # global generator and would make the host depend on what ran before it.
        with torch.no_grad():
            for module in self.modules():
                if isinstance(module, nn.Linear):
                    fan_in = module.weight.shape[1]
                    module.weight.copy_(
                        torch.randn(module.weight.shape, generator=g) * fan_in**-0.5
                    )
                    module.bias.zero_()
                elif isinstance(module, nn.Embedding):
                    module.weight.copy_(torch.randn(module.weight.shape, generator=g))
            self.position.weight.mul_(0.5)
        self.requires_grad_(False)
        self.eval()

    def token_id(self, piece: str) -> int:
        return zlib.crc32(piece.lower().encode("utf-8")) % self.vocab_size

    def tokenize(self, text: str) -> Tokens:
        found = [(m.group(), m.start(), m.end()) for m in _PIECE.finditer(text)]
        return Tokens(
            tuple(self.token_id(piece) for piece, _, _ in found),
            tuple((a, b) for _, a, b in found),
        )

    @torch.no_grad()
    def forward(
        self, ids: Sequence[Sequence[int]], layers: Sequence[int]
    ) -> tuple[torch.Tensor, torch.Tensor]:
        chosen = resolve_layers(layers, self.n_layers)
        x_ids, mask = pad(ids)
        positions = torch.arange(x_ids.shape[1]).clamp(max=self.max_len - 1)
        x = self.embed(x_ids) + self.position(positions)
        states = [x]
        for block in self.blocks:
            x = block(x)
            states.append(x)
        return torch.stack([states[i] for i in chosen], dim=2), mask


# -- HFHost -------------------------------------------------------------------


class HFHost:
    """
    A Hugging Face causal LM as a host. Frozen, eval mode, no gradients.

    `model` is a hub repo id or a local directory. A vision-language repo such as
    `Qwen/Qwen3.5-2B` loads as its text model alone. `dtype` is what the model runs in
    ("float16" or "bfloat16" on a GPU halves memory; CPUs want "float32");
    states come back in that dtype and `cache.py` stores float16 either way.

    Tokenization uses the fast tokenizer's offset mapping and adds no special
    tokens, so token i of `tokenize` is row i of `forward` and every token has
    characters. A chat template is the caller's business: apply it to the text
    first if the host should see one.

    Only the layers asked for are kept: `output_hidden_states=True` makes the
    model return all of them, and they are indexed and the rest dropped before
    anything is moved to the CPU.
    """

    def __init__(
        self,
        model: str,
        *,
        dtype: str = "float32",
        device: str | None = None,
        revision: str | None = None,
        local_files_only: bool = False,
        tokenizer: Any = None,
    ) -> None:
        try:
            from transformers import AutoModelForCausalLM, AutoTokenizer
        except ImportError as e:  # pragma: no cover - depends on the environment
            raise ImportError(
                "HFHost needs transformers: `uv sync --group face --group host`"
            ) from e

        self.device = torch.device(device or ("cuda" if torch.cuda.is_available() else "cpu"))
        self.dtype = getattr(torch, dtype)
        shared: dict[str, Any] = {"local_files_only": local_files_only}
        if revision is not None:
            shared["revision"] = revision
        self.tokenizer: Any = tokenizer or AutoTokenizer.from_pretrained(model, **shared)
        if not getattr(self.tokenizer, "is_fast", False):
            raise ValueError(f"{model}: character offsets need a fast tokenizer")
        self.model: Any = AutoModelForCausalLM.from_pretrained(model, dtype=self.dtype, **shared)
        self.model.to(self.device).eval().requires_grad_(False)

        config = self.model.config
        self.hidden_size = int(config.hidden_size)
        self.n_layers = int(config.num_hidden_layers)
        self.name = f"hf:{model}" + (f"@{revision}" if revision else "")
        pad_id = self.tokenizer.pad_token_id
        self._pad_id = int(pad_id) if pad_id is not None else 0

    def to(self, device: str) -> None:
        """Move the model, for a host built before its GPU was there."""
        self.device = torch.device(device)
        self.model.to(self.device)

    def tokenize(self, text: str) -> Tokens:
        enc = self.tokenizer(text, add_special_tokens=False, return_offsets_mapping=True)
        return Tokens(
            tuple(int(i) for i in enc["input_ids"]),
            tuple((int(a), int(b)) for a, b in enc["offset_mapping"]),
        )

    @torch.no_grad()
    def forward(
        self, ids: Sequence[Sequence[int]], layers: Sequence[int]
    ) -> tuple[torch.Tensor, torch.Tensor]:
        chosen = resolve_layers(layers, self.n_layers)
        x_ids, mask = pad(ids, self._pad_id)
        # Right padding and a causal model: a real token never attends to a pad,
        # so its state is the same as in a batch of one. The mask is passed
        # anyway, for models that use it for more than attention.
        out = self.model(
            input_ids=x_ids.to(self.device),
            attention_mask=mask.to(self.device).long(),
            output_hidden_states=True,
            use_cache=False,
            logits_to_keep=1,  # nobody reads them, and all of them would dwarf the states
        )
        hidden = out.hidden_states
        if len(hidden) != self.n_layers + 1:
            raise RuntimeError(
                f"{self.name}: expected {self.n_layers + 1} hidden states, got {len(hidden)}"
            )
        return torch.stack([hidden[i] for i in chosen], dim=2).cpu(), mask

    def chat_ids(self, messages: Sequence[dict[str, str]]) -> list[int]:
        """Ids of a conversation through the chat template, ready for the reply to follow."""
        text = self.tokenizer.apply_chat_template(
            list(messages), tokenize=False, add_generation_prompt=True, enable_thinking=False
        )
        return [int(i) for i in self.tokenizer(text, add_special_tokens=False)["input_ids"]]

    def _stop_ids(self) -> set[int]:
        # The tokenizer's end is the end of a chat turn, the generation config's
        # the end of a text. For Qwen3.5 they differ, and either ends a reply.
        found: set[int] = set()
        for eos in (self.tokenizer.eos_token_id, self.model.generation_config.eos_token_id):
            if eos is not None:
                found.update(eos if isinstance(eos, list) else [eos])
        return found

    @torch.no_grad()
    def generate(
        self,
        prompt: Sequence[int],
        layers: Sequence[int],
        *,
        max_new_tokens: int = 160,
        temperature: float = 0.7,
        top_k: int = 20,
        seed: int | None = None,
    ) -> Iterator[tuple[int, torch.Tensor]]:
        """
        Continue `prompt`, yielding each new token's id and its (layers, hidden) states.

        A token's states are the ones the model has after reading that token --
        the same as its row in `forward` over prompt and reply together. They
        come out of the step that also predicts the next token, so the face
        costs no extra pass through the model. The end-of-turn token is not
        yielded. `temperature=0` is greedy.
        """
        chosen = resolve_layers(layers, self.n_layers)
        stop = self._stop_ids()
        g = torch.Generator()
        if seed is None:
            g.seed()
        else:
            g.manual_seed(seed)

        def step(ids: Sequence[int], past: Any) -> Any:
            return self.model(
                input_ids=torch.tensor([list(ids)], device=self.device),
                past_key_values=past,
                use_cache=True,
                output_hidden_states=True,
                logits_to_keep=1,
            )

        out = step(prompt, None)
        for _ in range(max_new_tokens):
            logits = out.logits[0, -1].float().cpu()
            if temperature <= 0:
                token = int(logits.argmax())
            else:
                best = logits.topk(min(top_k, len(logits)))
                p = (best.values / temperature).softmax(-1)
                token = int(best.indices[torch.multinomial(p, 1, generator=g)])
            if token in stop:
                return
            out = step([token], out.past_key_values)
            yield token, torch.stack([out.hidden_states[i][0, -1] for i in chosen]).cpu()


_TINY_NAME = re.compile(r"tinyhost-h(\d+)-l(\d+)(?:-a(\d+))?-v(\d+)-s(\d+)")


def make_host(spec: str, **kwargs: Any) -> Host:
    """
    `tiny`, `tiny:HIDDENxLAYERS` (e.g. `tiny:256x4`), or `hf:REPO_OR_PATH`.

    A host's own `name` is accepted too, so the name recorded in a cache or a
    checkpoint is enough to build the same host again.
    """
    if spec == "tiny":
        return TinyHost(**kwargs)
    if spec.startswith("tiny:"):
        hidden, _, depth = spec[5:].partition("x")
        return TinyHost(hidden_size=int(hidden), n_layers=int(depth or 4), **kwargs)
    named = _TINY_NAME.fullmatch(spec)
    if named:
        hidden, depth, heads, vocab, seed = (int(g) if g else 4 for g in named.groups())
        return TinyHost(hidden, depth, heads, vocab, seed=seed, **kwargs)
    if spec.startswith("hf:"):
        repo, _, revision = spec[3:].partition("@")
        if revision:
            kwargs.setdefault("revision", revision)
        return HFHost(repo, **kwargs)
    raise ValueError(f"unknown host {spec!r}; expected tiny, tiny:HxL or hf:REPO")
