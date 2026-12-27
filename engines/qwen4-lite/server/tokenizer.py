"""The model's tokenizer, built on the `tiktoken` package from the model's data files.

Nothing of the official Python code runs here. The data comes from two files of the model folder:
  * `tiktoken.model`: one line for each base token, "<base64 of the token bytes> <token id>";
  * `tokenizer_config.json`: `pretokenize_regex` (the split pattern) and `added_tokens_decoder`
    (the names of the special tokens that have one).

Two constants are taken from the text of the official `tokenization_qwen4.py`: 276 special slots follow the
base tokens (line 30), a slot without a name is called `<|reserved_token_<id>|>` (lines 66-69), and the
vocabulary has 248,320 tokens (lines 78-80). The official class builds its `tiktoken.Encoding` in the same
way (lines 71-76) and encodes a text segment with `allowed_special="all"` or with `disallowed_special=()`
(lines 170-174).
"""
from __future__ import annotations

import base64
import codecs
import json
from pathlib import Path
from typing import Iterable, Sequence

import tiktoken

N_SPECIAL_SLOTS = 276
N_VOCAB = 248320

IM_START = "<|im_start|>"
IM_END = "<|im_end|>"
ENDOFTEXT = "<|endoftext|>"
THINK_OPEN = "<think>"
THINK_CLOSE = "</think>"
TOOL_CALL_OPEN = "<tool_call>"
TOOL_CALL_CLOSE = "</tool_call>"


class Tokenizer:
    """Text to token ids and back. It has the two methods that the official chat encoder asks of a
    tokenizer: `tokenize_segment` and `decode`."""

    def __init__(self, model_dir: str | Path):
        model_dir = Path(model_dir)
        ranks: dict[bytes, int] = {}
        for line in (model_dir / "tiktoken.model").read_bytes().splitlines():
            if line:
                token, rank = line.split()
                ranks[base64.b64decode(token)] = int(rank)
        config = json.loads((model_dir / "tokenizer_config.json").read_text(encoding="utf-8"))
        named = {int(token_id): entry["content"] for token_id, entry in config["added_tokens_decoder"].items()}

        self.model_dir = model_dir
        self.n_base = len(ranks)
        self.n_vocab = self.n_base + N_SPECIAL_SLOTS
        if self.n_vocab != N_VOCAB:
            raise ValueError(f"unexpected vocabulary size {self.n_vocab}, the model has {N_VOCAB}")
        self.special: dict[str, int] = {
            named.get(token_id, f"<|reserved_token_{token_id}|>"): token_id
            for token_id in range(self.n_base, self.n_vocab)
        }
        self._enc = tiktoken.Encoding(name="tiktoken.model", pat_str=config["pretokenize_regex"],
                                      mergeable_ranks=ranks, special_tokens=self.special)
        if self._enc.n_vocab != self.n_vocab:
            raise ValueError("the token ids of the vocabulary are not contiguous")

        self._bytes: list[bytes] = [b""] * self.n_vocab
        for token, token_id in ranks.items():
            self._bytes[token_id] = token
        for name, token_id in self.special.items():
            self._bytes[token_id] = name.encode("utf-8")

        self.im_start = self.special[IM_START]
        self.im_end = self.special[IM_END]
        self.endoftext = self.special[ENDOFTEXT]
        self.think_open = self.special[THINK_OPEN]
        self.think_close = self.special[THINK_CLOSE]
        self.tool_call_open = self.special[TOOL_CALL_OPEN]
        self.tool_call_close = self.special[TOOL_CALL_CLOSE]
        self.eos_token = str(config.get("eos_token") or IM_END)
        self.eog_ids = frozenset((self.im_end, self.endoftext))
        """Tokens that end the output: `eos_token_id` of the model's `generation_config.json`."""

    def tokenize_segment(self, text: str, *, allow_special: bool = False) -> list[int]:
        """Token ids of one text segment. `allow_special=True`: the names of special tokens in the text
        become their single ids. False: the text is plain data and never gives a special id."""
        if not isinstance(text, str):
            raise TypeError(f"text must be str, got {type(text).__name__}")
        if allow_special:
            return self._enc.encode(text, allowed_special="all")
        return self._enc.encode(text, disallowed_special=())

    def decode(self, token_ids: int | Sequence[int], **kwargs) -> str:
        """Text of the tokens. A special token gives its name; bytes that are not UTF-8 give U+FFFD."""
        values = [token_ids] if isinstance(token_ids, int) else list(token_ids)
        return self._enc.decode(values)

    def token_bytes(self, token_id: int) -> bytes:
        """The bytes of one token (the UTF-8 name for a special token)."""
        return self._bytes[token_id]

    def is_special(self, token_id: int) -> bool:
        """True for the 276 special slots (ids from `n_base` on)."""
        return token_id >= self.n_base

    def plain_piece(self, token_id: int) -> bytes:
        """The bytes of a base token; empty for a special token (what llama.cpp renders for a control token
        when special tokens are not shown)."""
        return b"" if token_id >= self.n_base else self._bytes[token_id]

    def vocab_bytes(self) -> list[bytes]:
        """Every token's bytes, by id."""
        return list(self._bytes)

    def tokenize_mixed(self, content: object, parse_special: bool = True) -> list[int]:
        """Tokens of the `content` field of `POST /tokenize`: a string, or a list of strings and token ids."""
        if isinstance(content, str):
            return self.tokenize_segment(content, allow_special=parse_special)
        if isinstance(content, list):
            out: list[int] = []
            for part in content:
                if isinstance(part, str):
                    out.extend(self.tokenize_segment(part, allow_special=parse_special))
                elif isinstance(part, int) and not isinstance(part, bool):
                    out.append(part)
                else:
                    raise ValueError('"content" must be a string, or a list of strings and token ids')
            return out
        raise ValueError('"content" must be a string, or a list of strings and token ids')


class StreamDecoder:
    """Token bytes to text, piece by piece. A piece never ends inside a UTF-8 character: the bytes of a
    character that is not complete yet are held back until the rest arrives."""

    def __init__(self) -> None:
        self._decoder = codecs.getincrementaldecoder("utf-8")(errors="replace")

    def feed(self, data: bytes) -> str:
        """Add bytes; returns the text that is complete now (may be empty)."""
        return self._decoder.decode(data, False)

    def flush(self) -> str:
        """End of a text part that other text follows: held bytes that never became a character give U+FFFD."""
        text = self._decoder.decode(b"", True)
        self._decoder.reset()
        return text

    def drop(self) -> None:
        """End of the output: held bytes are thrown away (llama.cpp does not send an incomplete tail,
        `tools/server/server-context.cpp:2145-2178`)."""
        self._decoder.reset()


def decode_stream(tokenizer: Tokenizer, token_ids: Iterable[int]) -> list[str]:
    """The text pieces that a stream of these tokens gives, one for each token (empty pieces included)."""
    decoder = StreamDecoder()
    return [decoder.feed(tokenizer.token_bytes(t)) for t in token_ids]
