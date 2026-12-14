# Orbital — An operating system for AI agents
# Copyright (C) 2026 Orbital Contributors
# SPDX-License-Identifier: GPL-3.0-or-later
"""The two dictation models, pinned: every file's size and sha256, and the
repository commit it is fetched at (never a moving branch).

Both are sherpa-onnx exports published by the sherpa-onnx maintainer on
Hugging Face. ``huggingface.co`` is the global source; ``hf-mirror.com``
serves the same repositories at the same paths and is reachable from
mainland China. The UI language orders them (zh -> the mirror first, the
same rule the in-app upgrade uses); the other one is the fallback.

* ``whisper``    OpenAI Whisper large-v3-turbo, int8 (encoder + decoder).
                 Best English of the candidates measured, keeps Chinese
                 words dropped into English speech (run/1214-voice report).
* ``sensevoice`` FunAudioLLM SenseVoice-small, int8 (the 2024-07-17
                 export: the 2025-09-09 one tags all speech Cantonese and
                 drops punctuation). Chinese first; ~20x faster than Whisper
                 on CPU.
"""

from __future__ import annotations

from dataclasses import dataclass, field

SOURCES: dict[str, str] = {
    "global": "https://huggingface.co",
    "china": "https://hf-mirror.com",
}


def source_order(region: str | None) -> list[str]:
    return ["china", "global"] if region == "china" else ["global", "china"]


@dataclass(frozen=True)
class ModelFile:
    name: str
    size: int
    sha256: str


@dataclass(frozen=True)
class VoiceModel:
    id: str
    kind: str                  # "whisper" | "sense_voice" (the sherpa-onnx loader)
    repo: str                  # <owner>/<name> on Hugging Face (and its mirror)
    revision: str              # the commit the files are pinned to
    files: tuple[ModelFile, ...]
    roles: dict[str, str] = field(default_factory=dict)  # loader argument -> file name

    @property
    def size(self) -> int:
        return sum(f.size for f in self.files)

    def path_of(self, role: str) -> str:
        return self.roles[role]


def file_url(base: str, model: VoiceModel, f: ModelFile) -> str:
    return f"{base.rstrip('/')}/{model.repo}/resolve/{model.revision}/{f.name}"


WHISPER = VoiceModel(
    id="whisper",
    kind="whisper",
    repo="csukuangfj/sherpa-onnx-whisper-turbo",
    revision="2ca6ff69fc878651b770880507669577ac41c2ff",
    files=(
        ModelFile("turbo-encoder.int8.onnx", 674716297,
                  "b02dcdf54f348741e93fe732b67d933c8dcb6735655f710640143081db38878b"),
        ModelFile("turbo-decoder.int8.onnx", 361080764,
                  "20accd02388482eb3a46bd615631adfdc85e1eb2c7db9ea3f02a40ffe6b81547"),
        ModelFile("turbo-tokens.txt", 816730,
                  "b34b360dbb493e781e479794586d661700670d65564001f23024971d1f2fa126"),
    ),
    roles={"encoder": "turbo-encoder.int8.onnx", "decoder": "turbo-decoder.int8.onnx",
           "tokens": "turbo-tokens.txt"},
)

SENSEVOICE = VoiceModel(
    id="sensevoice",
    kind="sense_voice",
    repo="csukuangfj/sherpa-onnx-sense-voice-zh-en-ja-ko-yue-2024-07-17",
    revision="2365baeacb507f821a0c8120fcee3d484dba7a07",
    files=(
        ModelFile("model.int8.onnx", 239233841,
                  "c71f0ce00bec95b07744e116345e33d8cbbe08cef896382cf907bf4b51a2cd51"),
        ModelFile("tokens.txt", 315894,
                  "f449eb28dc567533d7fa59be34e2abca8784f771850c78a47fb731a31429a1dc"),
    ),
    roles={"model": "model.int8.onnx", "tokens": "tokens.txt"},
)

MODELS: tuple[VoiceModel, ...] = (WHISPER, SENSEVOICE)
