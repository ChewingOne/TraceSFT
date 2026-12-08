"""Local generation with the pinned Qwen3-8B MLX artifact."""

from __future__ import annotations

import re
from hashlib import file_digest
from pathlib import Path
from time import perf_counter


MODEL_ID = "mlx-community/Qwen3-8B-4bit"
MODEL_REVISION = "545dc4251c05440727734bcd94334791f6ab0192"
SMOKE_MODEL_ID = "mlx-community/Qwen3-0.6B-4bit"
SMOKE_MODEL_REVISION = "73e3e38d981303bc594367cd910ea6eb48349da8"
PROMPT_VERSION = "grounded-qa-mlx-v2"
MODEL_WEIGHTS = {
    (MODEL_ID, MODEL_REVISION): (
        4_607_835_174, "f2d29621aab300336ad645567ff38c42aac755513006ef4e8a579cf7ef5256d8",
    ),
    (SMOKE_MODEL_ID, SMOKE_MODEL_REVISION): (
        335_450_584, "392e8d466d56100ada00eb82031fb854297fc9e389b7d303eba3af114e87bce2",
    ),
}
MODEL_FILES = (
    "config.json",
    "model.safetensors",
    "model.safetensors.index.json",
    "tokenizer.json",
    "tokenizer_config.json",
    "special_tokens_map.json",
    "added_tokens.json",
    "vocab.json",
    "merges.txt",
)


def download_snapshot(model_id: str, revision: str) -> Path:
    """Fetch only the model weights and tokenizer files used by MLX."""
    from huggingface_hub import snapshot_download
    from huggingface_hub.errors import LocalEntryNotFoundError

    options = {"repo_id": model_id, "revision": revision, "allow_patterns": MODEL_FILES}
    try:
        cached = Path(snapshot_download(**options, local_files_only=True))
    except LocalEntryNotFoundError:
        cached = None
    if cached is None or not all((cached / name).is_file() for name in MODEL_FILES):
        cached = Path(snapshot_download(**options))

    expected = MODEL_WEIGHTS.get((model_id, revision))
    if expected is not None:
        expected_size, expected_sha256 = expected
        weights = cached / "model.safetensors"
        if weights.stat().st_size != expected_size:
            raise ValueError(f"模型权重大小与锁定版本不一致：{model_id}@{revision}")
        with weights.open("rb") as stream:
            actual_sha256 = file_digest(stream, "sha256").hexdigest()
        if actual_sha256 != expected_sha256:
            raise ValueError(f"模型权重 SHA-256 与锁定版本不一致：{model_id}@{revision}")
    return cached


def grounded_messages(sample: dict, *, numeric: bool = False) -> list[dict[str, str]]:
    context = "\n\n".join(
        f"[{source['evidence_id']}]\n{source['text']}" for source in sample["context"]
    )
    if numeric or sample["source"]["dataset"] == "TAT-QA":
        return [
            {"role": "system", "content": (
                "Answer in English using the supplied financial material. Give a brief calculation if helpful. "
                "Put a single number on a new line prefixed by 'Final answer:', using % or the units "
                "thousand, million, or billion where applicable. On a separate 'Evidence:' line cite "
                "the provided document IDs in square brackets. Say 'Insufficient evidence' if needed."
            )},
            {"role": "user", "content": f"Material\n{context}\n\nQuestion\n{sample['question']}"},
        ]
    return [
        {
            "role": "system",
            "content": "请根据给定资料回答问题。资料不足时说明缺少什么。引用资料时使用对应的[证据ID]。",
        },
        {
            "role": "user",
            "content": f"资料\n{context}\n\n问题\n{sample['question']}",
        },
    ]


class MLXProvider:
    """Generate grounded replies with greedy decoding on Apple silicon."""

    def __init__(self, model_id: str, revision: str, max_tokens: int) -> None:
        if not re.fullmatch(r"[0-9a-f]{40}", revision):
            raise ValueError("An immutable 40-character model revision is required")
        if max_tokens < 1:
            raise ValueError("max_tokens must be positive")
        self.model_id = model_id
        self.revision = revision
        self.max_tokens = max_tokens
        self._loaded = None

    def prepare(self) -> None:
        """Load the pinned model once before the worker starts processing samples."""
        if self._loaded is None:
            try:
                from mlx_lm import load
            except (ImportError, OSError, RuntimeError) as exc:
                raise RuntimeError("无法初始化 MLX-LM，请检查推理依赖与本机 Metal 支持。") from exc
            try:
                model_dir = download_snapshot(self.model_id, self.revision)
            except Exception as exc:
                raise RuntimeError("无法获取或校验锁定的模型文件，请检查 Hugging Face 连接和本地缓存。") from exc
            try:
                self._loaded = load(
                    str(model_dir),
                    tokenizer_config={"trust_remote_code": False},
                    trust_remote_code=False,
                )
            except Exception as exc:
                raise RuntimeError("无法加载锁定的 MLX 模型，请检查模型文件、依赖和可用内存。") from exc

    def __call__(self, sample: dict) -> dict:
        return self.generate_messages(grounded_messages(sample), max_tokens=self.max_tokens)

    def generate_messages(self, messages: list[dict[str, str]], *, max_tokens: int) -> dict:
        self.prepare()
        from mlx_lm import stream_generate
        from mlx_lm.sample_utils import make_sampler

        model, tokenizer = self._loaded
        started = perf_counter()
        rendered = tokenizer.apply_chat_template(
            messages,
            tokenize=False,
            add_generation_prompt=True,
            enable_thinking=False,
        )
        prompt_tokens = tokenizer.encode(rendered, add_special_tokens=False)
        chunks = []
        last_chunk = None
        for chunk in stream_generate(
            model,
            tokenizer,
            prompt=prompt_tokens,
            max_tokens=max_tokens,
            sampler=make_sampler(temp=0.0),
        ):
            chunks.append(chunk.text)
            last_chunk = chunk
        if last_chunk is None:
            raise RuntimeError("MLX generation returned no token metadata")

        return {
            "response": "".join(chunks).strip(),
            "prompt_tokens": last_chunk.prompt_tokens,
            "generation_tokens": last_chunk.generation_tokens,
            "finish_reason": last_chunk.finish_reason,
            "latency_ms": round((perf_counter() - started) * 1000, 2),
        }
