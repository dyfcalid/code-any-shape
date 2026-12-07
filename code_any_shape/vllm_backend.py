"""Batch generation with vLLM: many images, the decoding of the paper's evaluation.

Same prompt, image handling and loop stop as ``model.py``.  With temperature > 0 every (decode seed, item id) pair
samples from its own seed, ``row_seed``, so a decode can be repeated.
"""
from __future__ import annotations

import zlib

from .model import CHECK_EVERY, DEFAULT_MODEL, MAX_NEW_TOKENS, SYSTEM_PROMPT, USER_PROMPT, is_looping, load_image

try:
    import torch
    from vllm.v1.sample.logits_processor import BatchUpdate, LogitsProcessor, MoveDirectionality

    class LoopStop(LogitsProcessor):
        """Force the end token on every request whose output has become periodic (``model.is_looping``)."""

        def __init__(self, vllm_config, device, is_pin_memory):
            from transformers import AutoTokenizer

            tok = AutoTokenizer.from_pretrained(vllm_config.model_config.tokenizer)
            eos = (tok.eos_token_id, tok.convert_tokens_to_ids("<|im_end|>"), tok.convert_tokens_to_ids("<|endoftext|>"))
            self._eos = sorted({i for i in eos if isinstance(i, int) and i >= 0})
            self._out: dict[int, list[int]] = {}
            self._hit: set[int] = set()

        def is_argmax_invariant(self) -> bool:
            return False

        def update_state(self, batch_update: BatchUpdate | None) -> None:
            if batch_update is not None:
                for i in batch_update.removed:
                    self._out.pop(i, None)
                    self._hit.discard(i)
                for i, _params, _prompt, out_ids in batch_update.added:
                    self._out[i] = out_ids
                    self._hit.discard(i)
                for a, b, direction in batch_update.moved:
                    oa, ha = self._out.pop(a, None), a in self._hit
                    self._hit.discard(a)
                    if direction == MoveDirectionality.SWAP:
                        ob, hb = self._out.pop(b, None), b in self._hit
                        self._hit.discard(b)
                        if ob is not None:
                            self._out[a] = ob
                        if hb:
                            self._hit.add(a)
                    else:
                        self._hit.discard(b)
                    if oa is not None:
                        self._out[b] = oa
                    if ha:
                        self._hit.add(b)
            for i, out in self._out.items():
                if i in self._hit or not out or len(out) % CHECK_EVERY:
                    continue
                n = len(out)
                while n and out[n - 1] < 0:          # the placeholder of the token being sampled
                    n -= 1
                if n and is_looping(out[:n]):
                    self._hit.add(i)

        def apply(self, logits: torch.Tensor) -> torch.Tensor:
            rows = [i for i in self._hit if i < logits.shape[0]]
            if rows and self._eos:
                logits[rows, :] = float("-inf")
                logits[rows, self._eos[0]] = 0.0
            return logits
except ImportError:  # vLLM is optional
    LoopStop = None


def row_seed(seed: int, item_id: str) -> int:
    """The sampling seed of one item in decode `seed`."""
    return (seed * 1000003 + zlib.crc32(item_id.encode())) % (2 ** 31)


def generate_batch(requests, *, model: str = DEFAULT_MODEL, temperature: float = 0.0, top_p: float = 0.95,
                   max_new_tokens: int = MAX_NEW_TOKENS, chunk: int = 512, gpu_memory_utilization: float = 0.9,
                   max_num_seqs: int = 256):
    """Decode every request ``(seed, item_id, image)``, an image being a path or a PIL image; yield
    ``{"seed", "id", "text", "n_tokens", "finish"}`` as each chunk ends.  Images are loaded one chunk at a time."""
    if LoopStop is None:
        raise ImportError("vLLM is not installed: pip install vllm (or use the transformers backend)")
    from vllm import LLM, SamplingParams

    llm = LLM(model=model, max_model_len=max_new_tokens + 1024, limit_mm_per_prompt={"image": 1},
              mm_processor_cache_gb=0, max_num_seqs=max_num_seqs, gpu_memory_utilization=gpu_memory_utilization,
              logits_processors=[LoopStop])
    base = SamplingParams(temperature=temperature, top_p=top_p if temperature > 0 else 1.0, max_tokens=max_new_tokens)
    requests = [(int(seed), str(item_id), image) for seed, item_id, image in requests]
    for a in range(0, len(requests), chunk):
        part = requests[a:a + chunk]
        messages, params = [], []
        for seed, item_id, image in part:
            messages.append([{"role": "system", "content": SYSTEM_PROMPT},
                             {"role": "user", "content": [{"type": "image_pil", "image_pil": load_image(image)},
                                                          {"type": "text", "text": USER_PROMPT}]}])
            sp = base.clone()
            if temperature > 0:
                sp.seed = row_seed(seed, item_id)
            params.append(sp)
        outputs = llm.chat(messages, params, chat_template_kwargs={"enable_thinking": False})
        for (seed, item_id, _), out in zip(part, outputs):
            c = out.outputs[0]
            n = len(c.token_ids) - (c.finish_reason == "stop")      # the end token is not part of the program
            yield {"seed": seed, "id": item_id, "text": c.text, "n_tokens": n, "finish": c.finish_reason}
