"""Code-Any-Shape with Hugging Face transformers: one image in, one GeoFunc program out.

The model reads one image of an object rendered the way its training images were rendered (``render.py``) and writes
a GeoFunc program that rebuilds the object.  Decoding uses the training prompt, the image with its alpha channel
dropped, no thinking, and a loop stop that ends a degenerate repetition early.
"""
from __future__ import annotations

import io
from dataclasses import dataclass

from PIL import Image, ImageOps

DEFAULT_MODEL = "Dyfcalid/code-any-shape-4b"
SYSTEM_PROMPT = "You convert a single image of an object into GeoFunc Python that builds it. Output only the code."
USER_PROMPT = "Reconstruct this object as GeoFunc Python."
MAX_NEW_TOKENS = 12288

# Loop stop: a program whose last >= MIN_SPAN tokens are >= MIN_REPEATS exact copies of one unit of <= MAX_PERIOD
# tokens will not finish; it is ended at once instead of running to the token limit.
MAX_PERIOD = 128
MIN_SPAN = 1536
MIN_REPEATS = 4
CHECK_EVERY = 16


def is_looping(tokens, max_period: int = MAX_PERIOD, min_span: int = MIN_SPAN, min_repeats: int = MIN_REPEATS) -> int:
    """The period of the repeating tail of `tokens`, or 0 when the tail does not repeat."""
    n = len(tokens)
    if n < min_span:
        return 0
    for p in range(1, max_period + 1):
        span = max(min_repeats, -(-min_span // p)) * p
        if span > n:
            continue
        unit = tokens[n - p:]
        tail = tokens[n - span:]
        if all(tail[i:i + p] == unit for i in range(0, span, p)):
            return p
    return 0


def load_image(image) -> Image.Image:
    """An image (a path, the bytes of an image file or a PIL image) as the model reads it: EXIF orientation applied,
    alpha channel dropped.

    The transparent background of a canonical render stores black, so the model sees the object on black."""
    if isinstance(image, (bytes, bytearray)):
        image = io.BytesIO(image)
    if not isinstance(image, Image.Image):
        image = Image.open(image)
    return ImageOps.exif_transpose(image).convert("RGB")


def chat_messages(image: Image.Image) -> list[dict]:
    return [
        {"role": "system", "content": [{"type": "text", "text": SYSTEM_PROMPT}]},
        {"role": "user", "content": [{"type": "image", "image": image}, {"type": "text", "text": USER_PROMPT}]},
    ]


@dataclass
class Generation:
    text: str           # the program as written (special tokens removed)
    n_tokens: int       # program tokens, the end token excluded
    finish: str         # "stop" (the program ended), "length" (token limit) or "loop" (loop stop)


class CodeAnyShape:
    """The model on one GPU (or CPU), one image at a time.

        model = CodeAnyShape()                       # Dyfcalid/code-any-shape-4b from the Hugging Face Hub
        program = model.generate("examples/images/gear.png").text

    For many images, ``vllm_backend.generate_batch`` is several times faster."""

    def __init__(self, model: str = DEFAULT_MODEL, device: str | None = None, revision: str | None = None):
        import torch
        from transformers import AutoModelForImageTextToText, AutoProcessor

        kw = {"revision": revision} if revision else {}
        self.processor = AutoProcessor.from_pretrained(model, **kw)
        self.model = AutoModelForImageTextToText.from_pretrained(model, dtype=torch.bfloat16, **kw).eval()
        self.device = device or ("cuda" if torch.cuda.is_available() else "cpu")
        self.model.to(self.device)

    def eos_ids(self) -> list[int]:
        """The tokens that end a program: <|im_end|> first, then the tokenizer's and the generation config's."""
        tok = self.processor.tokenizer
        ids = [tok.convert_tokens_to_ids("<|im_end|>"), tok.eos_token_id]
        gc = self.model.generation_config.eos_token_id
        ids += list(gc) if isinstance(gc, (list, tuple)) else [gc]
        out = []
        for i in ids:
            if isinstance(i, int) and i >= 0 and i not in out:
                out.append(i)
        return out

    def generate(self, image, *, temperature: float = 0.0, top_p: float = 0.95, seed: int = 0,
                 max_new_tokens: int = MAX_NEW_TOKENS, stream: bool = False) -> Generation:
        """Write the program for one image.  temperature 0 decodes greedily; above 0 it samples with top-p (no
        top-k) from `seed`.  stream=True prints the program while it is written."""
        import torch
        from transformers import LogitsProcessor, LogitsProcessorList, TextStreamer

        inputs = self.processor.apply_chat_template(
            chat_messages(load_image(image)), add_generation_prompt=True, tokenize=True, return_dict=True,
            return_tensors="pt", enable_thinking=False).to(self.device)
        prompt_len = int(inputs["input_ids"].shape[1])
        tok = self.processor.tokenizer
        eos = self.eos_ids()
        looped = []

        class LoopStop(LogitsProcessor):
            def __call__(self, input_ids, scores):
                n = input_ids.shape[1] - prompt_len
                if not looped and n >= MIN_SPAN and n % CHECK_EVERY == 0 and is_looping(input_ids[0, prompt_len:].tolist()):
                    looped.append(n)
                if looped:
                    scores = torch.full_like(scores, float("-inf"))
                    scores[:, eos[0]] = 0.0
                return scores

        kw = dict(max_new_tokens=max_new_tokens, do_sample=temperature > 0, eos_token_id=eos,
                  pad_token_id=tok.pad_token_id if tok.pad_token_id is not None else eos[-1],
                  logits_processor=LogitsProcessorList([LoopStop()]))
        if temperature > 0:
            kw.update(temperature=float(temperature), top_p=float(top_p), top_k=0)
            torch.manual_seed(int(seed))
        if stream:
            kw["streamer"] = TextStreamer(tok, skip_prompt=True, skip_special_tokens=True)
        with torch.inference_mode():
            ids = self.model.generate(**inputs, **kw)[0, prompt_len:].tolist()
        ended = bool(ids) and ids[-1] in eos
        finish = "loop" if looped else ("stop" if ended else "length")
        return Generation(tok.decode(ids, skip_special_tokens=True), len(ids) - ended, finish)
