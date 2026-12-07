"""Bring an image of one object close to the model's input: a 518 x 518 gray render of the object on black, its
bounding box filling 1/1.2 of the frame.

A canonical render (CAS-Bench, ``render.py``) is used as it is.  Any other image: the background, found from its
alpha channel or flooded in from a uniform border, turns black; the object is cropped, padded to the canonical framing,
resized and turned gray.  An object on a busy background needs a cut-out first (an RGBA image).
"""
from __future__ import annotations

import numpy as np
from PIL import Image, ImageOps

IMAGE_SIZE = 518
FG_RATIO = 1.0 / 1.2


def _border(a: np.ndarray, w: int = 4) -> np.ndarray:
    return np.concatenate([a[:w].reshape(-1, a.shape[-1]), a[-w:].reshape(-1, a.shape[-1]),
                           a[:, :w].reshape(-1, a.shape[-1]), a[:, -w:].reshape(-1, a.shape[-1])])


def looks_canonical(img: Image.Image) -> bool:
    """518 x 518 with a transparent (RGBA) or black (RGB) border."""
    if img.size != (IMAGE_SIZE, IMAGE_SIZE):
        return False
    if img.mode == "RGBA":
        return bool((_border(np.asarray(img)[..., 3:]) == 0).all())
    return bool((_border(np.asarray(img.convert("RGB"))) < 8).all())


def _flood_background(rgb: np.ndarray, tol: float):
    """The background region connected to the image border, or None when the border is not one colour."""
    from scipy import ndimage

    border = _border(rgb)
    bg = np.median(border, axis=0)
    if np.mean(np.abs(border - bg).max(axis=1) <= tol) < 0.9:
        return None
    lab, _ = ndimage.label(np.abs(rgb - bg).max(axis=2) <= tol)
    edge = np.unique(np.concatenate([lab[0], lab[-1], lab[:, 0], lab[:, -1]]))
    return np.isin(lab, edge[edge > 0])


def prepare_image(img, tol: float = 18.0) -> tuple[Image.Image, str]:
    """-> (the model's input image, what was done)."""
    img = ImageOps.exif_transpose(img if isinstance(img, Image.Image) else Image.open(img))
    if looks_canonical(img):
        return img, "a canonical render, used as it is"
    if img.mode in ("RGBA", "LA") or (img.mode == "P" and "transparency" in img.info):
        rgba = np.asarray(img.convert("RGBA")).astype(np.float32)
        rgb, fg, note = rgba[..., :3] * (rgba[..., 3:] / 255.0), rgba[..., 3] > 127, "alpha as the object mask"
        if fg.mean() > 0.995:
            rgb, fg = rgba[..., :3], None
    else:
        rgb, fg = np.asarray(img.convert("RGB")).astype(np.float32), None
    if fg is None:
        bg = _flood_background(rgb, tol)
        if bg is None:
            fg, note = np.ones(rgb.shape[:2], bool), "background kept (the border is not one colour)"
        else:
            rgb = rgb.copy()
            rgb[bg] = 0.0
            fg, note = ~bg, "background flooded from the border"
    ys, xs = np.nonzero(fg)
    if len(xs) == 0:
        raise ValueError("no object found in the image")
    gray = 0.299 * rgb[..., 0] + 0.587 * rgb[..., 1] + 0.114 * rgb[..., 2]
    pil = Image.fromarray(np.clip(np.repeat(gray[..., None], 3, axis=2), 0, 255).astype(np.uint8))
    x0, x1, y0, y1 = xs.min(), xs.max() + 1, ys.min(), ys.max() + 1
    side = max(x1 - x0, y1 - y0) / FG_RATIO
    cx, cy = (x0 + x1) / 2.0, (y0 + y1) / 2.0
    box = (int(round(cx - side / 2)), int(round(cy - side / 2)), int(round(cx + side / 2)), int(round(cy + side / 2)))
    canvas = Image.new("RGB", (box[2] - box[0], box[3] - box[1]), (0, 0, 0))
    canvas.paste(pil, (-box[0], -box[1]))
    return canvas.resize((IMAGE_SIZE, IMAGE_SIZE), Image.LANCZOS), note + ", reframed, gray"
