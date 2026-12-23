"""Watercolour look without any AI model: filters the ink drawing of render/ink.py, in seconds.

Lines and colours are separated, the colours are lightened and painted loosely (they bleed past the
lines, pool at their edges and granulate), then the lines go back on top.
"""
from __future__ import annotations

import numpy as np
from PIL import Image, ImageFilter

PAPER = np.array([250, 247, 238], np.float32)
INK = np.array([58, 46, 48], np.float32)


def noise(shape: tuple, cell: int, rng) -> np.ndarray:
    """Smooth noise in [-1, 1] with features about `cell` pixels wide."""
    height, width = shape
    small = rng.random((height // cell + 3, width // cell + 3)).astype(np.float32)
    image = Image.fromarray(small, mode="F").resize(((width // cell + 3) * cell, (height // cell + 3) * cell),
                                                    Image.BICUBIC)
    return np.asarray(image)[:height, :width] * 2 - 1


def warp(array: np.ndarray, dx: np.ndarray, dy: np.ndarray) -> np.ndarray:
    height, width = array.shape[:2]
    ys, xs = np.mgrid[0:height, 0:width]
    return array[np.clip(ys + dy.round().astype(int), 0, height - 1),
                 np.clip(xs + dx.round().astype(int), 0, width - 1)]


def paint(source: Image.Image, land: np.ndarray, seed: int = 5) -> Image.Image:
    rng = np.random.default_rng(seed)
    pixels = np.asarray(source, np.float32)
    shape = pixels.shape[:2]
    lum = pixels.mean(-1)

    # lines: darker than their surroundings, or nearly black
    around = np.asarray(source.convert("L").filter(ImageFilter.BoxBlur(4)), np.float32)
    lines = np.clip((150 - lum) / 80, 0, 1) * np.clip((around - lum) / 30, 0, 1)
    detail = np.clip((around - lum - 6) / 60, 0, 1)          # windows, railings: kept as a soft tint

    # colour: the drawing without its lines, paler, with warm lights and blue-grey (not violet) shadows
    flat = np.asarray(source.filter(ImageFilter.MedianFilter(5)), np.float32)
    grey = flat.mean(-1, keepdims=True)
    colour = grey + (flat - grey) * 1.12
    shade = np.clip((185 - grey) / 90, 0, 1)
    colour += shade * np.array([-4, 7, -6], np.float32)
    colour = 255 - (255 - colour) * 0.82

    # loose brush: the colour does not stop exactly on the lines
    colour = warp(colour, noise(shape, 40, rng) * 1.8, noise(shape, 40, rng) * 1.8)
    colour = np.asarray(Image.fromarray(colour.clip(0, 255).astype(np.uint8))
                        .filter(ImageFilter.GaussianBlur(0.8)), np.float32)

    # pigment pools at the edge of each wash, settles unevenly, and catches the grain of the paper
    soft = np.asarray(Image.fromarray(colour.clip(0, 255).astype(np.uint8)).filter(ImageFilter.GaussianBlur(5)),
                      np.float32)
    pooling = np.clip((soft - colour).mean(-1) / 40, 0, 1)
    density = (1 + 0.24 * noise(shape, 170, rng) + 0.2 * noise(shape, 45, rng) + 0.12 * noise(shape, 13, rng)
               + 0.14 * noise(shape, 3, rng) + 0.9 * pooling)
    colour = PAPER - (PAPER - np.minimum(colour, PAPER)) * np.clip(density, 0.35, 1.9)[..., None]

    # white paper showing through in the lightest places
    bare = np.clip((noise(shape, 90, rng) - 0.35) * 2.5, 0, 1) * 0.55
    colour += (PAPER - colour) * bare[..., None]

    # pen: a slightly shaky hand with uneven pressure
    lines = warp(lines, noise(shape, 45, rng) * 0.7, noise(shape, 45, rng) * 0.7)
    lines *= np.clip(0.78 + 0.35 * noise(shape, 16, rng), 0.35, 1)
    colour = colour * (1 - 0.45 * detail[..., None]) + np.array([92, 104, 128], np.float32) * 0.45 * detail[..., None]
    result = colour * (1 - 0.85 * lines[..., None]) + INK * 0.85 * lines[..., None]

    result *= (1 + 0.035 * noise(shape, 2, rng) + 0.02 * noise(shape, 7, rng))[..., None]
    mask = Image.fromarray((land * 255).astype(np.uint8)).filter(ImageFilter.MaxFilter(3))
    mask = np.asarray(mask.filter(ImageFilter.GaussianBlur(0.8)), np.float32)[..., None] / 255
    result = result * mask + PAPER * (1 - mask)
    return Image.fromarray(result.clip(0, 255).astype(np.uint8))
