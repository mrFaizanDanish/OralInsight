"""Training-time damage that makes a good clinic photo look like a poor phone photo, and mirroring that
keeps the FDI numbers right. Used for the tooth detector, the numbering model and the tooth close-ups.
"""
import random

import cv2
import numpy as np

# class index = position in 11..18, 21..28, 31..38, 41..48; a mirrored mouth swaps 1x<->2x and 3x<->4x
MIRROR_CLASS = np.array([(q ^ 1) * 8 + t for q in range(4) for t in range(8)])


def damage(image: np.ndarray, strength: float = 1.0, rng: random.Random = random) -> np.ndarray:
    """One to three random faults on a uint8 image (RGB or BGR; colour casts go both ways).

    strength scales the blur: a tooth close-up is enlarged, so the same shaky photo looks about three
    times as blurred in it."""
    faults = rng.sample(FAULTS, rng.choice((1, 1, 2, 2, 3)))
    if jpeg in faults:      # a camera or chat app compresses last
        faults = [f for f in faults if f is not jpeg] + [jpeg]
    for fault in faults:
        image = fault(image, strength, rng)
    return np.ascontiguousarray(image)


def jpeg(image, strength, rng):
    quality = int(rng.triangular(10, 90, 25)) if rng.random() < 0.85 else rng.randint(4, 10)
    return cv2.imdecode(cv2.imencode(".jpg", image, [cv2.IMWRITE_JPEG_QUALITY, quality])[1], cv2.IMREAD_COLOR)


def blur(image, strength, rng):
    side = max(image.shape[:2])
    sigma = side * rng.uniform(0.0008, 0.007) * strength
    if rng.random() < 0.7:
        return cv2.GaussianBlur(image, (0, 0), max(0.3, sigma))
    length = max(3, int(sigma * 4) | 1)      # a shaken hand
    kernel = np.zeros((length, length), np.float32)
    kernel[length // 2] = 1
    kernel = cv2.warpAffine(kernel, cv2.getRotationMatrix2D((length / 2 - 0.5,) * 2, rng.uniform(0, 180), 1), (length, length))
    return cv2.filter2D(image, -1, kernel / max(kernel.sum(), 1e-6))


def noise(image, strength, rng):
    sigma = rng.uniform(4, 32)
    grain = np.empty(image.shape, np.int16)
    cv2.setRNGSeed(rng.randrange(1 << 30))
    cv2.randn(grain, 0, sigma)
    return np.clip(image + grain, 0, 255).astype(np.uint8)


def light(image, strength, rng):
    factor = rng.uniform(0.28, 0.8) if rng.random() < 0.55 else rng.uniform(1.2, 1.9)
    return _table(image, lambda v: v * factor)


def contrast(image, strength, rng):
    factor, middle = rng.uniform(0.3, 0.8), rng.uniform(90, 160)
    return _table(image, lambda v: middle + (v - middle) * factor)


def cast(image, strength, rng):
    warm = rng.uniform(0.5, 0.95)
    gains = [1.0 + rng.uniform(-0.1, 0.15), rng.uniform(0.85, 1.05), warm]
    if rng.random() < 0.5:
        gains.reverse()
    return np.clip(image * np.array(gains, np.float32), 0, 255).astype(np.uint8)


def low_resolution(image, strength, rng):
    h, w = image.shape[:2]
    scale = rng.uniform(0.2, 0.65)
    small = cv2.resize(image, None, fx=scale, fy=scale, interpolation=cv2.INTER_AREA)
    return cv2.resize(small, (w, h), interpolation=rng.choice((cv2.INTER_LINEAR, cv2.INTER_CUBIC, cv2.INTER_NEAREST)))


def _table(image, change):
    return cv2.LUT(image, np.clip(change(np.arange(256, dtype=np.float32)), 0, 255).astype(np.uint8))


FAULTS = [jpeg, jpeg, blur, noise, light, contrast, cast, low_resolution]
