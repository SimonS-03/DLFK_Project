"""Callable RGB PIL transforms for the evaluation suppression hook."""

import random

from PIL import Image, ImageFilter, ImageOps


class _PatchTransform:
    def __init__(self, grid_size: int = 3) -> None:
        if grid_size < 1:
            raise ValueError("grid_size must be positive")
        self.grid_size = grid_size

    def _boxes(self, image: Image.Image) -> list[tuple[int, int, int, int]]:
        # Center equal-sized patches and leave any leftover border pixels intact.
        width, extra_x = divmod(image.width, self.grid_size)
        height, extra_y = divmod(image.height, self.grid_size)
        if not width or not height:
            raise ValueError("grid_size exceeds an image dimension")
        left, top = extra_x // 2, extra_y // 2
        return [
            (x, y, x + width, y + height)
            for y in range(top, top + height * self.grid_size, height)
            for x in range(left, left + width * self.grid_size, width)
        ]


class PatchShuffle(_PatchTransform):
    """Randomly permute the patches of a grid_size × grid_size grid."""

    def __call__(self, image: Image.Image) -> Image.Image:
        boxes = self._boxes(image)
        if len(boxes) == 1:
            return image
        sources = boxes.copy()
        while sources == boxes:
            random.shuffle(sources)

        output = image.copy()
        for source, target in zip(sources, boxes):
            output.paste(image.crop(source), target)
        return output


class PatchRotation(_PatchTransform):
    """Use random right-angle turns for square patches and 180° for rectangles."""

    def __call__(self, image: Image.Image) -> Image.Image:
        boxes = self._boxes(image)
        x0, y0, x1, y1 = boxes[0]
        turns = (Image.Transpose.ROTATE_180,)
        if x1 - x0 == y1 - y0:
            turns = (
                Image.Transpose.ROTATE_90,
                Image.Transpose.ROTATE_180,
                Image.Transpose.ROTATE_270,
            )

        output = image.copy()
        for box in boxes:
            output.paste(image.crop(box).transpose(random.choice(turns)), box)
        return output


class BilateralFilter:
    """Smooth textures while preserving edges. Diameter and sigma_space are in pixels."""

    def __init__(
        self, diameter: int = 5, sigma_color: float = 50, sigma_space: float = 5
    ) -> None:
        if diameter < 1 or sigma_color <= 0 or sigma_space <= 0:
            raise ValueError("diameter, sigma_color, and sigma_space must be positive")
        self.diameter = diameter
        self.sigma_color = sigma_color
        self.sigma_space = sigma_space

    def __call__(self, image: Image.Image) -> Image.Image:
        import cv2
        import numpy as np

        pixels = cv2.bilateralFilter(
            np.asarray(image), self.diameter, self.sigma_color, self.sigma_space
        )
        return Image.fromarray(pixels)


class GaussianBlur:
    """Blur with a Gaussian standard deviation of radius pixels."""

    def __init__(self, radius: float = 2.0) -> None:
        if radius < 0:
            raise ValueError("radius must be nonnegative")
        self._filter = ImageFilter.GaussianBlur(radius)

    def __call__(self, image: Image.Image) -> Image.Image:
        return image.filter(self._filter)


class Grayscale:
    """Convert to luminance and replicate it across three RGB channels."""

    def __call__(self, image: Image.Image) -> Image.Image:
        return ImageOps.grayscale(image).convert("RGB")


class ChannelShuffle:
    """Apply one random non-identity RGB channel permutation to the whole image."""

    _orders = ((0, 2, 1), (1, 0, 2), (1, 2, 0), (2, 0, 1), (2, 1, 0))

    def __call__(self, image: Image.Image) -> Image.Image:
        channels = image.split()
        r, g, b = random.choice(self._orders)
        return Image.merge("RGB", (channels[r], channels[g], channels[b]))
