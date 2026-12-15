"""Callable RGB PIL transforms for the evaluation suppression hook."""

import math
import random

from PIL import Image, ImageFilter


class _PatchTransform:
    def __init__(self, grid_size: int = 3) -> None:
        if grid_size < 1:
            raise ValueError("grid_size must be positive")
        self.grid_size = grid_size

    def _boxes(self, image: Image.Image) -> list[tuple[int, int, int, int]]:
        # Center the equal-sized grid within the image.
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
    """Project variant: shuffle a centered divisible crop, then resize if needed.

    The grid permutation moves at least one patch when possible. Individual
    patches can stay in place. Resizing uses bilinear interpolation.
    """

    def __call__(self, image: Image.Image) -> Image.Image:
        boxes = self._boxes(image)
        if len(boxes) == 1:
            return image
        sources = boxes.copy()
        while sources == boxes:
            random.shuffle(sources)

        left, top = boxes[0][:2]
        right, bottom = boxes[-1][2:]
        output = Image.new(image.mode, (right - left, bottom - top))
        for source, target in zip(sources, boxes):
            output.paste(image.crop(source), (target[0] - left, target[1] - top))
        if output.size != image.size:
            output = output.resize(image.size, Image.Resampling.BILINEAR)
        return output


class PatchShuffle_Like_Paper(_PatchTransform):
    """Shuffle patches of identical dimensions across a full-image grid."""

    def __call__(self, image: Image.Image) -> Image.Image:
        x_edges = [i * image.width // self.grid_size for i in range(self.grid_size + 1)]
        y_edges = [i * image.height // self.grid_size for i in range(self.grid_size + 1)]
        groups: dict[tuple[int, int], list[tuple[int, int, int, int]]] = {}
        for top, bottom in zip(y_edges, y_edges[1:]):
            for left, right in zip(x_edges, x_edges[1:]):
                size = (right - left, bottom - top)
                groups.setdefault(size, []).append((left, top, right, bottom))

        output = image.copy()
        for targets in groups.values():
            sources = targets.copy()
            random.shuffle(sources)
            for source, target in zip(sources, targets):
                output.paste(image.crop(source), target)
        return output


class PatchRotation(_PatchTransform):
    """Independently sample right-angle turns, including 0°, within each patch.

    Rectangular patches use 0° or 180° so they still fit their original slots.
    """

    def __call__(self, image: Image.Image) -> Image.Image:
        boxes = self._boxes(image)
        x0, y0, x1, y1 = boxes[0]
        turns = (None, Image.Transpose.ROTATE_180)
        if x1 - x0 == y1 - y0:
            turns = (
                None,
                Image.Transpose.ROTATE_90,
                Image.Transpose.ROTATE_180,
                Image.Transpose.ROTATE_270,
            )

        output = image.copy()
        for box in boxes:
            turn = random.choice(turns)
            if turn is not None:
                output.paste(image.crop(box).transpose(turn), box)
        return output


class BilateralFilter:
    """Smooth textures using a neighborhood of diameter pixels.

    sigma_color controls weighting by color difference, and sigma_space
    controls weighting by distance in pixels.
    """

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
    """Use OpenCV with an odd kernel size, or Pillow for radius-only calls.

    If sigma is omitted or zero, OpenCV derives it from the kernel size.
    """

    def __init__(
        self, radius: float | None = None, *, kernel_size: int | None = None,
        sigma: float | None = None,
    ) -> None:
        self.kernel_size = kernel_size
        self.sigma = 0.0 if sigma is None else sigma
        if kernel_size is None:
            if sigma is not None:
                raise ValueError("sigma requires kernel_size")
            radius = 2.0 if radius is None else radius
            if radius < 0:
                raise ValueError("radius must be nonnegative")
            self._filter = ImageFilter.GaussianBlur(radius)
        else:
            if radius is not None:
                raise ValueError("radius and kernel_size cannot be combined")
            if not isinstance(kernel_size, int) or kernel_size < 1 or kernel_size % 2 == 0:
                raise ValueError("kernel_size must be a positive odd integer")
            if not math.isfinite(self.sigma) or self.sigma < 0:
                raise ValueError("sigma must be finite and nonnegative")

    def __call__(self, image: Image.Image) -> Image.Image:
        if self.kernel_size is None:
            return image.filter(self._filter)

        import cv2
        import numpy as np

        kernel = (self.kernel_size, self.kernel_size)
        return Image.fromarray(cv2.GaussianBlur(np.asarray(image), kernel, self.sigma))


class Grayscale:
    """Blend the original RGB image with three-channel grayscale at strength alpha."""

    def __init__(self, alpha: float = 1.0) -> None:
        if not 0 <= alpha <= 1:
            raise ValueError("alpha must be between 0 and 1")
        self.alpha = alpha

    def __call__(self, image: Image.Image) -> Image.Image:
        if self.alpha == 0:
            return image

        import cv2
        import numpy as np

        pixels = np.asarray(image)
        gray = cv2.cvtColor(pixels, cv2.COLOR_RGB2GRAY)
        gray_rgb = cv2.cvtColor(gray, cv2.COLOR_GRAY2RGB)
        if self.alpha < 1:
            gray_rgb = cv2.addWeighted(pixels, 1 - self.alpha, gray_rgb, self.alpha, 0)
        return Image.fromarray(gray_rgb)


class ChannelShuffle:
    """Uniformly sample one of the six RGB orders for the whole image."""

    _orders = ((0, 1, 2), (0, 2, 1), (1, 0, 2), (1, 2, 0), (2, 0, 1), (2, 1, 0))

    def __call__(self, image: Image.Image) -> Image.Image:
        channels = image.split()
        r, g, b = random.choice(self._orders)
        return Image.merge("RGB", (channels[r], channels[g], channels[b]))


class SinusoidalWarp:
    """Continuously warp image shape using a smooth sinusoidal displacement.

    Backward-maps output coordinates (x, y) to source coordinates:
        x_in = x + amplitude * sin(2*pi*y / period + phase) * sin(pi*x / (W - 1))
        y_in = y  (or the symmetric vertical warp when two_dimensional=True)

    When phase is None, a uniform random phase in [0, 2*pi) is sampled per call
    using Python's random module (respecting random.seed).
    """

    _interpolations = ("linear", "cubic", "lanczos")

    def __init__(
        self,
        amplitude: float = 16.0,
        period: float = 112.0,
        phase: float | None = None,
        interpolation: str = "cubic",
        two_dimensional: bool = False,
    ) -> None:
        if not math.isfinite(amplitude) or amplitude < 0:
            raise ValueError("amplitude must be finite and nonnegative")
        if not math.isfinite(period) or period <= 0:
            raise ValueError("period must be finite and positive")
        if phase is not None and not math.isfinite(phase):
            raise ValueError("phase must be finite or None")
        if interpolation not in self._interpolations:
            raise ValueError(f"interpolation must be one of {self._interpolations}")
        self.amplitude = float(amplitude)
        self.period = float(period)
        self.phase = None if phase is None else float(phase)
        self.interpolation = interpolation
        self.two_dimensional = bool(two_dimensional)

    def __call__(self, image: Image.Image) -> Image.Image:
        if self.amplitude == 0:
            return image

        import cv2
        import numpy as np

        interp_flags = {
            "linear": cv2.INTER_LINEAR,
            "cubic": cv2.INTER_CUBIC,
            "lanczos": cv2.INTER_LANCZOS4,
        }

        pixels = np.asarray(image)
        height, width = pixels.shape[:2]
        if width < 2 or height < 2:
            return image

        phi_x = random.uniform(0.0, 2.0 * math.pi) if self.phase is None else self.phase

        x = np.arange(width, dtype=np.float32)
        y = np.arange(height, dtype=np.float32)
        grid_x, grid_y = np.meshgrid(x, y)

        envelope_x = np.sin(math.pi * grid_x / (width - 1))
        wave_x = np.sin((2.0 * math.pi * grid_y) / self.period + phi_x)
        map_x = (grid_x + self.amplitude * wave_x * envelope_x).astype(np.float32)

        if self.two_dimensional:
            phi_y = random.uniform(0.0, 2.0 * math.pi) if self.phase is None else self.phase
            envelope_y = np.sin(math.pi * grid_y / (height - 1))
            wave_y = np.sin((2.0 * math.pi * grid_x) / self.period + phi_y)
            map_y = (grid_y + self.amplitude * wave_y * envelope_y).astype(np.float32)
        else:
            map_y = grid_y

        warped = cv2.remap(
            pixels,
            map_x,
            map_y,
            interpolation=interp_flags[self.interpolation],
            borderMode=cv2.BORDER_REFLECT_101,
        )
        return Image.fromarray(warped)
