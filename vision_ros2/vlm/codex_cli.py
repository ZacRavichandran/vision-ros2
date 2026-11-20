"""Vision adapter for the user's authenticated Codex CLI bridge.

The bridge owns CLI execution, completion/tool checks and credential handling.
This adapter supplies exact pixels and the existing verification response schema.
"""
import math
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
from PIL import Image

from .ollama import verification_schema


def validated_codex_timeout(value):
    if (type(value) not in (int, float) or not math.isfinite(value)
            or not 0 < value <= 90.):
        raise ValueError('Codex vision timeout must be finite and in (0, 90] seconds')
    return float(value)


class CodexVision:
    def __init__(self, model, timeout_s=90):
        if not isinstance(model, str) or not model.strip():
            raise ValueError('Codex vision requires an explicit model')
        self.model_name = model
        self.timeout_s = validated_codex_timeout(timeout_s)

    def open_query(self, prompt, image, detail_image=None):
        if not isinstance(prompt, str) or not prompt.strip():
            raise ValueError('Codex vision requires a nonempty prompt')
        images = [image] if detail_image is None else [image, detail_image]
        for pixels in images:
            if (not isinstance(pixels, np.ndarray) or pixels.dtype != np.uint8
                    or pixels.ndim != 3 or pixels.shape[2] != 3
                    or min(pixels.shape[:2]) <= 0):
                raise ValueError('Codex vision requires nonempty RGB uint8 images')
        schema = verification_schema(prompt) if prompt.startswith('MISSION_VERIFICATION_') else None
        # Private directory and deterministic ordering: Image1=context, Image2=detail.
        # PNG is lossless; no resize, enhancement, masking or coordinate conversion.
        with TemporaryDirectory(prefix='bridge-codex-vision-') as directory:
            paths = []
            for index, pixels in enumerate(images):
                path = Path(directory) / f'image-{index + 1}.png'
                Image.fromarray(pixels).save(path, format='PNG')
                paths.append(str(path))
            from vision_ros2.codex_bridge import run_codex
            result = run_codex([dict(role='user', content=prompt)],
                model=self.model_name, timeout_s=self.timeout_s,
                schema=schema, image_paths=tuple(paths))
        # The bridge must already reject errors, tools and incomplete turns.
        # Returning its text does not approve a candidate: node gates still run.
        answer = result.get('text') if isinstance(result, dict) else None
        if not isinstance(answer, str) or not answer.strip():
            raise ValueError('Codex vision returned no completed answer')
        return answer.strip()
