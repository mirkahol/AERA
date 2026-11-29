"""Blur faces and licence plates before images are published.

Street-level photos show people, vehicles and homes. Mapillary blurs uploads
itself; a dataset repository such as Zenodo publishes exactly what it is given,
so images are redacted here first.

Detection is done by a vision model and is not guaranteed to find everything.
Look through the redacted images before making a dataset public.
"""

from __future__ import annotations

import io
from pathlib import Path
from typing import Literal

import anthropic
from PIL import Image, ImageFilter
from pydantic import BaseModel, Field

from aera.config import Settings
from aera.council.consensus import clean_box
from aera.council.experts import EncodedImage
from aera.schema import Box, Capture

SYSTEM = """\
You prepare street-level photos for publication in an open research dataset by
locating personal information so it can be blurred. Find every instance of:
- face: any human face, however small, including people seen through windows.
- licence_plate: any vehicle registration plate, front or rear, readable or not.
- house_number: a street number on a private home.
Give each as a box of [left, top, right, bottom] fractions of image width and
height, 0 to 1, drawn generously enough to cover the whole item. Include
uncertain cases: a needless blur costs nothing, a missed face cannot be undone.
Return an empty list when there is nothing to blur."""


class Region(BaseModel):
    kind: Literal["face", "licence_plate", "house_number"]
    box: list[float] = Field(description="[left, top, right, bottom], fractions 0 to 1.")


class Regions(BaseModel):
    regions: list[Region]


class Redactor:
    """Finds personal information with a Claude model and blurs it."""

    def __init__(
        self,
        model: str = "claude-opus-5-5",
        client: anthropic.Anthropic | None = None,
        padding: float = 0.15,
    ):
        self.model = model
        self.padding = padding
        self._client = client or anthropic.Anthropic()

    def find(self, jpeg: bytes) -> list[Region]:
        image = EncodedImage.from_jpeg(jpeg)
        response = self._client.messages.parse(
            model=self.model,
            max_tokens=16000,
            system=SYSTEM,
            thinking={"type": "adaptive"},
            output_config={"effort": "medium"},
            messages=[
                {
                    "role": "user",
                    "content": [
                        image.block(),
                        {"type": "text", "text": "List everything in this photo to blur."},
                    ],
                }
            ],
            output_format=Regions,
        )
        if response.parsed_output is None:
            raise RuntimeError(
                f"{self.model} gave no redaction result ({response.stop_reason}); "
                "the image was left unpublished"
            )
        return response.parsed_output.regions

    def redact(self, jpeg: bytes) -> tuple[bytes, list[Region]]:
        regions = self.find(jpeg)
        return blur(jpeg, [r.box for r in regions], self.padding), regions


def blur(jpeg: bytes, boxes: list[Box], padding: float = 0.15) -> bytes:
    """Return the image with each box blurred beyond recognition. EXIF is dropped."""
    with Image.open(io.BytesIO(jpeg)) as source:
        image = source.convert("RGB")
    width, height = image.size
    for raw in boxes:
        x0, y0, x1, y1 = clean_box(raw)
        pad_x, pad_y = (x1 - x0) * padding, (y1 - y0) * padding
        area = (
            max(0, int((x0 - pad_x) * width)),
            max(0, int((y0 - pad_y) * height)),
            min(width, int((x1 + pad_x) * width) + 1),
            min(height, int((y1 + pad_y) * height) + 1),
        )
        if area[2] <= area[0] or area[3] <= area[1]:
            continue
        patch = image.crop(area)
        radius = max(8, max(patch.size) // 3)
        image.paste(patch.filter(ImageFilter.GaussianBlur(radius)), area)
    buffer = io.BytesIO()
    image.save(buffer, "JPEG", quality=90)
    return buffer.getvalue()


def redacted_image(settings: Settings, capture: Capture, redactor: Redactor) -> Path:
    """Path to the blurred copy of a capture, creating it on first use."""
    path = settings.redacted_dir / capture.session_id / f"{capture.id}.jpg"
    if not path.exists():
        path.parent.mkdir(parents=True, exist_ok=True)
        blurred, _ = redactor.redact((settings.data_dir / capture.image_path).read_bytes())
        path.write_bytes(blurred)
    return path
