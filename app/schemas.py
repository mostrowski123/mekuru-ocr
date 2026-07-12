"""Pydantic models for API request/response validation."""

from pydantic import BaseModel


class OcrTextBlock(BaseModel):
    """A single detected text region with OCR results.

    Field names use snake_case to match mokuro's output format,
    which the Flutter client parses via MokuroTextBlock.fromOcrJson().
    """

    box: list[float]
    """Bounding rectangle [x1, y1, x2, y2] in image pixel coordinates."""

    vertical: bool
    """Whether the text is vertical (top-to-bottom)."""

    font_size: float
    """Estimated font size from text detection."""

    lines_coords: list[list[list[float]]]
    """Per-line quadrilateral coordinates.
    Each line is a list of 4 points: [[x1,y1],[x2,y2],[x3,y3],[x4,y4]]."""

    lines: list[str]
    """Recognized text per line."""


class OcrPageResponse(BaseModel):
    """OCR results for a single manga page."""

    img_width: int
    img_height: int
    blocks: list[OcrTextBlock]


class HealthResponse(BaseModel):
    status: str = "ok"
    models_loaded: bool = True


class ErrorResponse(BaseModel):
    detail: str
