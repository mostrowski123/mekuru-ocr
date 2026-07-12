"""Tests for OCR pipeline with mocked ML models."""

from unittest.mock import MagicMock, patch

import numpy as np
from PIL import Image

from app.schemas import OcrPageResponse
from app.services.ocr_pipeline import process_page


def _make_test_image(width: int = 800, height: int = 1200) -> Image.Image:
    """Create a blank test image."""
    return Image.fromarray(np.zeros((height, width, 3), dtype=np.uint8))


def _make_mock_block(x1, y1, x2, y2, vertical=True):
    """Create a mock text detection block."""
    blk = MagicMock()
    blk.xyxy = np.array([x1, y1, x2, y2])
    blk.vertical = vertical
    return blk


class _FakeLineBlock:
    """Mimics comic-text-detector block API used by mokuro-style processing."""

    def __init__(self):
        self.xyxy = np.array([10, 20, 110, 220], dtype=np.float32)
        self.vertical = True
        self.font_size = 64.0
        self._lines = np.array(
            [
                [[20, 30], [40, 30], [40, 130], [20, 130]],
                [[50, 30], [70, 30], [70, 130], [50, 130]],
            ],
            dtype=np.float32,
        )

    def lines_array(self):
        return self._lines

    def get_transformed_region(self, _img, _line_idx, textheight):
        return np.zeros((textheight, 32, 3), dtype=np.uint8)


class TestProcessPage:
    @patch("app.services.ocr_pipeline.ModelHolder")
    def test_no_blocks_detected(self, mock_holder_cls):
        """Empty page returns no blocks."""
        holder = MagicMock()
        holder.is_loaded = True
        mock_holder_cls.get.return_value = holder

        result_obj = MagicMock()
        result_obj.blk_list = []
        holder.text_detector.return_value = result_obj

        image = _make_test_image(800, 1200)
        result = process_page(image)

        assert isinstance(result, OcrPageResponse)
        assert result.img_width == 800
        assert result.img_height == 1200
        assert result.blocks == []

    @patch("app.services.ocr_pipeline.ModelHolder")
    def test_none_blk_list(self, mock_holder_cls):
        """None blk_list returns no blocks."""
        holder = MagicMock()
        holder.is_loaded = True
        mock_holder_cls.get.return_value = holder

        result_obj = MagicMock()
        result_obj.blk_list = None
        holder.text_detector.return_value = result_obj

        result = process_page(_make_test_image())
        assert result.blocks == []

    @patch("app.services.ocr_pipeline.ModelHolder")
    def test_tuple_detector_output(self, mock_holder_cls):
        """Tuple detector output (mask, refined_mask, blk_list) is supported."""
        holder = MagicMock()
        holder.is_loaded = True
        mock_holder_cls.get.return_value = holder

        holder.text_detector.return_value = (
            np.zeros((1, 1), dtype=np.uint8),
            np.zeros((1, 1), dtype=np.uint8),
            [_make_mock_block(100, 200, 500, 800, vertical=True)],
        )
        holder.ocr.return_value = "tuple format text"

        result = process_page(_make_test_image())
        assert len(result.blocks) == 1
        assert result.blocks[0].lines == ["tuple format text"]

    @patch("app.services.ocr_pipeline.ModelHolder")
    def test_mokuro_like_line_processing(self, mock_holder_cls):
        """Line-level OCR path should preserve line coords and orientation."""
        holder = MagicMock()
        holder.is_loaded = True
        mock_holder_cls.get.return_value = holder

        holder.text_detector.return_value = (
            np.zeros((2, 2), dtype=np.uint8),
            np.zeros((2, 2), dtype=np.uint8),
            [_FakeLineBlock()],
        )
        holder.ocr.side_effect = ["line-a", "line-b"]

        result = process_page(_make_test_image())

        assert len(result.blocks) == 1
        block = result.blocks[0]
        assert block.vertical is True
        assert block.font_size == 64.0
        assert block.lines == ["line-a", "line-b"]
        assert len(block.lines_coords) == 2

    @patch("app.services.ocr_pipeline.ModelHolder")
    def test_single_vertical_block(self, mock_holder_cls):
        """Single vertical text block processed correctly."""
        holder = MagicMock()
        holder.is_loaded = True
        mock_holder_cls.get.return_value = holder

        result_obj = MagicMock()
        result_obj.blk_list = [_make_mock_block(100, 200, 500, 800, vertical=True)]
        holder.text_detector.return_value = result_obj
        holder.ocr.return_value = "テスト"

        result = process_page(_make_test_image())

        assert len(result.blocks) == 1
        block = result.blocks[0]
        assert block.vertical is True
        assert block.lines == ["テスト"]
        assert block.box == [100.0, 200.0, 500.0, 800.0]
        assert block.font_size > 0
        assert len(block.lines_coords) == 1
        assert len(block.lines_coords[0]) == 4  # 4 points in quad

    @patch("app.services.ocr_pipeline.ModelHolder")
    def test_horizontal_block(self, mock_holder_cls):
        """Horizontal text block has vertical=False."""
        holder = MagicMock()
        holder.is_loaded = True
        mock_holder_cls.get.return_value = holder

        result_obj = MagicMock()
        result_obj.blk_list = [_make_mock_block(50, 50, 400, 100, vertical=False)]
        holder.text_detector.return_value = result_obj
        holder.ocr.return_value = "横書き"

        result = process_page(_make_test_image())

        assert len(result.blocks) == 1
        assert result.blocks[0].vertical is False

    @patch("app.services.ocr_pipeline.ModelHolder")
    def test_empty_ocr_text_skipped(self, mock_holder_cls):
        """Blocks with empty OCR text are skipped."""
        holder = MagicMock()
        holder.is_loaded = True
        mock_holder_cls.get.return_value = holder

        result_obj = MagicMock()
        result_obj.blk_list = [_make_mock_block(100, 200, 300, 400)]
        holder.text_detector.return_value = result_obj
        holder.ocr.return_value = ""

        result = process_page(_make_test_image())
        assert result.blocks == []

    @patch("app.services.ocr_pipeline.ModelHolder")
    def test_whitespace_only_text_skipped(self, mock_holder_cls):
        """Blocks with whitespace-only OCR text are skipped."""
        holder = MagicMock()
        holder.is_loaded = True
        mock_holder_cls.get.return_value = holder

        result_obj = MagicMock()
        result_obj.blk_list = [_make_mock_block(100, 200, 300, 400)]
        holder.text_detector.return_value = result_obj
        holder.ocr.return_value = "   "

        result = process_page(_make_test_image())
        assert result.blocks == []

    @patch("app.services.ocr_pipeline.ModelHolder")
    def test_degenerate_box_skipped(self, mock_holder_cls):
        """Degenerate bounding boxes (too small) are skipped."""
        holder = MagicMock()
        holder.is_loaded = True
        mock_holder_cls.get.return_value = holder

        result_obj = MagicMock()
        result_obj.blk_list = [_make_mock_block(100, 200, 101, 201)]  # 1x1 box
        holder.text_detector.return_value = result_obj

        result = process_page(_make_test_image())
        assert result.blocks == []

    @patch("app.services.ocr_pipeline.ModelHolder")
    def test_multiple_blocks(self, mock_holder_cls):
        """Multiple blocks are all processed."""
        holder = MagicMock()
        holder.is_loaded = True
        mock_holder_cls.get.return_value = holder

        result_obj = MagicMock()
        result_obj.blk_list = [
            _make_mock_block(10, 20, 100, 200),
            _make_mock_block(300, 400, 500, 600),
        ]
        holder.text_detector.return_value = result_obj
        holder.ocr.side_effect = ["テキスト1", "テキスト2"]

        result = process_page(_make_test_image())
        assert len(result.blocks) == 2

    @patch("app.services.ocr_pipeline.ModelHolder")
    def test_lazy_load_invoked_before_inference(self, mock_holder_cls):
        """process_page loads the models on demand instead of failing."""
        holder = MagicMock()
        mock_holder_cls.get.return_value = holder

        result_obj = MagicMock()
        result_obj.blk_list = []
        holder.text_detector.return_value = result_obj

        process_page(_make_test_image())

        holder.ensure_loaded.assert_called_once_with()

    @patch("app.services.ocr_pipeline.ModelHolder")
    def test_model_load_failure_propagates(self, mock_holder_cls):
        """A failed lazy load surfaces as ModelLoadError."""
        from app.services.models import ModelLoadError

        holder = MagicMock()
        holder.ensure_loaded.side_effect = ModelLoadError("weights missing")
        mock_holder_cls.get.return_value = holder

        import pytest

        with pytest.raises(ModelLoadError, match="weights missing"):
            process_page(_make_test_image())

    @patch("app.services.ocr_pipeline.ModelHolder")
    def test_box_clamped_to_image_bounds(self, mock_holder_cls):
        """Boxes extending beyond image boundaries are clamped."""
        holder = MagicMock()
        holder.is_loaded = True
        mock_holder_cls.get.return_value = holder

        # Box extends beyond 800x1200 image
        result_obj = MagicMock()
        result_obj.blk_list = [_make_mock_block(-10, -20, 900, 1300)]
        holder.text_detector.return_value = result_obj
        holder.ocr.return_value = "clamped"

        result = process_page(_make_test_image(800, 1200))
        assert len(result.blocks) == 1
        box = result.blocks[0].box
        assert box[0] >= 0  # x1
        assert box[1] >= 0  # y1
        assert box[2] <= 800  # x2
        assert box[3] <= 1200  # y2

    @patch("app.services.ocr_pipeline.ModelHolder")
    def test_response_format_matches_mokuro(self, mock_holder_cls):
        """Verify output structure matches MokuroTextBlock.fromOcrJson() expectations."""
        holder = MagicMock()
        holder.is_loaded = True
        mock_holder_cls.get.return_value = holder

        result_obj = MagicMock()
        result_obj.blk_list = [_make_mock_block(100, 200, 500, 800, vertical=True)]
        holder.text_detector.return_value = result_obj
        holder.ocr.return_value = "テスト文字"

        result = process_page(_make_test_image(1700, 2400))
        data = result.model_dump()

        # Check top-level keys
        assert "img_width" in data
        assert "img_height" in data
        assert "blocks" in data

        # Check block keys match mokuro snake_case format
        block_data = data["blocks"][0]
        assert "box" in block_data
        assert "vertical" in block_data
        assert "font_size" in block_data  # snake_case
        assert "lines_coords" in block_data  # snake_case
        assert "lines" in block_data

        # Check types
        assert isinstance(block_data["box"], list)
        assert isinstance(block_data["vertical"], bool)
        assert isinstance(block_data["font_size"], float)
        assert isinstance(block_data["lines_coords"], list)
        assert isinstance(block_data["lines"], list)
