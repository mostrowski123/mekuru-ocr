"""Tests for Pydantic response models and JSON serialization."""

from app.schemas import ErrorResponse, HealthResponse, OcrPageResponse, OcrTextBlock


class TestOcrTextBlock:
    def test_serialization_snake_case_keys(self):
        """Verify JSON output uses snake_case keys matching MokuroTextBlock.fromOcrJson()."""
        block = OcrTextBlock(
            box=[100.0, 200.0, 500.0, 800.0],
            vertical=True,
            font_size=36.5,
            lines_coords=[[[100, 200], [500, 200], [500, 800], [100, 800]]],
            lines=["test text"],
        )
        data = block.model_dump()

        assert "font_size" in data  # snake_case, not camelCase
        assert "lines_coords" in data
        assert data["font_size"] == 36.5
        assert data["vertical"] is True
        assert data["box"] == [100.0, 200.0, 500.0, 800.0]
        assert data["lines"] == ["test text"]

    def test_multiple_lines(self):
        block = OcrTextBlock(
            box=[0, 0, 100, 100],
            vertical=False,
            font_size=12.0,
            lines_coords=[
                [[0, 0], [100, 0], [100, 50], [0, 50]],
                [[0, 50], [100, 50], [100, 100], [0, 100]],
            ],
            lines=["line one", "line two"],
        )
        data = block.model_dump()
        assert len(data["lines"]) == 2
        assert len(data["lines_coords"]) == 2

    def test_empty_lines(self):
        block = OcrTextBlock(
            box=[0, 0, 50, 50],
            vertical=True,
            font_size=10.0,
            lines_coords=[],
            lines=[],
        )
        data = block.model_dump()
        assert data["lines"] == []
        assert data["lines_coords"] == []


class TestOcrPageResponse:
    def test_empty_blocks(self):
        response = OcrPageResponse(img_width=1700, img_height=2400, blocks=[])
        data = response.model_dump()
        assert data["img_width"] == 1700
        assert data["img_height"] == 2400
        assert data["blocks"] == []

    def test_with_blocks(self):
        block = OcrTextBlock(
            box=[10, 20, 30, 40],
            vertical=True,
            font_size=14.0,
            lines_coords=[[[10, 20], [30, 20], [30, 40], [10, 40]]],
            lines=["hello"],
        )
        response = OcrPageResponse(
            img_width=800, img_height=1200, blocks=[block]
        )
        data = response.model_dump()
        assert len(data["blocks"]) == 1
        assert data["blocks"][0]["lines"] == ["hello"]

    def test_json_round_trip(self):
        """Verify JSON serialization produces valid mokuro-compatible output."""
        response = OcrPageResponse(
            img_width=1700,
            img_height=2400,
            blocks=[
                OcrTextBlock(
                    box=[100.0, 200.0, 500.0, 800.0],
                    vertical=True,
                    font_size=36.5,
                    lines_coords=[
                        [[100, 200], [500, 200], [500, 800], [100, 800]]
                    ],
                    lines=["test"],
                )
            ],
        )
        json_str = response.model_dump_json()
        restored = OcrPageResponse.model_validate_json(json_str)
        assert restored.img_width == 1700
        assert len(restored.blocks) == 1
        assert restored.blocks[0].font_size == 36.5


class TestHealthResponse:
    def test_default_status(self):
        assert HealthResponse().status == "ok"


class TestErrorResponse:
    def test_detail(self):
        err = ErrorResponse(detail="something went wrong")
        assert err.detail == "something went wrong"
