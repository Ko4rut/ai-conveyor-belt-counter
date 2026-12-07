from pathlib import Path

import pytest

from src.data.annotation.annotation_importer import AnnotationImporter


@pytest.mark.parametrize("name, expected", [
    ("lemon_01_frame_000020_jpg.rf.757154a2cbe945fe47d54818e8074e7a.jpg",
     "lemon_01_frame_000020.jpg"),
    ("a_b_png.rf.abc123.png", "a_b.png"),
])
def test_original_name(name, expected):
    assert AnnotationImporter.original_name(Path(name)) == expected


def test_invalid_export_name():
    with pytest.raises(ValueError, match="Unsupported Roboflow filename"):
        AnnotationImporter.original_name(Path("unknown.jpg"))
