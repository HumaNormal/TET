import json

import pytest

from tet_vcm.data.official_annotations import CocoGroundTruth


def test_reads_coco_ground_truth_and_skips_crowd(tmp_path):
    path = tmp_path / "instances.json"
    path.write_text(json.dumps({
        "images": [{"id": 7, "file_name": "nested/frame_0007.png"}],
        "categories": [{"id": 1, "name": "person"}],
        "annotations": [
            {"image_id": 7, "category_id": 1, "bbox": [10, 20, 30, 40]},
            {"image_id": 7, "category_id": 1, "bbox": [1, 2, 3, 4], "iscrowd": 1},
        ],
    }), encoding="utf-8")

    annotation = CocoGroundTruth(path).for_filename("frame_0007.png")

    assert annotation.image_id == 7
    assert annotation.boxes == [[10.0, 20.0, 40.0, 60.0]]
    assert annotation.labels == [1]
    assert annotation.category_names == ["person"]


def test_rejects_missing_official_image_annotation(tmp_path):
    path = tmp_path / "instances.json"
    path.write_text(json.dumps({
        "images": [], "categories": [{"id": 1, "name": "person"}], "annotations": [],
    }), encoding="utf-8")

    with pytest.raises(KeyError, match="missing image filename"):
        CocoGroundTruth(path).for_filename("frame_0000.png")
