import pytest
import torch

from tet_vcm.evaluation.detection_map import coco_bbox_map


def target(box=(0, 0, 10, 10), label=1):
    return {"boxes": torch.tensor([box], dtype=torch.float32), "labels": torch.tensor([label])}


def prediction(box=(0, 0, 10, 10), label=1, score=.9):
    return {"boxes": torch.tensor([box], dtype=torch.float32), "labels": torch.tensor([label]), "scores": torch.tensor([score])}


def test_perfect_prediction_has_unit_coco_map():
    result = coco_bbox_map([prediction()], [target()])
    assert result.map == pytest.approx(1.0)
    assert result.map_50 == pytest.approx(1.0)
    assert result.map_75 == pytest.approx(1.0)


def test_wrong_class_has_zero_map():
    assert coco_bbox_map([prediction(label=2)], [target(label=1)]).map == 0.0


def test_iou_thresholds_are_averaged():
    result = coco_bbox_map([prediction(box=(0, 0, 10, 6))], [target()])
    assert result.map_50 > result.map_75
    assert 0.0 < result.map < 1.0


def test_empty_ground_truth_is_rejected():
    empty_target = {"boxes": torch.empty((0, 4)), "labels": torch.empty(0, dtype=torch.int64)}
    with pytest.raises(ValueError, match="ground-truth"):
        coco_bbox_map([prediction()], [empty_target])
