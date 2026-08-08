from pathlib import Path

import torch

from tet_vcm.evaluation import (
    create_phase5b_preview,
    load_trained_tet,
)
from tet_vcm.detection.retention import (
    FilteredPrediction,
)
from tet_vcm.tet import (
    TaskEnhancementTile,
)


def make_config() -> dict:
    return {
        "tet": {
            "channels": 3,
            "height": 16,
            "width": 16,
            "initialization": "zeros",
            "initialization_std": 0.001,
            "clamp_output": True,
        }
    }


def empty_prediction() -> FilteredPrediction:
    return FilteredPrediction(
        boxes=torch.zeros(
            (0, 4),
            dtype=torch.float32,
        ),
        labels=torch.zeros(
            (0,),
            dtype=torch.int64,
        ),
        scores=torch.zeros(
            (0,),
            dtype=torch.float32,
        ),
    )


def test_trained_tet_checkpoint_is_restored(
    tmp_path: Path,
) -> None:
    config = make_config()

    source = TaskEnhancementTile(
        channels=3,
        tile_height=16,
        tile_width=16,
        initialization="zeros",
    )

    with torch.no_grad():
        source.tile.fill_(0.01)

    checkpoint_path = (
        tmp_path
        / "tet.pt"
    )

    torch.save(
        {
            "phase": "phase5",
            "iteration": 10,
            "state_dict": source.state_dict(),
        },
        checkpoint_path,
    )

    loaded, checkpoint = load_trained_tet(
        config=config,
        checkpoint_path=checkpoint_path,
        device="cpu",
    )

    torch.testing.assert_close(
        loaded.tile,
        source.tile,
    )

    assert checkpoint["iteration"] == 10


def test_loaded_tet_preserves_expected_shape(
    tmp_path: Path,
) -> None:
    config = make_config()

    source = TaskEnhancementTile(
        channels=3,
        tile_height=16,
        tile_width=16,
    )

    checkpoint_path = (
        tmp_path
        / "tet.pt"
    )

    torch.save(
        {
            "state_dict": source.state_dict(),
        },
        checkpoint_path,
    )

    loaded, _ = load_trained_tet(
        config=config,
        checkpoint_path=checkpoint_path,
    )

    assert tuple(loaded.tile.shape) == (
        3,
        16,
        16,
    )


def test_phase5b_preview_contains_four_columns() -> None:
    original = torch.zeros(
        3,
        320,
        320,
    )

    reconstructed = torch.full(
        (3, 320, 320),
        0.25,
    )

    enhanced = torch.full(
        (3, 320, 320),
        0.30,
    )

    prediction = empty_prediction()

    preview = create_phase5b_preview(
        original_tensor=original,
        reconstructed_tensor=reconstructed,
        enhanced_tensor=enhanced,
        original_prediction=prediction,
        reconstructed_prediction=prediction,
        enhanced_prediction=prediction,
        categories=[],
    )

    expected_width = (
        16 * 2
        + 320 * 4
        + 14 * 3
    )

    expected_height = (
        16 * 2
        + 42
        + 320
    )

    assert preview.size == (
        expected_width,
        expected_height,
    )