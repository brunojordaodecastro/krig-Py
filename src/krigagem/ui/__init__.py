from __future__ import annotations

from typing import Any

__all__ = [
    "StagedUpload",
    "copy_staged_upload",
    "discard_staged_upload",
    "numeric_columns",
    "preferred_layer",
    "raster_preview_data_url",
    "stage_upload",
]


def __getattr__(name: str) -> Any:
    if name == "raster_preview_data_url":
        from krigagem.ui.presentation import raster_preview_data_url

        return raster_preview_data_url
    if name in {
        "StagedUpload", "copy_staged_upload", "discard_staged_upload",
        "numeric_columns", "preferred_layer", "stage_upload",
    }:
        from krigagem.ui.uploads import (
            StagedUpload,
            copy_staged_upload,
            discard_staged_upload,
            numeric_columns,
            preferred_layer,
            stage_upload,
        )

        return {
            "StagedUpload": StagedUpload,
            "copy_staged_upload": copy_staged_upload,
            "discard_staged_upload": discard_staged_upload,
            "numeric_columns": numeric_columns,
            "preferred_layer": preferred_layer,
            "stage_upload": stage_upload,
        }[name]
    raise AttributeError(name)
