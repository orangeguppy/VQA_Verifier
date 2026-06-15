from __future__ import annotations

import json
from pathlib import Path

import torch
from PIL import Image
from torch.utils.data import Dataset

SUPPORTED_EXTENSIONS = {".png", ".jpg", ".jpeg", ".bmp", ".tif", ".tiff", ".webp"}

class MultiViewImageDataset(Dataset):
    # ============
    # Init the counterfactual dataset directories for loading the sample dirs later
    # ============
    VIEW_DIR_DEFAULTS = {
        "og_image": "imgs_cropped_labeled",
        "og_image_flipped": "imgs_cropped_flipped_labelled",
        "eye_roi_focus": "imgs_cropped_eye_focus_blurred_labelled",
        "eye_roi_blur": "imgs_cropped_eye_roi_blurred_labelled",
        "mouth_roi_focus": "imgs_cropped_mouth_focus_blurred_labelled",
        "mouth_roi_blur": "imgs_cropped_mouth_roi_blurred_labelled",
        "forehead_roi_focus": "imgs_cropped_forehead_focus_blurred_labelled",
        "forehead_roi_blur": "imgs_cropped_forehead_roi_blurred_labelled",
    }
    VIEW_NAMES = tuple(VIEW_DIR_DEFAULTS.keys())
    # This is the GT segmentation maps directory
    CONCEPT_MAP_DIRNAME = "concept_map_tensors_cropped"

    def __init__(self, root_dir=".", require_concept_map=True):
        # ======
        # Stores the root as an absolutr Path variable so that we can use this to build relative file paths reliably
        # ======
        self.root_dir = Path(root_dir).resolve()

        # ======
        # In our original dataset, we also include images which do not have clinician annotations (healthy subjects)
        # In this project, we only evaluate images which have at least 1 positive symptom annotation.
        # There are still negative examples for each of the 5 symptoms, because within annotated images,
        # each individual symptom can still be present or absent.
        # If this variable is toggled to False, images from healthy subjects will be included as well but there are no GT
        # VQA labels for them so the pipeline will break.
        # ======
        self.require_concept_map = require_concept_map
        self.concept_map_dir = self.root_dir / self.CONCEPT_MAP_DIRNAME
        
        # ======
        # For each curated view, build the corresponding counterfactual dataset dir
        # ======
        self.view_dirs = {
            view_name: self.root_dir / directory_name
            for view_name, directory_name in self.VIEW_DIR_DEFAULTS.items()
        }

        # ======
        # For each view, store the filelist (all instances of images for this view)
        # ======
        self._files_by_view = {}

        for view_name, view_dir in self.view_dirs.items():
            files_by_stem = {}

            for path in sorted(view_dir.iterdir()):
                # Do not include invalid files
                if not path.is_file() or path.suffix.lower() not in SUPPORTED_EXTENSIONS:
                    continue

                files_by_stem.setdefault(path.stem, path)

            self._files_by_view[view_name] = files_by_stem

        self.sample_names = self._build_sample_names()

    def __len__(self) -> int:
        return len(self.sample_names)

    def __getitem__(self, idx: int):
        sample_name = self.sample_names[idx]
        view_tensors = tuple(
            self._load_image_tensor(self._files_by_view[view_name][sample_name])
            for view_name in self.VIEW_NAMES
        )

        items = view_tensors
        items = (*items, sample_name)
        return items

    def _build_sample_names(self):
        sample_names = sorted(self._files_by_view["og_image"].keys())
        if not sample_names:
            raise FileNotFoundError(f"No images found in {self.view_dirs['og_image']}")

        if not self.concept_map_dir.is_dir():
            raise FileNotFoundError(f"Missing concept map directory: {self.concept_map_dir}")

        concept_map_names = {
            path.stem for path in self.concept_map_dir.iterdir() if path.is_file() and path.suffix == ".pt"
        }
        sample_names = [sample_name for sample_name in sample_names if sample_name in concept_map_names]

        if not sample_names:
            raise FileNotFoundError(f"No dataset samples with concept maps found in {self.concept_map_dir}")

        return sample_names

    def _load_image_tensor(self, image_path: Path) -> torch.Tensor:
        with Image.open(image_path) as image:
            image = image.convert("RGB")
            width, height = image.size
            tensor = torch.ByteTensor(torch.ByteStorage.from_buffer(image.tobytes()))
            tensor = tensor.view(height, width, 3).permute(2, 0, 1).float()
        return tensor / 255.0

    def get_view_path(self, idx: int, view_name: str) -> Path:
        if view_name not in self.VIEW_NAMES:
            raise KeyError(f"Unknown view '{view_name}'. Expected one of {self.VIEW_NAMES}")
        sample_name = self.sample_names[idx]
        return self._files_by_view[view_name][sample_name]