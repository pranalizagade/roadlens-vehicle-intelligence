
"""Vehicle dataset loader using COCO annotations and OpenCV."""

import json
import random
from pathlib import Path

import cv2
import numpy as np
import torch
from torch.utils.data import Dataset


def affine_image_and_box(image, bbox, angle=0, scale=1.0, tx=0, ty=0):
    """Apply an affine transformation to an image and its bounding box."""

    h, w = image.shape[:2]

    matrix = cv2.getRotationMatrix2D(
        (w / 2, h / 2), angle, scale
    )

    matrix[0, 2] += tx
    matrix[1, 2] += ty

    warped = cv2.warpAffine(
        image,
        matrix,
        (w, h),
        borderMode=cv2.BORDER_REFLECT
    )

    x, y, bw, bh = bbox

    corners = np.array([
        [x, y, 1],
        [x + bw, y, 1],
        [x, y + bh, 1],
        [x + bw, y + bh, 1]
    ], dtype=np.float32)

    moved = corners @ matrix.T

    x1 = max(0, float(moved[:, 0].min()))
    y1 = max(0, float(moved[:, 1].min()))
    x2 = min(float(w), float(moved[:, 0].max()))
    y2 = min(float(h), float(moved[:, 1].max()))

    return warped, [
        x1,
        y1,
        max(0, x2 - x1),
        max(0, y2 - y1)
    ]


class COCEDataset(Dataset):

    def __init__(
        self,
        annotation_file="data/vehicle_dataset/annotations/vehicles_coco.json",
        image_dir="data/vehicle_dataset/images",
        image_size=128,
        augment=False,
        image_ids=None
    ):

        annotation_path = Path(annotation_file)
        self.image_dir = Path(image_dir)

        if not annotation_path.exists():
            raise FileNotFoundError(
                f"Annotation file not found: {annotation_path}"
            )

        if not self.image_dir.exists():
            raise FileNotFoundError(
                f"Image directory not found: {self.image_dir}"
            )

        self.data = json.loads(
            annotation_path.read_text(encoding="utf-8")
        )

        self.image_size = image_size
        self.augment = augment

        self.images = {
            item["id"]: item
            for item in self.data["images"]
        }

        self.cat_to_idx = {
            category["id"]: index
            for index, category in enumerate(
                sorted(
                    self.data["categories"],
                    key=lambda c: c["id"]
                )
            )
        }

        self.class_names = [
            category["name"]
            for category in sorted(
                self.data["categories"],
                key=lambda c: c["id"]
            )
        ]

        selected_ids = (
            set(image_ids)
            if image_ids is not None
            else set(self.images.keys())
        )

        self.items = [
            annotation
            for annotation in self.data["annotations"]
            if annotation["image_id"] in selected_ids
            and annotation["image_id"] in self.images
            and annotation["category_id"] in self.cat_to_idx
            and annotation["bbox"][2] > 0
            and annotation["bbox"][3] > 0
        ]

        if not self.items:
            raise ValueError(
                "No valid annotations found for the selected images."
            )

        print("\nVehicle dataset loaded")
        print("Images in COCO file:", len(self.images))
        print("Selected image IDs:", len(selected_ids))
        print("Valid vehicle crops:", len(self.items))
        print("Classes:", self.class_names)
        print("Augmentation:", self.augment)

    def __len__(self):
        return len(self.items)

    def __getitem__(self, index):

        annotation = self.items[index]
        metadata = self.images[annotation["image_id"]]

        image_path = self.image_dir / metadata["file_name"]

        image = cv2.imread(str(image_path))

        if image is None:
            raise FileNotFoundError(
                f"Could not read image: {image_path}"
            )

        bbox = list(map(float, annotation["bbox"]))

        if self.augment:

            image, bbox = affine_image_and_box(
                image,
                bbox,
                angle=random.uniform(-10, 10),
                scale=random.uniform(0.95, 1.05),
                tx=random.uniform(-5, 5),
                ty=random.uniform(-5, 5)
            )

        x, y, box_width, box_height = bbox

        height, width = image.shape[:2]

        x1 = max(0, min(width, int(x)))
        y1 = max(0, min(height, int(y)))
        x2 = max(0, min(width, int(x + box_width)))
        y2 = max(0, min(height, int(y + box_height)))

        crop = image[y1:y2, x1:x2]

        # Ignore invalid or extremely small crops safely.
        if crop.size == 0 or crop.shape[0] < 2 or crop.shape[1] < 2:
            x, y, box_width, box_height = annotation["bbox"]
            x1 = max(0, int(x))
            y1 = max(0, int(y))
            x2 = min(width, int(x + box_width))
            y2 = min(height, int(y + box_height))
            crop = image[y1:y2, x1:x2]

        if crop.size == 0:
            crop = image

        crop = cv2.resize(
            crop,
            (self.image_size, self.image_size)
        )

        crop = cv2.cvtColor(
            crop,
            cv2.COLOR_BGR2RGB
        ).astype(np.float32) / 255.0

        mean = np.array(
            [0.485, 0.456, 0.406],
            dtype=np.float32
        )

        std = np.array(
            [0.229, 0.224, 0.225],
            dtype=np.float32
        )

        crop = (crop - mean) / std

        tensor = torch.from_numpy(
            crop.transpose(2, 0, 1).copy()
        ).float()

        label = self.cat_to_idx[
            annotation["category_id"]
        ]

        return tensor, torch.tensor(label, dtype=torch.long)
