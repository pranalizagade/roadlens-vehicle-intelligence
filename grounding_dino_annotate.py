
"""Vehicle Vision Intelligence - Grounding DINO Annotation Pipeline.

Detects vehicles using category-specific zero-shot prompts.
Exports annotations in COCO format and saves visualizations.
"""

import argparse
import json
from pathlib import Path

import torch
from PIL import Image, ImageDraw
from transformers import (
    AutoProcessor,
    AutoModelForZeroShotObjectDetection
)

# --------------------------------------------------
# CONFIGURATION
# --------------------------------------------------

MODEL_ID = "IDEA-Research/grounding-dino-tiny"

BASE_DIR = Path(__file__).resolve().parent

IMAGE_DIR = BASE_DIR / "data" / "vehicle_dataset" / "images"

OUTPUT_DIR = BASE_DIR / "data" / "vehicle_dataset" / "annotations"
VIS_DIR = OUTPUT_DIR / "visualizations"
OUTPUT_FILE = OUTPUT_DIR / "vehicles_coco.json"
VEHICLE_CATEGORIES = [
    "car",
    "motorcycle",
    "bus",
    "truck",
    "bicycle"
]
IMAGE_EXTENSIONS = {".jpg", ".jpeg", ".png", ".webp"}
BOX_THRESHOLD = 0.35
TEXT_THRESHOLD = 0.25


# --------------------------------------------------
# LOAD MODEL
# --------------------------------------------------

def load_model():

    device = "cuda" if torch.cuda.is_available() else "cpu"

    print("=" * 60)
    print("LOADING GROUNDING DINO")
    print("=" * 60)

    print("Model:", MODEL_ID)
    print("Device:", device)

    processor = AutoProcessor.from_pretrained(MODEL_ID)

    model = AutoModelForZeroShotObjectDetection.from_pretrained(
        MODEL_ID
    ).to(device)

    model.eval()

    print("Model loaded successfully!")

    return processor, model, device


# --------------------------------------------------
# DETECT OBJECTS
# --------------------------------------------------

def detect_objects(
    image,
    prompt,
    processor,
    model,
    device
):

    inputs = processor(
        images=image,
        text=prompt.lower(),
        return_tensors="pt"
    ).to(device)

    with torch.no_grad():

        outputs = model(**inputs)

    try:

        results = processor.post_process_grounded_object_detection(
            outputs,
            inputs.input_ids,
            box_threshold=BOX_THRESHOLD,
            text_threshold=TEXT_THRESHOLD,
            target_sizes=[(image.height, image.width)]
        )

    except TypeError:

        results = processor.post_process_grounded_object_detection(
            outputs,
            inputs.input_ids,
            threshold=BOX_THRESHOLD,
            text_threshold=TEXT_THRESHOLD,
            target_sizes=[(image.height, image.width)]
        )

    return results[0]


# --------------------------------------------------
# GET CATEGORY FROM IMAGE NAME
# --------------------------------------------------

def get_category(image_path):

    category = image_path.stem.split("_")[0].lower()

    if category not in VEHICLE_CATEGORIES:
        return None

    return category


# --------------------------------------------------
# ANNOTATE DATASET
# --------------------------------------------------

def annotate_dataset(max_images=None):

    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    VIS_DIR.mkdir(parents=True, exist_ok=True)

    if not IMAGE_DIR.exists():
        raise FileNotFoundError(
            f"Vehicle image directory not found: {IMAGE_DIR}"
        )

    image_paths = sorted(
        path for path in IMAGE_DIR.iterdir()
        if path.is_file()
        and path.suffix.lower() in IMAGE_EXTENSIONS
    )

    if max_images is not None:
        image_paths = image_paths[:max_images]

    if not image_paths:
        raise RuntimeError("No vehicle images found.")

    print("\nTotal images to process:", len(image_paths))

    processor, model, device = load_model()

    # Fixed category IDs keep labels consistent.
    category_map = {
        name: index
        for index, name in enumerate(VEHICLE_CATEGORIES, start=1)
    }

    coco = {
        "info": {
            "description": "Vehicle Vision Intelligence - Grounding DINO",
            "version": "1.0"
        },
        "licenses": [],
        "images": [],
        "annotations": [],
        "categories": [
            {
                "id": category_map[name],
                "name": name,
                "supercategory": "vehicle"
            }
            for name in VEHICLE_CATEGORIES
        ]
    }

    annotation_id = 1
    failed_images = []

    category_detection_counts = {
        name: 0 for name in VEHICLE_CATEGORIES
    }

    # --------------------------------------------------
    # PROCESS EACH IMAGE
    # --------------------------------------------------

    for image_id, image_path in enumerate(image_paths, start=1):

        print(
            f"\nProcessing {image_id}/{len(image_paths)}: "
            f"{image_path.name}"
        )

        try:

            category = get_category(image_path)

            if category is None:
                print("Skipping unknown category.")
                failed_images.append(image_path.name)
                continue

            image = Image.open(image_path).convert("RGB")

            width, height = image.size

            prompt = f"{category}."

            detections = detect_objects(
                image,
                prompt,
                processor,
                model,
                device
            )

            visual = image.copy()
            draw = ImageDraw.Draw(visual)

            boxes = detections["boxes"].cpu().tolist()
            scores = detections["scores"].cpu().tolist()

            detected_count = 0

            coco["images"].append({
                "id": image_id,
                "file_name": image_path.name,
                "width": width,
                "height": height
            })

            for box, score in zip(boxes, scores):

                x1, y1, x2, y2 = box

                # Clamp coordinates to image boundaries.
                x1 = max(0, min(width, x1))
                y1 = max(0, min(height, y1))
                x2 = max(0, min(width, x2))
                y2 = max(0, min(height, y2))

                box_width = x2 - x1
                box_height = y2 - y1

                if box_width <= 0 or box_height <= 0:
                    continue

                # Use filename-derived category consistently.
                label = category

                coco["annotations"].append({

                    "id": annotation_id,

                    "image_id": image_id,

                    "category_id": category_map[label],

                    "bbox": [
                        round(x1, 2),
                        round(y1, 2),
                        round(box_width, 2),
                        round(box_height, 2)
                    ],

                    "area": round(
                        box_width * box_height, 2
                    ),

                    "iscrowd": 0,

                    "segmentation": [],

                    "score": round(float(score), 4)
                })

                draw.rectangle(
                    [x1, y1, x2, y2],
                    outline="red",
                    width=3
                )

                draw.text(
                    (x1, max(0, y1 - 18)),
                    f"{label} {score:.2f}",
                    fill="yellow"
                )

                annotation_id += 1
                detected_count += 1

            visual.save(VIS_DIR / image_path.name)

            category_detection_counts[category] += detected_count

            print("Category:", category)
            print("Detections:", detected_count)

        except Exception as error:

            print("ERROR:", error)

            failed_images.append(image_path.name)

    # --------------------------------------------------
    # SAVE COCO JSON
    # --------------------------------------------------

    OUTPUT_FILE.write_text(
        json.dumps(coco, indent=4),
        encoding="utf-8"
    )

    # Save processing summary.
    summary = {
        "total_images_found": len(image_paths),
        "images_annotated": len(coco["images"]),
        "total_annotations": len(coco["annotations"]),
        "failed_images": failed_images,
        "category_detection_counts": category_detection_counts
    }

    summary_file = OUTPUT_DIR / "annotation_summary.json"

    summary_file.write_text(
        json.dumps(summary, indent=4),
        encoding="utf-8"
    )

    # --------------------------------------------------
    # FINAL REPORT
    # --------------------------------------------------

    print("\n" + "=" * 60)
    print("VEHICLE ANNOTATION COMPLETED")
    print("=" * 60)

    print("Images found:", len(image_paths))
    print("Images annotated:", len(coco["images"]))
    print("Total annotations:", len(coco["annotations"]))

    print("\nCategory-wise detections:")

    for category, count in category_detection_counts.items():
        print(f"{category}: {count}")

    print("\nCategories:", coco["categories"])

    print("Failed images:", len(failed_images))
    print("COCO JSON:", OUTPUT_FILE)
    print("Visualizations:", VIS_DIR)
    print("Summary:", summary_file)

    print("=" * 60)


# --------------------------------------------------
# MAIN
# --------------------------------------------------

if __name__ == "__main__":

    parser = argparse.ArgumentParser(
        description="Vehicle Grounding DINO Annotation Pipeline"
    )

    parser.add_argument(
        "--max-images",
        type=int,
        default=None,
        help="Optional limit on number of images"
    )

    args = parser.parse_args()

    annotate_dataset(
        max_images=args.max_images
    )
