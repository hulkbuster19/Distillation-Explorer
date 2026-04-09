# -*- coding: utf-8 -*-
"""
Created on Thu Apr  9 00:32:36 2026

@author: Phillip
"""

import json
import shutil
from pathlib import Path
from typing import List, Dict, Tuple

import torch
from PIL import Image
from torchvision import datasets, transforms

from research.core.config import cfg, CHECKPOINT_DIR, PROJECT_ROOT
from research.core.models import TeacherDenseNet, StudentCNN
from research.core.runners import load_model_checkpoint


PROCESSED_DIR = PROJECT_ROOT / "data" / "processed"
EXAMPLES_DIR = PROJECT_ROOT / "app" / "static" / "examples"


def ensure_dirs():
    PROCESSED_DIR.mkdir(parents=True, exist_ok=True)
    EXAMPLES_DIR.mkdir(parents=True, exist_ok=True)


def get_eval_dataset():
    transform = transforms.Compose([
        transforms.Resize((cfg.image_size, cfg.image_size)),
        transforms.ToTensor(),
    ])

    test_root = Path(cfg.data_dir) / "test"
    dataset = datasets.ImageFolder(root=test_root, transform=transform)
    return dataset


def predict_dataset_with_confidence(model, dataset, device: str) -> Tuple[List[int], List[float]]:
    """
    Run inference over an ImageFolder dataset and return:
    - integer predictions
    - confidence of the predicted class
    """
    model.eval()
    preds = []
    confidences = []

    with torch.no_grad():
        for path, _ in dataset.samples:
            img = Image.open(path).convert("RGB")
            x = dataset.transform(img).unsqueeze(0).to(device)

            output = model(x)
            logits = output[0] if isinstance(output, tuple) else output
            probs = torch.softmax(logits, dim=1)

            pred = torch.argmax(probs, dim=1).item()
            conf = probs[0, pred].item()

            preds.append(pred)
            confidences.append(conf)

    return preds, confidences


def label_name(idx: int, class_to_idx: Dict[str, int]) -> str:
    idx_to_class = {v: k for k, v in class_to_idx.items()}
    return idx_to_class[idx]


def copy_example_image(src_path: str, example_id: int) -> str:
    src = Path(src_path)
    dst_name = f"example_{example_id}{src.suffix.lower()}"
    dst = EXAMPLES_DIR / dst_name
    shutil.copy2(src, dst)
    return f"/static/examples/{dst_name}"


def classify_case_type(record):
    true_idx = record["true_idx"]
    baseline_correct = record["baseline_pred"] == true_idx
    distilled_correct = record["distilled_pred"] == true_idx

    if (not baseline_correct) and distilled_correct:
        return "baseline_wrong_distilled_right"

    if baseline_correct and (not distilled_correct):
        return "baseline_right_distilled_wrong"

    if (not baseline_correct) and (not distilled_correct):
        return "both_wrong"

    if baseline_correct and distilled_correct:
        return "all_correct"

    return "mixed_disagreement"


def build_candidate_records(
    dataset,
    teacher_preds,
    teacher_confidences,
    baseline_preds,
    baseline_confidences,
    distilled_preds,
    distilled_confidences,
):
    records = []

    for i, (
        (path, true_idx),
        t_pred, t_conf,
        b_pred, b_conf,
        d_pred, d_conf
    ) in enumerate(
        zip(
            dataset.samples,
            teacher_preds, teacher_confidences,
            baseline_preds, baseline_confidences,
            distilled_preds, distilled_confidences
        )
    ):
        record = {
            "index": i,
            "path": path,
            "true_idx": true_idx,
            "teacher_pred": t_pred,
            "teacher_confidence": t_conf,
            "baseline_pred": b_pred,
            "baseline_confidence": b_conf,
            "distilled_pred": d_pred,
            "distilled_confidence": d_conf,
        }
        record["case_type"] = classify_case_type(record)
        records.append(record)

    return records


def select_examples(records, max_examples: int = 12):
    """
    Prioritize:
    1. baseline wrong / distilled right
    2. baseline right / distilled wrong
    3. both wrong
    4. all correct
    """
    selected = []

    priority_order = [
        "baseline_wrong_distilled_right",
        "baseline_right_distilled_wrong",
        "both_wrong",
        "all_correct",
    ]

    def note_for_case(case_type):
        notes = {
            "baseline_wrong_distilled_right": "The distilled student corrected the baseline error on this case.",
            "baseline_right_distilled_wrong": "The baseline student was correct, but the distilled student missed this case.",
            "both_wrong": "Both student models failed on this difficult case.",
            "all_correct": "All models agreed on this easier example.",
            "mixed_disagreement": "This example highlights disagreement between the teacher and student models.",
        }
        return notes.get(case_type, "Representative test example.")

    used_indices = set()

    for case_type in priority_order:
        matches = [r for r in records if r["case_type"] == case_type]
        for r in matches[:3]:
            if len(selected) >= max_examples:
                break
            if r["index"] in used_indices:
                continue

            used_indices.add(r["index"])
            selected.append({
                **r,
                "note": note_for_case(case_type),
            })

    for r in records:
        if len(selected) >= max_examples:
            break
        if r["index"] in used_indices:
            continue

        used_indices.add(r["index"])
        selected.append({
            **r,
            "note": note_for_case(r["case_type"]),
        })

    return selected[:max_examples]


def to_dashboard_examples(selected, class_to_idx):
    output = []

    for example_id, record in enumerate(selected):
        image_url = copy_example_image(record["path"], example_id)

        output.append({
            "id": example_id,
            "image_url": image_url,
            "true_label": label_name(record["true_idx"], class_to_idx),
            "teacher_prediction": label_name(record["teacher_pred"], class_to_idx),
            "teacher_confidence": record["teacher_confidence"],
            "baseline_prediction": label_name(record["baseline_pred"], class_to_idx),
            "baseline_confidence": record["baseline_confidence"],
            "distilled_prediction": label_name(record["distilled_pred"], class_to_idx),
            "distilled_confidence": record["distilled_confidence"],
            "case_type": record["case_type"],
            "note": record["note"],
        })

    return output


def save_json(data, path: Path):
    with open(path, "w", encoding="utf-8") as f:
        json.dump(data, f, indent=2)


def main():
    ensure_dirs()
    device = cfg.device

    dataset = get_eval_dataset()
    print(f"Loaded test dataset with {len(dataset)} images.")
    print("Class mapping:", dataset.class_to_idx)

    teacher = TeacherDenseNet()
    baseline = StudentCNN()
    distilled = StudentCNN()

    teacher_ckpt = CHECKPOINT_DIR / "teacher_densenet121.pth"
    baseline_ckpt = CHECKPOINT_DIR / "student_baseline.pth"
    distilled_ckpt = CHECKPOINT_DIR / "student_distilled.pth"

    if not teacher_ckpt.exists():
        raise FileNotFoundError(f"Missing teacher checkpoint: {teacher_ckpt}")
    if not baseline_ckpt.exists():
        raise FileNotFoundError(f"Missing baseline checkpoint: {baseline_ckpt}")
    if not distilled_ckpt.exists():
        raise FileNotFoundError(f"Missing distilled checkpoint: {distilled_ckpt}")

    teacher = load_model_checkpoint(teacher, str(teacher_ckpt), device)
    baseline = load_model_checkpoint(baseline, str(baseline_ckpt), device)
    distilled = load_model_checkpoint(distilled, str(distilled_ckpt), device)

    print("Running teacher predictions...")
    teacher_preds, teacher_confidences = predict_dataset_with_confidence(teacher, dataset, device)

    print("Running baseline student predictions...")
    baseline_preds, baseline_confidences = predict_dataset_with_confidence(baseline, dataset, device)

    print("Running distilled student predictions...")
    distilled_preds, distilled_confidences = predict_dataset_with_confidence(distilled, dataset, device)

    records = build_candidate_records(
        dataset,
        teacher_preds,
        teacher_confidences,
        baseline_preds,
        baseline_confidences,
        distilled_preds,
        distilled_confidences,
    )

    selected = select_examples(records, max_examples=12)
    dashboard_examples = to_dashboard_examples(selected, dataset.class_to_idx)

    output_path = PROCESSED_DIR / "sample_predictions.json"
    save_json(dashboard_examples, output_path)

    print(f"Saved sample predictions to: {output_path}")
    print(f"Copied example images to: {EXAMPLES_DIR}")
    print("Done.")


if __name__ == "__main__":
    main()