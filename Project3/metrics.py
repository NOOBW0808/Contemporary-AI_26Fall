"""保存文本/CSV 混淆矩阵、每类准确率及总体准确率。"""

import csv
from pathlib import Path

import numpy as np

from engine import EpochResult
from utils import save_json


def write_test_results(result: EpochResult, class_names: list[str], output_dir: Path) -> dict:
    matrix = result.confusion_matrix
    if matrix is None or int(matrix.sum()) != result.sample_count:
        raise ValueError("缺少混淆矩阵，或矩阵样本数与测试样本数不符")
    if int(np.trace(matrix)) != round(result.accuracy * result.sample_count):
        raise ValueError("混淆矩阵对角线与总体准确率不一致")
    per_class = []
    for index, name in enumerate(class_names):
        total, correct = int(matrix[index].sum()), int(matrix[index, index])
        per_class.append({
            "class_id": index, "class_name": name, "total": total,
            "correct": correct, "accuracy": correct / total if total else None,
        })
    metrics = {
        "sample_count": result.sample_count, "correct": int(np.trace(matrix)),
        "loss": result.loss, "accuracy": result.accuracy, "per_class": per_class,
        "confusion_matrix_axes": "rows=true labels, columns=predicted labels",
    }
    save_json(output_dir / "test_metrics.json", metrics)
    with (output_dir / "confusion_matrix.csv").open("w", newline="", encoding="utf-8-sig") as file:
        writer = csv.writer(file)
        writer.writerow(["actual/predicted", *class_names])
        writer.writerows([[name, *row.tolist()] for name, row in zip(class_names, matrix)])
    with (output_dir / "per_class_accuracy.csv").open("w", newline="", encoding="utf-8-sig") as file:
        writer = csv.DictWriter(file, fieldnames=list(per_class[0]))
        writer.writeheader()
        writer.writerows(per_class)

    lines = [
        f"Test samples: {result.sample_count}", f"Test loss: {result.loss:.6f}",
        f"Overall accuracy: {result.accuracy:.2%} ({metrics['correct']}/{result.sample_count})",
        "", "Per-class accuracy = correct predictions / true-class samples:",
    ]
    for item in per_class:
        accuracy = "N/A" if item["accuracy"] is None else f"{item['accuracy']:.2%}"
        lines.append(f"{item['class_id']:2d} {item['class_name']:12s} {accuracy:>8s} ({item['correct']}/{item['total']})")
    lines.extend(["", "Confusion matrix: rows=true labels, columns=predicted labels", "id " + " ".join(f"{i:5d}" for i in range(10))])
    lines.extend(f"{i:2d} " + " ".join(f"{int(value):5d}" for value in row) for i, row in enumerate(matrix))
    report = "\n".join(lines) + "\n"
    (output_dir / "test_report.txt").write_text(report, encoding="utf-8")
    print(report, flush=True)
    return metrics
