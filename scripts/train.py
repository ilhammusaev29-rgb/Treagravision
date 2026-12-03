"""Дообучение RF-DETR (Apache-2.0) на датасете Ultralytics Construction-PPE (CC BY 4.0).

Запуск (из корня репозитория):
    .venv\\Scripts\\python scripts\\train.py

Датасет: data/cppe/construction-ppe (скачать: см. README, раздел «Модель»).
Результат: models/ppe-rfdetr/checkpoint_best_total.pth
"""
import argparse
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--dataset", default=str(ROOT / "data" / "cppe" / "construction-ppe"))
    p.add_argument("--out", default=str(ROOT / "models" / "ppe-rfdetr"))
    p.add_argument("--size", choices=["small", "medium"], default="medium")
    p.add_argument("--epochs", type=int, default=40)
    p.add_argument("--batch", type=int, default=4)
    p.add_argument("--accum", type=int, default=4)
    p.add_argument("--workers", type=int, default=2)
    a = p.parse_args()

    from rfdetr import RFDETRMedium, RFDETRSmall

    model = (RFDETRMedium if a.size == "medium" else RFDETRSmall)()
    model.train(
        dataset_dir=a.dataset,
        dataset_file="yolo",
        output_dir=a.out,
        epochs=a.epochs,
        batch_size=a.batch,
        grad_accum_steps=a.accum,
        num_workers=a.workers,
        lr=1e-4,
        early_stopping=True,
    )


if __name__ == "__main__":
    main()
