"""Рисует рамки детекции СИЗ на фото. Рамки — результат модели, ничего не правится руками.

Запуск (из корня репозитория):
    .venv\\Scripts\\python scripts\\annotate.py
    .venv\\Scripts\\python scripts\\annotate.py --input images/raw --only us-BG6YySKVXL0.jpg

Что делает:
  * берёт все .jpg/.png/.webp из --input;
  * прогоняет через дообученную RF-DETR (models/ppe-rfdetr/checkpoint_best_total.pth);
  * рисует рамки: зелёная — СИЗ есть, красная — СИЗ нет, серая — «не видно»
    (модель не уверена или не нашла ни «есть», ни «нет» для каски/жилета у человека);
  * сохраняет WebP в public/annotated/ и сырые детекции в public/annotated/detections.json.

Пороги:
  --conf     уверенность, с которой рамка считается зелёной/красной (по умолчанию 0.5);
  --unsure   нижняя граница «не уверена» (0.3): между unsure и conf рамка серая.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

from PIL import Image, ImageDraw, ImageFont, ImageOps

ROOT = Path(__file__).resolve().parents[1]

GREEN = (34, 160, 84)
RED = (214, 30, 80)       # малиновый: отличается от фирменного #E4381C
GRAY = (128, 134, 142)
PERSON = (255, 255, 255)

# класс модели -> (СИЗ, есть ли он, подпись)
PPE = {
    "helmet": ("helmet", True, "Каска"),
    "no_helmet": ("helmet", False, "Нет каски"),
    "vest": ("vest", True, "Жилет"),
    "no_vest": ("vest", False, "Нет жилета"),
    "goggles": ("goggles", True, "Очки"),
    "no_goggle": ("goggles", False, "Нет очков"),
    "gloves": ("gloves", True, "Перчатки"),
    "no_gloves": ("gloves", False, "Нет перчаток"),
    "boots": ("boots", True, "Спецобувь"),
    "no_boots": ("boots", False, "Нет спецобуви"),
}
NOUN = {"helmet": "Каска", "vest": "Жилет", "goggles": "Очки", "gloves": "Перчатки", "boots": "Спецобувь"}
KEY_ITEMS = {"helmet": "Каска", "vest": "Жилет"}  # для них рисуем «не видно»
SKIP_DRAW = {"boots", "gloves"}  # мелкие СИЗ с обзорной камеры ненадёжны — не рисуем по умолчанию


def load_font(size: int) -> ImageFont.FreeTypeFont:
    for name in ("C:/Windows/Fonts/bahnschrift.ttf", "C:/Windows/Fonts/arialbd.ttf",
                 "/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf"):
        if Path(name).exists():
            return ImageFont.truetype(name, size)
    return ImageFont.load_default(size)


def overlap(inner, outer) -> float:
    """Доля площади inner, лежащая внутри outer."""
    x1, y1 = max(inner[0], outer[0]), max(inner[1], outer[1])
    x2, y2 = min(inner[2], outer[2]), min(inner[3], outer[3])
    inter = max(0, x2 - x1) * max(0, y2 - y1)
    area = max(1e-6, (inner[2] - inner[0]) * (inner[3] - inner[1]))
    return inter / area


def draw_box(d: ImageDraw.ImageDraw, box, color, text, font, width, dashed=False, text_color=(255, 255, 255)):
    x1, y1, x2, y2 = box
    if dashed:
        step = width * 4
        for x in range(int(x1), int(x2), step * 2):
            d.line([(x, y1), (min(x + step, x2), y1)], fill=color, width=width)
            d.line([(x, y2), (min(x + step, x2), y2)], fill=color, width=width)
        for y in range(int(y1), int(y2), step * 2):
            d.line([(x1, y), (x1, min(y + step, y2))], fill=color, width=width)
            d.line([(x2, y), (x2, min(y + step, y2))], fill=color, width=width)
    else:
        d.rectangle(box, outline=color, width=width)
    if text:
        pad = max(3, width)
        tb = d.textbbox((0, 0), text, font=font)
        tw, th = tb[2] - tb[0], tb[3] - tb[1]
        ty = y1 - th - 2 * pad if y1 - th - 2 * pad > 0 else y1
        tx = min(x1, d.im.size[0] - tw - 2 * pad)  # не вылезать за правый край
        d.rectangle([tx, ty, tx + tw + 2 * pad, ty + th + 2 * pad], fill=color)
        d.text((tx + pad, ty + pad - tb[1]), text, fill=text_color, font=font)


def annotate(model, path: Path, out_dir: Path, conf: float, unsure: float, max_side: int) -> dict:
    img = ImageOps.exif_transpose(Image.open(path)).convert("RGB")
    det = model.predict(img, threshold=unsure)
    names = det.data.get("class_name") if hasattr(det, "data") else None
    if names is None:
        names = [model.class_names[int(c)] for c in det.class_id]

    items = [{"cls": str(n), "conf": float(c), "box": [float(v) for v in b]}
             for n, c, b in zip(names, det.confidence, det.xyxy)]

    persons = [i for i in items if i["cls"].lower() == "person" and i["conf"] >= conf]
    ppe = [i for i in items if i["cls"] in PPE]

    scale = min(1.0, max_side / max(img.size))
    if scale < 1:
        img = img.resize((round(img.width * scale), round(img.height * scale)), Image.LANCZOS)
    s = lambda b: [v * scale for v in b]  # noqa: E731

    w = max(2, round(max(img.size) / 400))
    font = load_font(max(14, round(max(img.size) / 60)))
    d = ImageDraw.Draw(img)

    for p in persons:
        draw_box(d, s(p["box"]), PERSON, f"Человек {p['conf']:.2f}", font, max(1, w - 1), text_color=(21, 21, 21))

    drawn = []
    for i in ppe:
        item, present, label = PPE[i["cls"]]
        if item in SKIP_DRAW:
            continue
        if i["conf"] >= conf:
            color = GREEN if present else RED
            text = f"{label} {i['conf']:.2f}"
        else:
            # неуверенная детекция показывается, только если она на человеке
            if not any(overlap(i["box"], p["box"]) > 0.5 for p in persons):
                continue
            color = GRAY
            text = f"{NOUN[item]}: не видно {i['conf']:.2f}"
        draw_box(d, s(i["box"]), color, text, font, w, dashed=color == GRAY)
        drawn.append({**i, "item": item, "present": present, "state": "unsure" if color == GRAY else ("ok" if present else "missing")})

    # «не видно»: человек есть, а уверенного ответа про каску/жилет нет
    for p in persons:
        for item, label in KEY_ITEMS.items():
            sure = [i for i in ppe if PPE[i["cls"]][0] == item and i["conf"] >= conf and overlap(i["box"], p["box"]) > 0.5]
            if sure:
                continue
            x1, y1, x2, y2 = p["box"]
            h = y2 - y1
            zone = [x1, y1, x2, y1 + 0.22 * h] if item == "helmet" else [x1, y1 + 0.25 * h, x2, y1 + 0.65 * h]
            draw_box(d, s(zone), GRAY, f"{label}: не видно", font, max(1, w - 1), dashed=True)
            drawn.append({"cls": None, "item": item, "state": "unsure", "box": zone, "person_box": p["box"]})

    out = out_dir / (path.stem + ".webp")
    img.save(out, "WEBP", quality=82, method=6)
    small = img.copy()
    small.thumbnail((960, 960), Image.LANCZOS)  # для телефонов (srcset)
    small.save(out_dir / (path.stem + "-960.webp"), "WEBP", quality=80, method=6)
    return {"file": path.name, "output": out.name, "size": img.size, "raw": items, "drawn": drawn}


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--input", default=str(ROOT / "images" / "raw"))
    ap.add_argument("--out", default=str(ROOT / "public" / "annotated"))
    ap.add_argument("--weights", default=str(ROOT / "models" / "ppe-rfdetr" / "checkpoint_best_total.pth"))
    ap.add_argument("--conf", type=float, default=0.5)
    ap.add_argument("--unsure", type=float, default=0.3)
    ap.add_argument("--max-side", type=int, default=1920)
    ap.add_argument("--only", nargs="*", help="обработать только эти файлы")
    a = ap.parse_args()

    from rfdetr import RFDETR

    model = RFDETR.from_checkpoint(a.weights)
    out_dir = Path(a.out)
    out_dir.mkdir(parents=True, exist_ok=True)

    files = sorted(p for p in Path(a.input).iterdir() if p.suffix.lower() in {".jpg", ".jpeg", ".png", ".webp"})
    if a.only:
        files = [p for p in files if p.name in a.only]

    log_path = out_dir / "detections.json"
    log = json.loads(log_path.read_text(encoding="utf-8")) if log_path.exists() else {}
    for p in files:
        r = annotate(model, p, out_dir, a.conf, a.unsure, a.max_side)
        log[p.name] = r
        states = [x["state"] for x in r["drawn"]]
        print(f"{p.name}: ok={states.count('ok')} missing={states.count('missing')} unsure={states.count('unsure')}")
    log_path.write_text(json.dumps(log, ensure_ascii=False, indent=1), encoding="utf-8")
    print(f"Готово: {out_dir}")


if __name__ == "__main__":
    main()
