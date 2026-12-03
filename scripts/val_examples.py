"""Примеры работы модели на проверочной выборке (val): «до» — исходное фото, «после» — рамки модели.

Val-фото модель при обучении НЕ видела, поэтому это честная проверка.
Под каждой парой — сверка с ручной разметкой датасета (IoU >= 0.5).

Запуск (из корня репозитория):
    .venv\\Scripts\\python scripts\\val_examples.py --n 10
Результат: notes/val-examples/*.jpg и notes/val-examples/index.html
"""
from __future__ import annotations

import argparse
import html
import random
import sys
from pathlib import Path

from PIL import Image, ImageDraw, ImageOps

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
from annotate import GRAY, GREEN, PERSON, PPE, RED, draw_box, load_font  # noqa: E402

DS = ROOT / "data" / "cppe" / "construction-ppe"
NAMES = ["helmet", "gloves", "vest", "boots", "goggles", "Person", "no_helmet",
         "no_goggle", "no_gloves", "no_boots", "forklift", "no_vest"]
RU = {"Person": "Человек", "forklift": "Погрузчик", **{k: v[2] for k, v in PPE.items()}}


def read_gt(img: Image.Image, label: Path):
    w, h = img.size
    out = []
    for line in label.read_text().split("\n"):
        p = line.split()
        if len(p) != 5:
            continue
        c, x, y, bw, bh = int(p[0]), *map(float, p[1:])
        out.append((NAMES[c], [(x - bw / 2) * w, (y - bh / 2) * h, (x + bw / 2) * w, (y + bh / 2) * h]))
    return out


def iou(a, b):
    x1, y1, x2, y2 = max(a[0], b[0]), max(a[1], b[1]), min(a[2], b[2]), min(a[3], b[3])
    i = max(0, x2 - x1) * max(0, y2 - y1)
    u = (a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1]) - i
    return i / u if u > 0 else 0


def match(gt, pred):
    """Жадное сопоставление по классу: (найдено, пропущено, лишнее)."""
    used, tp = set(), 0
    for cls, box, _ in sorted(pred, key=lambda p: -p[2]):
        best, bi = 0.5, None
        for j, (gc, gb) in enumerate(gt):
            if j not in used and gc == cls and iou(box, gb) >= best:
                best, bi = iou(box, gb), j
        if bi is not None:
            used.add(bi)
            tp += 1
    return tp, len(gt) - tp, len(pred) - tp


def color_for(cls):
    if cls == "Person":
        return PERSON, (21, 21, 21)
    if cls in PPE:
        return (GREEN if PPE[cls][1] else RED), (255, 255, 255)
    return GRAY, (255, 255, 255)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--n", type=int, default=10)
    ap.add_argument("--seed", type=int, default=7)
    ap.add_argument("--conf", type=float, default=0.5)
    ap.add_argument("--weights", default=str(ROOT / "models" / "ppe-rfdetr" / "checkpoint_best_total.pth"))
    a = ap.parse_args()

    out_dir = ROOT / "notes" / "val-examples"
    out_dir.mkdir(parents=True, exist_ok=True)

    # берём фото, где есть и «есть СИЗ», и «нет СИЗ» — так видно оба цвета
    cands = []
    for img_path in sorted((DS / "images" / "val").glob("*.jpg")):
        lab = DS / "labels" / "val" / (img_path.stem + ".txt")
        if not lab.exists():
            continue
        cls = {NAMES[int(l.split()[0])] for l in lab.read_text().split("\n") if l.strip()}
        n_people = sum(1 for l in lab.read_text().split("\n") if l.startswith("5 "))
        if cls & {"no_helmet", "no_vest", "no_goggle"} and cls & {"helmet", "vest"} and 1 <= n_people <= 6:
            cands.append(img_path)
    random.Random(a.seed).shuffle(cands)
    picked = cands[: a.n]
    print(f"кандидатов: {len(cands)}, взято: {len(picked)}")

    from rfdetr import RFDETR
    model = RFDETR.from_checkpoint(a.weights)

    rows, tot = [], [0, 0, 0]
    for k, path in enumerate(picked, 1):
        img = ImageOps.exif_transpose(Image.open(path)).convert("RGB")
        gt = read_gt(img, DS / "labels" / "val" / (path.stem + ".txt"))
        det = model.predict(img, threshold=a.conf)
        names = det.data.get("class_name") if hasattr(det, "data") else None
        if names is None:
            names = [model.class_names[int(c)] for c in det.class_id]
        pred = [(str(n), [float(v) for v in b], float(c)) for n, c, b in zip(names, det.confidence, det.xyxy)]
        tp, fn, fp = match(gt, pred)
        tot = [tot[0] + tp, tot[1] + fn, tot[2] + fp]

        scale = min(1.0, 1100 / max(img.size))
        base = img.resize((round(img.width * scale), round(img.height * scale)), Image.LANCZOS)
        after = base.copy()
        d = ImageDraw.Draw(after)
        w = max(2, round(max(base.size) / 400))
        font = load_font(max(14, round(max(base.size) / 55)))
        for cls, box, c in sorted(pred, key=lambda p: p[0] != "Person"):
            col, tcol = color_for(cls)
            draw_box(d, [v * scale for v in box], col, f"{RU.get(cls, cls)} {c:.2f}", font, w, text_color=tcol)

        gap = 16
        hdr = 44
        pair = Image.new("RGB", (base.width * 2 + gap, base.height + hdr), (21, 21, 21))
        pair.paste(base, (0, hdr))
        pair.paste(after, (base.width + gap, hdr))
        hd = ImageDraw.Draw(pair)
        hf = load_font(26)
        hd.text((10, 8), "ДО: исходное фото", fill=(255, 255, 255), font=hf)
        hd.text((base.width + gap + 10, 8), "ПОСЛЕ: что нашла модель", fill=(255, 255, 255), font=hf)
        name = f"{k:02d}.jpg"
        pair.save(out_dir / name, quality=88)

        found = sorted({RU.get(c, c) for c, _, _ in pred})
        gt_cls = sorted({RU.get(c, c) for c, _ in gt})
        rows.append((name, path.name, tp, fn, fp, len(gt), found, gt_cls))
        print(f"{name} {path.name}: найдено {tp}/{len(gt)}, пропущено {fn}, лишних {fp}")

    rec = tot[0] / max(1, tot[0] + tot[1])
    prec = tot[0] / max(1, tot[0] + tot[2])
    print(f"ИТОГО: найдено {tot[0]}, пропущено {tot[1]}, лишних {tot[2]} | полнота {rec:.0%}, точность {prec:.0%}")

    cards = "\n".join(
        f"<figure><img src='{n}' loading='lazy'><figcaption><b>Пример {i}</b> · {html.escape(src)}<br>"
        f"По ручной разметке объектов: {g}. Модель нашла верно: <b>{tp}</b>, пропустила: <b>{fn}</b>, лишних рамок: <b>{fp}</b>.<br>"
        f"<span>В разметке: {html.escape(', '.join(gc))}</span><br><span>Модель нашла: {html.escape(', '.join(fd))}</span>"
        f"</figcaption></figure>"
        for i, (n, src, tp, fn, fp, g, fd, gc) in enumerate(rows, 1))
    (out_dir / "index.html").write_text(f"""<!DOCTYPE html><html lang="ru"><meta charset="utf-8">
<title>Treagra Vision: примеры модели на проверочной выборке</title>
<style>body{{background:#151515;color:#eee;font:16px/1.5 'Nunito Sans',Segoe UI,sans-serif;max-width:1400px;margin:0 auto;padding:24px}}
h1{{font-family:Oswald,Bahnschrift,sans-serif;font-weight:500}}figure{{margin:0 0 40px}}img{{width:100%;border-radius:4px}}
figcaption{{color:#bbb;margin-top:8px}}figcaption span{{color:#999;font-size:14px}}.leg i{{display:inline-block;width:14px;height:14px;margin:0 6px -2px 14px}}</style>
<h1>Модель RF-DETR на фото, которых она не видела при обучении</h1>
<p>{len(rows)} случайных фото из проверочной части датасета Construction-PPE (CC BY 4.0). Порог уверенности {a.conf}.
Итого по этим фото: модель верно нашла {tot[0]} объектов, пропустила {tot[1]}, лишних рамок {tot[2]}
(полнота {rec:.0%}, точность {prec:.0%}). На всей проверочной выборке mAP50 = 0.85.</p>
<p class="leg"><i style="background:#22a054"></i>СИЗ есть <i style="background:#d61e50"></i>СИЗ нет <i style="background:#fff"></i>человек <i style="background:#80868e"></i>прочее (погрузчик)</p>
{cards}</html>""", encoding="utf-8")
    print(out_dir / "index.html")


if __name__ == "__main__":
    main()
