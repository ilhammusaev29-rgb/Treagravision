"""Живое демо СИЗ-шлюза с веб-камеры или IP-камеры (RTSP).

Запуск (из корня репозитория):
    .venv\\Scripts\\python scripts\\live.py                 # камера 0
    .venv\\Scripts\\python scripts\\live.py --cam 1
    .venv\\Scripts\\python scripts\\live.py --cam rtsp://user:pass@192.168.1.10/stream
    .venv\\Scripts\\python scripts\\live.py --require helmet vest goggles --hold 2

Логика (как в продукте):
  * у каждого человека свой номер (простой трекер по перекрытию рамок), СИЗ привязываются к человеку по рамке;
  * у каждого СИЗ три состояния: «есть», «нет», «не видно»; «не видно» — не нарушение;
  * нарушение засчитывается, только если «нет» держится --hold секунд подряд;
  * проход открыт, если все обязательные СИЗ («--require») уверенно видны --ok-hold секунд.
  * подтверждённые нарушения пишутся в notes/live/events.csv + снимок.

Картинка и кнопки — в браузере: http://127.0.0.1:8765 (открывается сама; доступна только с этого компьютера).
"""
from __future__ import annotations

import argparse
import csv
import sys
import threading
import time
from datetime import datetime
from pathlib import Path

import cv2
import numpy as np
from PIL import Image, ImageDraw

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
from annotate import GRAY, GREEN, NOUN, PPE, RED, load_font, overlap  # noqa: E402

GEN = {"helmet": "каски", "vest": "жилета", "goggles": "очков", "gloves": "перчаток", "boots": "спецобуви"}


class Camera:
    """Читает кадры в отдельном потоке, отдаёт самый свежий (без задержки очереди)."""

    def __init__(self, src):
        self.src = src
        if isinstance(src, int):
            self.cap = cv2.VideoCapture(src, cv2.CAP_DSHOW)
            self.cap.set(cv2.CAP_PROP_FRAME_WIDTH, 1280)
            self.cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 720)
        else:
            self.cap = cv2.VideoCapture(src)
        self.frame, self.alive = None, True
        threading.Thread(target=self._run, daemon=True).start()

    def _run(self):
        while self.alive:
            ok, f = self.cap.read()
            if ok:
                self.frame = f
            else:
                time.sleep(0.01)

    def read(self):
        return None if self.frame is None else self.frame.copy()

    def close(self):
        self.alive = False
        time.sleep(0.05)
        self.cap.release()


def iou(a, b):
    x1, y1, x2, y2 = max(a[0], b[0]), max(a[1], b[1]), min(a[2], b[2]), min(a[3], b[3])
    i = max(0, x2 - x1) * max(0, y2 - y1)
    u = (a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1]) - i
    return i / u if u > 0 else 0


class IouTracker:
    """Простой трекер: человек сохраняет номер, если его рамка перекрывается с прошлой (IoU >= 0.3).
    Потерянный трек живёт --lost секунд (человек на миг пропал из детекций — номер не сбрасывается)."""

    def __init__(self, lost=1.5):
        self.tracks, self.next_id, self.lost = {}, 1, lost  # id -> (box, last_seen)

    def update(self, boxes, now):
        ids, used = [], set()
        for b in boxes:
            best, bid = 0.3, None
            for tid, (pb, _) in self.tracks.items():
                if tid not in used and iou(b, pb) >= best:
                    best, bid = iou(b, pb), tid
            if bid is None:
                bid, self.next_id = self.next_id, self.next_id + 1
            used.add(bid)
            self.tracks[bid] = (b, now)
            ids.append(bid)
        self.tracks = {k: v for k, v in self.tracks.items() if now - v[1] <= self.lost}
        return ids

    def reset(self):
        self.tracks.clear()


PAGE = """<!DOCTYPE html><html lang="ru"><meta charset="utf-8"><title>Treagra Vision — живой тест</title>
<style>body{margin:0;background:#151515;color:#eee;font:16px Segoe UI,sans-serif;display:flex;flex-direction:column;height:100vh}
img{flex:1;min-height:0;object-fit:contain;width:100%}nav{display:flex;gap:8px;padding:10px;align-items:center}
button{background:#272727;color:#fff;border:1px solid #444;padding:8px 14px;font:inherit;cursor:pointer;border-radius:4px}
button:hover{border-color:#E4381C}#m{color:#AFB4BF;margin-left:8px}</style>
<nav><b style="font-family:Oswald,Bahnschrift">Treagra Vision · живой тест</b>
<button onclick="c('s')">Снимок</button><button onclick="c('c')">Другая камера</button>
<button onclick="c('g')">Перчатки/обувь</button><button onclick="c('q')">Остановить</button><span id="m"></span></nav>
<img id="v" alt="">
<script>
const v=document.getElementById('v'),m=document.getElementById('m');let prev;
async function loop(){
  try{const r=await fetch('/frame?'+Date.now(),{cache:'no-store'});
    if(r.status===200){const u=URL.createObjectURL(await r.blob());v.src=u;if(prev)URL.revokeObjectURL(prev);prev=u;}
    else await new Promise(z=>setTimeout(z,100));
  }catch(e){m.textContent='нет связи с программой — она остановлена?';await new Promise(z=>setTimeout(z,1000));}
  requestAnimationFrame(loop);}
loop();
function c(k){fetch('/cmd?k='+k).then(r=>r.text()).then(t=>document.getElementById('m').textContent=t)}</script></html>"""


class Web:
    """Отдаёт страницу и MJPEG-поток на 127.0.0.1 (только этот компьютер)."""

    def __init__(self, port):
        from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
        self.jpeg, self.cmds = None, []
        web = self

        class H(BaseHTTPRequestHandler):
            def log_message(self, *a):
                pass

            def do_GET(self):
                if self.path.startswith("/stream"):
                    self.send_response(200)
                    self.send_header("Content-Type", "multipart/x-mixed-replace; boundary=f")
                    self.end_headers()
                    last = None
                    try:
                        while True:
                            j = web.jpeg
                            if j is not None and j is not last:
                                last = j
                                head = b"--f\r\nContent-Type: image/jpeg\r\nContent-Length: %d\r\n\r\n" % len(j)
                                self.wfile.write(head + j + b"\r\n")
                            time.sleep(0.02)
                    except (BrokenPipeError, ConnectionResetError, ConnectionAbortedError):
                        return
                elif self.path.startswith("/frame"):
                    if web.jpeg is None:
                        self.send_response(204)
                        self.end_headers()
                    else:
                        self._send(web.jpeg, "image/jpeg")
                elif self.path.startswith("/cmd?k="):
                    k = self.path[7:8]
                    web.cmds.append(k)
                    msg = {"s": "снимок сохранён в notes/live", "c": "переключаю камеру…",
                           "g": "перчатки/обувь: переключено", "q": "остановлено, вкладку можно закрыть"}.get(k, "?")
                    self._send(msg.encode("utf-8"), "text/plain; charset=utf-8")
                else:
                    self._send(PAGE.encode("utf-8"), "text/html; charset=utf-8")

            def _send(self, body, ctype):
                self.send_response(200)
                self.send_header("Content-Type", ctype)
                self.send_header("Content-Length", str(len(body)))
                self.send_header("Cache-Control", "no-store")
                self.end_headers()
                self.wfile.write(body)

        self.srv = ThreadingHTTPServer(("127.0.0.1", port), H)
        self.srv.daemon_threads = True
        threading.Thread(target=self.srv.serve_forever, daemon=True).start()


class Track:
    def __init__(self):
        self.since = {}      # item -> (state, t начала этого состояния)
        self.reported = set()

    def update(self, item, state, now):
        prev = self.since.get(item)
        if prev is None or prev[0] != state:
            self.since[item] = (state, now)
        return now - self.since[item][1]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--cam", default="0")
    ap.add_argument("--weights", default=str(ROOT / "models" / "ppe-rfdetr" / "checkpoint_best_total.pth"))
    ap.add_argument("--conf", type=float, default=0.5)
    ap.add_argument("--unsure", type=float, default=0.3)
    ap.add_argument("--require", nargs="+", default=["helmet", "vest"])
    ap.add_argument("--hold", type=float, default=2.0, help="сек «нет» подряд до нарушения")
    ap.add_argument("--ok-hold", type=float, default=1.0, help="сек «всё есть» подряд до открытия")
    ap.add_argument("--port", type=int, default=8765)
    ap.add_argument("--no-browser", action="store_true")
    a = ap.parse_args()

    from rfdetr import RFDETR


    print("Загружаю модель…")
    model = RFDETR.from_checkpoint(a.weights)
    try:
        model.optimize_for_inference()
        print("optimize_for_inference: ок")
    except Exception as e:  # noqa: BLE001
        print("optimize_for_inference недоступно:", e)

    out_dir = ROOT / "notes" / "live"
    out_dir.mkdir(parents=True, exist_ok=True)
    log_path = out_dir / "events.csv"
    new_log = not log_path.exists()
    log_f = open(log_path, "a", newline="", encoding="utf-8-sig")
    log = csv.writer(log_f, delimiter=";")
    if new_log:
        log.writerow(["время", "человек", "событие", "снимок"])

    cam_id = int(a.cam) if a.cam.isdigit() else a.cam
    cam = Camera(cam_id)
    tracker = IouTracker()
    tracks: dict[int, Track] = {}
    show_small = False
    font = load_font(20)
    big = load_font(34)
    fps, t_prev = 0.0, time.time()
    web = Web(a.port)
    url = f"http://127.0.0.1:{a.port}"
    print("Открой в браузере:", url, flush=True)
    if not a.no_browser:
        import webbrowser
        webbrowser.open(url)

    while True:
        frame = cam.read()
        if frame is None:
            if "q" in web.cmds:
                break
            time.sleep(0.03)
            continue
        now = time.time()
        img = Image.fromarray(cv2.cvtColor(frame, cv2.COLOR_BGR2RGB))
        det = model.predict(img, threshold=a.unsure)
        names = det.data.get("class_name") if hasattr(det, "data") else None
        if names is None:
            names = [model.class_names[int(c)] for c in det.class_id]
        names = np.array([str(n) for n in names])

        person_boxes = [[float(v) for v in b] for n, c, b in zip(names, det.confidence, det.xyxy)
                        if n.lower() == "person" and c >= a.conf]
        person_ids = tracker.update(person_boxes, now)
        ppe = [(str(n), float(c), [float(v) for v in b])
               for n, c, b in zip(names, det.confidence, det.xyxy) if str(n) in PPE]

        d = ImageDraw.Draw(img)
        W, H = img.size
        gate_people = []
        for box, tid in zip(person_boxes, person_ids):
            tr = tracks.setdefault(int(tid), Track())
            mine = [p for p in ppe if overlap(p[2], box) > 0.5]
            status = {}
            for item in a.require:
                yes = max((c for n, c, _ in mine if PPE[n][0] == item and PPE[n][1]), default=0)
                no = max((c for n, c, _ in mine if PPE[n][0] == item and not PPE[n][1]), default=0)
                if yes >= a.conf and yes >= no:
                    st = "ok"
                elif no >= a.conf:
                    st = "missing"
                else:
                    st = "unsure"
                status[item] = (st, tr.update(item, st, now))

            missing = [i for i, (s, dt) in status.items() if s == "missing" and dt >= a.hold]
            all_ok = all(s == "ok" and dt >= a.ok_hold for s, dt in status.values())
            if missing:
                verdict, col = "Нет " + ", ".join(GEN[i] for i in missing), RED
                key = ",".join(missing)
                if key not in tr.reported:
                    tr.reported.add(key)
                    snap = out_dir / f"{datetime.now():%Y%m%d-%H%M%S}-id{tid}.jpg"
                    cv2.imwrite(str(snap), frame)
                    log.writerow([f"{datetime.now():%Y-%m-%d %H:%M:%S}", tid, verdict, snap.name])
                    log_f.flush()
            elif all_ok:
                verdict, col = "Комплект полный", GREEN
                tr.reported.clear()
            else:
                pend = [i for i, (s, _) in status.items() if s == "missing"]
                verdict = ("Проверка: нет " + ", ".join(GEN[i] for i in pend) + "?") if pend else "Проверка…"
                col = GRAY
            gate_people.append((verdict, col, missing, all_ok))

            d.rectangle(box, outline=col, width=4)
            lines = [f"#{tid}  {verdict}"] + [
                f"{NOUN[i]}: " + {"ok": "есть", "missing": "нет", "unsure": "не видно"}[s] + f" {dt:.1f}с"
                for i, (s, dt) in status.items()]
            y = box[1] - 26 * len(lines) - 6
            if y < 36:  # человек близко: подписи внутри рамки, под строкой статуса
                y = max(36, box[1] + 6)
            for k, t in enumerate(lines):
                tb = d.textbbox((0, 0), t, font=font)
                c2 = col if k == 0 else (30, 30, 30)
                d.rectangle([box[0], y + 26 * k, box[0] + tb[2] + 12, y + 26 * k + 26], fill=c2)
                d.text((box[0] + 6, y + 26 * k + 2), t, fill=(255, 255, 255), font=font)

        for n, c, b in ppe:
            item, present, label = PPE[n]
            if item in ("gloves", "boots") and not show_small:
                continue
            col = (GREEN if present else RED) if c >= a.conf else GRAY
            d.rectangle(b, outline=col, width=2)
            d.text((b[0] + 3, b[3] - 22), f"{label} {c:.2f}", fill=col, font=font)

        # табло шлюза
        if not gate_people:
            text, col = "Подойдите к камере", (60, 60, 60)
        elif any(g[2] for g in gate_people):
            text, col = [g for g in gate_people if g[2]][0][0] + " — проход закрыт", RED
        elif all(g[3] for g in gate_people):
            text, col = "Комплект полный — проход открыт", GREEN
        else:
            text, col = "Проверка комплекта…", GRAY
        d.rectangle([0, H - 60, W, H], fill=col)
        d.text((20, H - 52), text, fill=(255, 255, 255), font=big)

        dt = now - t_prev
        t_prev = now
        fps = 0.9 * fps + 0.1 * (1 / max(dt, 1e-3))
        req = ", ".join(NOUN[i] for i in a.require)
        d.text((10, 8), f"{fps:4.1f} к/с · камера {cam_id} · обязательно: {req} · нарушение через {a.hold:.0f} с",
               fill=(255, 255, 255), font=font, stroke_width=2, stroke_fill=(0, 0, 0))

        bgr = cv2.cvtColor(np.asarray(img), cv2.COLOR_RGB2BGR)
        web.jpeg = cv2.imencode(".jpg", bgr, [cv2.IMWRITE_JPEG_QUALITY, 80])[1].tobytes()
        if not getattr(main, "shown", False):
            main.shown = True
            print("первый кадр показан", W, H, flush=True)
        k = ord(web.cmds.pop(0)) if web.cmds else -1
        if k == ord("q"):
            break
        if k == ord("s"):
            p = out_dir / f"shot-{datetime.now():%Y%m%d-%H%M%S}.jpg"
            cv2.imwrite(str(p), bgr)
            print("снимок:", p)
        if k == ord("g"):
            show_small = not show_small
        if k == ord("c") and isinstance(cam_id, int):
            cam.close()
            cam_id = 1 - cam_id if cam_id in (0, 1) else 0
            cam = Camera(cam_id)
            tracker.reset()
            tracks.clear()

    cam.close()
    log_f.close()
    web.srv.shutdown()


if __name__ == "__main__":
    main()
