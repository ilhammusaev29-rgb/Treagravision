# Treagra Vision — сайт-презентация

Одностраничный статический сайт о проекте видеоконтроля СИЗ Treagra Vision (Treagra Safety).
Стек: [Astro](https://astro.build) 7, без бэкенда. Сборка — обычные HTML, CSS и WebP в папке `dist/`.

## Запуск локально

Нужен Node.js 22 или новее.

```bash
npm install
npm run dev        # http://localhost:4321, правки видны сразу
npm run build      # готовый сайт в dist/
npm run preview    # посмотреть собранную версию
```

`dist/` можно открыть на любом хостинге или скопировать на флешку для показа без интернета: шрифты и картинки лежат внутри сборки.

## Где что лежит

| Что | Где |
|---|---|
| Все тексты сайта (русский) | `src/content/ru.json` |
| Какое фото в каком блоке | `photos.config.json` |
| Исходные фото | `images/raw/` |
| Авторы и лицензии фото | `images/credits.json` |
| Фото с рамками (генерируются) | `public/annotated/` |
| Разделы сайта | `src/components/*.astro` |
| Цвета, шрифты, отступы | `src/styles/global.css` |
| Источники цен (только для себя, на сайте не показываются) | `notes/prices.md` |

Казахская версия: скопировать `ru.json` в `kk.json`, перевести и подключить в `src/lib/data.ts`.

Заглушки вида `[нужно уточнить: …]` выводятся жёлтыми плашками. Найти их все: поиск `"todo"` в `src/content/ru.json`.

## Как заменить фото

1. Положите фото в `images/raw/` (jpg, png или webp).
2. Добавьте запись об авторе и лицензии в `images/credits.json`. Для своих фото со склада Treagra напишите, например, `"author": "Treagra Safety", "license": "собственное фото"`.
3. Перегенерируйте рамки (см. ниже).
4. Укажите имя файла без расширения в `photos.config.json`, а подпись — в `photoCaptions` в `src/content/ru.json`.
5. `npm run build`.

Если модель ошиблась на фото, не правьте рамки руками: возьмите другое фото.

## Модель и перегенерация рамок

- Модель: **RF-DETR Medium** (Roboflow, Apache License 2.0), дообучена на **Ultralytics Construction-PPE Dataset** (Ultralytics team, November 2026, CC BY 4.0). Обе лицензии разрешают коммерческое использование, CC BY требует указывать авторство: это сделано в блоке «Источники».
- Качество на проверочной части датасета: mAP50 = 0.85, mAP50-95 = 0.61.
- Цвета: зелёная рамка — СИЗ есть (уверенность от 0.50), красная — СИЗ нет (класс `no_*`, от 0.50), серая пунктирная — «не видно» (уверенность 0.30–0.50 или модель не нашла ни «есть», ни «нет» для каски или жилета у человека). Перчатки и обувь не рисуются: с обзорного ракурса это ненадёжно.

### Окружение (Windows, RTX 4060)

```powershell
py -m venv --system-site-packages .venv      # использует системный torch с CUDA
.venv\Scripts\python -m pip install -r scripts\requirements.txt --no-deps
```

`--no-deps` нужен, чтобы pip не заменил torch с CUDA на сборку без неё. Если torch с CUDA в системе нет, сначала поставьте его по инструкции https://pytorch.org.

### Обучение (один раз, около 30 минут на RTX 4060 Ti)

```powershell
# датасет, ~650 МБ
curl -L -o data\construction-ppe.zip https://github.com/ultralytics/assets/releases/download/v0.0.0/construction-ppe.zip
tar -xf data\construction-ppe.zip -C data\cppe   # создайте папку data\cppe заранее
.venv\Scripts\python scripts\train.py
```

Веса появятся в `models/ppe-rfdetr/checkpoint_best_total.pth`. Папки `data/` и `models/` в git не попадают: они большие.

### Рамки

```powershell
.venv\Scripts\python scripts\annotate.py                         # все фото из images\raw
.venv\Scripts\python scripts\annotate.py --only my-photo.jpg     # одно фото
.venv\Scripts\python scripts\annotate.py --conf 0.6              # строже порог
```

Скрипт пишет `public/annotated/<имя>.webp` (до 1920 px), `<имя>-960.webp` для телефонов и `detections.json` с сырыми ответами модели.

### Веса модели

Готовые веса (`checkpoint_best_total.pth`, 134 МБ) в git не входят: GitHub не принимает файлы больше 100 МБ. Их скачивают из релиза [model-v1](https://github.com/ilhammusaev29-rgb/Treagravision/releases/tag/model-v1) (прямая ссылка: https://github.com/ilhammusaev29-rgb/Treagravision/releases/download/model-v1/checkpoint_best_total.pth). Положите файл в `models/ppe-rfdetr/`, тогда обучать заново не нужно.

### Проверка модели на размеченных фото

```powershell
.venv\Scripts\python scripts\val_examples.py
```

Скрипт берёт 10 фото из проверочной части датасета и сверяет ответы модели с разметкой (IoU 0.5, порог 0.5). Результат: `notes/val-examples/01–10.jpg` и `index.html` с картинками «до/после». Подробности в `ПРОВЕРКА.md`.

## Живой тест СИЗ-шлюза (веб-камера или IP-камера)

```powershell
.venv\Scripts\python scripts\live.py                       # веб-камера 0
.venv\Scripts\python scripts\live.py --cam 1               # другая камера
.venv\Scripts\python scripts\live.py --cam rtsp://user:pass@192.168.1.10/stream
```

Картинка открывается в браузере: http://127.0.0.1:8765. Окна OpenCV не используются, потому что в окружении стоит `opencv-python-headless`. Сервер слушает только этот компьютер.

Как работает:
- у каждого человека свой номер (простой трекер по перекрытию рамок), СИЗ привязываются к человеку по рамке;
- у каждого СИЗ три состояния: «есть», «нет», «не видно». «Не видно» нарушением не считается;
- нарушение засчитывается, если «нет» держится `--hold` секунд подряд (по умолчанию 2 с);
- «Проход открыт», если все обязательные СИЗ уверенно видны `--ok-hold` секунд (по умолчанию 1 с).

| Параметр | По умолчанию | Что делает |
|---|---|---|
| `--cam` | `0` | номер веб-камеры или адрес RTSP |
| `--require` | `helmet vest` | обязательные СИЗ (можно добавить `goggles`, `gloves`, `boots`) |
| `--conf` | `0.5` | порог уверенности для «есть» / «нет» |
| `--unsure` | `0.3` | ниже этого порога рамка не учитывается, между `--unsure` и `--conf` — «не видно» |
| `--hold` | `2.0` | секунд «нет» подряд до нарушения |
| `--ok-hold` | `1.0` | секунд «всё есть» подряд до открытия прохода |
| `--port` | `8765` | порт страницы |
| `--no-browser` | — | не открывать браузер автоматически |

Кнопки на странице: снимок, смена камеры, показ перчаток и обуви, остановка.

Подтверждённые нарушения пишутся в `notes/live/events.csv` (время; номер человека; событие; файл снимка) и снимки рядом. В этой папке лица людей, поэтому она в `.gitignore` и в репозиторий не попадает.

Скорость: около 30 кадров/с на RTX 4060 Ti.

## Публикация на GitHub Pages

1. Создайте репозиторий и запушьте проект.
2. В репозитории: Settings → Pages → Source: **GitHub Actions**.
3. Workflow `.github/workflows/deploy.yml` запускается вручную: Actions → Deploy to GitHub Pages → Run workflow. Для приватного репозитория Pages работает только на платном тарифе GitHub, иначе сделайте репозиторий публичным или используйте Vercel / Netlify / Cloudflare Pages (команда сборки `npm run build`, папка `dist`).
   Адрес будет `https://<пользователь>.github.io/<репозиторий>/`. Пути под него workflow настраивает сам через переменные `SITE` и `BASE`.

Перед показом клиентам перепроверьте цены в `notes/prices.md`: они собраны 2 декабря 2026 и помечены на сайте как ориентировочные.
