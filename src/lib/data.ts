import ru from '../content/ru.json';
import photos from '../../photos.config.json';
import credits from '../../images/credits.json';
import detections from '../../public/annotated/detections.json';

// Позже: kk.json рядом с ru.json и выбор языка здесь.
export const t = ru;
export const photoConfig = photos;

const base = import.meta.env.BASE_URL.replace(/\/$/, '');
export const asset = (p: string) => `${base}/${p.replace(/^\//, '')}`;

type Det = Record<string, { size: [number, number] }>;

export interface Photo {
  id: string;
  src: string;
  srcSmall: string;
  width: number;
  height: number;
  caption: string;
  author: string;
  authorUrl: string;
  source: string;
  license: string;
  licenseUrl: string;
}

export function photo(id: string): Photo {
  const d = (detections as unknown as Det)[`${id}.jpg`];
  const c = (credits as any[]).find((x) => x.file === `${id}.jpg`);
  if (!d || !c) throw new Error(`Фото ${id}: нет разметки (запустите scripts/annotate.py) или записи в images/credits.json`);
  return {
    id,
    src: asset(`annotated/${id}.webp`),
    srcSmall: asset(`annotated/${id}-960.webp`),
    width: d.size[0],
    height: d.size[1],
    caption: (ru.photoCaptions as Record<string, string>)[id] ?? '',
    author: c.author,
    authorUrl: c.author_url,
    source: c.source,
    license: c.license,
    licenseUrl: c.license_url,
  };
}

/** Все фото, которые реально показаны на сайте (для блока «Авторы фото»). */
export function usedPhotos(): Photo[] {
  const ids = [photos.hero, ...photos.gallery, photos.limitation];
  return [...new Set(ids)].map(photo);
}
