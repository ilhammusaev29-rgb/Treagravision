import { readFileSync } from 'node:fs';
import { createRequire } from 'node:module';

const require = createRequire(import.meta.url);
const dir = require.resolve('lucide-static/package.json').replace(/package\.json$/, 'icons/');
const cache = new Map<string, string>();

/** Иконка lucide как строка SVG: одинаковая толщина линии 1.5 и размер по умолчанию 18. */
export function icon(name: string, size = 18): string {
  const key = `${name}:${size}`;
  if (!cache.has(key)) {
    const raw = readFileSync(`${dir}${name}.svg`, 'utf-8')
      .replace(/<!--[\s\S]*?-->/, '')
      .replace(/width="24"/, `width="${size}"`)
      .replace(/height="24"/, `height="${size}"`)
      .replace(/stroke-width="2"/, 'stroke-width="1.5" aria-hidden="true" focusable="false"')
      .trim();
    cache.set(key, raw);
  }
  return cache.get(key)!;
}
