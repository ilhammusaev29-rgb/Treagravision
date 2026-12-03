// @ts-check
import { defineConfig } from 'astro/config';

// Для GitHub Pages задайте SITE и BASE (см. README), например:
// SITE=https://<user>.github.io BASE=/treagra-vision npm run build
export default defineConfig({
  site: process.env.SITE || undefined,
  base: process.env.BASE || '/',
  trailingSlash: 'ignore',
});
