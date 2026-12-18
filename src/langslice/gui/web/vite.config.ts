// Builds the window's page into ../static as index.html, ui.js, ui.css and ui-outlines.js
// (the deep-zoom stage's worker, a file of its own as the content policy wants): fixed names
// directly in static/ (the server serves only those), no inline script or style (the
// page's content policy allows 'self' only), the fonts and logos the page already ships
// left where they are.
import { defineConfig } from 'vite';
import react from '@vitejs/plugin-react';

export default defineConfig({
  plugins: [react()],
  base: './',
  publicDir: false,
  worker: {
    format: 'es',
    rolldownOptions: { output: { entryFileNames: 'ui-outlines.js' } },
  },
  build: {
    outDir: '../static',
    emptyOutDir: false,
    assetsInlineLimit: 0,
    cssCodeSplit: false,
    modulePreload: false,
    chunkSizeWarningLimit: 1500,
    rollupOptions: {
      input: 'index.html',
      output: {
        entryFileNames: 'ui.js',
        chunkFileNames: 'ui-[name].js',
        assetFileNames: info => (info.names?.[0]?.endsWith('.css') ? 'ui.css' : '[name][extname]'),
      },
    },
  },
});
