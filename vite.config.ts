import fs from 'fs';
import path from 'path';
import { defineConfig } from 'vite';

export default defineConfig(() => {
  // Disable HMR WebSocket by default in AI Studio / Cloud Run preview where WS upgrades are not proxied.
  // Developers running locally can explicitly opt in via ENABLE_HMR=true (when DISABLE_HMR !== 'true').
  const enableHmr =
    process.env.ENABLE_HMR === 'true' &&
    process.env.DISABLE_HMR !== 'true' &&
    !process.env.K_SERVICE &&
    !process.env.APP_URL;

  return {
    plugins: [
      // Copies src/assets into dist/ so root-relative URLs like
      // "/src/assets/images/..." still resolve in production builds.
      {
        name: 'copy-unbundled-src-assets',
        apply: 'build',
        closeBundle(error?: Error): void {
          if (error) {
            return;
          }
          const distDir = path.resolve(__dirname, 'dist');
          const srcAssets = path.resolve(__dirname, 'src/assets');
          const distAssets = path.resolve(distDir, 'src/assets');
          if (fs.existsSync(distDir) && fs.existsSync(srcAssets)) {
            fs.cpSync(srcAssets, distAssets, { recursive: true, force: true });
          }
        },
      },
    ],
    resolve: {
      alias: {
        '@': path.resolve(__dirname, '.'),
      },
    },
    server: {
      hmr: enableHmr ? true : false,
      ws: enableHmr,
      watch: enableHmr ? {} : null,
    },
  };
});
