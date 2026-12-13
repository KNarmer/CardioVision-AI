import { defineConfig } from 'vite'
import react from '@vitejs/plugin-react'

// In development the frontend runs on :5173 and forwards API and WebSocket calls to the
// FastAPI backend on :8000. Override the target with BACKEND_URL if needed.
const backend = process.env.BACKEND_URL || 'http://127.0.0.1:8000'

export default defineConfig({
  plugins: [react()],
  server: {
    port: 5173,
    proxy: {
      '/api': backend,
      '/ws': { target: backend.replace(/^http/, 'ws'), ws: true },
    },
  },
})
