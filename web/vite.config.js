import { defineConfig } from "vite";
import react from "@vitejs/plugin-react";

// In development, requests to /api go to the Python server on port 8000 (run: uvicorn api.main:app --port 8000)
export default defineConfig({
  plugins: [react()],
  server: { proxy: { "/api": "http://localhost:8000" } },
});
