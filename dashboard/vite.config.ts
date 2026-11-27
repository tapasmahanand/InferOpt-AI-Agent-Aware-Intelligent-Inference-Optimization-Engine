import { defineConfig } from 'vite'

export default defineConfig({
  server: {
    proxy: Object.fromEntries(
      ['/api', '/v1', '/health', '/ready'].map((path) => [
        path,
        'http://127.0.0.1:8000',
      ]),
    ),
  },
})
