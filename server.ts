import { spawn, type ChildProcess } from 'node:child_process';
import fs from 'node:fs';
import path from 'node:path';
import express, { type Request, type Response } from 'express';
import { nodeRuntime } from './server/xgbRuntime.ts';

const PORT = Number(process.env.PORT || 3000);
const FASTAPI_HOST = '127.0.0.1';
const FASTAPI_PORT = Number(process.env.FASTAPI_PORT || 8001);
const FASTAPI_BASE_URL = `http://${FASTAPI_HOST}:${FASTAPI_PORT}`;

let backendProcess: ChildProcess | null = null;
let fastApiAvailable = false;

async function isFastApiAlive(): Promise<boolean> {
  try {
    const controller = new AbortController();
    const timer = setTimeout(() => controller.abort(), 900);
    const res = await fetch(`${FASTAPI_BASE_URL}/health`, { signal: controller.signal });
    clearTimeout(timer);
    if (!res.ok) return false;
    const data = (await res.json()) as Record<string, unknown>;
    return typeof data.model_ready === 'boolean';
  } catch {
    return false;
  }
}

function resolveVenvUvicorn(): string | null {
  const venvUvicorn = path.resolve(process.cwd(), '.venv/bin/uvicorn');
  if (fs.existsSync(venvUvicorn)) {
    return venvUvicorn;
  }
  return null;
}

async function ensureFastApiRunningInBackground(): Promise<void> {
  if (await isFastApiAlive()) {
    fastApiAvailable = true;
    console.log(`[OncoVigil] FastAPI backend detected on ${FASTAPI_BASE_URL}`);
    return;
  }

  const executable = resolveVenvUvicorn();
  if (!executable) {
    fastApiAvailable = false;
    console.log('[OncoVigil] Python .venv not found; serving real RACE-XGB inference & artifacts via built-in Node runtime.');
    return;
  }

  console.log(`[OncoVigil] Launching FastAPI backend via ${executable}...`);
  try {
    backendProcess = spawn(
      executable,
      ['backend.main:app', '--host', FASTAPI_HOST, '--port', String(FASTAPI_PORT)],
      {
        cwd: process.cwd(),
        stdio: ['ignore', 'pipe', 'pipe'],
        env: process.env,
      },
    );

    backendProcess.on('error', (err) => {
      console.warn(`[OncoVigil] FastAPI spawn warning (${err.message}); falling back to Node runtime.`);
      fastApiAvailable = false;
      backendProcess = null;
    });

    backendProcess.stdout?.on('data', (chunk: Buffer) => {
      process.stdout.write(`[FastAPI] ${chunk.toString()}`);
    });
    backendProcess.stderr?.on('data', (chunk: Buffer) => {
      process.stderr.write(`[FastAPI] ${chunk.toString()}`);
    });
    backendProcess.on('exit', (code) => {
      console.log(`[FastAPI] Process exited with code ${code ?? 'null'}`);
      fastApiAvailable = false;
      backendProcess = null;
    });

    for (let attempt = 0; attempt < 25; attempt += 1) {
      if (await isFastApiAlive()) {
        fastApiAvailable = true;
        console.log(`[OncoVigil] FastAPI backend ready on ${FASTAPI_BASE_URL}`);
        return;
      }
      if (!backendProcess) break;
      await new Promise((resolve) => setTimeout(resolve, 400));
    }
  } catch (err) {
    console.warn('[OncoVigil] FastAPI launch skipped; using built-in Node runtime.', err);
    fastApiAvailable = false;
  }
}

async function handleApiRequest(req: Request, res: Response): Promise<void> {
  const targetPath = req.originalUrl.replace(/^\/api/, '') || '/';

  if (fastApiAvailable) {
    const targetUrl = `${FASTAPI_BASE_URL}${targetPath}`;
    try {
      const headers: Record<string, string> = {};
      if (typeof req.headers['content-type'] === 'string') {
        headers['content-type'] = req.headers['content-type'];
      }
      if (typeof req.headers['accept'] === 'string') {
        headers['accept'] = req.headers['accept'];
      }

      const init: RequestInit = {
        method: req.method,
        headers,
      };

      if (req.method !== 'GET' && req.method !== 'HEAD') {
        init.body = JSON.stringify(req.body ?? {});
        if (!headers['content-type']) {
          headers['content-type'] = 'application/json';
        }
      }

      const upstream = await fetch(targetUrl, init);
      const contentType = upstream.headers.get('content-type') || 'application/json';
      const text = await upstream.text();
      res.status(upstream.status).setHeader('content-type', contentType).send(text);
      return;
    } catch {
      fastApiAvailable = false;
    }
  }

  // Fallback / Cold-container built-in runtime over exported RACE-XGB artifacts
  const result = nodeRuntime.handleRequest(req.method, targetPath, req.body);
  res.status(result.status).json(result.data);
}

async function startServer(): Promise<void> {
  const app = express();
  app.use(express.json({ limit: '2mb' }));

  app.use('/api', (req, res) => {
    void handleApiRequest(req, res);
  });

  if (process.env.NODE_ENV !== 'production') {
    const { createServer: createViteServer } = await import('vite');
    const vite = await createViteServer({
      server: { middlewareMode: true },
      appType: 'spa',
    });
    app.use(vite.middlewares);
  } else {
    const distDir = path.resolve(process.cwd(), 'dist');
    app.use(express.static(distDir));
    app.get('*', (_req, res) => {
      res.sendFile(path.join(distDir, 'index.html'));
    });
  }

  const server = app.listen(PORT, '0.0.0.0', () => {
    console.log(`[OncoVigil] Web server listening on http://0.0.0.0:${PORT}`);
    void ensureFastApiRunningInBackground();
  });

  const shutdown = () => {
    if (backendProcess && !backendProcess.killed) {
      backendProcess.kill('SIGTERM');
    }
    server.close(() => {
      process.exit(0);
    });
  };

  process.on('SIGINT', shutdown);
  process.on('SIGTERM', shutdown);
}

startServer().catch((err) => {
  console.error('[OncoVigil] Fatal startup error:', err);
  process.exit(1);
});
