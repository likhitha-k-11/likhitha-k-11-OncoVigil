import type {
  ComparisonResponse,
  ConfusionMatrixResponse,
  CorrelationResponse,
  DatasetDistributionsResponse,
  DatasetResponse,
  FeaturesResponse,
  GlobalExplainResponse,
  HealthResponse,
  MetricsResponse,
  PredictionResponse,
  RocResponse,
  TrainingHistoryResponse,
} from '../types/oncovigil';

const rawBaseUrl = import.meta.env.VITE_API_BASE_URL as string | undefined;
export const API_BASE_URL = (rawBaseUrl && rawBaseUrl.trim().length > 0 ? rawBaseUrl : '/api').replace(/\/+$/, '');

export class ApiError extends Error {
  status: number;
  detail: unknown;

  constructor(message: string, status: number, detail?: unknown) {
    super(message);
    this.name = 'ApiError';
    this.status = status;
    this.detail = detail;
  }
}

async function requestJson<T>(path: string, init?: RequestInit): Promise<T> {
  const url = `${API_BASE_URL}${path.startsWith('/') ? path : `/${path}`}`;
  let response: Response;
  try {
    response = await fetch(url, {
      ...init,
      headers: {
        'Content-Type': 'application/json',
        ...(init?.headers ?? {}),
      },
    });
  } catch (err) {
    throw new ApiError(
      err instanceof Error ? `Cannot reach backend (${err.message})` : 'Backend connection failed',
      0,
    );
  }

  const text = await response.text();
  let parsed: unknown = null;
  if (text) {
    try {
      parsed = JSON.parse(text);
    } catch {
      parsed = text;
    }
  }

  if (!response.ok) {
    let message = `Request failed (${response.status})`;
    if (parsed && typeof parsed === 'object') {
      const obj = parsed as Record<string, unknown>;
      if (typeof obj.detail === 'string') {
        message = obj.detail;
      } else if (obj.detail && typeof obj.detail === 'object') {
        const d = obj.detail as Record<string, unknown>;
        if (typeof d.message === 'string') message = d.message;
      } else if (Array.isArray(obj.detail) && obj.detail[0]?.msg) {
        message = String(obj.detail[0].msg);
      } else if (typeof obj.error === 'string') {
        message = obj.error;
      }
    }
    throw new ApiError(message, response.status, parsed);
  }

  return parsed as T;
}

export const api = {
  getHealth: () => requestJson<HealthResponse>('/health'),
  getFeatures: () => requestJson<FeaturesResponse>('/features'),
  getMetrics: () => requestJson<MetricsResponse>('/metrics'),
  getDataset: () => requestJson<DatasetResponse>('/dataset'),
  getDatasetDistributions: () => requestJson<DatasetDistributionsResponse>('/dataset/distributions'),
  getDatasetCorrelation: () => requestJson<CorrelationResponse>('/dataset/correlation'),
  getModelComparison: () => requestJson<ComparisonResponse>('/model/comparison'),
  getTrainingHistory: () => requestJson<TrainingHistoryResponse>('/model/training-history'),
  getModelRoc: () => requestJson<RocResponse>('/model/roc'),
  getConfusionMatrix: () => requestJson<ConfusionMatrixResponse>('/model/confusion-matrix'),
  getGlobalExplain: () => requestJson<GlobalExplainResponse>('/explain/global'),
  predict: (features: Record<string, number>) =>
    requestJson<PredictionResponse>('/predict', {
      method: 'POST',
      body: JSON.stringify({ features }),
    }),
  explain: (features: Record<string, number>) =>
    requestJson<PredictionResponse>('/explain', {
      method: 'POST',
      body: JSON.stringify({ features }),
    }),
};
