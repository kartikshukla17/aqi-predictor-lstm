const API_BASE = process.env.NEXT_PUBLIC_API_BASE ?? "http://127.0.0.1:8000";

export interface PredictionResponse {
  predicted_aqi: number;
  category: string;
}

export interface HistoryPoint {
  date: string;
  aqi: number;
  category: string;
}

export interface ForecastPoint {
  date: string;
  predicted_aqi: number;
  category: string;
}

async function getJson<T>(path: string): Promise<T> {
  const r = await fetch(`${API_BASE}${path}`, { cache: "no-store" });
  if (!r.ok) throw new Error(`${path} → ${r.status}`);
  return (await r.json()) as T;
}

export const api = {
  health: () => getJson<{ status: string }>("/health"),
  latest: () => getJson<PredictionResponse>("/predict/latest"),
  history: (days = 90) => getJson<HistoryPoint[]>(`/history?days=${days}`),
  forecast: (days = 7) => getJson<ForecastPoint[]>(`/forecast?days=${days}`),
};
