"use client";

import { useEffect, useState } from "react";

import { ForecastChart } from "@/components/ForecastChart";
import { Legend } from "@/components/Legend";
import { PredictionCard } from "@/components/PredictionCard";
import { StationMapLoader } from "@/components/StationMapLoader";
import { TrendChart } from "@/components/TrendChart";
import {
  api,
  type ForecastPoint,
  type HistoryPoint,
  type PredictionResponse,
} from "@/lib/api";

const HISTORY_DAYS = 90;
const FORECAST_DAYS = 7;

export default function Home() {
  const [latest, setLatest] = useState<PredictionResponse | null>(null);
  const [history, setHistory] = useState<HistoryPoint[]>([]);
  const [forecast, setForecast] = useState<ForecastPoint[]>([]);
  const [loading, setLoading] = useState(true);
  const [error, setError] = useState<string | null>(null);

  useEffect(() => {
    let cancelled = false;
    (async () => {
      try {
        const [latestRes, historyRes, forecastRes] = await Promise.all([
          api.latest(),
          api.history(HISTORY_DAYS),
          api.forecast(FORECAST_DAYS),
        ]);
        if (cancelled) return;
        setLatest(latestRes);
        setHistory(historyRes);
        setForecast(forecastRes);
      } catch (e) {
        if (!cancelled) setError((e as Error).message);
      } finally {
        if (!cancelled) setLoading(false);
      }
    })();
    return () => {
      cancelled = true;
    };
  }, []);

  const lastActual = history.at(-1);

  return (
    <main className="min-h-screen px-6 py-10 max-w-7xl mx-auto">
      <header className="mb-8">
        <div className="flex items-baseline justify-between flex-wrap gap-2">
          <h1 className="text-3xl font-semibold text-slate-100">
            AQI Bengaluru
          </h1>
          <div className="text-sm text-slate-500">
            LSTM forecast · {lastActual ? `last data: ${lastActual.date}` : "loading…"}
          </div>
        </div>
        <p className="text-slate-400 mt-2 text-sm">
          Time-series prediction of Bengaluru's daily Air Quality Index.
        </p>
      </header>

      <div className="grid lg:grid-cols-3 gap-6">
        <div className="lg:col-span-2 space-y-6">
          <PredictionCard
            aqi={latest?.predicted_aqi ?? null}
            loading={loading}
            error={error}
          />
          <TrendChart data={history} predictedNext={latest?.predicted_aqi ?? null} />
          <ForecastChart data={forecast} />
        </div>
        <div className="space-y-6">
          <Legend />
          <StationMapLoader aqi={latest?.predicted_aqi ?? null} />
        </div>
      </div>

      <footer className="mt-12 text-center text-xs text-slate-600">
        Trained on CPCB historical data. Categories per India National AQI standard.
      </footer>
    </main>
  );
}
