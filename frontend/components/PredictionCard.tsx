"use client";

import { adviceFor, categoryFor, colorFor } from "@/lib/aqi";
import { CategoryBadge } from "./CategoryBadge";

interface Props {
  aqi: number | null;
  loading: boolean;
  error: string | null;
}

export function PredictionCard({ aqi, loading, error }: Props) {
  if (loading) {
    return (
      <div className="rounded-2xl bg-slate-900/60 border border-slate-800 p-8 animate-pulse h-64" />
    );
  }
  if (error || aqi === null) {
    return (
      <div className="rounded-2xl bg-slate-900/60 border border-red-900 p-8 text-red-300">
        <div className="text-sm uppercase tracking-wide text-red-400">Prediction unavailable</div>
        <div className="mt-2 text-base">{error ?? "No data"}</div>
      </div>
    );
  }
  const cat = categoryFor(aqi);
  const color = colorFor(aqi);
  return (
    <div
      className="rounded-2xl border p-8 relative overflow-hidden"
      style={{
        background: `linear-gradient(135deg, ${color}18, #0b122000 70%)`,
        borderColor: `${color}55`,
      }}
    >
      <div className="text-xs uppercase tracking-widest text-slate-400">Predicted AQI — Tomorrow</div>
      <div className="flex items-baseline gap-3 mt-3">
        <div className="text-7xl font-light tabular-nums" style={{ color }}>
          {Math.round(aqi)}
        </div>
        <CategoryBadge aqi={aqi} category={cat} />
      </div>
      <div className="text-slate-300 mt-4 text-sm leading-relaxed">{adviceFor(cat)}</div>
    </div>
  );
}
