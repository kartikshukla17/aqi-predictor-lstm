"use client";

import {
  Bar,
  BarChart,
  CartesianGrid,
  Cell,
  ResponsiveContainer,
  Tooltip,
  XAxis,
  YAxis,
} from "recharts";

import type { ForecastPoint } from "@/lib/api";
import { colorFor } from "@/lib/aqi";

interface Props {
  data: ForecastPoint[];
}

export function ForecastChart({ data }: Props) {
  return (
    <div className="rounded-2xl bg-slate-900/60 border border-slate-800 p-6">
      <div className="flex items-center justify-between">
        <div>
          <div className="text-xs uppercase tracking-widest text-slate-400">Forecast</div>
          <div className="text-lg text-slate-200 mt-1">Next {data.length} days</div>
        </div>
        <div className="text-xs text-slate-500 max-w-xs text-right">
          Iterative — accuracy degrades with horizon
        </div>
      </div>
      <div className="h-64 mt-4">
        <ResponsiveContainer width="100%" height="100%">
          <BarChart data={data} margin={{ top: 10, right: 10, left: 0, bottom: 0 }}>
            <CartesianGrid stroke="#1e293b" strokeDasharray="3 3" vertical={false} />
            <XAxis
              dataKey="date"
              tick={{ fill: "#64748b", fontSize: 11 }}
              tickFormatter={(d) => d.slice(5)}
            />
            <YAxis tick={{ fill: "#64748b", fontSize: 11 }} />
            <Tooltip
              contentStyle={{
                backgroundColor: "#0f172a",
                border: "1px solid #1e293b",
                borderRadius: 8,
                color: "#e2e8f0",
              }}
              labelStyle={{ color: "#94a3b8" }}
              formatter={(v: number, _n, p) => [`${Math.round(v)} (${p.payload.category})`, "AQI"]}
            />
            <Bar dataKey="predicted_aqi" radius={[6, 6, 0, 0]}>
              {data.map((d) => (
                <Cell key={d.date} fill={colorFor(d.predicted_aqi)} />
              ))}
            </Bar>
          </BarChart>
        </ResponsiveContainer>
      </div>
    </div>
  );
}
