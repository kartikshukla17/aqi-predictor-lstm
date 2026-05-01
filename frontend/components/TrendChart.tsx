"use client";

import {
  Area,
  AreaChart,
  CartesianGrid,
  ReferenceLine,
  ResponsiveContainer,
  Tooltip,
  XAxis,
  YAxis,
} from "recharts";

import type { HistoryPoint } from "@/lib/api";
import { colorFor } from "@/lib/aqi";

interface Props {
  data: HistoryPoint[];
  predictedNext: number | null;
}

export function TrendChart({ data, predictedNext }: Props) {
  return (
    <div className="rounded-2xl bg-slate-900/60 border border-slate-800 p-6">
      <div className="flex items-center justify-between">
        <div>
          <div className="text-xs uppercase tracking-widest text-slate-400">Historical AQI</div>
          <div className="text-lg text-slate-200 mt-1">Last {data.length} days</div>
        </div>
      </div>
      <div className="h-72 mt-4">
        <ResponsiveContainer width="100%" height="100%">
          <AreaChart data={data}>
            <defs>
              <linearGradient id="aqiFill" x1="0" y1="0" x2="0" y2="1">
                <stop offset="0%" stopColor="#60a5fa" stopOpacity={0.5} />
                <stop offset="100%" stopColor="#60a5fa" stopOpacity={0} />
              </linearGradient>
            </defs>
            <CartesianGrid stroke="#1e293b" strokeDasharray="3 3" vertical={false} />
            <XAxis
              dataKey="date"
              tick={{ fill: "#64748b", fontSize: 11 }}
              tickFormatter={(d) => d.slice(5)}
              minTickGap={40}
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
              formatter={(v: number) => [Math.round(v), "AQI"]}
            />
            <Area type="monotone" dataKey="aqi" stroke="#60a5fa" fill="url(#aqiFill)" strokeWidth={2} />
            {predictedNext !== null && (
              <ReferenceLine
                y={predictedNext}
                stroke={colorFor(predictedNext)}
                strokeDasharray="4 4"
                label={{
                  value: `Tomorrow: ${Math.round(predictedNext)}`,
                  fill: colorFor(predictedNext),
                  fontSize: 12,
                  position: "right",
                }}
              />
            )}
          </AreaChart>
        </ResponsiveContainer>
      </div>
    </div>
  );
}
