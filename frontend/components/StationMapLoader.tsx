"use client";

import dynamic from "next/dynamic";

const StationMap = dynamic(() => import("./StationMap"), {
  ssr: false,
  loading: () => (
    <div className="rounded-2xl bg-slate-900/60 border border-slate-800 p-6 h-96 animate-pulse" />
  ),
});

export function StationMapLoader({ aqi }: { aqi: number | null }) {
  return <StationMap aqi={aqi} />;
}
