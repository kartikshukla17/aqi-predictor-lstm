const ITEMS: { range: string; label: string; color: string }[] = [
  { range: "0–50", label: "Good", color: "#22c55e" },
  { range: "51–100", label: "Satisfactory", color: "#84cc16" },
  { range: "101–200", label: "Moderate", color: "#eab308" },
  { range: "201–300", label: "Poor", color: "#f97316" },
  { range: "301–400", label: "Very Poor", color: "#ef4444" },
  { range: "401+", label: "Severe", color: "#7f1d1d" },
];

export function Legend() {
  return (
    <div className="rounded-2xl bg-slate-900/60 border border-slate-800 p-6">
      <div className="text-xs uppercase tracking-widest text-slate-400">Reference</div>
      <div className="text-lg text-slate-200 mt-1 mb-4">India AQI categories</div>
      <div className="grid grid-cols-2 gap-3">
        {ITEMS.map((it) => (
          <div key={it.label} className="flex items-center gap-3 text-sm">
            <span
              className="w-3 h-3 rounded-sm shrink-0"
              style={{ backgroundColor: it.color }}
            />
            <span className="text-slate-200">{it.label}</span>
            <span className="text-slate-500 ml-auto tabular-nums">{it.range}</span>
          </div>
        ))}
      </div>
    </div>
  );
}
