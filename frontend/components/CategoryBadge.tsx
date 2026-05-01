import { colorFor } from "@/lib/aqi";

export function CategoryBadge({ aqi, category }: { aqi: number; category: string }) {
  const color = colorFor(aqi);
  return (
    <span
      className="inline-flex items-center gap-2 px-3 py-1 rounded-full text-sm font-medium"
      style={{
        backgroundColor: `${color}22`,
        color,
        border: `1px solid ${color}55`,
      }}
    >
      <span className="w-2 h-2 rounded-full" style={{ backgroundColor: color }} />
      {category}
    </span>
  );
}
