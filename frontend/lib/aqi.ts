export type AqiCategory =
  | "Good"
  | "Satisfactory"
  | "Moderate"
  | "Poor"
  | "Very Poor"
  | "Severe";

export function categoryFor(aqi: number): AqiCategory {
  if (aqi <= 50) return "Good";
  if (aqi <= 100) return "Satisfactory";
  if (aqi <= 200) return "Moderate";
  if (aqi <= 300) return "Poor";
  if (aqi <= 400) return "Very Poor";
  return "Severe";
}

export function colorFor(aqi: number): string {
  if (aqi <= 50) return "#22c55e";
  if (aqi <= 100) return "#84cc16";
  if (aqi <= 200) return "#eab308";
  if (aqi <= 300) return "#f97316";
  if (aqi <= 400) return "#ef4444";
  return "#7f1d1d";
}

export function adviceFor(category: AqiCategory): string {
  switch (category) {
    case "Good": return "Air is clean. Enjoy outdoor activities.";
    case "Satisfactory": return "Acceptable. Sensitive groups may want to limit prolonged exertion.";
    case "Moderate": return "Children, elderly, and those with respiratory issues should reduce outdoor time.";
    case "Poor": return "Everyone may experience breathing discomfort on prolonged exposure.";
    case "Very Poor": return "Avoid outdoor exertion. Use a mask if you must go out.";
    case "Severe": return "Stay indoors. Air is hazardous to all.";
  }
}
