import type { Config } from "tailwindcss";

const config: Config = {
  content: ["./app/**/*.{ts,tsx}", "./components/**/*.{ts,tsx}"],
  theme: {
    extend: {
      colors: {
        aqi: {
          good: "#22c55e",
          satisfactory: "#84cc16",
          moderate: "#eab308",
          poor: "#f97316",
          "very-poor": "#ef4444",
          severe: "#7f1d1d",
        },
      },
    },
  },
  plugins: [],
};

export default config;
