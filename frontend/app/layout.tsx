import type { Metadata } from "next";
import "./globals.css";

export const metadata: Metadata = {
  title: "AQI Bengaluru — LSTM Forecast",
  description: "Air Quality Index forecast for Bengaluru, powered by an LSTM model",
};

export default function RootLayout({ children }: { children: React.ReactNode }) {
  return (
    <html lang="en">
      <body>{children}</body>
    </html>
  );
}
