"use client";

import "leaflet/dist/leaflet.css";
import { CircleMarker, MapContainer, Popup, TileLayer, Tooltip } from "react-leaflet";

import { categoryFor, colorFor } from "@/lib/aqi";

const STATIONS: { name: string; zone: string; lat: number; lng: number }[] = [
  { name: "BTM Layout", zone: "South", lat: 12.9166, lng: 77.6101 },
  { name: "Hebbal", zone: "North", lat: 13.0359, lng: 77.5970 },
  { name: "Jayanagar", zone: "South", lat: 12.925, lng: 77.5938 },
  { name: "Bwssb Kadabesanahalli", zone: "East", lat: 12.9387, lng: 77.6963 },
  { name: "Silk Board", zone: "South-East", lat: 12.9176, lng: 77.6233 },
];

export default function StationMap({ aqi }: { aqi: number | null }) {
  return (
    <div className="rounded-2xl bg-slate-900/60 border border-slate-800 p-6">
      <div className="flex items-center justify-between">
        <div>
          <div className="text-xs uppercase tracking-widest text-slate-400">Monitoring stations</div>
          <div className="text-lg text-slate-200 mt-1">Bengaluru</div>
        </div>
        <div className="text-xs text-slate-500 max-w-xs text-right">
          Single city-wide model — same value at all stations
        </div>
      </div>
      <div className="h-80 mt-4 rounded-xl overflow-hidden">
        <MapContainer
          center={[12.9716, 77.5946]}
          zoom={11}
          scrollWheelZoom={false}
          style={{ height: "100%", width: "100%", background: "#0f172a" }}
        >
          <TileLayer
            attribution='&copy; OpenStreetMap'
            url="https://{s}.tile.openstreetmap.org/{z}/{x}/{y}.png"
          />
          {STATIONS.map((s) => {
            const value = aqi ?? 0;
            const color = aqi !== null ? colorFor(value) : "#475569";
            return (
              <CircleMarker
                key={s.name}
                center={[s.lat, s.lng]}
                radius={12}
                pathOptions={{
                  color,
                  fillColor: color,
                  fillOpacity: 0.6,
                  weight: 2,
                }}
              >
                <Tooltip>{s.name}</Tooltip>
                <Popup>
                  <div style={{ color: "#0f172a" }}>
                    <div style={{ fontWeight: 600 }}>{s.name}</div>
                    <div style={{ fontSize: 12, color: "#475569" }}>{s.zone}</div>
                    {aqi !== null && (
                      <div style={{ marginTop: 4 }}>
                        AQI <strong>{Math.round(value)}</strong> — {categoryFor(value)}
                      </div>
                    )}
                  </div>
                </Popup>
              </CircleMarker>
            );
          })}
        </MapContainer>
      </div>
    </div>
  );
}
