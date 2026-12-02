import { syllable } from "./transliterate.js";

const COLORS = ["#2e7d32", "#1565c0", "#ef6c00", "#8e24aa"]; 

export default function PhotoOverlay({ photo, size, glyphs, labels, policy, flagged, selected, onSelect }) {
  const stroke = size.width / 330;
  const font = size.width / 36;
  return (
    <div className="photo">
      <img src={photo.url} alt="Your photo" />
      <svg viewBox={`0 0 ${size.width} ${size.height}`} preserveAspectRatio="none" aria-hidden="true">
        {glyphs.map((g, i) => {
          const [x0, y0, x1, y1] = g.bbox;
          const color = flagged.has(i) ? "#d32f2f" : COLORS[g.word % COLORS.length];
          return (
            <g key={i} onClick={() => onSelect(i)} style={{ cursor: "pointer", pointerEvents: "all" }}>
              <rect
                x={x0}
                y={y0}
                width={x1 - x0}
                height={y1 - y0}
                fill={selected === i ? "rgba(255,193,7,0.3)" : "transparent"}
                stroke={color}
                strokeWidth={stroke}
                strokeDasharray={flagged.has(i) ? `${stroke * 3} ${stroke * 2}` : undefined}
              />
              <text
                x={x0}
                y={Math.max(y0 - stroke * 2, font)}
                fontSize={font}
                fontWeight="700"
                fill={color}
                stroke="#fff"
                strokeWidth={stroke * 0.8}
                paintOrder="stroke"
              >
                {syllable(labels[i], policy)}
              </text>
            </g>
          );
        })}
      </svg>
    </div>
  );
}
