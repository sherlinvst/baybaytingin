import { describe, syllable } from "./transliterate.js";

export default function GlyphCard({ index, glyph, label, allLabels, policy, flagged, selected, changed, onChange, onSelect }) {
  const best = [...new Set([glyph.label, ...glyph.top.map((t) => t[0])])];
  const rest = allLabels.filter((l) => !best.includes(l));
  return (
    <div
      id={`glyph-${index}`}
      className={`glyph${flagged ? " flagged" : ""}${selected ? " selected" : ""}`}
      onClick={onSelect}
    >
      <img className="crop" src={glyph.crop} alt={`Glyph ${index + 1} as the model sees it`} />
      <div className="reading">{syllable(label, policy)}</div>
      <div className="conf">{changed ? "edited" : `${Math.round(glyph.prob * 100)}%`}</div>
      <select
        value={label}
        aria-label={`Correct glyph ${index + 1}`}
        onChange={(e) => onChange(e.target.value)}
      >
        <optgroup label="Best guesses">
          {best.map((l) => (
            <option key={l} value={l}>
              {describe(l)}
            </option>
          ))}
        </optgroup>
        {rest.length > 0 && (
          <optgroup label="All glyphs">
            {rest.map((l) => (
              <option key={l} value={l}>
                {describe(l)}
              </option>
            ))}
          </optgroup>
        )}
      </select>
    </div>
  );
}
