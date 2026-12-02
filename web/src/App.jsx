import { useEffect, useMemo, useRef, useState } from "react";
import { Camera, Upload, Copy } from "lucide-react";
import { getInfo, readPhoto } from "./api.js";
import { prepare } from "./image.js";
import { POLICIES, textFromLayout } from "./transliterate.js";
import PhotoOverlay from "./PhotoOverlay.jsx";
import GlyphCard from "./GlyphCard.jsx";
import logo from "./asset/baybay-tingin-logo.png"


const LOW_CONFIDENCE = 0.8;
function friendly(error) {
  if (!error) return "";
  if (error.kind === "network")
    return "Can't reach the server. If it hasn't been used for a while it may still be waking up, so try again in a few seconds.";
  if (error.kind === "timeout") return "The server took too long to answer. Try again.";
  return error.message || "Something went wrong.";
}

async function copy(text) {
  try {
    await navigator.clipboard.writeText(text);
    return true;
  } catch {
    const area = document.createElement("textarea");
    area.value = text;
    document.body.appendChild(area);
    area.select();
    const ok = document.execCommand("copy");
    area.remove();
    return ok;
  }
}

export default function App() {
  const [info, setInfo] = useState(null); // { model, labels }
  const [photo, setPhoto] = useState(null); // { blob, url, width, height }
  const [result, setResult] = useState(null); // answer of /api/read
  const [status, setStatus] = useState("idle"); // idle | loading | error
  const [slow, setSlow] = useState(false);
  const [error, setError] = useState(null);
  const [policy, setPolicy] = useState("i_u");
  const [overrides, setOverrides] = useState({});
  const [selected, setSelected] = useState(null);
  const [copied, setCopied] = useState(false);
  const running = useRef(null);

  // Wake the server up while the person is still taking the photo.
  useEffect(() => {
    const ctl = new AbortController();
    getInfo(ctl.signal).then(setInfo).catch(() => {});
    return () => ctl.abort();
  }, []);

  async function analyse(p) {
    running.current?.abort();
    const ctl = new AbortController();
    running.current = ctl;
    const giveUp = setTimeout(() => ctl.abort("timeout"), 120000);
    const slowTimer = setTimeout(() => setSlow(true), 6000);
    setStatus("loading");
    setSlow(false);
    setError(null);
    try {
      const r = await readPhoto(p.blob, true, ctl.signal);
      setResult(r);
      setOverrides({});
      setSelected(null);
      setStatus("idle");
      if (!info) getInfo().then(setInfo).catch(() => {});
    } catch (e) {
      if (e.name === "AbortError") {
        if (ctl.signal.reason === "timeout") {
          setError({ kind: "timeout" });
          setStatus("error");
        }
        return; // replaced by a newer request
      }
      setError(e);
      setStatus("error");
    } finally {
      clearTimeout(giveUp);
      clearTimeout(slowTimer);
      setSlow(false);
    }
  }

  async function onFile(e) {
    const file = e.target.files?.[0];
    e.target.value = "";
    if (!file) return;
    try {
      const p = await prepare(file);
      if (photo) URL.revokeObjectURL(photo.url);
      setPhoto(p);
      setResult(null);
      analyse(p);
    } catch (err) {
      setError(err);
      setStatus("error");
    }
  }

  const labels = useMemo(() => (result ? result.glyphs.map((g, i) => overrides[i] ?? g.label) : []), [result, overrides]);
  const flagged = useMemo(
    () => new Set(result ? result.glyphs.filter((g, i) => g.prob < LOW_CONFIDENCE && overrides[i] === undefined).map((g) => g.index) : []),
    [result, overrides]
  );
  const text = useMemo(() => (result ? textFromLayout(result.layout, labels, policy) : ""), [result, labels, policy]);
  const allLabels = info?.labels ?? [];

  function choose(i, value) {
    setOverrides((o) => {
      const next = { ...o };
      if (value === result.glyphs[i].label) delete next[i];
      else next[i] = value;
      return next;
    });
  }

  function select(i) {
    setSelected(i);
    document.getElementById(`glyph-${i}`)?.scrollIntoView({ behavior: "smooth", block: "center" });
  }

  async function onCopy() {
    if (await copy(text)) {
      setCopied(true);
      setTimeout(() => setCopied(false), 1500);
    }
  }
// Shadows: Soft warm ambient tint (rgba(74, 44, 17, 0.06))
// Corner Radii: Rounded cards (16px to 20px), buttons (12px to 14px), pills (9999px)
  return (
    <main>
      <header>
        <h1 className="logo"><img src={logo} height={50}></img> BaybayTingin</h1>
        <p>Read handwritten Baybayin from a photo.</p>
      </header>

      <section className="actions">
        <label className="btn primary">
          <Camera size={20} /> Take a photo
          <input type="file" accept="image/*" capture="environment" onChange={onFile} hidden />
        </label>
        <label className="btn">
          <Upload size={18} /> Upload a photo
          <input type="file" accept="image/*" onChange={onFile} hidden />
        </label>
      </section>

      <section className="card">
        <details className="tips">
          <summary><b>Tips for a good photo</b></summary>
          <ul>
            <li>Dark pen on plain, unlined paper, in even light.</li>
            <li>Hold the camera straight above the page and fill the picture with the writing.</li>
            <li>Leave a clear gap between words.</li>
            <li>Avoid shadows across the writing.</li>
          </ul>
        </details>
      </section>

      {status === "loading" && (
        <div className="notice" role="status">
          <span className="spinner" aria-hidden="true" /> Reading the photo...
          {slow && <p>The server may be waking up after a quiet period. This can take up to a minute the first time.</p>}
        </div>
      )}

      {status === "error" && (
        <div className="notice error" role="alert">
          <p>{friendly(error)}</p>
          {photo && (
            <button className="btn" onClick={() => analyse(photo)}>
              Try again
            </button>
          )}
        </div>
      )}

      {photo && (
        <PhotoSection photo={photo} result={result} labels={labels} policy={policy} flagged={flagged} selected={selected} onSelect={select} />
      )}

      {result && result.glyphs.length === 0 && (
        <div className="notice">
          <p>{result.message ?? "No writing was found. Try a closer, brighter photo with dark ink on plain paper."}</p>
        </div>
      )}

      {result && result.glyphs.length > 0 && (
        <>
          <section className="card">
            <h2>Transliteration</h2>
            <pre className="text" aria-live="polite">{text}</pre>
            <button className="btn" onClick={onCopy}>
              <Copy size={16} /> {copied ? "Copied" : "Copy text"}
            </button>
          </section>

          <section className="card">
            <h2>Settings</h2>
            <fieldset>
              <legend>Glyphs that can be read two ways are written as</legend>
              <div className="segmented">
                {POLICIES.map(([value, name]) => (
                  <label key={value} className={policy === value ? "on" : ""}>
                    <input type="radio" name="policy" value={value} checked={policy === value} onChange={() => setPolicy(value)} />
                    {name}
                  </label>
                ))}
              </div>
            </fieldset>
          </section>

          <section className="card">
            <h2>Check the glyphs</h2>
            <p className="hint">
              {flagged.size > 0
                ? `${flagged.size} uncertain glyph${flagged.size > 1 ? "s are" : " is"} outlined in red. `
                : "Every glyph looks confident. "}
              Pick a different reading from a glyph's menu to correct it.
            </p>
            {result.layout.map((line, li) => (
              <div className="line" key={li}>
                {line.map((word, wi) => (
                  <div className="word" key={wi}>
                    {word.map((i) => (
                      <GlyphCard
                        key={i}
                        index={i}
                        glyph={result.glyphs[i]}
                        label={labels[i]}
                        allLabels={allLabels}
                        policy={policy}
                        flagged={flagged.has(i)}
                        selected={selected === i}
                        changed={overrides[i] !== undefined}
                        onChange={(v) => choose(i, v)}
                        onSelect={() => setSelected(i)}
                      />
                    ))}
                  </div>
                ))}
              </div>
            ))}
          </section>
        </>
      )}

      <footer>
        <p>
          Baybayin writes e and i with one glyph, and o and u with one glyph, so the spelling of those syllables is a choice, not
          something the writing can tell. Results depend on clear, dark handwriting.
        </p>
        {info && <p className="small">Model: {info.model}</p>}
      </footer>
    </main>
  );
}

function PhotoSection({ photo, result, labels, policy, flagged, selected, onSelect }) {
  if (!result || result.glyphs.length === 0) {
    return (
      <div className="photo">
        <img src={photo.url} alt="Your photo" />
      </div>
    );
  }
  return (
    <PhotoOverlay
      photo={photo}
      size={result.image}
      glyphs={result.glyphs}
      labels={labels}
      policy={policy}
      flagged={flagged}
      selected={selected}
      onSelect={onSelect}
    />
  );
}
