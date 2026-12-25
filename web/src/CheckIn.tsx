import { useEffect, useRef, useState } from "react";
import { analyse, checkIn, FEELINGS, STRESSORS, type Frame, type Helpline, type Lang, type Result, type Role } from "./api";
import Sentence from "./Sentence";

const EXAMPLES: Record<string, string> = {
  English: "I am really stressed about my final exams. My father is worried about the semester fee.",
  "Roman Urdu": "Mujhe exams ki wajah se bohat tension hai. Presentation se bhi dar lagta hai.",
  Urdu: "میں امتحانات کی وجہ سے بہت پریشان ہوں۔ مجھے اپنے مستقبل سے ڈر لگتا ہے۔",
};
const ROLES: [Role, string][] = [
  ["EXPERIENCER", "Who"],
  ["CAUSE", "Because of"],
  ["TIME", "When"],
  ["PLACE", "Where"],
  ["INTENSITY", "How strongly"],
];
const LIMIT = 3000;

function Phones({ lines }: { lines: Helpline[] }) {
  return (
    <ul className="phones">
      {lines.map((h) => (
        <li key={h.number}>
          <a href={`tel:${h.number.replace(/\s/g, "")}`}>{h.number}</a>
          <span>{h.name}</span>
          <small>{h.hours}</small>
        </li>
      ))}
    </ul>
  );
}

function Fixed({ text, lang }: { text: string; lang: Lang }) {
  return (
    <p className="fixed" lang={lang === "ur" ? "ur" : undefined} dir={lang === "ur" ? "rtl" : undefined}>
      {text}
    </p>
  );
}

/** A recording of the fixed message. It never plays by itself: other people may be in the room. */
function Listen({ name, lang }: { name: "message" | "support"; lang: Lang }) {
  if (lang === "en") return null;
  return (
    <div className="listen">
      <span id={`listen-${name}`}>Listen in Urdu</span>
      <audio controls preload="none" src={`/${name}-ur.wav`} aria-labelledby={`listen-${name}`} />
    </div>
  );
}

function Reading({ frame, lang }: { frame: Frame; lang: Lang }) {
  const script = lang === "ur" ? "urdu" : undefined;
  const negated = frame.roles.some((r) => r.role === "NEG");
  const rows: [string, string][] = [];
  for (const [role, name] of ROLES) {
    const words = frame.roles.filter((r) => r.role === role).map((r) => r.text);
    if (words.length) rows.push([name, words.join(", ")]);
  }
  return (
    <li>
      <h3>
        {negated ? `No ${FEELINGS[frame.sense].toLowerCase()}` : FEELINGS[frame.sense]} “<bdi className={script}>{frame.pred.text}</bdi>”
      </h3>
      <dl>
        {rows.map(([k, v]) => (
          <div key={k}>
            <dt>{k}</dt>
            <dd dir="auto" className={script}>{v}</dd>
          </div>
        ))}
        {frame.stressor && frame.stressor !== "not stated" && (
          <div>
            <dt>Kind of stress</dt>
            <dd>{STRESSORS[frame.stressor]}</dd>
          </div>
        )}
      </dl>
    </li>
  );
}

export default function CheckIn() {
  const [text, setText] = useState("");
  const [done, setDone] = useState<{ text: string; result: Result } | null>(null);
  const [busy, setBusy] = useState(false);
  const [slow, setSlow] = useState(false);
  const [error, setError] = useState("");
  const [counted, setCounted] = useState<"no" | "saving" | "yes">("no");
  const output = useRef<HTMLElement>(null);

  useEffect(() => {
    if (!busy) return setSlow(false);
    const t = setTimeout(() => setSlow(true), 4000);
    return () => clearTimeout(t);
  }, [busy]);
  useEffect(() => {
    if (done) output.current?.focus();
  }, [done]);

  async function read(e: React.FormEvent) {
    e.preventDefault();
    if (!text.trim()) return setError("Write a sentence or two first.");
    setBusy(true);
    setError("");
    setDone(null);
    try {
      setDone({ text, result: await analyse(text) });
      setCounted("no");
    } catch (err) {
      setError((err as Error).message);
    } finally {
      setBusy(false);
    }
  }

  async function count() {
    setCounted("saving");
    setError("");
    try {
      await checkIn(done!.text);
      setCounted("yes");
    } catch (err) {
      setCounted("no");
      setError((err as Error).message);
    }
  }

  const r = done?.result;
  return (
    <div className="column">
      <h1>What is on your mind?</h1>
      <p className="lead">
        Write in English, Roman Urdu or Urdu. SUKOON labels the feelings in your words and what they are about. It is not a
        diagnosis, and your text is not saved.
      </p>
      <form onSubmit={read}>
        <label htmlFor="post">Your text</label>
        <textarea id="post" dir="auto" rows={4} maxLength={LIMIT} value={text} onChange={(e) => setText(e.target.value)} />
        <div className="actions">
          <button className="main" disabled={busy}>
            {busy ? "Reading…" : "Read my text"}
          </button>
          <span className="examples">
            Try an example:{" "}
            {Object.entries(EXAMPLES).map(([name, example]) => (
              <button type="button" className="link" key={name} onClick={() => setText(example)}>
                {name}
              </button>
            ))}
          </span>
        </div>
      </form>
      <p role="status" className="status">
        {busy && slow ? "Still loading the language model. The first text can take up to a minute." : ""}
      </p>
      {error && (
        <p role="alert" className="error">
          {error}
        </p>
      )}

      {r && (
        <section ref={output} tabIndex={-1} aria-label="Result" className="result">
          {r.high_risk ? (
            <div className="urgent">
              <h2>Please talk to someone now</h2>
              <Fixed text={r.message!} lang={r.lang} />
              <Listen name="message" lang={r.lang} />
              <Phones lines={r.helplines} />
            </div>
          ) : r.frames.length === 0 ? (
            <>
              <p>
                No clear feeling was found in this text. SUKOON misses things, so if something is bothering you, talk to your
                counsellor or call one of these numbers.
              </p>
              <Phones lines={r.helplines} />
            </>
          ) : (
            <>
              <Sentence text={done.text} frames={r.frames} lang={r.lang} />
              <ul className="readings">
                {r.frames.map((f) => (
                  <Reading key={`${f.pred.start}-${f.pred.end}`} frame={f} lang={r.lang} />
                ))}
              </ul>
              {!r.message && (
                <details open>
                  <summary>Phone numbers for support</summary>
                  <Phones lines={r.helplines} />
                </details>
              )}
              {r.message && (
                <div className="support">
                  <Fixed text={r.message} lang={r.lang} />
                  <Listen name="support" lang={r.lang} />
                  <details open>
                    <summary>Phone numbers for support</summary>
                    <Phones lines={r.helplines} />
                  </details>
                  {counted === "yes" ? (
                    <p role="status">Counted. Only the week, language, feeling and kind of stress were kept.</p>
                  ) : (
                    <p>
                      <button onClick={count} disabled={counted === "saving"}>
                        Count this anonymously
                      </button>{" "}
                      <span className="note">
                        Optional. Adds the week, language, feeling and kind of stress to your university’s totals, never your
                        words.
                      </span>
                    </p>
                  )}
                </div>
              )}
              <p className="note">Read by the {r.engine}. It makes mistakes, most often in Roman Urdu.</p>
            </>
          )}
        </section>
      )}
    </div>
  );
}
