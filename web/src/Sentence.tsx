import { FEELINGS, type Frame, type Lang, type Role } from "./api";

const LABEL: Partial<Record<Role, string>> = { EXPERIENCER: "who", CAUSE: "because of" };

/** Chrome breaks labelled words in the middle of a line, so each word is kept whole unless it is too long for a phone. */
const words = (s: string) => s.split(/(\s+)/).map((w, i) => (w.trim() && w.length <= 20 ? <span key={i} className="whole">{w}</span> : w));

/** The student's own words, with the feeling, its cause and who feels it labelled underneath. */
export default function Sentence({ text, frames, lang }: { text: string; frames: Frame[]; lang: Lang }) {
  const marks = frames
    .flatMap((f) => [
      { ...f.pred, kind: "feeling", label: FEELINGS[f.sense].toLowerCase() },
      ...f.roles
        .filter((r) => LABEL[r.role])
        .map((r) => ({ start: r.start, end: r.end, text: r.text, kind: r.role.toLowerCase(), label: LABEL[r.role]! })),
    ])
    .sort((a, b) => a.start - b.start || b.end - a.end);

  const parts: React.ReactNode[] = [];
  // Python counts characters, JavaScript counts UTF-16 units; an emoji is one of the first and two of the second.
  const chars = Array.from(text);
  const slice = (s: number, e?: number) => chars.slice(s, e).join("");
  let at = 0;
  for (const m of marks) {
    if (m.start < at) continue; // already labelled for another feeling
    parts.push(slice(at, m.start));
    parts.push(
      <ruby key={m.start} className={m.kind}>
        {words(slice(m.start, m.end))}
        <rp> (</rp>
        <rt lang="en" dir="ltr">
          {m.label}
        </rt>
        <rp>) </rp>
      </ruby>,
    );
    at = m.end;
  }
  parts.push(slice(at));
  return (
    <p className="sentence" lang={lang === "en" ? "en" : lang === "ur" ? "ur" : "ur-Latn"} dir={lang === "ur" ? "rtl" : "ltr"}>
      {parts}
    </p>
  );
}
