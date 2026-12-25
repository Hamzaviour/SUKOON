import { useEffect, useState } from "react";
import { ApiError, FEELINGS, LANGS, STRESSORS, trends, type Group, type Lang, type Trends } from "./api";

const SOURCES = { checkins: "Student check-ins", demo: "Demo data" } as const;
type Source = keyof typeof SOURCES;

// Joy is only counted as a worry when it is negated, as in "not happy".
const WORRIES = { ...FEELINGS, JOY: "Not happy" };
const UNKNOWN = ["other", "not stated"];

/** Known kinds of stress go in the chart; the rest is said in one line, so it does not flatten the bars. */
function StressKinds({ group, min }: { group: Group; min: number }) {
  const count = (k: string) => group.rows.find((r) => r.key === k)?.posts.toLocaleString("en");
  const rest = [
    count("other") && `about ${count("other")} posts name another cause`,
    count("not stated") && `about ${count("not stated")} do not say what the cause is`,
  ].filter(Boolean);
  return (
    <Bars
      title="Kind of stress"
      group={{ ...group, rows: group.rows.filter((r) => !UNKNOWN.includes(r.key)) }}
      names={STRESSORS}
      min={min}
      extra={rest.length ? `Not in the chart: ${rest.join(" and ")}.` : undefined}
    />
  );
}

type BarsProps = { title: string; group: Group; names?: Record<string, string>; min: number; extra?: string };

function Bars({ title, group, names, min, extra }: BarsProps) {
  const top = Math.max(...group.rows.map((r) => r.posts));
  return (
    <section className="chart">
      <h2>{title}</h2>
      {group.rows.length === 0 ? (
        <p>No group has reached {min} posts yet.</p>
      ) : (
        <table className="bars">
          <thead className="hidden">
            <tr>
              <th scope="col">Group</th>
              <th scope="col">Posts</th>
            </tr>
          </thead>
          <tbody>
            {group.rows.map((r) => (
              <tr key={r.key}>
                <th scope="row">{names?.[r.key] ?? r.key}</th>
                <td>
                  <div>
                    <span className="bar" style={{ width: `${(r.posts / top) * 100}%` }} />
                    <span>{r.posts.toLocaleString("en")}</span>
                  </div>
                </td>
              </tr>
            ))}
          </tbody>
        </table>
      )}
      {group.hidden && group.rows.length > 0 && <p className="note">Groups with fewer than {min} posts are hidden.</p>}
      {extra && <p className="note">{extra}</p>}
    </section>
  );
}

function Cross({ cells, min }: { cells: Record<string, Record<string, number>>; min: number }) {
  const rows = Object.keys(STRESSORS).filter((s) => cells[s]);
  const cols = Object.keys(FEELINGS).filter((f) => rows.some((s) => cells[s][f]));
  if (!rows.length) return null;
  const top = Math.max(...rows.flatMap((s) => Object.values(cells[s])));
  return (
    <section className="chart wide">
      <h2>Which feelings go with which stress</h2>
      <div className="scroll" tabIndex={0} role="region" aria-label="Feelings by kind of stress">
        <table className="cross">
          <thead>
            <tr>
              <td />
              {cols.map((c) => (
                <th scope="col" key={c}>
                  {WORRIES[c as keyof typeof WORRIES]}
                </th>
              ))}
            </tr>
          </thead>
          <tbody>
            {rows.map((s) => (
              <tr key={s}>
                <th scope="row">{STRESSORS[s]}</th>
                {cols.map((c) => {
                  const n = cells[s][c];
                  const share = n ? Math.sqrt(n / top) : 0;
                  return (
                    <td
                      key={c}
                      style={n ? { background: `color-mix(in oklab, var(--cobalt) ${Math.round(8 + share * 82)}%, white)`, color: share > 0.5 ? "#fff" : undefined } : undefined}
                    >
                      {n ? n.toLocaleString("en") : <span title={`None, or fewer than ${min} posts`}>–</span>}
                    </td>
                  );
                })}
              </tr>
            ))}
          </tbody>
        </table>
      </div>
      <p className="note">A dash means no posts, or fewer than {min}.</p>
    </section>
  );
}

/** One sentence that says what the numbers say. */
function headline(d: Extract<Trends, { enough: true }>) {
  const named = d.stressor.rows.filter((r) => !UNKNOWN.includes(r.key));
  if (!named.length) return `${d.posts.toLocaleString("en")} posts mention a worry. No single kind of stress stands out yet.`;
  const top = named.filter((r) => r.posts === named[0].posts).map((r) => STRESSORS[r.key]);
  const first = top.length > 1 ? `Most common known causes, about level: ${top.join("; ")}` : `Most common known cause: ${top[0]}`;
  const share = `about ${named[0].posts.toLocaleString("en")} ${top.length > 1 ? "posts each, out of" : "of"} ${d.posts.toLocaleString("en")} posts that mention a worry`;
  const few = named[0].posts < d.posts / 10 ? " Most posts name no cause, or one that SUKOON does not know." : "";
  return `${first}, in ${share}.${few}`;
}

export default function Dashboard() {
  const [source, setSource] = useState<Source>("checkins");
  const [langs, setLangs] = useState<Lang[]>(Object.keys(LANGS) as Lang[]);
  const [code, setCode] = useState("");
  const [data, setData] = useState<Trends | null>(null);
  const [error, setError] = useState<ApiError | null>(null);

  useEffect(() => {
    const stop = new AbortController();
    trends(source, langs, code, stop.signal).then(
      (d) => (setData(d), setError(null)),
      (e) => {
        if (!stop.signal.aborted) (setData(null), setError(e));
      },
    );
    return () => stop.abort();
  }, [source, langs, code]);

  const toggle = (l: Lang) =>
    setLangs((now) => (now.includes(l) ? (now.length > 1 ? now.filter((x) => x !== l) : now) : [...now, l]));

  return (
    <div className="page">
      <h1>What is weighing on students</h1>
      <div className="filters">
        <fieldset>
          <legend>Data</legend>
          {(Object.keys(SOURCES) as Source[]).map((s) => (
            <label key={s}>
              <input type="radio" name="source" checked={source === s} onChange={() => setSource(s)} /> {SOURCES[s]}
            </label>
          ))}
        </fieldset>
        <fieldset>
          <legend>Language</legend>
          {(Object.keys(LANGS) as Lang[]).map((l) => (
            <label key={l}>
              <input type="checkbox" checked={langs.includes(l)} disabled={langs.length === 1 && langs[0] === l} onChange={() => toggle(l)} />{" "}
              {LANGS[l]}
            </label>
          ))}
        </fieldset>
      </div>

      {source === "demo" && (
        <p className="demo">
          Demo data: public dataset sentences labelled by the rule baseline. They are not from students and say nothing about any
          university. They have no dates, so there is no weekly chart.
        </p>
      )}
      {error?.status === 401 && source === "checkins" ? (
        <form
          className="code"
          onSubmit={(e) => {
            e.preventDefault();
            setCode(String(new FormData(e.currentTarget).get("code")));
          }}
        >
          <label htmlFor="code">Counsellor code</label>
          <input id="code" name="code" type="password" autoComplete="off" required />
          <button className="main">Show student trends</button>
          {code && (
            <p role="alert" className="error">
              That code is not right. Check it with your counselling office.
            </p>
          )}
        </form>
      ) : error ? (
        <p role="alert" className="error">
          {error.message}
        </p>
      ) : !data ? (
        <p role="status">Loading…</p>
      ) : !data.enough ? (
        <p className="empty">
          Nothing to show yet. Trends appear once at least {data.min_group} posts have been counted, so that no single student
          can be picked out. Choose Demo data to see how the dashboard works.
        </p>
      ) : (
        <>
          <p className="headline">{headline(data)}</p>
          <div className="charts">
            <StressKinds group={data.stressor} min={data.min_group} />
            <Bars title="Feeling" group={data.emotion} names={WORRIES} min={data.min_group} />
            <Bars title="Language" group={data.language} names={LANGS} min={data.min_group} />
            {source === "checkins" && <Bars title="Posts by week" group={data.week} min={data.min_group} />}
            <Cross cells={data.cross} min={data.min_group} />
          </div>
          <p className="note">
            Counts are rounded to the nearest {data.round}. One post can appear in more than one group. No text or name is stored.
          </p>
        </>
      )}
    </div>
  );
}
