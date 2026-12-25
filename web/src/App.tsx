import { useEffect, useState } from "react";
import CheckIn from "./CheckIn";
import Dashboard from "./Dashboard";

const PAGES = { "": "Check in", dashboard: "Counsellor dashboard" } as const;
type Page = keyof typeof PAGES;

const current = (): Page => (location.hash === "#/dashboard" ? "dashboard" : "");

export default function App() {
  const [page, setPage] = useState<Page>(current);
  useEffect(() => {
    const update = () => setPage(current());
    addEventListener("hashchange", update);
    return () => removeEventListener("hashchange", update);
  }, []);
  useEffect(() => {
    document.title = `${PAGES[page]} | SUKOON`;
  }, [page]);

  return (
    <>
      <div className="tiles" aria-hidden="true" />
      <header className="top">
        <a className="brand" href="#/">
          SUKOON <span lang="ur">سکون</span>
        </a>
        <nav aria-label="Pages">
          {(Object.keys(PAGES) as Page[]).map((p) => (
            <a key={p} href={`#/${p}`} aria-current={p === page ? "page" : undefined}>
              {PAGES[p]}
            </a>
          ))}
        </nav>
      </header>
      {/* Both pages stay mounted so a half-written text is not lost when switching. */}
      <main hidden={page !== ""}>
        <CheckIn />
      </main>
      <main hidden={page !== "dashboard"}>{page === "dashboard" && <Dashboard />}</main>
    </>
  );
}
