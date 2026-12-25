export type Lang = "en" | "ru" | "ur";
export type Role = "EXPERIENCER" | "CAUSE" | "TIME" | "PLACE" | "INTENSITY" | "NEG";
export type Span = { start: number; end: number; text: string };
export type Frame = {
  sense: string;
  pred: Span;
  roles: (Span & { role: Role })[];
  concern: boolean;
  stressor: string | null;
};
export type Helpline = { name: string; number: string; hours: string };
export type Result = {
  lang: Lang;
  high_risk: boolean;
  frames: Frame[];
  engine: string;
  message: string | null;
  helplines: Helpline[];
};
export type Group = { rows: { key: string; posts: number }[]; hidden: boolean };
export type Trends =
  | { enough: false; min_group: number }
  | {
      enough: true;
      min_group: number;
      round: number;
      posts: number;
      stressor: Group;
      emotion: Group;
      language: Group;
      week: Group;
      cross: Record<string, Record<string, number>>;
    };

export const LANGS: Record<Lang, string> = { en: "English", ru: "Roman Urdu", ur: "Urdu" };
export const FEELINGS: Record<string, string> = {
  STRESS: "Stress",
  FEAR: "Fear",
  SADNESS: "Sadness",
  ANGER: "Anger",
  DISGUST: "Disgust",
  JOY: "Joy",
  SURPRISE: "Surprise",
};
export const STRESSORS: Record<string, string> = {
  academic: "Studies and exams",
  financial: "Money and fees",
  family: "Family",
  hostel: "Hostel life",
  career: "Jobs and future",
  relationship: "Friends and relationships",
  health: "Health and sleep",
  other: "Something else",
  "not stated": "Not stated",
};

export class ApiError extends Error {
  constructor(public status: number, message: string) {
    super(message);
  }
}

async function call<T>(path: string, init?: RequestInit): Promise<T> {
  let res: Response;
  try {
    res = await fetch(path, init);
  } catch (e) {
    if (e instanceof DOMException && e.name === "AbortError") throw e;
    throw new ApiError(0, "SUKOON's server is not running. Start it with “python -m app.server”, then try again.");
  }
  if (res.ok) return res.json();
  const detail = await res.json().then((b) => b.detail, () => null);
  throw new ApiError(res.status, typeof detail === "string" ? detail : `The server could not do that (error ${res.status}). Try again.`);
}

const post = (text: string): RequestInit => ({
  method: "POST",
  headers: { "Content-Type": "application/json" },
  body: JSON.stringify({ text }),
});

export const analyse = (text: string) => call<Result>("/api/analyse", post(text));
export const checkIn = (text: string) => call<{ counted: unknown }>("/api/checkins", post(text));
export const trends = (source: string, langs: Lang[], code: string, signal: AbortSignal) => {
  const q = new URLSearchParams([["source", source], ...langs.map((l) => ["lang", l])]);
  return call<Trends>(`/api/trends?${q}`, { signal, headers: code ? { "X-Counsellor-Code": code } : {} });
};
