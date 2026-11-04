// Small typed client for the Safe Guard API. Requests go to relative /api paths (the dev
// server proxies them; in production the API serves the web app or VITE_API_BASE_URL is set)
// and carry the session cookie.
import type {
  CaregiverIn,
  CaregiverOut,
  CaregiverPatch,
  EventOut,
  EventPage,
  EventReview,
  Health,
  Me,
  ModelInfo,
  ReplayClip,
  ReviewStatus,
  SessionClosed,
  SessionIn,
  SessionOut,
  SettingsIn,
  SettingsOut,
  Skeleton,
  TestResult,
} from "./types";

export const API_BASE: string = (import.meta.env.VITE_API_BASE_URL as string | undefined) ?? "";

export class ApiError extends Error {
  readonly status: number;
  constructor(status: number, message: string) {
    super(message);
    this.name = "ApiError";
    this.status = status;
  }
}

async function request<T>(method: string, path: string, body?: unknown): Promise<T> {
  const res = await fetch(`${API_BASE}${path}`, {
    method,
    credentials: "include",
    headers: body === undefined ? undefined : { "Content-Type": "application/json" },
    body: body === undefined ? undefined : JSON.stringify(body),
  });
  if (!res.ok) {
    let detail = res.statusText;
    try {
      const data = (await res.json()) as { detail?: unknown };
      if (typeof data.detail === "string") detail = data.detail;
      else if (Array.isArray(data.detail)) detail = "invalid input";
    } catch {
      // not JSON
    }
    throw new ApiError(res.status, detail || `HTTP ${res.status}`);
  }
  if (res.status === 204) return undefined as T;
  return (await res.json()) as T;
}

export interface EventFilters {
  review_status?: ReviewStatus;
  since?: string;
  until?: string;
  limit?: number;
  offset?: number;
}

function query(params: Record<string, string | number | undefined>): string {
  const q = new URLSearchParams();
  for (const [k, v] of Object.entries(params)) if (v !== undefined && v !== "") q.set(k, String(v));
  const s = q.toString();
  return s ? `?${s}` : "";
}

export const api = {
  health: () => request<Health>("GET", "/api/health"),
  login: (email: string, password: string) =>
    request<Me>("POST", "/api/auth/login", { email, password }),
  logout: () => request<void>("POST", "/api/auth/logout"),
  me: () => request<Me>("GET", "/api/auth/me"),
  model: () => request<ModelInfo>("GET", "/api/model"),
  createSession: (body: SessionIn) => request<SessionOut>("POST", "/api/sessions", body),
  closeSession: (id: string) =>
    request<SessionClosed>("DELETE", `/api/sessions/${encodeURIComponent(id)}`),
  replayClips: () => request<ReplayClip[]>("GET", "/api/replay-clips"),
  events: (f: EventFilters = {}) => request<EventPage>("GET", `/api/events${query({ ...f })}`),
  event: (id: number) => request<EventOut>("GET", `/api/events/${id}`),
  skeleton: (id: number) => request<Skeleton>("GET", `/api/events/${id}/skeleton`),
  review: (id: number, body: EventReview) => request<EventOut>("PATCH", `/api/events/${id}`, body),
  settings: () => request<SettingsOut>("GET", "/api/settings"),
  saveSettings: (body: SettingsIn) => request<SettingsOut>("PUT", "/api/settings", body),
  caregivers: () => request<CaregiverOut[]>("GET", "/api/caregivers"),
  addCaregiver: (body: CaregiverIn) => request<CaregiverOut>("POST", "/api/caregivers", body),
  updateCaregiver: (id: number, body: CaregiverPatch) =>
    request<CaregiverOut>("PATCH", `/api/caregivers/${id}`, body),
  deleteCaregiver: (id: number) => request<void>("DELETE", `/api/caregivers/${id}`),
  testNotification: () => request<TestResult[]>("POST", "/api/notifications/test"),
};

/** WebSocket URL for a stream path such as /api/sessions/<id>/stream. */
export function wsUrl(path: string): string {
  const base = API_BASE || window.location.origin;
  const url = new URL(path, base);
  url.protocol = url.protocol === "https:" ? "wss:" : "ws:";
  return url.toString();
}
