import type {
  AuthClient,
  AuthSession,
  AuthUser,
  ForgotPasswordResponse,
  GoogleStatus,
  LoginPayload,
  RegisterPayload,
} from "./types";

const SESSION_STORAGE_KEY = "cr-auth-session";
const DEMO_STORAGE_KEY = "cr-auth-demo";
const API_KEY_STORAGE_KEY = "nr-token";

function baseHeaders(token?: string): Record<string, string> {
  const headers: Record<string, string> = {};
  if (typeof window !== "undefined") {
    const apiKey = window.sessionStorage.getItem(API_KEY_STORAGE_KEY);
    if (apiKey) headers["X-API-Key"] = apiKey;
  }
  if (token) {
    headers["Authorization"] = `Bearer ${token}`;
  }
  return headers;
}

async function authRequest<T>(
  path: string,
  options: {
    method?: string;
    body?: unknown;
    token?: string;
  } = {},
): Promise<T> {
  const headers = baseHeaders(options.token);
  if (options.body !== undefined) {
    headers["Content-Type"] = "application/json";
  }

  const response = await fetch(`/api/auth${path}`, {
    method: options.method || (options.body !== undefined ? "POST" : "GET"),
    headers,
    credentials: "include",
    body: options.body !== undefined ? JSON.stringify(options.body) : undefined,
  });

  if (!response.ok) {
    let message = `Authentication request failed (HTTP ${response.status})`;
    const raw = await response.text();
    try {
      const parsed = JSON.parse(raw);
      if (typeof parsed?.detail === "string") {
        message = parsed.detail;
      } else if (Array.isArray(parsed?.detail)) {
        message = parsed.detail
          .map((item: { msg?: string }) => item?.msg || "Invalid input")
          .join("; ");
      } else if (typeof parsed?.message === "string") {
        message = parsed.message;
      }
    } catch {
      if (raw.trim()) message = raw.trim();
    }
    throw new Error(message);
  }

  return (await response.json()) as T;
}

export function createAuthClient(): AuthClient {
  return {
    demo: () => authRequest<AuthSession>("/demo", {method:"POST"}),
    login: (payload: LoginPayload) =>
      authRequest<AuthSession>("/login", { method: "POST", body: payload }),

    register: (payload: RegisterPayload) =>
      authRequest<AuthSession>("/register", { method: "POST", body: payload }),

    me: async (token?: string): Promise<AuthUser | null> => {
      try {
        const res = await authRequest<{ authenticated: boolean; user: AuthUser }>(
          "/me",
          { method: "GET", token },
        );
        return res.authenticated ? res.user : null;
      } catch {
        return null;
      }
    },

    logout: async (token?: string): Promise<void> => {
      await authRequest("/logout", { method: "POST", token });
    },

    forgotPassword: (email: string) =>
      authRequest<ForgotPasswordResponse>("/forgot-password", {
        method: "POST",
        body: { email },
      }),

    googleStatus: () =>
      authRequest<GoogleStatus>("/google/status", { method: "GET" }),

    startGoogleLogin: (rememberMe: boolean) => {
      if (typeof window === "undefined") return;
      const params = new URLSearchParams({
        remember_me: rememberMe ? "1" : "0",
        next: "/",
        origin: window.location.origin,
      });
      window.location.assign(`/api/auth/google/login?${params.toString()}`);
    },
  };
}

export const defaultAuthClient = createAuthClient();

// Sessions are deliberately cookie-only: no bearer credential is readable by JavaScript.
export function loadStoredSession(): AuthSession | null {
  saveStoredSession(null);
  return null;
}
export function getSessionToken(): null { return null; }
export function saveStoredSession(_session: AuthSession | null): void {
  if(typeof window === "undefined")return;
  window.localStorage.removeItem(SESSION_STORAGE_KEY);
  window.sessionStorage.removeItem(SESSION_STORAGE_KEY);
}

export function loadDemoFlag(): boolean {
  if (typeof window === "undefined") return false;
  return window.sessionStorage.getItem(DEMO_STORAGE_KEY) === "1";
}

export function saveDemoFlag(active: boolean): void {
  if (typeof window === "undefined") return;
  if (active) {
    window.sessionStorage.setItem(DEMO_STORAGE_KEY, "1");
  } else {
    window.sessionStorage.removeItem(DEMO_STORAGE_KEY);
  }
}
