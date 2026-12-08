// @vitest-environment jsdom
import React from "react";
import { cleanup, fireEvent, render, screen, waitFor } from "@testing-library/react";
import { afterEach, describe, expect, it, vi } from "vitest";
import { AuthGate, AuthProvider } from "./AuthContext";
import type { AuthClient, AuthSession } from "./types";

function makeClient(overrides: Partial<AuthClient> = {}): AuthClient {
  const defaultSession: AuthSession = {
    token: "tok-123",
    expires_at: Math.floor(Date.now() / 1000) + 3600,
    remember_me: true,
    user: {
      id: "u1",
      email: "ada@example.com",
      full_name: "Ada Lovelace",
      provider: "local",
    },
  };
  return {
    demo: vi.fn(async()=>({...defaultSession,user:{...defaultSession.user,id:"guest_unit",full_name:"Demo Guest",provider:"demo",is_guest:true}})),
    login: vi.fn(async () => defaultSession),
    register: vi.fn(async (payload) => ({
      ...defaultSession,
      user: {
        ...defaultSession.user,
        email: payload.email,
        full_name: payload.full_name,
      },
    })),
    me: vi.fn(async () => defaultSession.user),
    logout: vi.fn(async () => undefined),
    forgotPassword: vi.fn(async () => ({
      ok: true,
      delivery: "local_only",
      message: "No outbound email server is configured in this local workspace.",
    })),
    googleStatus: vi.fn(async () => ({
      configured: false,
      provider: "google",
      message: "Google OAuth is not configured on this local server.",
    })),
    startGoogleLogin: vi.fn(),
    ...overrides,
  };
}

function mountAuth(client: AuthClient, verifyStoredSession = false, showOverview = false) {
  const result = render(
    <AuthProvider
      client={client}
      initialSession={null}
      initialDemo={false}
      verifyStoredSession={verifyStoredSession}
    >
      <AuthGate>
        {({ user, isDemo, signOut }) => (
          <div>
            <span data-testid="workspace-state">
              {user ? `user:${user.full_name}` : isDemo ? "demo-active" : "anon"}
            </span>
            <button onClick={() => void signOut()}>Sign out</button>
          </div>
        )}
      </AuthGate>
    </AuthProvider>,
  );
  const tab=screen.queryByRole('tab',{name:'Sign in'});
  if(tab&&!showOverview)fireEvent.click(tab);
  return result;
}

afterEach(() => {
  cleanup();
  window.sessionStorage.clear();
  window.localStorage.clear();
  window.history.replaceState({}, "", "/");
  vi.clearAllMocks();
});

describe("CognixRoute authentication UI", () => {
  it("defaults to public Overview and preserves the existing sign-in controls", () => {
    const client=makeClient();mountAuth(client,false,true);
    expect(screen.getByRole('tab',{name:'Overview'}).getAttribute('aria-selected')).toBe('true');
    expect(screen.getByText('Intelligence that adapts.')).toBeTruthy();
    expect(screen.getByRole('heading',{name:'About CognixRoute'})).toBeTruthy();
    expect(screen.queryByText('Live Camera Intelligence')).toBeNull();
    expect(screen.queryByRole('heading',{name:'Image analysis'})).toBeNull();
    fireEvent.click(screen.getByRole('tab',{name:'Sign in'}));
    expect(screen.getByRole('heading',{name:'Welcome'})).toBeTruthy();
    for(const name of ['Sign In','Continue with Google','Create Account'])expect(screen.getByRole('button',{name})).toBeTruthy();
    expect(screen.queryByRole('button',{name:/Explore Demo Workspace/i})).toBeNull();
  });

  it("keeps entered values and the architecture mounted while tabs change",()=>{
    mountAuth(makeClient());
    const architecture=screen.getByRole('figure',{name:'Conceptual adaptive AI routing architecture'});
    fireEvent.change(screen.getByLabelText('Email'),{target:{value:'ada@example.com'}});
    fireEvent.click(screen.getByRole('tab',{name:'Overview'}));
    fireEvent.keyDown(screen.getByRole('tab',{name:'Overview'}),{key:'ArrowRight'});
    expect((screen.getByLabelText('Email') as HTMLInputElement).value).toBe('ada@example.com');
    expect(screen.getByRole('figure',{name:'Conceptual adaptive AI routing architecture'})).toBe(architecture);
  });

  it("toggles password visibility and validates login form before submit", async () => {
    const client = makeClient();
    mountAuth(client);

    const pwInput = screen.getByLabelText("Password") as HTMLInputElement;
    expect(pwInput.type).toBe("password");
    fireEvent.click(screen.getByRole("button", { name: "Show password" }));
    expect(pwInput.type).toBe("text");

    fireEvent.click(screen.getByRole("button", { name: "Sign In" }));
    expect(screen.getByRole("alert").textContent).toContain("Enter your email address.");
    expect(client.login).not.toHaveBeenCalled();

    fireEvent.change(screen.getByLabelText("Email"), {
      target: { value: "ada@example.com" },
    });
    fireEvent.change(pwInput, { target: { value: "password123" } });
    fireEvent.click(screen.getByRole("button", { name: "Sign In" }));

    await waitFor(() =>
      expect(screen.getByTestId("workspace-state").textContent).toBe("user:Ada Lovelace"),
    );
    expect(client.login).toHaveBeenCalledWith({
      email: "ada@example.com",
      password: "password123",
      remember_me: true,
    });
  });

  it("switches to Create Account, validates matching passwords, and registers", async () => {
    const client = makeClient();
    mountAuth(client);

    fireEvent.click(screen.getByRole("button", { name: "Create Account" }));
    expect(screen.getByLabelText("Full Name")).toBeTruthy();
    expect(screen.getByLabelText("Confirm Password")).toBeTruthy();

    fireEvent.change(screen.getByLabelText("Full Name"), {
      target: { value: "Grace Hopper" },
    });
    fireEvent.change(screen.getByLabelText("Email"), {
      target: { value: "grace@example.com" },
    });
    fireEvent.change(screen.getByLabelText("Password"), {
      target: { value: "compiler123" },
    });
    fireEvent.change(screen.getByLabelText("Confirm Password"), {
      target: { value: "mismatch123" },
    });
    fireEvent.click(screen.getByRole("button", { name: "Create Account" }));
    expect(screen.getByRole("alert").textContent).toContain("Passwords do not match.");

    fireEvent.change(screen.getByLabelText("Confirm Password"), {
      target: { value: "compiler123" },
    });
    fireEvent.click(screen.getByRole("button", { name: "Create Account" }));

    await waitFor(() =>
      expect(screen.getByTestId("workspace-state").textContent).toBe("user:Grace Hopper"),
    );
    expect(client.register).toHaveBeenCalledTimes(1);
  });

  it("launches official Google OAuth when configured and shows status otherwise", async () => {
    const unconfigured = makeClient();
    mountAuth(unconfigured);

    fireEvent.click(screen.getByRole("button", { name: "Continue with Google" }));
    await waitFor(() =>
      expect(screen.getByRole("alert").textContent).toContain("Google OAuth is not configured"),
    );
    cleanup();

    const configured = makeClient({
      googleStatus: vi.fn(async () => ({
        configured: true,
        provider: "google",
        login_url: "/api/auth/google/login",
        message: "Google OAuth is configured on this server.",
      })),
    });
    mountAuth(configured);
    fireEvent.click(screen.getByRole("button", { name: "Continue with Google" }));
    await waitFor(() => expect(configured.startGoogleLogin).toHaveBeenCalledWith(true));
  });

  it("restores cookie session across reloads and surfaces OAuth redirect errors", async () => {
    const restored = makeClient();
    mountAuth(restored, true);
    await waitFor(() =>
      expect(screen.getByTestId("workspace-state").textContent).toBe("user:Ada Lovelace"),
    );
    cleanup();

    window.history.replaceState({}, "", "/?auth_error=Google+sign-in+was+cancelled.");
    const loggedOut = makeClient({ me: vi.fn(async () => null) });
    mountAuth(loggedOut, true);
    await waitFor(() =>
      expect(screen.getByRole("alert").textContent).toContain("Google sign-in was cancelled."),
    );
    expect(window.location.search).toBe("");
  });

  it("supports Forgot password and legal modals without a demo entry", async () => {
    const client = makeClient();
    mountAuth(client);

    fireEvent.click(screen.getByRole("button", { name: "Privacy Policy" }));
    expect(screen.getByRole("dialog", { name: "Privacy Policy" })).toBeTruthy();
    fireEvent.click(screen.getByRole("button", { name: "Close dialog" }));

    fireEvent.click(screen.getByRole("button", { name: "Forgot password?" }));
    fireEvent.change(screen.getByLabelText("Email"), {
      target: { value: "ada@example.com" },
    });
    fireEvent.click(screen.getByRole("button", { name: "Send Reset Instructions" }));
    await waitFor(() =>
      expect(screen.getByRole("status").textContent).toContain("No outbound email server"),
    );

    expect(screen.queryByRole("button", {name:/Explore Demo Workspace/i})).toBeNull();
  });
});

