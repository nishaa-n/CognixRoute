import React, { createContext, useContext, useEffect, useState } from "react";
import {
  defaultAuthClient,
  loadDemoFlag,
  loadStoredSession,
  saveDemoFlag,
  saveStoredSession,
} from "./authClient";
import { AuthScreen } from "./AuthScreen";
import type {
  AuthClient,
  AuthMode,
  AuthSession,
  AuthUser,
  ForgotPasswordResponse,
  GoogleStatus,
  LoginPayload,
  RegisterPayload,
} from "./types";

export interface AuthContextValue {
  user: AuthUser | null;
  session: AuthSession | null;
  isAuthenticated: boolean;
  isDemo: boolean;
  isChecking: boolean;
  authMode: AuthMode;
  oauthError: string;
  clearOauthError: () => void;
  setAuthMode: (mode: AuthMode) => void;
  login: (payload: LoginPayload) => Promise<AuthSession>;
  register: (payload: RegisterPayload) => Promise<AuthSession>;
  forgotPassword: (email: string) => Promise<ForgotPasswordResponse>;
  checkGoogleAuth: () => Promise<GoogleStatus>;
  startGoogleLogin: (rememberMe?: boolean) => void;
  enterDemo: () => Promise<void>;
  signOut: () => Promise<void>;
  openAuth: (mode?: AuthMode) => void;
}

const AuthContext = createContext<AuthContextValue | null>(null);

export interface AuthProviderProps {
  children: React.ReactNode;
  client?: AuthClient;
  initialSession?: AuthSession | null;
  initialDemo?: boolean;
  verifyStoredSession?: boolean;
}

function consumeUrlAuthError(): string {
  if (typeof window === "undefined") return "";
  try {
    const url = new URL(window.location.href);
    const err = url.searchParams.get("auth_error") || "";
    if (err) {
      url.searchParams.delete("auth_error");
      const nextUrl =
        url.pathname + (url.search ? url.search : "") + url.hash;
      window.history.replaceState({}, "", nextUrl);
    }
    return err;
  } catch {
    return "";
  }
}

export function AuthProvider({
  children,
  client = defaultAuthClient,
  initialSession,
  initialDemo,
  verifyStoredSession = true,
}: AuthProviderProps) {
  const [session, setSession] = useState<AuthSession | null>(() =>
    initialSession !== undefined ? initialSession : loadStoredSession(),
  );
  const [isDemo, setIsDemo] = useState<boolean>(() =>
    initialDemo !== undefined ? initialDemo : loadDemoFlag(),
  );
  const [authMode, setAuthMode] = useState<AuthMode>("login");
  const [oauthError, setOauthError] = useState<string>(() =>
    consumeUrlAuthError(),
  );
  const [isChecking, setIsChecking] = useState<boolean>(() =>
    Boolean(verifyStoredSession),
  );

  useEffect(() => {
    if (!verifyStoredSession) {
      setIsChecking(false);
      return;
    }
    let active = true;
    client
      .me(session?.token)
      .then((verifiedUser) => {
        if (!active) return;
        if (verifiedUser) {
          saveDemoFlag(Boolean(verifiedUser.is_guest));
          setIsDemo(Boolean(verifiedUser.is_guest));
          const updated: AuthSession = {
            token: session?.token || "",
            expires_at:
              verifiedUser.expires_at ??
              session?.expires_at ??
              Math.floor(Date.now() / 1000) + 24 * 3600,
            remember_me:
              verifiedUser.remember_me ?? session?.remember_me ?? true,
            user: verifiedUser,
          };
          setSession(updated);
          saveStoredSession(updated);
        } else {
          setSession(null);
          saveStoredSession(null);
        }
      })
      .finally(() => {
        if (active) setIsChecking(false);
      });
    return () => {
      active = false;
    };
  }, []);

  useEffect(()=>{
    const expire=()=>{saveStoredSession(null);saveDemoFlag(false);setSession(null);setIsDemo(false);setAuthMode("login");setOauthError("Your session expired. Please sign in again.");};
    window.addEventListener("cr-session-expired",expire);
    return()=>window.removeEventListener("cr-session-expired",expire);
  },[]);

  async function login(payload: LoginPayload): Promise<AuthSession> {
    const next = await client.login(payload);
    saveDemoFlag(false);
    setIsDemo(false);
    setOauthError("");
    saveStoredSession(next);
    setSession(next);
    return next;
  }

  async function register(payload: RegisterPayload): Promise<AuthSession> {
    const next = await client.register(payload);
    saveDemoFlag(false);
    setIsDemo(false);
    setOauthError("");
    saveStoredSession(next);
    setSession(next);
    return next;
  }

  async function forgotPassword(
    email: string,
  ): Promise<ForgotPasswordResponse> {
    return client.forgotPassword(email);
  }

  async function checkGoogleAuth(): Promise<GoogleStatus> {
    return client.googleStatus();
  }

  function startGoogleLogin(rememberMe = true) {
    saveDemoFlag(false);
    setIsDemo(false);
    setOauthError("");
    if (client.startGoogleLogin) {
      client.startGoogleLogin(rememberMe);
    }
  }

  async function enterDemo() {
    const demo=client.demo || defaultAuthClient.demo;
    if(!demo)throw new Error('Guest workspace is unavailable');
    const next=await demo();
    saveDemoFlag(true);
    setIsDemo(true);
    setOauthError('');
    saveStoredSession(next);
    setSession(next);
  }

  async function signOut() {
    await client.logout(session?.token);
    saveStoredSession(null);
    saveDemoFlag(false);
    setSession(null);
    setIsDemo(false);
    setOauthError("");
    setAuthMode("login");
  }

  function openAuth(mode: AuthMode = "login") {
    saveDemoFlag(false);
    setIsDemo(false);
    setAuthMode(mode);
  }

  return (
    <AuthContext.Provider
      value={{
        user: session?.user ?? null,
        session,
        isAuthenticated: Boolean(session?.user),
        isDemo,
        isChecking,
        authMode,
        oauthError,
        clearOauthError: () => setOauthError(""),
        setAuthMode,
        login,
        register,
        forgotPassword,
        checkGoogleAuth,
        startGoogleLogin,
        enterDemo,
        signOut,
        openAuth,
      }}
    >
      {children}
    </AuthContext.Provider>
  );
}

export function useAuth(): AuthContextValue {
  const ctx = useContext(AuthContext);
  if (!ctx) {
    throw new Error("useAuth must be used inside an AuthProvider");
  }
  return ctx;
}

export interface AuthGateProps {
  children:
    | React.ReactNode
    | ((auth: AuthContextValue) => React.ReactNode);
  brandName?: string;
}

export function AuthGate({ children, brandName }: AuthGateProps) {
  const auth = useAuth();

  if (auth.isChecking) {
    return (
      <div className="cr-auth-shell cr-auth-loading" role="status">
        <div className="cr-auth-spinner" aria-hidden="true" />
        <span>Restoring CognixRoute session…</span>
      </div>
    );
  }

  if (!auth.isAuthenticated) {
    return <AuthScreen brandName={brandName} />;
  }

  return (
    <>
      {typeof children === "function" ? children(auth) : children}
    </>
  );
}
