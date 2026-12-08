import React, { useEffect, useState } from "react";
import {
  AlertCircle,
  ArrowLeft,
  CheckCircle2,
  Eye,
  EyeOff,
  Lock,
  LogIn,
  Mail,
  ShieldCheck,
  User,
  UserPlus,
  X,
} from "lucide-react";
import { useAuth } from "./AuthContext";
import { CognixRouteShowcase } from "./CognixRouteShowcase";
import type { AuthMode } from "./types";
import "./auth.css";
import "./landing.css";
import { PublicOverview } from "./PublicOverview";

function GoogleGlyph() {
  return (
    <svg viewBox="0 0 24 24" width="18" height="18" aria-hidden="true">
      <path
        fill="#EA4335"
        d="M12 10.2v3.92h5.46c-.24 1.26-.96 2.33-2.04 3.04l3.3 2.56c1.92-1.77 3.03-4.38 3.03-7.48 0-.72-.06-1.42-.19-2.04H12z"
      />
      <path
        fill="#34A853"
        d="M12 22c2.75 0 5.06-.91 6.75-2.48l-3.3-2.56c-.91.61-2.08.98-3.45.98-2.65 0-4.9-1.79-5.7-4.2H2.89v2.64A10 10 0 0 0 12 22z"
      />
      <path
        fill="#4A90E2"
        d="M6.3 13.74A6.01 6.01 0 0 1 6 12c0-.6.11-1.19.3-1.74V7.62H2.89A10 10 0 0 0 2 12c0 1.61.39 3.14 1.09 4.38l3.21-2.64z"
      />
      <path
        fill="#FBBC05"
        d="M12 6.06c1.5 0 2.84.52 3.9 1.53l2.92-2.92C17.05 2.99 14.74 2 12 2a10 10 0 0 0-9.11 5.62l3.41 2.64c.8-2.41 3.05-4.2 5.7-4.2z"
      />
    </svg>
  );
}

export interface AuthScreenProps {
  brandName?: string;
  initialMode?: AuthMode;
  onGoogleAuth?: () => Promise<void> | void;
}

export function AuthScreen({
  brandName = "CognixRoute",
  initialMode,
  onGoogleAuth,
}: AuthScreenProps) {
  const auth = useAuth();
  const mode = auth.authMode;
  const [activeTab,setActiveTab]=useState<'overview'|'signin'>(()=>initialMode||auth.oauthError?'signin':'overview');
  useEffect(()=>{if(mode!=='login'||auth.oauthError)setActiveTab('signin');},[mode,auth.oauthError]);
  function tabKey(event:React.KeyboardEvent<HTMLButtonElement>){
    if(!['ArrowLeft','ArrowRight','Home','End'].includes(event.key))return;
    event.preventDefault();
    const next=event.key==='Home'?'overview':event.key==='End'?'signin':activeTab==='overview'?'signin':'overview';
    setActiveTab(next);document.getElementById('cr-tab-'+next)?.focus();
  }


  const [fullName, setFullName] = useState("");
  const [email, setEmail] = useState("");
  const [password, setPassword] = useState("");
  const [confirmPassword, setConfirmPassword] = useState("");
  const [rememberMe, setRememberMe] = useState(true);
  const [showPassword, setShowPassword] = useState(false);
  const [showConfirmPassword, setShowConfirmPassword] = useState(false);

  const [submitting, setSubmitting] = useState(false);
  const [error, setError] = useState("");
  const [statusMessage, setStatusMessage] = useState("");
  const [legalDialog, setLegalDialog] = useState<"privacy" | "terms" | null>(
    null,
  );

  useEffect(() => {
    if (initialMode) auth.setAuthMode(initialMode);
  }, [initialMode]);

  useEffect(() => {
    if (auth.oauthError) {
      setError(auth.oauthError);
      auth.clearOauthError();
    }
  }, [auth.oauthError]);

  function switchMode(nextMode: AuthMode) {
    setError("");
    setStatusMessage("");
    setShowPassword(false);
    setShowConfirmPassword(false);
    auth.setAuthMode(nextMode);
  }

  function validateEmail(value: string): string | null {
    const trimmed = value.trim();
    if (!trimmed) return "Enter your email address.";
    if (!/^[^@\s]+@[^@\s]+\.[^@\s]+$/.test(trimmed)) {
      return "Enter a valid email address.";
    }
    return null;
  }

  async function handleLoginSubmit(e: React.FormEvent) {
    e.preventDefault();
    setError("");
    setStatusMessage("");

    const emailErr = validateEmail(email);
    if (emailErr) return setError(emailErr);
    if (!password) return setError("Enter your password.");

    setSubmitting(true);
    try {
      await auth.login({
        email: email.trim(),
        password,
        remember_me: rememberMe,
      });
    } catch (err) {
      setError((err as Error).message || "Unable to sign in.");
    } finally {
      setSubmitting(false);
    }
  }

  async function handleRegisterSubmit(e: React.FormEvent) {
    e.preventDefault();
    setError("");
    setStatusMessage("");

    if (!fullName.trim()) return setError("Enter your full name.");
    const emailErr = validateEmail(email);
    if (emailErr) return setError(emailErr);
    if (password.length < 8) {
      return setError("Password must be at least 8 characters long.");
    }
    if (password !== confirmPassword) {
      return setError("Passwords do not match.");
    }

    setSubmitting(true);
    try {
      await auth.register({
        full_name: fullName.trim(),
        email: email.trim(),
        password,
        remember_me: rememberMe,
      });
    } catch (err) {
      setError((err as Error).message || "Unable to create account.");
    } finally {
      setSubmitting(false);
    }
  }

  async function handleForgotSubmit(e: React.FormEvent) {
    e.preventDefault();
    setError("");
    setStatusMessage("");

    const emailErr = validateEmail(email);
    if (emailErr) return setError(emailErr);

    setSubmitting(true);
    try {
      const res = await auth.forgotPassword(email.trim());
      setStatusMessage(res.message);
    } catch (err) {
      setError((err as Error).message || "Unable to process password reset.");
    } finally {
      setSubmitting(false);
    }
  }

  async function handleGoogleClick() {
    setError("");
    setStatusMessage("");
    if (onGoogleAuth) {
      setSubmitting(true);
      try {
        await onGoogleAuth();
      } catch (err) {
        setError((err as Error).message || "Google sign-in failed.");
      } finally {
        setSubmitting(false);
      }
      return;
    }

    setSubmitting(true);
    try {
      const status = await auth.checkGoogleAuth();
      if (status.configured) {
        auth.startGoogleLogin(rememberMe);
        return;
      }
      setError(status.message);
    } catch {
      setError(
        "Google OAuth requires server OAuth credentials. Sign in with email and password.",
      );
    } finally {
      setSubmitting(false);
    }
  }

  const passwordLongEnough = password.length >= 8;
  const passwordsMatch =
    confirmPassword.length > 0 && password === confirmPassword;

  return (
    <div className="cr-auth-shell cr-public-landing">
      <main className="cr-auth-container">
        <CognixRouteShowcase brandName={brandName} />

        <section className="cr-landing-panel" aria-label="Explore CognixRoute and sign in">
          <nav className="cr-landing-tabs" role="tablist" aria-label="Public landing navigation">
            <button id="cr-tab-overview" type="button" role="tab" aria-selected={activeTab==='overview'} aria-controls="cr-panel-overview" tabIndex={activeTab==='overview'?0:-1} onClick={()=>setActiveTab('overview')} onKeyDown={tabKey}>Overview</button>
            <button id="cr-tab-signin" type="button" role="tab" aria-selected={activeTab==='signin'} aria-controls="cr-panel-signin" tabIndex={activeTab==='signin'?0:-1} onClick={()=>setActiveTab('signin')} onKeyDown={tabKey}>Sign in</button>
          </nav>
          <div id="cr-panel-overview" role="tabpanel" aria-labelledby="cr-tab-overview" hidden={activeTab!=='overview'} className="cr-landing-content"><PublicOverview onSignIn={()=>setActiveTab('signin')}/></div>
          <div id="cr-panel-signin" role="tabpanel" aria-labelledby="cr-tab-signin" hidden={activeTab!=='signin'} className="cr-landing-content">
        <section
          className="cr-auth-card"
          aria-label={
            mode === "login"
              ? "Sign in"
              : mode === "register"
                ? "Create account"
                : "Reset password"
          }
        >
          <div className="cr-card-header">
            {mode === "login" && (
              <>
                <h1>Welcome</h1>
                <p>Sign in to your {brandName} workspace</p>
              </>
            )}
            {mode === "register" && (
              <>
                <h1>
                  Create <span>Account</span>
                </h1>
                <p>Create your {brandName} workspace</p>
              </>
            )}
            {mode === "forgot" && (
              <>
                <h1>
                  Reset <span>Password</span>
                </h1>
                <p>Recover access to your {brandName} workspace</p>
              </>
            )}
          </div>

          {error && (
            <div className="cr-auth-alert cr-auth-alert-error" role="alert">
              <AlertCircle size={17} />
              <span>{error}</span>
            </div>
          )}

          {statusMessage && (
            <div className="cr-auth-alert cr-auth-alert-info" role="status">
              <CheckCircle2 size={17} />
              <span>{statusMessage}</span>
            </div>
          )}

          {mode === "login" && (
            <form className="cr-auth-form" onSubmit={handleLoginSubmit} noValidate>
              <div className="cr-field">
                <label htmlFor="cr-login-email">
                  <Mail size={15} />
                  <span>Email</span>
                </label>
                <div className="cr-input-wrap">
                  <input
                    id="cr-login-email"
                    type="email"
                    autoComplete="email"
                    placeholder="Enter your email"
                    value={email}
                    onChange={(e) => setEmail(e.target.value)}
                    disabled={submitting}
                    required
                  />
                </div>
              </div>

              <div className="cr-field">
                <label htmlFor="cr-login-password">
                  <Lock size={15} />
                  <span>Password</span>
                </label>
                <div className="cr-input-wrap">
                  <input
                    id="cr-login-password"
                    type={showPassword ? "text" : "password"}
                    autoComplete="current-password"
                    placeholder="Enter your password"
                    value={password}
                    onChange={(e) => setPassword(e.target.value)}
                    disabled={submitting}
                    required
                  />
                  <button
                    type="button"
                    className="cr-eye-btn"
                    onClick={() => setShowPassword((v) => !v)}
                    aria-label={showPassword ? "Hide password" : "Show password"}
                  >
                    {showPassword ? <EyeOff size={17} /> : <Eye size={17} />}
                  </button>
                </div>
              </div>

              <div className="cr-form-options">
                <label className="cr-checkbox">
                  <input
                    type="checkbox"
                    checked={rememberMe}
                    onChange={(e) => setRememberMe(e.target.checked)}
                    disabled={submitting}
                  />
                  <span>Remember me</span>
                </label>
                <button
                  type="button"
                  className="cr-link-btn"
                  onClick={() => switchMode("forgot")}
                >
                  Forgot password?
                </button>
              </div>

              <button
                type="submit"
                className="cr-primary-btn"
                disabled={submitting}
              >
                <LogIn size={18} />
                <span>{submitting ? "Signing in…" : "Sign In"}</span>
              </button>
            </form>
          )}

          {mode === "register" && (
            <form
              className="cr-auth-form"
              onSubmit={handleRegisterSubmit}
              noValidate
            >
              <div className="cr-field">
                <label htmlFor="cr-register-name">
                  <User size={15} />
                  <span>Full Name</span>
                </label>
                <div className="cr-input-wrap">
                  <input
                    id="cr-register-name"
                    type="text"
                    autoComplete="name"
                    placeholder="Enter your full name"
                    value={fullName}
                    onChange={(e) => setFullName(e.target.value)}
                    disabled={submitting}
                    required
                  />
                </div>
              </div>

              <div className="cr-field">
                <label htmlFor="cr-register-email">
                  <Mail size={15} />
                  <span>Email</span>
                </label>
                <div className="cr-input-wrap">
                  <input
                    id="cr-register-email"
                    type="email"
                    autoComplete="email"
                    placeholder="Enter your email"
                    value={email}
                    onChange={(e) => setEmail(e.target.value)}
                    disabled={submitting}
                    required
                  />
                </div>
              </div>

              <div className="cr-field">
                <label htmlFor="cr-register-password">
                  <Lock size={15} />
                  <span>Password</span>
                </label>
                <div className="cr-input-wrap">
                  <input
                    id="cr-register-password"
                    type={showPassword ? "text" : "password"}
                    autoComplete="new-password"
                    placeholder="Create a password (8+ characters)"
                    value={password}
                    onChange={(e) => setPassword(e.target.value)}
                    disabled={submitting}
                    required
                  />
                  <button
                    type="button"
                    className="cr-eye-btn"
                    onClick={() => setShowPassword((v) => !v)}
                    aria-label={showPassword ? "Hide password" : "Show password"}
                  >
                    {showPassword ? <EyeOff size={17} /> : <Eye size={17} />}
                  </button>
                </div>
                {password.length > 0 && (
                  <small
                    className={
                      passwordLongEnough ? "cr-hint-valid" : "cr-hint-muted"
                    }
                  >
                    {passwordLongEnough
                      ? "Password meets minimum 8-character requirement"
                      : `${8 - password.length} more character${8 - password.length === 1 ? "" : "s"} required`}
                  </small>
                )}
              </div>

              <div className="cr-field">
                <label htmlFor="cr-register-confirm">
                  <ShieldCheck size={15} />
                  <span>Confirm Password</span>
                </label>
                <div className="cr-input-wrap">
                  <input
                    id="cr-register-confirm"
                    type={showConfirmPassword ? "text" : "password"}
                    autoComplete="new-password"
                    placeholder="Confirm your password"
                    value={confirmPassword}
                    onChange={(e) => setConfirmPassword(e.target.value)}
                    disabled={submitting}
                    required
                  />
                  <button
                    type="button"
                    className="cr-eye-btn"
                    onClick={() => setShowConfirmPassword((v) => !v)}
                    aria-label={
                      showConfirmPassword
                        ? "Hide confirm password"
                        : "Show confirm password"
                    }
                  >
                    {showConfirmPassword ? (
                      <EyeOff size={17} />
                    ) : (
                      <Eye size={17} />
                    )}
                  </button>
                </div>
                {confirmPassword.length > 0 && (
                  <small
                    className={
                      passwordsMatch ? "cr-hint-valid" : "cr-hint-error"
                    }
                  >
                    {passwordsMatch
                      ? "Passwords match"
                      : "Passwords do not match"}
                  </small>
                )}
              </div>

              <div className="cr-form-options">
                <label className="cr-checkbox">
                  <input
                    type="checkbox"
                    checked={rememberMe}
                    onChange={(e) => setRememberMe(e.target.checked)}
                    disabled={submitting}
                  />
                  <span>Remember me</span>
                </label>
              </div>

              <button
                type="submit"
                className="cr-primary-btn"
                disabled={submitting}
              >
                <UserPlus size={18} />
                <span>{submitting ? "Creating account…" : "Create Account"}</span>
              </button>
            </form>
          )}

          {mode === "forgot" && (
            <form className="cr-auth-form" onSubmit={handleForgotSubmit} noValidate>
              <div className="cr-field">
                <label htmlFor="cr-forgot-email">
                  <Mail size={15} />
                  <span>Email</span>
                </label>
                <div className="cr-input-wrap">
                  <input
                    id="cr-forgot-email"
                    type="email"
                    autoComplete="email"
                    placeholder="Enter your account email"
                    value={email}
                    onChange={(e) => setEmail(e.target.value)}
                    disabled={submitting}
                    required
                  />
                </div>
              </div>

              <button
                type="submit"
                className="cr-primary-btn"
                disabled={submitting}
              >
                <Mail size={18} />
                <span>
                  {submitting ? "Checking recovery…" : "Send Reset Instructions"}
                </span>
              </button>

              <button
                type="button"
                className="cr-secondary-btn"
                onClick={() => switchMode("login")}
              >
                <ArrowLeft size={16} />
                <span>Back to Sign In</span>
              </button>
            </form>
          )}

          {mode !== "forgot" && (
            <>
              <div className="cr-divider" role="separator">
                <span>or</span>
              </div>

              <button
                type="button"
                className="cr-google-btn"
                onClick={handleGoogleClick}
                disabled={submitting}
              >
                <GoogleGlyph />
                <span>Continue with Google</span>
              </button>

              <div className="cr-switch-row">
                {mode === "login" ? (
                  <>
                    <span>Don&apos;t have an account?</span>
                    <button
                      type="button"
                      className="cr-link-btn cr-link-strong"
                      onClick={() => switchMode("register")}
                    >
                      Create Account
                    </button>
                  </>
                ) : (
                  <>
                    <span>Already have an account?</span>
                    <button
                      type="button"
                      className="cr-link-btn cr-link-strong"
                      onClick={() => switchMode("login")}
                    >
                      Sign In
                    </button>
                  </>
                )}
              </div>
            </>
          )}

          <footer className="cr-legal">
            By continuing, you agree to our{" "}
            <button
              type="button"
              className="cr-legal-link"
              onClick={() => setLegalDialog("privacy")}
            >
              Privacy Policy
            </button>{" "}
            and{" "}
            <button
              type="button"
              className="cr-legal-link"
              onClick={() => setLegalDialog("terms")}
            >
              Terms of Service
            </button>
            .
          </footer>
        </section>
          </div>
        </section>
      </main>

      {legalDialog && (
        <div
          className="cr-modal-backdrop"
          role="presentation"
          onClick={() => setLegalDialog(null)}
        >
          <div
            className="cr-modal"
            role="dialog"
            aria-modal="true"
            aria-labelledby="cr-legal-title"
            onClick={(e) => e.stopPropagation()}
          >
            <div className="cr-modal-header">
              <h2 id="cr-legal-title">
                {legalDialog === "privacy" ? "Privacy Policy" : "Terms of Service"}
              </h2>
              <button
                type="button"
                className="cr-modal-close"
                aria-label="Close dialog"
                onClick={() => setLegalDialog(null)}
              >
                <X size={18} />
              </button>
            </div>
            {legalDialog === "privacy" ? (
              <div className="cr-modal-body">
                <p>
                  {brandName} stores local account credentials (PBKDF2-SHA256
                  password hashes), active session token digests, and workspace
                  artifacts in your configured local SQLite database.
                </p>
                <p>
                  Live inference requests transmit selected prompts or files to
                  configured external model providers only when Live mode is
                  selected. Sandbox workspaces operate on deterministic
                  local fixtures.
                </p>
              </div>
            ) : (
              <div className="cr-modal-body">
                <p>
                  {brandName} is provided as an adaptive AI inference and routing
                  workspace. Do not expose a single-user local instance to public
                  networks without access protection and TLS.
                </p>
                <p>
                  You are responsible for safeguarding API keys in server
                  environment configuration and verifying outputs for
                  high-stakes decisions.
                </p>
              </div>
            )}
          </div>
        </div>
      )}
    </div>
  );
}
