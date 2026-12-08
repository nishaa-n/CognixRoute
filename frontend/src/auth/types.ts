export type AuthMode = "login" | "register" | "forgot";

export interface AuthUser {
  id: string;
  email: string;
  full_name: string;
  provider: string;
  is_guest?: boolean;
  avatar_url?: string | null;
  created_at?: number;
  expires_at?: number;
  remember_me?: boolean;
}

export interface AuthSession {
  token?: string;
  expires_at: number;
  remember_me: boolean;
  user: AuthUser;
}

export interface LoginPayload {
  email: string;
  password: string;
  remember_me: boolean;
}

export interface RegisterPayload {
  full_name: string;
  email: string;
  password: string;
  remember_me: boolean;
}

export interface GoogleStatus {
  configured: boolean;
  provider: string;
  login_url?: string;
  redirect_uri?: string | null;
  message: string;
}

export interface ForgotPasswordResponse {
  ok: boolean;
  delivery: string;
  message: string;
}

export interface AuthClient {
  demo?: () => Promise<AuthSession>;
  login: (payload: LoginPayload) => Promise<AuthSession>;
  register: (payload: RegisterPayload) => Promise<AuthSession>;
  me: (token?: string) => Promise<AuthUser | null>;
  logout: (token?: string) => Promise<void>;
  forgotPassword: (email: string) => Promise<ForgotPasswordResponse>;
  googleStatus: () => Promise<GoogleStatus>;
  startGoogleLogin?: (rememberMe: boolean) => void;
}
