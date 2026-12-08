import { formatCost } from "./currencyStore";
export async function api(path: string, body?: unknown, method?: string, signal?: AbortSignal) {
  const headers: Record<string, string> = {};
  const token = sessionStorage.getItem("nr-token");
  if (token) headers["X-API-Key"] = token;
  if (body && !(body instanceof FormData)) headers["Content-Type"] = "application/json";
  const r = await fetch("/api" + path, {
    method: method || (body ? "POST" : "GET"),
    headers,
    credentials: "include",
    signal,
    body: body instanceof FormData ? body : body ? JSON.stringify(body) : undefined,
  });
  if (!r.ok) {
    if(r.status===401)window.dispatchEvent(new Event("cr-session-expired"));
    let msg: unknown = await r.text();
    try {
      const parsed = JSON.parse(String(msg));
      msg = parsed.detail ?? parsed;
    } catch {
      /* plain server error */
    }
    if (msg && typeof msg === "object") {
      const m = msg as Record<string, unknown>;
      msg = typeof m.message === "string" ? m.message : Array.isArray(msg) ? msg.map((x) => x.msg || JSON.stringify(x)).join("; ") : JSON.stringify(msg);
    }
    throw new Error(String(msg) || `Request failed (HTTP ${r.status})`);
  }
  const ct = r.headers?.get?.("content-type") || "application/json";
  return ct.includes("json") ? r.json() : r.text();
}
export function download(name: string, data: unknown, csv = false) {
  const url = URL.createObjectURL(
    new Blob([csv ? String(data) : JSON.stringify(data, null, 2)], { type: csv ? "text/csv" : "application/json" }),
  );
  const a = document.createElement("a");
  a.href = url;
  a.download = name;
  a.click();
  URL.revokeObjectURL(url);
}
export const money = formatCost;
export const ms = (n: number | null | undefined) =>
  n == null ? "—" : n < 1000 ? n.toFixed(n < 10 ? 1 : 0) + " ms" : (n / 1000).toFixed(2) + " s";
export const pct = (n: number | null | undefined, digits = 1) => (n == null ? "—" : (n * 100).toFixed(digits) + "%");
export const newRequestId = () =>
  (globalThis.crypto && "randomUUID" in globalThis.crypto ? globalThis.crypto.randomUUID() : String(Date.now()) + Math.random()).slice(0, 36);
export async function downloadFile(path:string,name:string) {
 const token=sessionStorage.getItem('nr-token');const r=await fetch('/api'+path,{credentials:'include',headers:token?{'X-API-Key':token}:{}});
 if(!r.ok)throw new Error('Original file unavailable; legacy documents may need re-uploading.');
 const url=URL.createObjectURL(await r.blob());const a=document.createElement('a');a.href=url;a.download=name;a.click();URL.revokeObjectURL(url);
}
