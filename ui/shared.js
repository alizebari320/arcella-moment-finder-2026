export const $ = id => document.getElementById(id);

export function timecode(value, decimals = true) {
  const tenths = Math.max(0, Math.floor((Number(value) || 0) * 10 + 1e-6));
  const hours = Math.floor(tenths / 36000);
  const minutes = Math.floor(tenths / 600) % 60;
  const seconds = Math.floor(tenths / 10) % 60;
  const whole = [hours, minutes, seconds].map(part => String(part).padStart(2, "0")).join(":");
  return whole + (decimals ? `.${tenths % 10}` : "");
}

export async function api(url, options) {
  const response = await fetch(url, options);
  const data = await response.json().catch(() => ({}));
  if (!response.ok) {
    const detail = Array.isArray(data.detail) ? data.detail.map(issue => issue.msg).join(" · ") : data.detail;
    throw new Error(detail || data.error || `HTTP ${response.status}`);
  }
  return data;
}

export function postJSON(body, signal) {
  return {method: "POST", signal, headers: {"Content-Type": "application/json"}, body: JSON.stringify(body)};
}
