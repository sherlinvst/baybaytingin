let base = (import.meta.env?.VITE_API_URL ?? "").replace(/\/$/, "");

export function setApiBase(url) {
  base = url.replace(/\/$/, "");
}

export class ApiError extends Error {
  constructor(message, kind) {
    super(message);
    this.kind = kind; 
  }
}

async function request(path, options) {
  let res;
  try {
    res = await fetch(`${base}${path}`, options);
  } catch (e) {
    if (e.name === "AbortError") throw e;
    throw new ApiError("Could not reach the server.", "network");
  }
  if (res.ok) return res.json();
  let detail = "";
  try {
    detail = (await res.json()).detail ?? "";
  } catch {
  
  }
  if (res.status === 413) throw new ApiError(detail || "The photo is too large.", "too_large");
  if (res.status === 400) throw new ApiError(detail || "That file is not a usable photo.", "bad_request");
  throw new ApiError(detail || `The server had a problem (${res.status}).`, "server");
}


export function getInfo(signal) {
  return request("/api/info", { signal });
}


export function readPhoto(blob, useMarks = true, signal) {
  const body = new FormData();
  body.append("file", blob, "photo.jpg");
  body.append("use_marks", String(useMarks));
  return request("/api/read", { method: "POST", body, signal });
}
