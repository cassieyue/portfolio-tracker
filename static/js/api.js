// Thin fetch wrappers. Every non-2xx response throws an Error carrying the API's detail.

async function errorMessage(res) {
  let detail = null;
  try {
    detail = (await res.json()).detail;
  } catch (_) {
    detail = null;
  }
  let msg;
  if (typeof detail === "string") {
    msg = detail;
  } else if (Array.isArray(detail)) {
    msg = detail.map((d) => (d && d.msg) || String(d)).join("; ");
  } else {
    msg = `HTTP ${res.status}`;
  }
  return res.status === 503 ? `Market data unavailable: ${msg}` : msg;
}

async function handle(res) {
  if (!res.ok) throw new Error(await errorMessage(res));
  const text = await res.text();
  return text ? JSON.parse(text) : null;
}

export async function get(path) {
  return handle(await fetch(path, { headers: { Accept: "application/json" } }));
}

export async function send(method, path, body) {
  const opts = { method, headers: { Accept: "application/json" } };
  if (body !== undefined) {
    opts.headers["Content-Type"] = "application/json";
    opts.body = JSON.stringify(body);
  }
  return handle(await fetch(path, opts));
}

export async function upload(path, file) {
  const form = new FormData();
  form.append("file", file);
  return handle(await fetch(path, { method: "POST", body: form }));
}
