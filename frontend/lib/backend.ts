export async function proxy(path: string, init?: RequestInit) {
  try {
    const url = process.env.BACKEND_URL ?? "http://127.0.0.1:8000";
    const response = await fetch(`${url}${path}`, {
      ...init, cache: "no-store", signal: AbortSignal.timeout(180_000),
    });
    return Response.json(await response.json(), { status: response.status });
  } catch {
    return Response.json({ detail: "Cannot reach the search service. Start the Python backend and try again." }, { status: 503 });
  }
}
