import { proxy } from "../../../lib/backend";

export async function POST(request: Request) {
  let body;
  try { body = await request.json(); }
  catch { return Response.json({ detail: "Invalid search request." }, { status: 400 }); }
  return proxy("/api/search", { method: "POST", headers: { "Content-Type": "application/json" }, body: JSON.stringify(body) });
}
