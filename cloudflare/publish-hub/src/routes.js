// Everything outside OAuth: the upload link (its token is the credential) and the PC's own API.
import { authorize, page, sameSecret } from "./auth.js";
import { claimJob, MAX_UPLOAD_BYTES, MEDIA_EXTENSIONS, now, recordResult, Rejected, replaceGroups, startJob } from "./store.js";

const json = (body, status = 200) => Response.json(body, { status });

const uploadPage = () => page("上傳素材", `
<p><input type="file" id="files" accept="image/*,video/*" multiple></p>
<ul id="done"></ul>
<p id="note"></p>
<script>
document.getElementById("files").addEventListener("change", async (event) => {
  const note = document.getElementById("note");
  for (const [index, file] of Array.from(event.target.files).entries()) {
    note.textContent = "上傳中：" + file.name;
    // Phones often call every photo image.jpg; each pick gets its own name so none replaces another.
    const name = file.name.replace(/(\\.[^.]*)?$/, "-" + Date.now() + "-" + index + "$1");
    const response = await fetch(location.pathname + "/" + encodeURIComponent(name), { method: "PUT", body: file });
    const item = document.createElement("li");
    item.textContent = response.ok ? file.name + " 完成" : file.name + " 失敗：" + (await response.text());
    document.getElementById("done").appendChild(item);
  }
  note.textContent = "傳完後回到對話告訴助理。";
});
</script>`);

/** A file name the PC can write as is; the extension decides what may be uploaded. */
function safeName(raw) {
  const cleaned = decodeURIComponent(raw).replace(/[^\p{L}\p{N}._-]+/gu, "_").replace(/^\.+/, "").slice(-80);
  const extension = cleaned.slice(cleaned.lastIndexOf(".")).toLowerCase();
  return cleaned.includes(".") && MEDIA_EXTENSIONS.includes(extension) ? cleaned : "";
}

async function upload(request, env, token, rawName) {
  const row = await env.DB.prepare("SELECT id, expires_at FROM uploads WHERE token = ?").bind(token).first();
  if (!row || row.expires_at < now()) return new Response("這個上傳連結已失效", { status: 404 });
  if (request.method === "GET" && !rawName) {
    return new Response(uploadPage(), { headers: { "Content-Type": "text/html; charset=utf-8" } });
  }
  if (request.method !== "PUT" || !rawName) return new Response("Not found", { status: 404 });
  const name = safeName(rawName);
  if (!name) return new Response(`只收這些格式：${MEDIA_EXTENSIONS.join(" ")}`, { status: 415 });
  const size = Number(request.headers.get("Content-Length") || 0);
  if (!size) return new Response("檔案是空的", { status: 411 });
  if (size > MAX_UPLOAD_BYTES) return new Response("檔案超過 100 MB", { status: 413 });
  await env.MEDIA.put(`${row.id}/${name}`, request.body);
  await env.DB
    .prepare(
      "INSERT INTO media (upload_id, name, size, uploaded_at) VALUES (?, ?, ?, ?) " +
        "ON CONFLICT(upload_id, name) DO UPDATE SET size = excluded.size",
    )
    .bind(row.id, name, size, now())
    .run();
  return json({ upload_id: row.id, name, size });
}

async function runner(request, env, path) {
  const bearer = (request.headers.get("Authorization") || "").replace(/^Bearer /, "");
  if (!(await sameSecret(bearer, env.RUNNER_KEY))) return new Response("Unauthorized", { status: 401 });
  if (request.method === "POST" && path === "claim") return json(await claimJob(env.DB));
  if (request.method === "PUT" && path === "groups") {
    await replaceGroups(env.DB, (await request.json()).groups);
    return json({ ok: true });
  }
  const media = path.match(/^media\/(up-[0-9a-f]+)\/(.+)$/);
  if (request.method === "GET" && media) {
    const object = await env.MEDIA.get(`${media[1]}/${decodeURIComponent(media[2])}`);
    return object ? new Response(object.body) : new Response("Not found", { status: 404 });
  }
  const start = path.match(/^jobs\/([A-Za-z0-9-]+)\/start$/);
  if (request.method === "POST" && start) {
    await startJob(env.DB, start[1]);
    return json({ ok: true });
  }
  const result = path.match(/^jobs\/([A-Za-z0-9-]+)\/result$/);
  if (request.method === "POST" && result) {
    await recordResult(env.DB, result[1], await request.json());
    return json({ ok: true });
  }
  return new Response("Not found", { status: 404 });
}

export const routes = {
  async fetch(request, env) {
    const { pathname } = new URL(request.url);
    try {
      if (pathname === "/authorize") return await authorize(request, env);
      const link = pathname.match(/^\/u\/([0-9a-f]+)(?:\/([^/]*))?$/);
      if (link) return await upload(request, env, link[1], link[2]);
      if (pathname.startsWith("/runner/")) return await runner(request, env, pathname.slice("/runner/".length));
      return new Response("Not found", { status: 404 });
    } catch (error) {
      if (error instanceof Rejected) return json({ error: error.message }, 400);
      throw error;
    }
  },
};
