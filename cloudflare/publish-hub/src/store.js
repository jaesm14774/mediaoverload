// D1 queries and the rules a post must meet. The PC checks the same rules again before posting.

export const PLATFORMS = ["facebook_profile", "facebook", "instagram_graph", "threads", "twitter", "youtube"];
export const GROUP_PREFIX = "fbgroup:";
export const MEDIA_EXTENSIONS = [".png", ".jpg", ".jpeg", ".webp", ".gif", ".mp4", ".mov", ".avi", ".webm", ".mkv", ".m4v"];
export const MAX_UPLOAD_BYTES = 100 * 1024 * 1024; // the Workers request body limit
const MAX_MEDIA = 10; // one Discord review message carries at most ten files
const UPLOAD_TTL_MS = 24 * 60 * 60 * 1000;

export class Rejected extends Error {}

export const now = () => new Date().toISOString();

export function randomToken(bytes = 24) {
  return Array.from(crypto.getRandomValues(new Uint8Array(bytes)), (byte) => byte.toString(16).padStart(2, "0")).join("");
}

export const groupUrl = (id) => `https://www.facebook.com/groups/${id}/`;

async function readMeta(db, key) {
  const row = await db.prepare("SELECT value FROM meta WHERE key = ?").bind(key).first();
  return row ? row.value : "";
}

export function writeMeta(db, key, value) {
  return db
    .prepare("INSERT INTO meta (key, value) VALUES (?, ?) ON CONFLICT(key) DO UPDATE SET value = excluded.value")
    .bind(key, value)
    .run();
}

export async function findGroups(db, query) {
  const { results } = await db.prepare("SELECT id, name FROM groups ORDER BY name").all();
  const wanted = String(query || "").trim().toLowerCase();
  const matched = wanted ? results.filter((g) => g.name.toLowerCase().includes(wanted) || g.id === wanted) : results;
  // Nothing contains the words as spoken: hand back the whole list so the assistant can pick by meaning.
  const groups = (matched.length ? matched : results).map((g) => ({ ...g, url: groupUrl(g.id) }));
  return {
    matched: wanted ? matched.length : results.length,
    total: results.length,
    groups,
    synced_at: await readMeta(db, "groups_synced_at"),
    pc_last_seen: await readMeta(db, "runner_seen_at"),
  };
}

export async function replaceGroups(db, groups) {
  const valid = Array.isArray(groups) && groups.length > 0 &&
    groups.every((g) => /^[0-9]{5,20}$/.test(String(g?.id ?? "")) && String(g?.name ?? "").trim());
  if (!valid) throw new Rejected("groups must be a non-empty list of {id, name} with numeric ids");
  const rows = JSON.stringify(groups.map((g) => ({ id: String(g.id), name: String(g.name).trim() })));
  // One statement for the whole list: a Worker request may only run a limited number of queries.
  await db.batch([
    db.prepare("DELETE FROM groups"),
    db
      .prepare(
        "INSERT OR REPLACE INTO groups (id, name) " +
          "SELECT json_extract(value, '$.id'), json_extract(value, '$.name') FROM json_each(?)",
      )
      .bind(rows),
  ]);
  await writeMeta(db, "groups_synced_at", now());
  await writeMeta(db, "refresh_groups", "");
}

export async function createUpload(db) {
  const upload = {
    upload_id: `up-${randomToken(8)}`,
    token: randomToken(),
    expires_at: new Date(Date.now() + UPLOAD_TTL_MS).toISOString(),
  };
  await db
    .prepare("INSERT INTO uploads (id, token, expires_at) VALUES (?, ?, ?)")
    .bind(upload.upload_id, upload.token, upload.expires_at)
    .run();
  return upload;
}

export async function listUpload(db, uploadId) {
  const { results } = await db
    .prepare("SELECT name, size FROM media WHERE upload_id = ? ORDER BY uploaded_at, name")
    .bind(String(uploadId || ""))
    .all();
  return results;
}

export async function createPost(db, input, defaultAccount) {
  const account = String(input.account || defaultAccount).trim();
  if (!/^[A-Za-z0-9][A-Za-z0-9._-]{0,79}$/.test(account)) throw new Rejected("account must name a character config");
  const targets = (input.targets || []).map((t) => String(t).trim());
  if (!targets.length || new Set(targets).size !== targets.length) {
    throw new Rejected("targets must be a non-empty list without repeats");
  }
  const groups = {};
  for (const target of targets) {
    if (PLATFORMS.includes(target)) continue;
    if (!target.startsWith(GROUP_PREFIX)) {
      throw new Rejected(`unknown target ${target}; use ${PLATFORMS.join(", ")} or fbgroup:<group id>`);
    }
    const id = target.slice(GROUP_PREFIX.length);
    const row = await db.prepare("SELECT name FROM groups WHERE id = ?").bind(id).first();
    if (!row) throw new Rejected(`group ${id} is not one of the joined groups; call find_groups for the id`);
    groups[id] = row.name;
  }
  const media = (await listUpload(db, input.upload_id)).map((file) => file.name);
  if (!media.length) throw new Rejected("upload_id has no uploaded file; Discord approval needs something to show");
  if (media.length > MAX_MEDIA) throw new Rejected(`a post takes at most ${MAX_MEDIA} files; start a new upload`);
  const caption = String(input.caption || "");
  const captions = input.captions || {};
  for (const key of Object.keys(captions)) {
    if (!targets.includes(key)) throw new Rejected(`captions names a target the post does not go to: ${key}`);
  }
  const silent = targets.filter((t) => !String(captions[t] || caption).trim());
  if (silent.length) throw new Rejected(`no caption for: ${silent.join(", ")}`);
  const params = {};
  if (String(input.youtube_title || "").trim()) {
    if (!targets.includes("youtube")) throw new Rejected("youtube_title needs the youtube target");
    params.youtube = { youtube_title: String(input.youtube_title).trim() };
  }

  const stamp = now();
  const id = `post-${stamp.replace(/[-:]/g, "").replace("T", "-").slice(0, 15)}-${randomToken(3)}`;
  const job = {
    account, upload_id: input.upload_id, media, caption,
    hashtags: String(input.hashtags || ""), targets, captions, params, groups,
  };
  await db
    .prepare("INSERT INTO jobs (id, status, job, created_at, updated_at) VALUES (?, 'queued', ?, ?, ?)")
    .bind(id, JSON.stringify(job), stamp, stamp)
    .run();
  return { job_id: id, status: "queued", targets, groups, media, pc_last_seen: await readMeta(db, "runner_seen_at") };
}

const jobView = (row) => {
  const job = JSON.parse(row.job);
  const result = row.result ? JSON.parse(row.result) : null;
  return {
    job_id: row.id,
    status: row.status,
    created_at: row.created_at,
    updated_at: row.updated_at,
    targets: job.targets,
    groups: job.groups,
    caption: job.caption,
    error: result?.error || "",
    outcomes: (result?.targets || []).map((t) => ({
      target: t.target, state: t.state, post_url: t.post_url, error: t.error, skipped: t.skipped,
    })),
  };
};

export async function postStatus(db, jobId) {
  const statement = jobId
    ? db.prepare("SELECT * FROM jobs WHERE id = ?").bind(jobId)
    : db.prepare("SELECT * FROM jobs ORDER BY created_at DESC, id DESC LIMIT 20");
  const { results } = await statement.all();
  return { posts: results.map(jobView), pc_last_seen: await readMeta(db, "runner_seen_at") };
}

// A claimed job is offered again until a runner starts it (lost reply, failed download, restart).
export async function claimJob(db) {
  await writeMeta(db, "runner_seen_at", now());
  const row = await db
    .prepare(
      "UPDATE jobs SET status = 'claimed', updated_at = ? WHERE id = (SELECT id FROM jobs " +
        "WHERE status IN ('queued', 'claimed') ORDER BY created_at, id LIMIT 1) RETURNING id, job",
    )
    .bind(now())
    .first();
  return {
    job: row ? { id: row.id, ...JSON.parse(row.job) } : null,
    refresh_groups: Boolean(await readMeta(db, "refresh_groups")),
    groups_synced_at: await readMeta(db, "groups_synced_at"),
  };
}

// Exactly one runner can start a job, whatever folder or machine it runs from.
export async function startJob(db, jobId) {
  const updated = await db
    .prepare("UPDATE jobs SET status = 'running', updated_at = ? WHERE id = ? AND status = 'claimed'")
    .bind(now(), jobId)
    .run();
  if (!updated.meta.changes) throw new Rejected(`job ${jobId} is not waiting to start`);
}

export async function recordResult(db, jobId, result) {
  const updated = await db
    .prepare("UPDATE jobs SET status = ?, result = ?, updated_at = ? WHERE id = ? AND status != 'queued'")
    .bind(String(result?.status || "unknown"), JSON.stringify(result), now(), jobId)
    .run();
  if (!updated.meta.changes) throw new Rejected(`no claimed job ${jobId}`);
}
