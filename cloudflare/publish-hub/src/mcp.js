// The tools an assistant sees. None of them posts anything: a post waits for the Discord accept.
import { McpServer } from "@modelcontextprotocol/server";
import { createMcpHandler } from "agents/mcp/server";
import { env } from "cloudflare:workers";
import { z } from "zod";

import { createPost, createUpload, findGroups, listUpload, postStatus, Rejected, writeMeta } from "./store.js";

async function answer(work) {
  try {
    return { content: [{ type: "text", text: JSON.stringify(await work()) }] };
  } catch (error) {
    if (!(error instanceof Rejected)) throw error;
    return { content: [{ type: "text", text: error.message }], isError: true };
  }
}

function createServer({ requestInfo }) {
  const origin = new URL(requestInfo.url).origin;
  const server = new McpServer({ name: "publish-hub", version: "1.0.0" });

  server.registerTool(
    "find_groups",
    {
      description:
        "Facebook groups the account has joined. Pass the words the user said; when nothing contains them " +
        "the whole list comes back. If more than one group could be meant, ask the user which.",
      inputSchema: z.object({ query: z.string().optional() }),
    },
    ({ query }) => answer(() => findGroups(env.DB, query)),
  );

  server.registerTool(
    "refresh_groups",
    {
      description: "Ask the PC to read the joined groups again, after the user joined a new one. Takes a few minutes.",
      inputSchema: z.object({}),
    },
    () => answer(async () => {
      await writeMeta(env.DB, "refresh_groups", "1");
      return { requested: true };
    }),
  );

  server.registerTool(
    "create_upload",
    {
      description:
        "Start a media upload (valid 24 hours). Give the user upload_page to pick files on their phone, or " +
        "PUT a file you hold to put_url with the file name appended; if you cannot reach that address, give " +
        "the user upload_page instead. Then call list_upload, then create_post.",
      inputSchema: z.object({}),
    },
    () => answer(async () => {
      const upload = await createUpload(env.DB);
      const base = `${origin}/u/${upload.token}`;
      return { upload_id: upload.upload_id, upload_page: base, put_url: `${base}/`, expires_at: upload.expires_at };
    }),
  );

  server.registerTool(
    "list_upload",
    {
      description: "Files that have arrived for an upload_id.",
      inputSchema: z.object({ upload_id: z.string() }),
    },
    ({ upload_id }) => answer(async () => ({ files: await listUpload(env.DB, upload_id) })),
  );

  server.registerTool(
    "create_post",
    {
      description:
        "Queue a post. It goes only to the targets named, and only after the user accepts it in Discord. " +
        "Targets: facebook_profile, facebook (the Page), instagram_graph, threads, twitter, youtube, and " +
        "fbgroup:<group id from find_groups>. Confirm the targets and caption with the user first.",
      inputSchema: z.object({
        upload_id: z.string(),
        targets: z.array(z.string()),
        caption: z.string(),
        hashtags: z.string().optional(),
        captions: z.record(z.string(), z.string()).optional().describe("Per-target caption, keyed by target"),
        youtube_title: z.string().optional(),
        account: z.string().optional(),
      }),
    },
    (input) => answer(() => createPost(env.DB, input, env.DEFAULT_ACCOUNT)),
  );

  server.registerTool(
    "post_status",
    {
      description:
        "Where a post stands, with each target's outcome and link; without job_id, the 20 latest posts. " +
        "Status claimed means the PC is fetching it, running that it is waiting for the Discord accept or posting. " +
        "pc_last_seen " +
        "is when the PC last asked for work: old with nothing claimed means the PC is off and posts wait.",
      inputSchema: z.object({ job_id: z.string().optional() }),
    },
    ({ job_id }) => answer(() => postStatus(env.DB, job_id)),
  );

  return server;
}

export const mcpHandler = {
  fetch: (request, workerEnv, ctx) => createMcpHandler(createServer)(request, workerEnv, ctx),
};
