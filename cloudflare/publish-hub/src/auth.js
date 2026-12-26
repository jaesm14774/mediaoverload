// The one person who may connect an assistant: whoever holds OWNER_PASSWORD.
import { AuthorizationError, CimdFetchError } from "@cloudflare/workers-oauth-provider";

export const escapeHtml = (value) => String(value).replace(/[&<>"']/g, (char) => `&#${char.charCodeAt(0)};`);

export const page = (title, body) => `<!doctype html>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>${escapeHtml(title)}</title>
<style>body{font:16px/1.6 system-ui;max-width:32rem;margin:2rem auto;padding:0 1rem}input,button{font:inherit;padding:.4rem}</style>
<h1>${escapeHtml(title)}</h1>
${body}`;

export async function sameSecret(given, expected) {
  if (!expected) return false;
  const digest = (text) => crypto.subtle.digest("SHA-256", new TextEncoder().encode(text));
  const [a, b] = await Promise.all([digest(given), digest(expected)]);
  return crypto.subtle.timingSafeEqual(a, b);
}

const html = (body, status = 200, headers = new Headers()) => {
  headers.set("Content-Type", "text/html; charset=utf-8");
  return new Response(body, { status, headers });
};

export async function authorize(request, env) {
  const oauth = env.OAUTH_PROVIDER;
  try {
    if (request.method === "GET") {
      const authRequest = await oauth.parseAuthRequest(request);
      const details = await oauth.describeConsent(authRequest);
      const consent = await oauth.beginConsent(authRequest);
      const body = page("連接發文中心", `
<p>允許 <strong>${escapeHtml(details.clientName)}</strong> 讀取你的社團清單並排入貼文？授權會送到
<strong>${escapeHtml(details.redirectHost)}</strong>。發文仍要你在 Discord 按接受。</p>
<form method="post">
  <input type="hidden" name="handle" value="${escapeHtml(consent.handle)}">
  <p><input type="password" name="password" placeholder="發文中心密碼" autocomplete="current-password" required></p>
  <p><button name="decision" value="approve">允許</button> <button name="decision" value="deny" formnovalidate>拒絕</button></p>
</form>`);
      return html(body, 200, consent.headers);
    }

    const form = await request.formData();
    const handle = String(form.get("handle"));
    if (form.get("decision") !== "approve") {
      const denied = await oauth.denyConsent(request, handle);
      return new Response(null, { status: 302, headers: denied.headers });
    }
    // Checked before the handle is spent, so a typo can be retried from the same page.
    if (!(await sameSecret(String(form.get("password")), env.OWNER_PASSWORD))) {
      return html(page("密碼不對", "<p>請按上一頁再試一次。</p>"), 401);
    }
    const approved = await oauth.approveConsent(request, handle, {});
    const { redirectTo } = await oauth.completeAuthorization({
      request: approved.request,
      userId: "owner",
      metadata: {},
      scope: approved.request.scope,
      props: { userId: "owner" },
    });
    approved.headers.set("Location", redirectTo);
    return new Response(null, { status: 302, headers: approved.headers });
  } catch (error) {
    if (error instanceof AuthorizationError && error.redirectTo) return Response.redirect(error.redirectTo, 302);
    if (error instanceof AuthorizationError || error instanceof CimdFetchError) {
      return html(page("授權失敗", "<p>請回到助理重新連接。</p>"), 400);
    }
    throw error;
  }
}
