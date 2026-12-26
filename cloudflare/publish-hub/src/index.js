// Publish hub: assistants queue posts here, the PC picks them up. Social credentials never come here.
import { OAuthProvider } from "@cloudflare/workers-oauth-provider";

import { mcpHandler } from "./mcp.js";
import { routes } from "./routes.js";

// The Worker's own address is read from each request, so there is no address to configure.
const provider = (origin) =>
  new OAuthProvider({
    apiRoute: "/mcp",
    apiHandler: mcpHandler,
    defaultHandler: routes,
    authorizeEndpoint: "/authorize",
    tokenEndpoint: "/oauth/token",
    clientRegistrationEndpoint: "/oauth/register",
    clientIdMetadataDocumentEnabled: true,
    scopesSupported: ["posts"],
    requiredScopes: ["posts"],
    resourceMetadata: { resource: `${origin}/mcp`, authorization_servers: [origin] },
    refreshTokenTTL: 90 * 24 * 60 * 60,
  });

export default {
  fetch: (request, env, ctx) => provider(new URL(request.url).origin).fetch(request, env, ctx),
};
