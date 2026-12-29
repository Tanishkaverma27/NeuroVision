import { defineConfig } from "vite";
import tailwindcss from "@tailwindcss/vite";
import { createReadStream } from "node:fs";
import { installModel } from "./backend/setup-model.mjs";

export default defineConfig({
  plugins: [
    tailwindcss(),
    {
      name: "local-checkpoint",
      configureServer(server) {
        if (process.env.VITE_INFERENCE === "api") return;
        const path = installModel();
        server.middlewares.use("/__local-model", (req, res) => {
          if (
            !["127.0.0.1", "::1", "::ffff:127.0.0.1"].includes(
              req.socket.remoteAddress,
            ) ||
            (req.headers["sec-fetch-site"] &&
              req.headers["sec-fetch-site"] !== "same-origin")
          ) {
            res.writeHead(403).end();
            return;
          }
          if (!path) {
            res.writeHead(404).end();
            return;
          }
          res.writeHead(200, {
            "Content-Type": "application/octet-stream",
            "Cache-Control": "no-store",
          });
          createReadStream(path)
            .on("error", () => res.destroy())
            .pipe(res);
        });
      },
    },
  ],
  build: { target: "es2022" },
  server: {
    host: "127.0.0.1",
    fs: {
      deny: [
        ".env",
        ".env.*",
        "*.{crt,pem,keras,h5,hdf5}",
        "**/.git/**",
        "**/backend/models/**",
      ],
    },
    proxy: { "/api": "http://127.0.0.1:8000" },
  },
});
