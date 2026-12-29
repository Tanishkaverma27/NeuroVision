// Import only the exact Colab export. Never replace a different local checkpoint.
import { createHash } from "node:crypto";
import { homedir } from "node:os";
import { join } from "node:path";
import { fileURLToPath } from "node:url";
import {
  readFileSync,
  statSync,
  mkdirSync,
  writeFileSync,
  existsSync,
} from "node:fs";
const root = fileURLToPath(new URL(".", import.meta.url));
const spec = JSON.parse(readFileSync(join(root, "checkpoint.json"), "utf8"));
const target = join(root, "models", spec.filename);
function verified(path) {
  if (!existsSync(path) || statSync(path).size !== spec.bytes) return;
  const data = readFileSync(path);
  if (createHash("sha256").update(data).digest("hex") === spec.sha256)
    return data;
}
export function installModel() {
  if (existsSync(target)) {
    if (!verified(target))
      throw Error(
        "Unexpected checkpoint in backend/models. Verify the file before starting.",
      );
    return target;
  }
  const downloads = join(homedir(), "Downloads");
  for (const file of [
    join(downloads, "best_mobilenet (1).keras"),
    join(downloads, spec.filename),
  ]) {
    const data = verified(file);
    if (data) {
      mkdirSync(join(root, "models"), { recursive: true });
      writeFileSync(target, data, { flag: "wx", mode: 0o600 });
      console.log("Verified Colab checkpoint installed in backend/models.");
      return target;
    }
  }
  console.warn(
    "Missing checkpoint. Place the original best_mobilenet.keras in backend/models and restart.",
  );
}
