// Copies the browser pose-estimation assets into public/ (runs before `npm run dev`):
// - MediaPipe WebAssembly files from node_modules -> public/mediapipe/wasm/
// - the pose model named in configs/pose.yaml -> public/models/pose_landmarker.task
//   taken from data/models/pose/ (sg-ml fetch-pose-model) or downloaded, and always
//   checked against the sha256 in configs/pose.yaml, so the browser uses exactly the
//   model the training poses came from (ADR 0009).
import { createHash } from "node:crypto";
import { cpSync, existsSync, mkdirSync, readFileSync, writeFileSync } from "node:fs";
import { dirname, join, resolve } from "node:path";
import { fileURLToPath } from "node:url";

const web = resolve(dirname(fileURLToPath(import.meta.url)), "..");
const root = resolve(web, "../..");

const wasmSrc = join(web, "node_modules/@mediapipe/tasks-vision/wasm");
const wasmDst = join(web, "public/mediapipe/wasm");
mkdirSync(wasmDst, { recursive: true });
cpSync(wasmSrc, wasmDst, { recursive: true });
console.log(`assets: MediaPipe wasm -> ${wasmDst}`);

const yaml = readFileSync(join(root, "configs/pose.yaml"), "utf8");
const field = (name) => {
  const m = yaml.match(new RegExp(`^\\s*${name}:\\s*(\\S+)`, "m"));
  if (!m) throw new Error(`configs/pose.yaml has no ${name}`);
  return m[1];
};
const [name, version, url, sha256] = ["name", "version", "url", "sha256"].map(field);
const dst = join(web, "public/models/pose_landmarker.task");
const sha = (buf) => createHash("sha256").update(buf).digest("hex");

if (existsSync(dst) && sha(readFileSync(dst)) === sha256) {
  console.log("assets: pose model up to date");
} else {
  const local = join(root, `data/models/pose/${name}-v${version}.task`);
  let data;
  if (existsSync(local)) {
    data = readFileSync(local);
  } else {
    console.log(`assets: downloading ${url}`);
    const res = await fetch(url);
    if (!res.ok) throw new Error(`download failed: ${res.status}`);
    data = Buffer.from(await res.arrayBuffer());
  }
  if (sha(data) !== sha256) throw new Error("pose model sha256 does not match configs/pose.yaml");
  mkdirSync(dirname(dst), { recursive: true });
  writeFileSync(dst, data);
  console.log(`assets: pose model ${name} v${version} -> ${dst}`);
}
