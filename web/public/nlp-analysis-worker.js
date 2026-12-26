import { createTextAnalysisRuntime } from "./nlp-semantic-runtime.js";

/** Streams a WASM file and reports its download, at most every 150 ms. */
async function wasmResponse(name, onProgress) {
  const response = await fetch(new URL(`./wasm/${name}`, import.meta.url));
  if (!response.ok || !response.body) {
    throw new Error(`The analysis program could not be downloaded (HTTP ${response.status}).`);
  }
  // Content-Length counts compressed bytes, the stream counts unpacked ones.
  const totalBytes = response.headers.get("Content-Encoding") ? 0 : Number(response.headers.get("Content-Length") ?? 0);
  let loadedBytes = 0;
  let reportedAt = 0;
  const counted = response.body.pipeThrough(new TransformStream({
    transform(chunk, controller) {
      loadedBytes += chunk.byteLength;
      const now = Date.now();
      if (now - reportedAt >= 150) {
        reportedAt = now;
        onProgress({ kind: "download", loadedBytes, totalBytes });
      }
      controller.enqueue(chunk);
    },
  }));
  return new Response(counted, { headers: { "Content-Type": "application/wasm" } });
}

let runtime;
async function getRuntime(onProgress) {
  if (!runtime) {
    const wasm = await import("./wasm/moenarch_text_analysis_wasm.js");
    const coreWasm = await import("./wasm/moenarch_text_core_wasm.js");
    await wasm.default({ module_or_path: wasmResponse("moenarch_text_analysis_wasm_bg.wasm", onProgress) });
    await coreWasm.default({ module_or_path: wasmResponse("moenarch_text_core_wasm_bg.wasm", onProgress) });
    runtime = createTextAnalysisRuntime(wasm, coreWasm);
  }
  return runtime;
}

// Serialize requests so their similarity matrices and model attempts do not overlap.
// The page owns cancellation by terminating this worker and its nested model worker.
let queue = Promise.resolve();
self.addEventListener("message", ({ data }) => {
  queue = queue.then(async () => {
    const onProgress = (progress) => self.postMessage({ id: data.id, progress });
    try {
      const analysis = await getRuntime(onProgress);
      const value = data.method === "packageSurface"
        ? analysis.packageSurface()
        : await analysis.runOperation(data.request, { onProgress });
      self.postMessage({ id: data.id, value });
    } catch (error) {
      self.postMessage({ id: data.id, error: error instanceof Error ? error.message : String(error) });
    }
  });
});
