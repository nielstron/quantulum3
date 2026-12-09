// Runs quantulum3 (Pyodide) and its disambiguation model (onnxruntime-web) off
// the main thread, so loading and parsing never block typing.
//
// in:  {text, full}       out: {text, json} or {text, error}
// in:  {text, call, ...}  out: the same with explained or error: what model
//                          call `call` of `text` looked at (browser_backend.explain)
// out: {status}           loading progress
// out: {ready: version}   loaded and warmed up
import { loadPyodide } from "https://cdn.jsdelivr.net/pyodide/v314.0.8/full/pyodide.mjs";
import * as ort from "https://cdn.jsdelivr.net/npm/onnxruntime-web@1.31.1/dist/ort.wasm.min.mjs";

ort.env.wasm.wasmPaths = "https://cdn.jsdelivr.net/npm/onnxruntime-web@1.31.1/dist/";
ort.env.wasm.numThreads = 1;  // GitHub Pages cannot enable cross-origin isolation

// the first parse loads the unit tables and compiles the regexes, the first
// model run initialises onnxruntime: do both before reporting ready
const WARMUP = "The walk took 15 minutes; the stars are 15 minutes apart.";

let backend, session;

async function init() {
  postMessage({status: "Loading Python…"});
  const pyodide = await loadPyodide();
  await pyodide.loadPackage(["micropip", "numpy"]);
  postMessage({status: "Installing quantulum3…"});
  await pyodide.runPythonAsync(`
import micropip
await micropip.install("inflect")
# num2words requires docopt, which has no wheel; only num2words' CLI uses it
await micropip.install(["num2words", "quantulum3"], deps=False)
`);
  const source = await (await fetch("browser_backend.py")).text();
  pyodide.FS.writeFile("/home/pyodide/browser_backend.py", source);
  backend = pyodide.pyimport("browser_backend");
  postMessage({status: "Loading the disambiguation model…"});
  const model = backend.model_bytes();
  session = await ort.InferenceSession.create(model.toJs());
  model.destroy();
  postMessage({status: "Warming up…"});
  await parse(WARMUP, false);
  postMessage({ready: pyodide.runPython("import quantulum3; quantulum3.__version__")});
}

function feeds(inputs) {
  const feeds = {};
  for (const [name, values] of Object.entries(inputs)) {
    feeds[name] = new ort.Tensor("int64", BigInt64Array.from(values, BigInt), [1, values.length]);
  }
  return feeds;
}

async function logits(inputs) {
  const out = await session.run(feeds(inputs), ["logits"]);
  return Array.from(out.logits.data);
}

// quantulum3 calls the model synchronously, onnxruntime-web is async: parse,
// compute the model calls that were missing, and parse again (see browser_backend.py)
async function parse(text, full) {
  for (let round = 0; round < 10; round++) {
    const json = backend.parse(text, full);
    if (json !== undefined) return json;
    const pending = backend.pending().toJs({dict_converter: Object.fromEntries});
    const results = [];
    for (const inputs of pending) results.push(await logits(inputs));
    backend.answer(results);
  }
  throw new Error("model calls did not converge after 10 rounds");
}

// the attention weights and values of a model call of `text`
async function explain(text, call) {
  await parse(text, false);  // the model calls of `text`, answered from the cache
  const inputs = backend.explain_inputs(call).toJs({dict_converter: Object.fromEntries});
  const names = backend.EXPLAIN_OUTPUTS.toJs();
  const out = await session.run(feeds(inputs), names);
  return backend.explain(call, names.map((n) => out[n].data), names.map((n) => out[n].dims));
}

// requests wait for loading, then run one at a time (they share the backend's state)
let queue = init().catch((err) => {
  postMessage({status: "Loading failed: " + err});
  throw err;
});

onmessage = ({data}) => {
  queue = queue.then(async () => {
    try {
      if ("call" in data) {
        postMessage({...data, explained: await explain(data.text, data.call)});
      } else {
        postMessage({text: data.text, json: await parse(data.text, data.full)});
      }
    } catch (err) {
      postMessage({...data, error: String(err)});
    }
  });
};
