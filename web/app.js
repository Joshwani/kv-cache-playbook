"use strict";

const DEFAULT_WHEEL = "kv_cache_playbook-0.1.0-py3-none-any.whl";

const PY_BOOTSTRAP = `
import json
from kv_cache_playbook.cache_math import (
    MODEL_PRESETS,
    ModelSpec,
    estimate_kv_bytes,
    kv_bytes_per_token,
    max_tokens_for_memory,
    human_bytes,
)
from kv_cache_playbook.attention import compare_cached_vs_full


def presets_json():
    rows = []
    for name, spec in MODEL_PRESETS.items():
        rows.append(
            {
                "name": name,
                "layers": spec.layers,
                "hidden_size": spec.hidden_size,
                "attention_heads": spec.attention_heads,
                "kv_heads": spec.kv_heads,
                "head_dim": spec.head_dim,
                "default_context": spec.default_context,
                "uses_gqa_or_mqa": spec.uses_gqa_or_mqa,
                "description": spec.description,
            }
        )
    return json.dumps(rows)


def _spec_from(payload):
    if payload.get("kind") == "preset":
        return MODEL_PRESETS[payload["name"]]
    return ModelSpec(
        name="custom",
        layers=int(payload["layers"]),
        hidden_size=int(payload["hidden_size"]),
        attention_heads=int(payload["attention_heads"]),
        kv_heads=int(payload["kv_heads"]),
        default_context=int(payload.get("default_context", 4096)),
        description="custom shape",
    )


def estimate_json(args_json):
    args = json.loads(args_json)
    try:
        spec = _spec_from(args)
        dtype = args["dtype"]
        seq = int(args["sequence_length"])
        conc = int(args["concurrency"])
        mem_gib = float(args["memory_gib"])

        per_token = kv_bytes_per_token(spec, dtype=dtype)
        total = estimate_kv_bytes(spec, sequence_length=seq, concurrency=conc, dtype=dtype)
        slots = max_tokens_for_memory(spec, memory_gib=mem_gib, dtype=dtype, utilization=0.9)
        full_sequences = slots // seq if seq else 0

        mha_spec = ModelSpec(
            name="mha",
            layers=spec.layers,
            hidden_size=spec.hidden_size,
            attention_heads=spec.attention_heads,
            kv_heads=spec.attention_heads,
            default_context=spec.default_context,
        )
        per_token_mha = kv_bytes_per_token(mha_spec, dtype=dtype)

        ratio = per_token_mha / per_token if per_token else 1.0
        return json.dumps(
            {
                "ok": True,
                "layers": spec.layers,
                "attention_heads": spec.attention_heads,
                "kv_heads": spec.kv_heads,
                "head_dim": spec.head_dim,
                "uses_gqa_or_mqa": spec.uses_gqa_or_mqa,
                "per_token_bytes": per_token,
                "per_token_human": human_bytes(per_token),
                "total_bytes": total,
                "total_human": human_bytes(total),
                "slots": slots,
                "full_sequences": full_sequences,
                "per_token_mha_bytes": per_token_mha,
                "per_token_mha_human": human_bytes(per_token_mha),
                "savings_factor": ratio,
            }
        )
    except Exception as exc:  # surface validation errors to the UI
        return json.dumps({"ok": False, "error": str(exc)})


def teach_json(tokens, heads, head_dim, seed):
    try:
        result = compare_cached_vs_full(
            tokens=int(tokens), heads=int(heads), head_dim=int(head_dim), seed=int(seed)
        )
        result["ok"] = True
        return json.dumps(result)
    except Exception as exc:
        return json.dumps({"ok": False, "error": str(exc)})
`;

const $ = (id) => document.getElementById(id);

let pyodide = null;
let presets = [];

function setBoot(message, isError = false) {
  const boot = $("boot");
  $("boot-message").textContent = message;
  boot.classList.toggle("boot-error", isError);
}

async function resolveWheelName() {
  try {
    const res = await fetch("./wheel.txt", { cache: "no-store" });
    if (res.ok) {
      const name = (await res.text()).trim();
      if (name) return name;
    }
  } catch (_) {
    /* fall through to default */
  }
  return DEFAULT_WHEEL;
}

async function boot() {
  try {
    setBoot("Loading the Python runtime (Pyodide)\u2026");
    pyodide = await loadPyodide();

    setBoot("Loading NumPy and the package installer\u2026");
    await pyodide.loadPackage(["numpy", "micropip"]);

    const wheel = await resolveWheelName();
    setBoot(`Installing kv_cache_playbook (${wheel})\u2026`);
    const micropip = pyodide.pyimport("micropip");
    await micropip.install(`./${wheel}`);

    pyodide.runPython(PY_BOOTSTRAP);
    presets = JSON.parse(pyodide.globals.get("presets_json")());

    initUI();

    $("boot").style.display = "none";
    $("app").classList.remove("app-hidden");
  } catch (err) {
    console.error(err);
    setBoot(
      "Could not start the in-browser runtime. Try a modern desktop browser, or use the kvplay CLI from the repository.",
      true
    );
  }
}

function initUI() {
  populateModels();
  wireEstimator();
  wireTeach();
  runEstimate();
}

function populateModels() {
  const select = $("model-select");
  select.innerHTML = "";
  for (const p of presets) {
    const opt = document.createElement("option");
    opt.value = p.name;
    const tag = p.uses_gqa_or_mqa ? " - GQA/MQA" : " - MHA";
    opt.textContent = `${p.name}${tag}`;
    select.appendChild(opt);
  }
  const custom = document.createElement("option");
  custom.value = "__custom__";
  custom.textContent = "Custom shape\u2026";
  select.appendChild(custom);

  const defaultPreset = presets.find((p) => p.name === "gqa-8b-like") || presets[0];
  if (defaultPreset) select.value = defaultPreset.name;
}

function currentModelPayload() {
  const name = $("model-select").value;
  if (name === "__custom__") {
    return {
      kind: "custom",
      layers: Number($("c-layers").value),
      hidden_size: Number($("c-hidden").value),
      attention_heads: Number($("c-attn-heads").value),
      kv_heads: Number($("c-kv-heads").value),
      default_context: Number($("seq-range").value),
    };
  }
  return { kind: "preset", name };
}

function wireEstimator() {
  const rangeBindings = [
    ["seq-range", "seq-out"],
    ["conc-range", "conc-out"],
    ["mem-range", "mem-out"],
  ];
  for (const [rangeId, outId] of rangeBindings) {
    $(rangeId).addEventListener("input", () => {
      $(outId).textContent = $(rangeId).value;
      runEstimate();
    });
  }

  $("model-select").addEventListener("change", () => {
    const isCustom = $("model-select").value === "__custom__";
    $("custom-shape").hidden = !isCustom;
    runEstimate();
  });

  $("dtype-select").addEventListener("change", runEstimate);

  for (const id of ["c-layers", "c-hidden", "c-attn-heads", "c-kv-heads"]) {
    $(id).addEventListener("input", runEstimate);
  }
}

function runEstimate() {
  const args = {
    ...currentModelPayload(),
    dtype: $("dtype-select").value,
    sequence_length: Number($("seq-range").value),
    concurrency: Number($("conc-range").value),
    memory_gib: Number($("mem-range").value),
  };

  const out = JSON.parse(pyodide.globals.get("estimate_json")(JSON.stringify(args)));
  const note = $("gqa-note");

  if (!out.ok) {
    $("r-per-token").textContent = "\u2014";
    $("r-total").textContent = "\u2014";
    $("r-slots").textContent = "\u2014";
    $("r-seqs").textContent = "\u2014";
    note.textContent = `Invalid shape: ${out.error}`;
    return;
  }

  $("r-per-token").textContent = out.per_token_human;
  $("r-total").textContent = out.total_human;
  $("r-slots").textContent = out.slots.toLocaleString();
  $("r-seqs").textContent = out.full_sequences.toLocaleString();

  const maxBytes = Math.max(out.per_token_mha_bytes, out.per_token_bytes);
  $("bar-mha").style.width = `${(out.per_token_mha_bytes / maxBytes) * 100}%`;
  $("bar-this").style.width = `${(out.per_token_bytes / maxBytes) * 100}%`;
  $("bar-mha-val").textContent = out.per_token_mha_human;
  $("bar-this-val").textContent = out.per_token_human;
  $("bar-this-name").textContent = `${$("model-select").value} (kv_heads = ${out.kv_heads})`;

  if (out.uses_gqa_or_mqa) {
    note.textContent = `With ${out.kv_heads} KV heads vs ${out.attention_heads} attention heads, this shape uses ${out.savings_factor.toFixed(1)}x less KV cache per token than full multi-head attention.`;
  } else {
    note.textContent =
      "This shape uses full multi-head attention (kv_heads = attention_heads), so there is no GQA/MQA saving. Try a gqa-* preset or lower the custom KV heads.";
  }
}

function wireTeach() {
  const bindings = [
    ["t-tokens", "t-tokens-out"],
    ["t-heads", "t-heads-out"],
    ["t-dim", "t-dim-out"],
  ];
  for (const [rangeId, outId] of bindings) {
    $(rangeId).addEventListener("input", () => {
      $(outId).textContent = $(rangeId).value;
    });
  }
  $("run-teach").addEventListener("click", runTeach);
}

function runTeach() {
  const button = $("run-teach");
  button.disabled = true;
  button.textContent = "Running\u2026";

  // Defer so the browser can paint the disabled state before the compute blocks.
  setTimeout(() => {
    try {
      const out = JSON.parse(
        pyodide.globals.get("teach_json")(
          Number($("t-tokens").value),
          Number($("t-heads").value),
          Number($("t-dim").value),
          Number($("t-seed").value)
        )
      );
      if (!out.ok) {
        renderTeachError(out.error);
      } else {
        renderTeach(out);
      }
    } finally {
      button.disabled = false;
      button.textContent = "Run the demo";
    }
  }, 20);
}

function renderTeachError(message) {
  const callout = $("teach-callout");
  callout.hidden = false;
  callout.innerHTML = `<span class="error">Could not run demo: ${escapeHtml(message)}</span>`;
  $("teach-chart").hidden = true;
  $("teach-table").hidden = true;
}

function renderTeach(out) {
  const callout = $("teach-callout");
  callout.hidden = false;
  const matches = out.max_abs_diff < 1e-9;
  callout.innerHTML = `
    <strong>Outputs match: max abs diff = ${out.max_abs_diff.toExponential(2)}</strong>
    ${matches ? "(effectively zero)" : ""}.
    Full recompute processed <strong>${out.full_kv_projection_rows}</strong> K/V projection rows;
    cached decode processed <strong>${out.cached_kv_projection_rows}</strong> -
    a <strong>${out.kv_projection_reduction.toFixed(2)}x</strong> reduction.
    Attention score pairs are identical (${out.full_attention_pairs}), because the query still
    attends over the whole visible prefix either way.
  `;

  const chart = $("teach-chart");
  chart.hidden = false;
  const maxRows = Math.max(out.full_kv_projection_rows, out.cached_kv_projection_rows);
  $("bar-full").style.width = `${(out.full_kv_projection_rows / maxRows) * 100}%`;
  $("bar-cached").style.width = `${(out.cached_kv_projection_rows / maxRows) * 100}%`;
  $("bar-full-val").textContent = `${out.full_kv_projection_rows} rows`;
  $("bar-cached-val").textContent = `${out.cached_kv_projection_rows} rows`;

  renderTeachTable(out);
}

function renderTeachTable(out) {
  const order = [
    ["tokens", "Tokens"],
    ["heads", "Heads"],
    ["head_dim", "Head dim"],
    ["max_abs_diff", "Max abs diff"],
    ["full_kv_projection_rows", "Full K/V projection rows"],
    ["cached_kv_projection_rows", "Cached K/V projection rows"],
    ["kv_projection_reduction", "K/V projection reduction"],
    ["full_attention_pairs", "Full attention pairs"],
    ["cached_attention_pairs", "Cached attention pairs"],
    ["full_elapsed_ms", "Full elapsed (ms)"],
    ["cached_elapsed_ms", "Cached elapsed (ms)"],
  ];
  const rows = order
    .map(([key, label]) => {
      const value = out[key];
      const display =
        typeof value === "number" && !Number.isInteger(value) ? value.toFixed(6) : value;
      return `<tr><td>${label}</td><td>${display}</td></tr>`;
    })
    .join("");
  const wrap = $("teach-table");
  wrap.hidden = false;
  wrap.innerHTML = `<table><thead><tr><th>Metric</th><th>Value</th></tr></thead><tbody>${rows}</tbody></table>`;
}

function escapeHtml(str) {
  return String(str)
    .replace(/&/g, "&amp;")
    .replace(/</g, "&lt;")
    .replace(/>/g, "&gt;");
}

boot();
