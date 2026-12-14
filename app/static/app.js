"use strict";

const KEY_STORAGE = "am_api_key";
const LAYERS = ["working", "episodic", "semantic", "procedural"];

const state = {
  apiKey: sessionStorage.getItem(KEY_STORAGE) || "",
  authRequired: true,
  principal: null,
  config: null,
  scenarios: [],
  memories: { working: {}, episodic: [], semantic: [], procedural: [], mutation_log: [] },
  lastChatResult: null,
  studioTab: "working",
  storeTab: "episodic",
  flowEvents: [],
  storeData: { objects: [], stats: {} },
  pendingJobs: new Map(), // job_id -> status element in a chat bubble
  sseAbort: null,
  booted: false,
};

const $ = (id) => document.getElementById(id);

function escapeHtml(text) {
  return String(text ?? "")
    .replace(/&/g, "&amp;")
    .replace(/</g, "&lt;")
    .replace(/>/g, "&gt;")
    .replace(/"/g, "&quot;")
    .replace(/'/g, "&#39;");
}

function renderMarkdown(text) {
  let html = escapeHtml(text || "");
  html = html.replace(/```(\w*)\n([\s\S]*?)```/g, (_, _lang, code) => `<pre><code>${code}</code></pre>`);
  html = html.replace(/`([^`\n]+)`/g, "<code>$1</code>");
  html = html.replace(/\*\*([^*]+)\*\*/g, "<strong>$1</strong>");

  const out = [];
  let inList = false;
  for (const line of html.split("\n")) {
    if (/^\s*[-*]\s+/.test(line)) {
      if (!inList) {
        out.push("<ul>");
        inList = true;
      }
      out.push(`<li>${line.replace(/^\s*[-*]\s+/, "")}</li>`);
      continue;
    }
    if (inList) {
      out.push("</ul>");
      inList = false;
    }
    const heading = line.match(/^(#{1,4})\s+(.*)$/);
    if (heading) out.push(`<p><strong>${heading[2]}</strong></p>`);
    else if (line.trim()) out.push(`<p>${line}</p>`);
  }
  if (inList) out.push("</ul>");
  return out.join("");
}

function showToast(msg, kind = "ok") {
  const el = $("toast-banner");
  el.textContent = msg;
  el.classList.toggle("error", kind === "error");
  el.classList.remove("hidden");
  clearTimeout(showToast._timer);
  showToast._timer = setTimeout(() => el.classList.add("hidden"), kind === "error" ? 7000 : 3500);
}

// ---------------- API & auth ----------------
class ApiError extends Error {
  constructor(status, detail) {
    super(detail);
    this.status = status;
  }
}

function authHeaders() {
  return state.apiKey ? { "X-API-Key": state.apiKey } : {};
}

async function api(path, options = {}) {
  const res = await fetch(path, {
    ...options,
    headers: { "Content-Type": "application/json", ...authHeaders(), ...(options.headers || {}) },
  });
  if (!res.ok) {
    let detail = await res.text();
    try {
      const parsed = JSON.parse(detail);
      detail = typeof parsed.detail === "string" ? parsed.detail : JSON.stringify(parsed.detail ?? parsed);
    } catch (_) {}
    if (res.status === 401 && state.authRequired) showLogin(detail);
    throw new ApiError(res.status, detail || res.statusText);
  }
  return res.json();
}

/** Run an async UI action with a busy button and a visible error instead of a silent rejection. */
async function withBusy(btn, fn) {
  const original = btn ? btn.innerHTML : "";
  if (btn) {
    btn.disabled = true;
    btn.innerHTML = `<span class="spinner"></span> ${original}`;
  }
  try {
    return await fn();
  } catch (err) {
    if (!(err instanceof ApiError && err.status === 401)) showToast(err.message || String(err), "error");
    return undefined;
  } finally {
    if (btn) {
      btn.disabled = false;
      btn.innerHTML = original;
    }
  }
}

function on(id, event, handler) {
  const el = $(id);
  if (el) el.addEventListener(event, handler);
}

function showLogin(message = "") {
  $("login-overlay").classList.remove("hidden");
  $("login-error").classList.toggle("hidden", !message);
  $("login-error").textContent = message;
  setTimeout(() => $("login-key").focus(), 0);
}

on("login-form", "submit", async (e) => {
  e.preventDefault();
  const key = $("login-key").value.trim();
  if (!key) return;
  state.apiKey = key;
  try {
    const who = await api("/api/whoami");
    sessionStorage.setItem(KEY_STORAGE, key);
    state.principal = who.principal;
    $("login-overlay").classList.add("hidden");
    $("login-key").value = "";
    await boot();
  } catch (err) {
    state.apiKey = "";
    showLogin(err.message);
  }
});

on("btn-logout", "click", () => {
  sessionStorage.removeItem(KEY_STORAGE);
  state.apiKey = "";
  if (state.sseAbort) state.sseAbort.abort();
  window.location.reload();
});

function getIdentity() {
  return {
    user_id: $("input-user-id").value.trim() || "demo_engineer",
    agent_id: $("input-agent-id").value.trim() || "memory_studio_agent",
    run_id: $("input-run-id").value.trim() || "session_1",
  };
}

function getEnabledLayers() {
  return Object.fromEntries(LAYERS.map((l) => [l, $(`ablate-${l}`).checked]));
}

// ---------------- Navigation ----------------
function navigateTo(pageName, updateHash = true) {
  const target = $(`page-${pageName}`);
  if (!target) return;
  document.querySelectorAll(".nav-item").forEach((b) => b.classList.toggle("active", b.dataset.page === pageName));
  document.querySelectorAll(".page").forEach((p) => p.classList.toggle("active", p.id === `page-${pageName}`));
  if (updateHash) window.location.hash = `#${pageName}`;
  if (!state.booted) return;
  if (pageName === "store") withBusy(null, refreshStoreExplorer);
  if (pageName === "flow") withBusy(null, refreshJobs);
  if (pageName === "models") withBusy(null, loadStatus);
}

document.querySelectorAll(".nav-item").forEach((btn) => btn.addEventListener("click", () => navigateTo(btn.dataset.page)));
window.addEventListener("hashchange", () => {
  const page = window.location.hash.replace("#", "");
  if (page) navigateTo(page, false);
});

on("btn-toggle-xray", "click", () => {
  const drawer = $("chat-xray-drawer");
  drawer.classList.toggle("collapsed");
  $("btn-toggle-xray").textContent = drawer.classList.contains("collapsed") ? "Turn Context ◂" : "Turn Context ▸";
});

document.querySelectorAll("#studio-inspector-tabs .subtab").forEach((btn) => {
  btn.addEventListener("click", () => {
    document.querySelectorAll("#studio-inspector-tabs .subtab").forEach((b) => b.classList.remove("active"));
    btn.classList.add("active");
    state.studioTab = btn.dataset.tab;
    renderStudioInspector();
  });
});

document.querySelectorAll("#store-layer-tabs .subtab").forEach((btn) => {
  btn.addEventListener("click", () => {
    document.querySelectorAll("#store-layer-tabs .subtab").forEach((b) => b.classList.remove("active"));
    btn.classList.add("active");
    state.storeTab = btn.dataset.storeTab;
    renderStoreExplorer();
  });
});

// ---------------- Status & Config ----------------
function setBadge(id, ok, label, title = "") {
  const el = $(id);
  el.innerHTML = `<span class="dot ${ok === true ? "ok" : ok === false ? "bad" : ""}"></span>${escapeHtml(label)}`;
  el.title = title;
}

async function loadStatus() {
  const st = await api("/api/status");
  const vs = st.vector_store || {};
  const os = st.storage || {};
  setBadge("badge-vector", vs.reachable, vs.backend === "qdrant_server" ? "Qdrant server" : "Qdrant embedded", vs.error || vs.url || vs.path || "");
  setBadge("badge-storage", os.reachable, os.label || os.backend || "?", os.error || os.endpoint_url || os.root || "");
  $("badge-writeback").textContent = `${st.writeback.mode}${st.writeback.pending ? ` • ${st.writeback.pending} pending` : ""}`;
  if (st.mlflow && st.mlflow.ui_url) $("mlflow-link").href = st.mlflow.ui_url;
  state.principal = st.principal;
  $("badge-principal").textContent = st.principal ? `${st.principal.name} (${st.principal.role})` : "—";
  $("btn-logout").classList.toggle("hidden", !state.authRequired);

  const objectRows = os.label === "local"
    ? `<div>Path: <code>${escapeHtml(os.root)}</code></div>`
    : `<div>Endpoint: <code>${escapeHtml(os.endpoint_url)}</code></div><div>Bucket / prefix: <code>${escapeHtml(os.bucket)}/${escapeHtml(os.prefix)}</code></div>`;
  $("infra-status").innerHTML = `
    <div class="infra-item"><strong><span class="dot ${os.reachable ? "ok" : "bad"}"></span>Object store: ${escapeHtml(os.label || "?")}</strong>
      ${objectRows}
      <div class="muted">${os.object_count ?? 0} objects • ${os.total_bytes ?? 0} bytes${os.error ? ` • ${escapeHtml(os.error)}` : ""}</div></div>
    <div class="infra-item"><strong><span class="dot ${vs.reachable ? "ok" : "bad"}"></span>Vector store: ${escapeHtml(vs.backend)}</strong>
      <div><code>${escapeHtml(vs.url || vs.path || "")}</code></div>
      <div class="muted">${(vs.collections || []).map(escapeHtml).join(", ") || (vs.error ? escapeHtml(vs.error) : "no collections yet")}</div></div>
    <div class="infra-item"><strong><span class="dot ${(st.working_store || {}).reachable ? "ok" : "bad"}"></span>Working memory: ${escapeHtml((st.working_store || {}).backend || "?")}</strong>
      <div><code>${escapeHtml((st.working_store || {}).location || "")}</code></div>
      <div class="muted">${(st.working_store || {}).sessions ?? 0} session(s)${(st.working_store || {}).error ? ` • ${escapeHtml(st.working_store.error)}` : ""} • roll back with <code>WORKING_BACKEND=sqlite</code></div></div>
    <div class="infra-item"><strong>Writeback: ${escapeHtml(st.writeback.mode)}</strong>
      <div class="muted">${st.writeback.pending} job(s) pending</div></div>
  `;
  return st;
}

async function loadConfig() {
  const cfgResp = await api("/api/config");
  state.config = cfgResp.config;
  const eff = cfgResp.effective || {};
  $("badge-model").textContent = `${eff.chat_model || "?"}`;
  $("badge-model").title = `chat ${eff.chat_provider}:${eff.chat_model} • extractor ${eff.extractor_provider}:${eff.extractor_model} (num_ctx ${eff.extractor_num_ctx})`;
  $("badge-ctx").textContent = `${eff.total_context_tokens || 4096} tok`;
  populateConfigForm(cfgResp.config);
  const isAdmin = !state.principal || state.principal.role === "admin";
  document.querySelectorAll("[data-save-config], [data-preset], #btn-reset-config, #btn-discover-models").forEach((b) => {
    b.disabled = !isAdmin;
    b.title = isAdmin ? "" : "Requires an admin API key";
  });
}

function setVal(id, value) {
  const el = $(id);
  if (!el) return;
  if (el.type === "checkbox") el.checked = Boolean(value);
  else el.value = value ?? "";
}

function populateConfigForm(cfg) {
  if (!cfg) return;
  setVal("cfg-llm-provider", cfg.llm.provider);
  setVal("cfg-llm-base-url", cfg.llm.base_url);
  setVal("cfg-llm-model", cfg.llm.model_id);
  setVal("cfg-llm-api-key", "");
  $("cfg-llm-key-status").textContent = cfg.llm.has_api_key ? `Key active: ${cfg.llm.api_key_masked || "local"}` : "No key configured";
  setVal("cfg-llm-thinking", cfg.llm.thinking_mode || "off");
  setVal("cfg-llm-temp", cfg.llm.temperature);
  setVal("cfg-llm-top-p", cfg.llm.top_p);
  setVal("cfg-llm-max-out", cfg.llm.max_output_tokens);
  setVal("cfg-llm-reasoning-budget", cfg.llm.reasoning_budget);

  setVal("cfg-split-extractor", cfg.use_separate_extractor);
  $("cfg-extractor-box").classList.toggle("hidden", !cfg.use_separate_extractor);
  setVal("cfg-ext-provider", cfg.extractor_llm.provider);
  setVal("cfg-ext-base-url", cfg.extractor_llm.base_url);
  setVal("cfg-ext-model", cfg.extractor_llm.model_id);
  setVal("cfg-ext-api-key", "");

  setVal("cfg-total-ctx", cfg.context_budget.total_context_tokens);
  setVal("cfg-sys-tokens", cfg.context_budget.system_prompt_tokens);
  setVal("cfg-overflow-strategy", cfg.context_budget.overflow_strategy);
  setVal("cfg-priority-order", (cfg.context_budget.layer_priority_order || []).join(","));
  setVal("cfg-sync-num-ctx", cfg.context_budget.sync_num_ctx_to_context_length);

  setVal("cfg-emb-provider", cfg.embedder.provider);
  setVal("cfg-emb-model", cfg.embedder.model);
  setVal("cfg-emb-dims", cfg.embedder.embedding_dims);
  setVal("cfg-emb-base-url", cfg.embedder.base_url);

  setVal("cfg-wm-enabled", cfg.working.enabled);
  setVal("cfg-wm-auto-consolidate", cfg.working.auto_consolidate_on_overflow);
  setVal("cfg-wm-max-turns", cfg.working.max_turns);
  setVal("cfg-wm-max-tokens", cfg.working.max_tokens);
  setVal("cfg-wm-eviction", cfg.working.eviction_policy);
  setVal("cfg-wm-scratchpad", cfg.working.include_scratchpad);

  setVal("cfg-em-enabled", cfg.episodic.enabled);
  setVal("cfg-em-topk", cfg.episodic.top_k);
  setVal("cfg-em-max-tokens", cfg.episodic.max_tokens);
  setVal("cfg-em-threshold", cfg.episodic.similarity_threshold);
  setVal("cfg-em-recency-weight", cfg.episodic.recency_weight);
  setVal("cfg-em-half-life", cfg.episodic.decay_half_life_hours);
  setVal("cfg-em-trigger", cfg.episodic.consolidation_trigger);
  setVal("cfg-em-interval", cfg.episodic.consolidation_interval_turns);
  setVal("cfg-em-prompt", cfg.episodic.custom_extraction_prompt);

  setVal("cfg-sm-enabled", cfg.semantic.enabled);
  setVal("cfg-sm-infer", cfg.semantic.supersede_conflicts);
  setVal("cfg-sm-topk", cfg.semantic.top_k);
  setVal("cfg-sm-max-tokens", cfg.semantic.max_tokens);
  setVal("cfg-sm-threshold", cfg.semantic.similarity_threshold);
  setVal("cfg-sm-mode", cfg.semantic.extraction_mode);
  setVal("cfg-sm-prompt", cfg.semantic.custom_fact_extraction_prompt);

  setVal("cfg-pm-enabled", cfg.procedural.enabled);
  setVal("cfg-pm-autolearn", cfg.procedural.auto_learn_from_feedback);
  setVal("cfg-pm-topk", cfg.procedural.top_k);
  setVal("cfg-pm-max-tokens", cfg.procedural.max_tokens);
  setVal("cfg-pm-mode", cfg.procedural.retrieval_mode);
  setVal("cfg-pm-infer", cfg.procedural.infer_on_add);
  setVal("cfg-pm-prompt", cfg.procedural.custom_rule_extraction_prompt);

  setVal("cfg-wb-mode", cfg.writeback.mode);
  setVal("cfg-wb-retries", cfg.writeback.max_retries);

  setVal("cfg-tools-enabled", cfg.tools.files_enabled);
  setVal("cfg-tools-rounds", cfg.tools.max_tool_rounds);
  setVal("cfg-tools-read-chars", cfg.tools.read_max_chars);
  setVal("cfg-tools-upload-mb", cfg.tools.max_upload_mb);
  $("chk-file-tools").checked = Boolean(cfg.tools.files_enabled);
  $("chk-file-tools").disabled = !cfg.tools.files_enabled;
}

on("cfg-split-extractor", "change", (e) => $("cfg-extractor-box").classList.toggle("hidden", !e.target.checked));

on("cfg-llm-provider", "change", (e) => {
  const p = e.target.value;
  if (p === "ollama") {
    $("cfg-llm-base-url").value = "http://localhost:11434/v1";
    $("cfg-llm-model").value = "qwen3.5:0.8b";
    $("cfg-llm-thinking").value = "off";
  } else if (p === "bedrock_mantle") {
    $("cfg-llm-base-url").value = "https://bedrock-mantle.us-east-1.api.aws/v1";
    $("cfg-llm-model").value = "nvidia.nemotron-super-3-120b";
    $("cfg-llm-thinking").value = "budget";
  }
});

on("btn-discover-models", "click", (e) =>
  withBusy(e.currentTarget, async () => {
    const resp = await api("/api/providers/models", {
      method: "POST",
      body: JSON.stringify({
        provider: $("cfg-llm-provider").value,
        base_url: $("cfg-llm-base-url").value.trim(),
        api_key: $("cfg-llm-api-key").value.trim(),
      }),
    });
    const sel = $("cfg-discovered-models");
    sel.innerHTML = "";
    if (!resp.models || !resp.models.length) {
      sel.innerHTML = `<option value="">${escapeHtml(resp.error || "No models found")}</option>`;
      return;
    }
    for (const m of resp.models) {
      const opt = document.createElement("option");
      opt.value = m.id;
      opt.textContent = m.parameter_size ? `${m.id} (${m.parameter_size})` : m.id;
      sel.appendChild(opt);
    }
  })
);

on("cfg-discovered-models", "change", (e) => {
  if (e.target.value) $("cfg-llm-model").value = e.target.value;
});

const num = (id) => parseFloat($(id).value);
const int = (id) => parseInt($(id).value, 10);

function buildConfigPatch() {
  const priorityOrder = $("cfg-priority-order").value.split(",").map((s) => s.trim()).filter(Boolean);
  const patch = {
    use_separate_extractor: $("cfg-split-extractor").checked,
    llm: {
      provider: $("cfg-llm-provider").value,
      base_url: $("cfg-llm-base-url").value.trim(),
      model_id: $("cfg-llm-model").value.trim(),
      thinking_mode: $("cfg-llm-thinking").value,
      temperature: num("cfg-llm-temp"),
      top_p: num("cfg-llm-top-p"),
      max_output_tokens: int("cfg-llm-max-out"),
      reasoning_budget: int("cfg-llm-reasoning-budget"),
    },
    extractor_llm: {
      provider: $("cfg-ext-provider").value,
      base_url: $("cfg-ext-base-url").value.trim(),
      model_id: $("cfg-ext-model").value.trim(),
    },
    context_budget: {
      total_context_tokens: int("cfg-total-ctx"),
      system_prompt_tokens: int("cfg-sys-tokens"),
      overflow_strategy: $("cfg-overflow-strategy").value,
      layer_priority_order: priorityOrder.length ? priorityOrder : ["procedural", "working", "semantic", "episodic"],
      sync_num_ctx_to_context_length: $("cfg-sync-num-ctx").checked,
    },
    embedder: {
      provider: $("cfg-emb-provider").value,
      model: $("cfg-emb-model").value.trim(),
      embedding_dims: int("cfg-emb-dims"),
      base_url: $("cfg-emb-base-url").value.trim(),
    },
    working: {
      enabled: $("cfg-wm-enabled").checked,
      auto_consolidate_on_overflow: $("cfg-wm-auto-consolidate").checked,
      max_turns: int("cfg-wm-max-turns"),
      max_tokens: int("cfg-wm-max-tokens"),
      eviction_policy: $("cfg-wm-eviction").value,
      include_scratchpad: $("cfg-wm-scratchpad").checked,
    },
    episodic: {
      enabled: $("cfg-em-enabled").checked,
      top_k: int("cfg-em-topk"),
      max_tokens: int("cfg-em-max-tokens"),
      similarity_threshold: num("cfg-em-threshold"),
      recency_weight: num("cfg-em-recency-weight"),
      decay_half_life_hours: num("cfg-em-half-life"),
      consolidation_trigger: $("cfg-em-trigger").value,
      consolidation_interval_turns: int("cfg-em-interval"),
      custom_extraction_prompt: $("cfg-em-prompt").value,
    },
    semantic: {
      enabled: $("cfg-sm-enabled").checked,
      supersede_conflicts: $("cfg-sm-infer").checked,
      top_k: int("cfg-sm-topk"),
      max_tokens: int("cfg-sm-max-tokens"),
      similarity_threshold: num("cfg-sm-threshold"),
      extraction_mode: $("cfg-sm-mode").value,
      custom_fact_extraction_prompt: $("cfg-sm-prompt").value,
    },
    procedural: {
      enabled: $("cfg-pm-enabled").checked,
      auto_learn_from_feedback: $("cfg-pm-autolearn").checked,
      top_k: int("cfg-pm-topk"),
      max_tokens: int("cfg-pm-max-tokens"),
      retrieval_mode: $("cfg-pm-mode").value,
      infer_on_add: $("cfg-pm-infer").checked,
      custom_rule_extraction_prompt: $("cfg-pm-prompt").value,
    },
    writeback: {
      mode: $("cfg-wb-mode").value,
      max_retries: int("cfg-wb-retries"),
    },
    tools: {
      files_enabled: $("cfg-tools-enabled").checked,
      max_tool_rounds: int("cfg-tools-rounds"),
      read_max_chars: int("cfg-tools-read-chars"),
      max_upload_mb: int("cfg-tools-upload-mb"),
    },
  };
  const keyVal = $("cfg-llm-api-key").value.trim();
  if (keyVal) patch.llm.api_key = keyVal;
  const extKeyVal = $("cfg-ext-api-key").value.trim();
  if (extKeyVal) patch.extractor_llm.api_key = extKeyVal;
  return patch;
}

document.querySelectorAll("[data-save-config]").forEach((btn) =>
  btn.addEventListener("click", () =>
    withBusy(btn, async () => {
      await api("/api/config", { method: "PATCH", body: JSON.stringify(buildConfigPatch()) });
      await Promise.all([loadConfig(), loadStatus()]);
      showToast("Configuration applied and saved.");
    })
  )
);

document.querySelectorAll("[data-preset]").forEach((btn) =>
  btn.addEventListener("click", () =>
    withBusy(btn, async () => {
      await api(`/api/config/preset/${encodeURIComponent(btn.dataset.preset)}`, { method: "POST" });
      await loadConfig();
      showToast(`Loaded preset: ${btn.dataset.preset}`);
    })
  )
);

on("btn-reset-config", "click", (e) =>
  withBusy(e.currentTarget, async () => {
    if (!confirm("Reset all memory and model settings to the default preset?")) return;
    await api("/api/config/reset", { method: "POST" });
    await loadConfig();
    showToast("Reset to default preset.");
  })
);

on("btn-export-config", "click", () => {
  if (!state.config) return;
  const blob = new Blob([JSON.stringify(state.config, null, 2)], { type: "application/json" });
  const a = document.createElement("a");
  a.href = URL.createObjectURL(blob);
  a.download = "agent_memory_config.json";
  a.click();
  URL.revokeObjectURL(a.href);
});

on("btn-infra-refresh", "click", (e) => withBusy(e.currentTarget, loadStatus));

// ---------------- Scenarios & Ablation ----------------
async function loadScenarios() {
  const data = await api("/api/scenarios");
  state.scenarios = data.scenarios || [];
  const sel = $("scenario-select");
  sel.innerHTML = "";
  for (const sc of state.scenarios) {
    const opt = document.createElement("option");
    opt.value = sc.id;
    opt.textContent = sc.title;
    sel.appendChild(opt);
  }
  renderScenarioSteps();
}

function renderScenarioSteps() {
  const sc = state.scenarios.find((s) => s.id === $("scenario-select").value);
  if (!sc) return;
  $("scenario-title").textContent = sc.title;
  $("scenario-desc").textContent = sc.description;
  $("scenario-focus-badge").textContent = sc.memory_focus;

  const container = $("scenario-steps");
  container.innerHTML = "";
  for (const step of sc.steps) {
    const card = document.createElement("div");
    card.className = "step-card";
    card.innerHTML = `
      <div>
        <div class="step-title">Step ${step.index + 1}: ${escapeHtml(step.title)}</div>
        <div class="step-prompt">${escapeHtml(step.prompt || step.expected_highlight)}</div>
      </div>
      <div class="row-gap" style="justify-content:space-between">
        <span class="pill small">${escapeHtml(step.action)}</span>
        <button class="btn btn-xs btn-primary" type="button">Run Step</button>
      </div>`;
    const btn = card.querySelector("button");
    btn.addEventListener("click", () => withBusy(btn, () => runScenarioStep(sc, step)));
    container.appendChild(card);
  }
}
on("scenario-select", "change", renderScenarioSteps);

async function runScenarioStep(sc, step) {
  $("input-user-id").value = sc.user_id;
  $("input-agent-id").value = sc.agent_id;
  if (step.session_id) $("input-run-id").value = step.session_id;

  $("scenario-output-box").classList.remove("hidden");
  $("scenario-output-meta").textContent = `Running ${step.title}… (waits for earlier background writeback first)`;
  $("scenario-output-body").textContent = "";

  const body = { step_index: step.index };
  if (step.action === "chat") {
    body.enabled_layers = getEnabledLayers();
    appendChatBubble("user", step.prompt);
  }
  const res = await api(`/api/scenarios/${encodeURIComponent(sc.id)}/step`, { method: "POST", body: JSON.stringify(body) });

  if (step.action === "chat") {
    const r = res.result;
    handleChatResult(r);
    $("scenario-output-meta").textContent = `${step.title} • ${r.latency_ms}ms • retrieved E:${r.retrieved.episodic.length} S:${r.retrieved.semantic.length} P:${r.retrieved.procedural.length}`;
    $("scenario-output-body").innerHTML =
      renderMarkdown(r.reply) + `<p class="small muted">Expected: ${escapeHtml(step.expected_highlight)}</p>`;
  } else {
    $("scenario-output-meta").textContent = `${step.title} (${step.action})`;
    $("scenario-output-body").innerHTML = renderMarkdown(
      `**${step.expected_highlight}**\n\n\`\`\`json\n${JSON.stringify(res.result, null, 2)}\n\`\`\``
    );
    await refreshMemories();
  }
  showToast(`Completed: ${step.title}`);
}

on("btn-run-ablation", "click", (e) =>
  withBusy(e.currentTarget, async () => {
    const text = $("ablation-prompt-input").value.trim();
    if (!text) return;
    const ablatedLayers = Object.fromEntries(LAYERS.map((l) => [l, $(`lab-${l}`).checked]));
    const grid = $("ablation-result");
    grid.classList.remove("hidden");
    grid.innerHTML = '<div class="empty-state"><span class="spinner"></span> Running both variants…</div>';
    const res = await api("/api/ablation", {
      method: "POST",
      body: JSON.stringify({
        ...getIdentity(),
        message: text,
        baseline_layers: Object.fromEntries(LAYERS.map((l) => [l, true])),
        ablated_layers: ablatedLayers,
      }),
    });
    const enabled = LAYERS.filter((l) => ablatedLayers[l]).join(", ") || "none";
    const col = (title, r) => `
      <div class="ablation-col">
        <h4>${escapeHtml(title)}</h4>
        <p class="small muted">${r.latency_ms} ms • ${r.budget_report.used_input_tokens} prompt tok • E:${r.retrieved.episodic.length} S:${r.retrieved.semantic.length} P:${r.retrieved.procedural.length}</p>
        <div class="markdown-body">${renderMarkdown(r.reply)}</div>
      </div>`;
    grid.innerHTML = col("Baseline (all 4 layers)", res.baseline) + col(`Ablated (${enabled})`, res.ablated);
  }).finally(() => {
    const grid = $("ablation-result");
    if (grid.querySelector(".spinner")) grid.innerHTML = '<div class="empty-state">Ablation failed. See the error message.</div>';
  })
);

// ---------------- Chat ----------------
function clearWelcome() {
  const welcome = $("chat-messages").querySelector(".welcome-card");
  if (welcome) welcome.remove();
}

function appendChatBubble(role, text, meta = null, extraClass = "") {
  clearWelcome();
  const box = $("chat-messages");
  const div = document.createElement("div");
  div.className = `chat-bubble ${role} ${extraClass}`.trim();
  if (role === "user") {
    div.textContent = text;
  } else {
    const body = document.createElement("div");
    body.className = "markdown-body";
    body.innerHTML = renderMarkdown(text);
    div.appendChild(body);
  }
  if (role === "assistant" && meta && meta.usage) decorateAssistantBubble(div, meta);
  box.appendChild(div);
  box.scrollTop = box.scrollHeight;
  return div;
}

function decorateAssistantBubble(div, meta) {
  const retrieved = meta.retrieved || {};
  const metaBar = document.createElement("div");
  metaBar.className = "chat-meta";
  metaBar.innerHTML = `
    <span class="pill pill-episodic">Episodic: ${(retrieved.episodic || []).length}</span>
    <span class="pill pill-semantic">Semantic: ${(retrieved.semantic || []).length}</span>
    <span class="pill pill-procedural">Procedural: ${(retrieved.procedural || []).length}</span>
    <span class="pill">${meta.latency_ms || 0} ms • ${meta.usage.total_tokens || 0} tok</span>
    ${meta.mlflow_trace_url ? `<a class="btn btn-xs btn-outline" href="${escapeHtml(meta.mlflow_trace_url)}" target="_blank" rel="noopener">Trace ↗</a>` : ""}`;
  div.appendChild(metaBar);

  if ((meta.tool_calls || []).length) {
    const tl = document.createElement("div");
    tl.className = "tool-log";
    tl.innerHTML = meta.tool_calls
      .map((t) => `<div class="tool-row ${t.ok ? "" : "failed"}"><span class="pill pill-storage">${escapeHtml(t.tool)}</span> ${escapeHtml(t.summary)}</div>`)
      .join("");
    div.appendChild(tl);
    if (meta.tool_calls.some((t) => t.ok && ["write_file", "delete_file"].includes(t.tool)) && state.storeTab === "files") {
      refreshFiles().catch(() => {});
    }
  }

  const wb = document.createElement("div");
  wb.className = "wb-status";
  div.appendChild(wb);
  const job = meta.writeback;
  if (!job) {
    wb.innerHTML = '<span class="pill">Memory not updated (read-only turn)</span>';
  } else if (job.mode === "sync" || job.status === "done") {
    renderWritebackStatus(wb, { status: "done", duration_ms: job.duration_ms }, meta.mutations);
  } else {
    wb.innerHTML = `<span class="spinner"></span> Saving to long-term memory in the background (job ${escapeHtml(job.job_id)})…`;
    state.pendingJobs.set(job.job_id, wb);
    pollJob(job.job_id);
  }

  if (meta.reasoning) {
    const det = document.createElement("details");
    det.innerHTML = `<summary class="small muted" style="cursor:pointer;margin-top:6px;">Thinking trace</summary><pre class="json-preview">${escapeHtml(meta.reasoning)}</pre>`;
    div.appendChild(det);
  }
}

function renderWritebackStatus(el, job, mutations) {
  const res = mutations || job.result || {};
  if (job.status === "failed") {
    el.innerHTML = `<span class="pill failed">Writeback failed</span> <span>${escapeHtml(job.error || "")}</span>`;
    return;
  }
  const evs = [
    ...(res.semantic_events || []).map((e) => ["semantic", e]),
    ...(res.episodic_events || []).map((e) => ["episodic", e]),
    ...(res.procedural_events || []).map((e) => ["procedural", e]),
  ];
  const chips = evs
    .map(([layer, e]) => `<span class="pill pill-${layer}" title="${escapeHtml(e.memory || "")}">${escapeHtml(layer)} ${escapeHtml(e.event || "ADD")}</span>`)
    .join(" ");
  el.innerHTML = `<span class="pill done">Memory saved${job.duration_ms ? ` in ${Math.round(job.duration_ms)} ms` : ""}</span> ${chips || '<span class="muted">nothing new to store</span>'}`;
}

async function pollJob(jobId, attempt = 0) {
  // SSE normally resolves the job first; polling covers dropped streams.
  await new Promise((r) => setTimeout(r, Math.min(1500 + attempt * 1000, 6000)));
  if (!state.pendingJobs.has(jobId)) return;
  try {
    const job = await api(`/api/writeback/jobs/${encodeURIComponent(jobId)}`);
    if (job.status === "done" || job.status === "failed") return resolveJob(job);
  } catch (_) {}
  if (attempt < 60) pollJob(jobId, attempt + 1);
}

async function resolveJob(jobOrId) {
  let job = jobOrId;
  if (typeof jobOrId === "string") {
    try {
      job = await api(`/api/writeback/jobs/${encodeURIComponent(jobOrId)}`);
    } catch (_) {
      return;
    }
  }
  const el = state.pendingJobs.get(job.job_id);
  if (!el) return;
  state.pendingJobs.delete(job.job_id);
  renderWritebackStatus(el, job);
  if (state.lastChatResult && state.lastChatResult.writeback && state.lastChatResult.writeback.job_id === job.job_id) {
    state.lastChatResult.writeback = { ...state.lastChatResult.writeback, status: job.status, duration_ms: job.duration_ms };
    state.lastChatResult.mutations = job.result || state.lastChatResult.mutations;
    updateLiveDiffPanel(state.lastChatResult);
  }
  refreshMemories().catch(() => {});
  if ($("page-flow").classList.contains("active")) refreshJobs().catch(() => {});
}

function handleChatResult(result) {
  state.lastChatResult = result;
  appendChatBubble("assistant", result.reply, result);
  renderBudgetMeter(result.budget_report);
  updateLiveDiffPanel(result);
  refreshMemories().catch(() => {});
}

async function sendChat(overrideText = null) {
  const text = (overrideText ?? $("chat-input").value).trim();
  if (!text) return;
  if (!overrideText) $("chat-input").value = "";
  appendChatBubble("user", text);
  const pending = appendChatBubble("assistant", "Thinking…", null, "pending");
  const btn = $("btn-send");
  btn.disabled = true;
  try {
    const res = await api("/api/chat", {
      method: "POST",
      body: JSON.stringify({
        ...getIdentity(),
        message: text,
        enabled_layers: getEnabledLayers(),
        auto_extract: $("chk-auto-extract").checked,
        use_tools: $("chk-file-tools").checked,
      }),
    });
    pending.remove();
    handleChatResult(res);
  } catch (err) {
    pending.classList.remove("pending");
    pending.classList.add("error");
    pending.querySelector(".markdown-body").innerHTML = renderMarkdown(`**Error:** ${err.message}`);
  } finally {
    btn.disabled = false;
    $("chat-input").focus();
  }
}

on("btn-send", "click", () => sendChat());
on("chat-input", "keydown", (e) => {
  if (e.key === "Enter" && !e.shiftKey && !e.isComposing) {
    e.preventDefault();
    if (!$("btn-send").disabled) sendChat();
  }
});
document.querySelectorAll("[data-quick-prompt]").forEach((btn) => btn.addEventListener("click", () => sendChat(btn.dataset.quickPrompt)));

on("btn-consolidate", "click", (e) =>
  withBusy(e.currentTarget, async () => {
    const res = await api("/api/working/consolidate", { method: "POST", body: JSON.stringify(getIdentity()) });
    await refreshMemories();
    if (res.status === "empty") showToast("Working Memory is empty; nothing to consolidate.");
    else showToast(`Consolidated ${res.turns_processed} turns: ${res.episodic_events.length} episode(s), ${res.semantic_events.length} fact event(s).`);
  })
);

on("btn-reset-working", "click", (e) =>
  withBusy(e.currentTarget, async () => {
    await api("/api/working/reset", { method: "POST", body: JSON.stringify({ ...getIdentity(), clear_scratchpad: true }) });
    await refreshMemories();
    showToast("Cleared Working Memory (long-term memory intact).");
  })
);

async function refreshMemories() {
  const q = new URLSearchParams(getIdentity()).toString();
  state.memories = await api(`/api/memories?${q}`);
  renderStudioInspector();
}

function renderBudgetMeter(report) {
  if (!report) return;
  $("budget-summary-label").textContent = `${report.used_input_tokens} / ${report.available_input_tokens} tok`;
  $("budget-meter-fill").style.width = `${Math.min(100, report.utilization_pct || 0)}%`;
  $("layer-token-bars").innerHTML = ["system", "procedural", "semantic", "episodic", "working"]
    .map((layer) => {
      const s = (report.sections || {})[layer] || { used: 0, trimmed: false };
      return `<div class="tok-box" title="${escapeHtml(layer)}${s.trimmed ? " (trimmed)" : ""}"><strong>${layer.slice(0, 4)}</strong><div>${s.used}${s.trimmed ? "✂" : ""}</div></div>`;
    })
    .join("");
}

function memItem(layer, item) {
  const superseded = Boolean(item.superseded);
  const meta = item.metadata || {};
  const when = (meta.timestamp || item.created_at || "").slice(0, 19).replace("T", " ");
  return `<div class="mem-item ${layer} ${superseded ? "superseded" : ""}">
    ${superseded ? '<span class="badge-superseded">superseded</span>' : ""}<span class="mem-text">${escapeHtml(item.memory)}</span>
    <div class="mem-meta">${escapeHtml(when)}${meta.source ? ` • ${escapeHtml(meta.source)}` : ""}${superseded && meta.supersede_reason ? ` • ${escapeHtml(meta.supersede_reason)}` : ""}</div>
  </div>`;
}

function renderStudioInspector() {
  const body = $("studio-inspector-body");
  const tab = state.studioTab;
  const m = state.memories || {};

  if (tab === "working") {
    const wm = m.working || {};
    const turns = wm.turns || [];
    body.innerHTML = `
      <div class="mem-item working">
        <div><strong>Goal:</strong> ${escapeHtml(wm.goal || "(none)")}</div>
        <div class="small muted">${wm.turn_count || 0}/${wm.max_turns || 6} turns • ${wm.total_tokens || 0}/${wm.max_tokens || 1200} tok</div>
        <details style="margin-top:6px">
          <summary class="small" style="cursor:pointer;color:var(--working)">Edit goal / scratchpad</summary>
          <div class="mem-edit">
            <input id="wm-edit-goal" type="text" value="${escapeHtml(wm.goal || "")}" placeholder="Active goal..." />
            <textarea id="wm-edit-pad" rows="3">${escapeHtml(JSON.stringify(wm.scratchpad || {}, null, 2))}</textarea>
            <button class="btn btn-xs btn-primary" id="btn-save-scratchpad" type="button">Save</button>
          </div>
        </details>
      </div>
      ${turns.length
        ? turns.map((t) => `<div class="mem-item working"><strong>${escapeHtml(t.role)}:</strong> ${escapeHtml(t.content.slice(0, 220))}${t.content.length > 220 ? "…" : ""}</div>`).join("")
        : '<div class="empty-state">Working Memory is empty.</div>'}`;
    on("btn-save-scratchpad", "click", (e) =>
      withBusy(e.currentTarget, async () => {
        let updates;
        try {
          updates = JSON.parse($("wm-edit-pad").value || "{}");
        } catch (err) {
          throw new Error(`Scratchpad must be valid JSON: ${err.message}`);
        }
        const id = getIdentity();
        await api("/api/working/scratchpad", {
          method: "POST",
          body: JSON.stringify({ user_id: id.user_id, run_id: id.run_id, goal: $("wm-edit-goal").value, updates, replace_scratchpad: true }),
        });
        await refreshMemories();
        showToast("Updated Working scratchpad.");
      })
    );
  } else if (["episodic", "semantic", "procedural"].includes(tab)) {
    const items = m[tab] || [];
    body.innerHTML = items.length ? items.map((x) => memItem(tab, x)).join("") : `<div class="empty-state">No ${tab} memories yet.</div>`;
  } else if (tab === "prompt") {
    const promptMsgs = (state.lastChatResult && state.lastChatResult.assembled_prompt) || [];
    body.innerHTML = promptMsgs.length
      ? `<pre class="json-preview">${escapeHtml(JSON.stringify(promptMsgs, null, 2))}</pre>`
      : '<div class="empty-state">Send a message to inspect the assembled prompt.</div>';
  }
}

// ---------------- Live Data-Flow (SSE over fetch so the API key travels in a header) ----------------
function setSseStatus(online, label) {
  $("sse-dot").classList.toggle("online", online);
  $("sse-status-pill").textContent = label;
}

async function connectSSE(attempt = 0) {
  if (state.sseAbort) state.sseAbort.abort();
  const ctrl = new AbortController();
  state.sseAbort = ctrl;
  try {
    const res = await fetch("/api/events/stream", { headers: authHeaders(), signal: ctrl.signal });
    if (res.status === 401) {
      setSseStatus(false, "Sign in to stream events");
      return;
    }
    if (!res.ok || !res.body) throw new Error(`HTTP ${res.status}`);
    setSseStatus(true, "Live • connected");
    attempt = 0;
    const reader = res.body.getReader();
    const decoder = new TextDecoder();
    let buffer = "";
    for (;;) {
      const { value, done } = await reader.read();
      if (done) break;
      buffer += decoder.decode(value, { stream: true });
      let idx;
      while ((idx = buffer.indexOf("\n\n")) >= 0) {
        const chunk = buffer.slice(0, idx);
        buffer = buffer.slice(idx + 2);
        const data = chunk
          .split("\n")
          .filter((l) => l.startsWith("data:"))
          .map((l) => l.slice(5).trim())
          .join("\n");
        if (!data) continue;
        try {
          ingestFlowEvent(JSON.parse(data));
        } catch (_) {}
      }
    }
  } catch (err) {
    if (ctrl.signal.aborted) return;
  }
  const delay = Math.min(30000, 1000 * 2 ** attempt);
  setSseStatus(false, `Reconnecting in ${Math.round(delay / 1000)}s…`);
  setTimeout(() => connectSSE(attempt + 1), delay);
}

function ingestFlowEvent(ev) {
  state.flowEvents.push(ev);
  if (state.flowEvents.length > 250) state.flowEvents.shift();

  const node = document.querySelector(`.pipe-node[data-stage="${CSS.escape(ev.stage || "")}"]`);
  if (node) {
    node.classList.remove("active", "done");
    node.classList.add(ev.status === "started" ? "active" : "done");
    const metricEl = $(`node-metric-${ev.stage}`);
    if (metricEl) metricEl.textContent = `${ev.summary}${ev.duration_ms != null ? ` (${ev.duration_ms}ms)` : ""}`;
    if (ev.status !== "started") setTimeout(() => node.classList.remove("active"), 900);
  }
  if (ev.event_type === "writeback_done" || ev.event_type === "writeback_failed") {
    const jobId = ev.payload && ev.payload.job && ev.payload.job.job_id;
    if (jobId && state.pendingJobs.has(jobId)) resolveJob(jobId);
  }
  renderFlowLedger();
}

function renderFlowLedger() {
  const filterStage = $("flow-stage-filter").value;
  const list = state.flowEvents.filter((e) => !filterStage || e.stage === filterStage).slice().reverse();
  $("flow-event-ledger").innerHTML = list.length
    ? list
        .map(
          (e) => `
      <div class="event-row">
        <div class="row-gap" style="justify-content:space-between">
          <span><span class="pill pill-${escapeHtml(e.stage)}">${escapeHtml(e.stage)}</span> <strong>${escapeHtml(e.event_type)}</strong>${e.status === "failed" ? ' <span class="pill failed">failed</span>' : ""}</span>
          <span class="small muted">${escapeHtml((e.timestamp || "").slice(11, 23))}</span>
        </div>
        <div style="margin-top:4px">${escapeHtml(e.summary)}</div>
        <details><summary>Payload JSON</summary><pre class="json-preview">${escapeHtml(JSON.stringify(e.payload || {}, null, 2))}</pre></details>
      </div>`
        )
        .join("")
    : '<div class="empty-state">No pipeline events recorded yet.</div>';
}

function updateLiveDiffPanel(res) {
  const b = res.budget_report || {};
  const muts = res.mutations || {};
  const wb = res.writeback || {};
  const list = (evs) =>
    (evs || []).length ? (evs || []).map((e) => `<div>• <strong>${escapeHtml(e.event || "ADD")}</strong> ${escapeHtml(e.memory || "")}</div>`).join("") : '<span class="muted">none</span>';
  $("flow-context-meta").textContent = `Trace ${res.trace_group_id || "—"} • ${b.used_input_tokens || 0}/${b.total_context_tokens || 0} tok`;
  $("flow-context-diff").innerHTML = `
    <div class="mem-item working"><strong>Context:</strong> ${b.used_input_tokens || 0} input tokens (${b.utilization_pct || 0}% of ${b.available_input_tokens || 0}) • trimmed: <strong>${Boolean(b.overflow_trimmed)}</strong></div>
    <div class="mem-item"><strong>Working evictions:</strong> ${(muts.working_evicted || []).length} turn(s) • <strong>Writeback:</strong> ${escapeHtml(wb.status || "n/a")} ${wb.job_id ? `(job ${escapeHtml(wb.job_id)})` : ""}</div>
    <div class="mem-item semantic"><strong>Semantic:</strong> ${list(muts.semantic_events)}</div>
    <div class="mem-item episodic"><strong>Episodic:</strong> ${list(muts.episodic_events)}</div>
    <div class="mem-item procedural"><strong>Procedural:</strong> ${list(muts.procedural_events)}</div>`;
}

on("flow-stage-filter", "change", renderFlowLedger);
on("btn-flow-clear", "click", () => {
  state.flowEvents = [];
  renderFlowLedger();
});

async function refreshJobs() {
  const data = await api("/api/writeback/jobs?limit=40");
  $("writeback-jobs").innerHTML = data.jobs.length
    ? data.jobs
        .map(
          (j) => `<div class="job-row">
        <span class="pill ${j.status === "done" ? "done" : j.status === "failed" ? "failed" : ""}">${escapeHtml(j.status)}</span>
        <span>${escapeHtml(j.kind)}</span>
        <span class="muted">${escapeHtml(j.user_id || j.agent_id)} / ${escapeHtml(j.run_id)}</span>
        <span class="muted">wait ${j.queue_wait_ms ?? "—"} ms</span>
        <span>${j.duration_ms != null ? `${Math.round(j.duration_ms)} ms` : '<span class="spinner"></span>'}</span>
        ${j.error ? `<div class="err">${escapeHtml(j.error)}</div>` : ""}
      </div>`
        )
        .join("")
    : '<div class="empty-state">No writeback jobs yet.</div>';
}
on("btn-jobs-refresh", "click", (e) => withBusy(e.currentTarget, refreshJobs));

// ---------------- Memory & Store Explorer ----------------
async function refreshStoreExplorer() {
  const id = getIdentity();
  const userFilter = $("store-filter-user").value.trim() || id.user_id;
  const q = new URLSearchParams({ user_id: userFilter, agent_id: id.agent_id, run_id: id.run_id }).toString();
  const [mems, storage, files] = await Promise.all([
    api(`/api/memories?${q}`),
    api("/api/storage/overview"),
    api(`/api/files?user_id=${encodeURIComponent(userFilter)}`),
  ]);
  state.memories = mems;
  state.storeData = storage;
  state.filesData = files;
  renderStoreStats();
  renderStoreExplorer();
}

function renderStoreStats() {
  const stats = state.storeData.stats || {};
  const m = state.memories || {};
  const superseded = (m.semantic || []).filter((x) => x.superseded).length;
  $("store-stats-pills").innerHTML = `
    <span class="pill pill-episodic">Episodic: ${(m.episodic || []).length}</span>
    <span class="pill pill-semantic">Semantic: ${(m.semantic || []).length - superseded} active${superseded ? `, ${superseded} superseded` : ""}</span>
    <span class="pill pill-procedural">Procedural: ${(m.procedural || []).length}</span>
    <span class="pill pill-storage">Files: ${((state.filesData || {}).files || []).length}</span>
    <span class="pill pill-storage">${escapeHtml(stats.label || stats.backend || "store")}: ${stats.object_count || 0} objects (${stats.total_bytes || 0} B)</span>`;
}

// ---------------- Files (object store) ----------------
function fileUser() {
  return $("store-filter-user").value.trim() || getIdentity().user_id;
}

function fmtBytes(n) {
  if (n < 1024) return `${n} B`;
  if (n < 1024 * 1024) return `${(n / 1024).toFixed(1)} KB`;
  return `${(n / 1024 / 1024).toFixed(1)} MB`;
}

async function refreshFiles() {
  state.filesData = await api(`/api/files?user_id=${encodeURIComponent(fileUser())}`);
  renderStoreStats();
  if (state.storeTab === "files") renderStoreExplorer();
}

async function uploadFiles(fileList, overwrite = false) {
  const uid = fileUser();
  let ok = 0;
  for (const file of fileList) {
    const form = new FormData();
    form.append("file", file);
    form.append("user_id", uid);
    form.append("overwrite", overwrite ? "true" : "false");
    const res = await fetch("/api/files/upload", { method: "POST", headers: authHeaders(), body: form });
    if (res.status === 409 && confirm(`${file.name} already exists. Replace it?`)) {
      await uploadFiles([file], true);
      ok += 1;
      continue;
    }
    if (!res.ok) {
      let detail = await res.text();
      try { detail = JSON.parse(detail).detail; } catch (_) {}
      showToast(`${file.name}: ${detail}`, "error");
      continue;
    }
    ok += 1;
  }
  if (ok) showToast(`Uploaded ${ok} file(s) to the object store.`);
  await refreshFiles();
}

async function downloadFile(name) {
  const q = new URLSearchParams({ user_id: fileUser(), name }).toString();
  const res = await fetch(`/api/files/download?${q}`, { headers: authHeaders() });
  if (!res.ok) throw new ApiError(res.status, await res.text());
  const blob = await res.blob();
  const a = document.createElement("a");
  a.href = URL.createObjectURL(blob);
  a.download = name.split("/").pop();
  a.click();
  setTimeout(() => URL.revokeObjectURL(a.href), 5000);
}

function renderFilesTab(container, search) {
  const data = state.filesData;
  if (!data) {
    container.innerHTML = '<div class="empty-state"><span class="spinner"></span> Loading files…</div>';
    refreshFiles().catch((err) => showToast(err.message, "error"));
    return;
  }
  const files = data.files.filter((f) => !search || f.name.toLowerCase().includes(search));
  container.innerHTML = `
    <div class="drop-zone" id="file-drop" tabindex="0">
      <strong>Drop files here</strong> or <label class="link-btn">browse<input type="file" id="file-input" multiple hidden /></label>
      <div class="small muted">${escapeHtml(data.allowed_extensions.join(" "))} • up to ${data.max_upload_mb} MB • user <code>${escapeHtml(data.user_id)}</code></div>
    </div>
    <div class="row-gap" style="margin:10px 0">
      <input id="new-file-name" type="text" placeholder="New file name, e.g. notes/plan.md or summary.docx" style="flex:1" />
      <button class="btn btn-xs" id="btn-new-file" type="button">Create from text</button>
    </div>
    <textarea id="new-file-content" rows="3" class="hidden" placeholder="File content…"></textarea>
    ${files.length ? files.map((f, i) => `
      <div class="mem-item file-row" data-fidx="${i}">
        <div class="row-gap" style="justify-content:space-between">
          <span><strong>${escapeHtml(f.name)}</strong></span>
          <span class="small muted">${fmtBytes(f.size_bytes)} • ${escapeHtml(f.content_type.split(";")[0])} • ${escapeHtml(f.updated_at.slice(0, 19).replace("T", " "))}</span>
        </div>
        <div class="row-gap" style="margin-top:6px">
          <button class="btn btn-xs" data-fact="view" type="button">View text</button>
          <button class="btn btn-xs" data-fact="download" type="button">Download</button>
          <button class="btn btn-xs btn-warn" data-fact="delete" type="button">Delete</button>
        </div>
      </div>`).join("") : '<div class="empty-state">No files yet. Upload one, or ask the agent to create one.</div>'}
    ${data.trash.length ? `<h4 class="small muted" style="margin:14px 0 6px">Trash (${data.trash.length})</h4>` + data.trash.map((t, i) => `
      <div class="mem-item trash-row" data-tidx="${i}">
        <span class="mem-text">${escapeHtml(t.original_name)}</span>
        <span class="small muted"> • deleted ${escapeHtml(t.deleted_at.slice(0, 15))} • ${fmtBytes(t.size_bytes)}</span>
        <div class="row-gap" style="margin-top:6px">
          <button class="btn btn-xs" data-tact="restore" type="button">Restore</button>
          <button class="btn btn-xs btn-warn" data-tact="purge" type="button">Delete forever</button>
        </div>
      </div>`).join("") : ""}`;

  const drop = $("file-drop");
  $("file-input").addEventListener("change", (e) => withBusy(null, () => uploadFiles(e.target.files)));
  drop.addEventListener("dragover", (e) => { e.preventDefault(); drop.classList.add("over"); });
  drop.addEventListener("dragleave", () => drop.classList.remove("over"));
  drop.addEventListener("drop", (e) => {
    e.preventDefault();
    drop.classList.remove("over");
    withBusy(null, () => uploadFiles(e.dataTransfer.files));
  });

  on("btn-new-file", "click", (e) => {
    const ta = $("new-file-content");
    if (ta.classList.contains("hidden")) {
      ta.classList.remove("hidden");
      ta.focus();
      e.currentTarget.textContent = "Save file";
      return;
    }
    withBusy(e.currentTarget, async () => {
      const name = $("new-file-name").value.trim();
      if (!name) throw new Error("Enter a file name with an extension (.txt, .md, .csv, .json, .docx).");
      await api("/api/files/create", { method: "POST", body: JSON.stringify({ user_id: fileUser(), name, content: ta.value }) });
      showToast(`Created ${name}.`);
      await refreshFiles();
    });
  });

  container.querySelectorAll(".file-row").forEach((row) => {
    const f = files[parseInt(row.dataset.fidx, 10)];
    row.querySelector('[data-fact="view"]').addEventListener("click", (e) =>
      withBusy(e.currentTarget, async () => {
        const q = new URLSearchParams({ user_id: fileUser(), name: f.name }).toString();
        const res = await api(`/api/files/text?${q}`);
        $("store-json-preview").textContent =
          `${res.name} — ${res.total_chars} chars${res.pages ? `, ${res.pages} pages` : ""}${res.truncated ? " (first part shown)" : ""}\n\n${res.text || res.note || "(no text)"}`;
      })
    );
    row.querySelector('[data-fact="download"]').addEventListener("click", (e) => withBusy(e.currentTarget, () => downloadFile(f.name)));
    row.querySelector('[data-fact="delete"]').addEventListener("click", (e) =>
      withBusy(e.currentTarget, async () => {
        if (!confirm(`Move ${f.name} to trash?`)) return;
        await api(`/api/files?${new URLSearchParams({ user_id: fileUser(), name: f.name })}`, { method: "DELETE" });
        showToast(`Moved ${f.name} to trash.`);
        await refreshFiles();
      })
    );
  });
  container.querySelectorAll(".trash-row").forEach((row) => {
    const t = data.trash[parseInt(row.dataset.tidx, 10)];
    row.querySelector('[data-tact="restore"]').addEventListener("click", (e) =>
      withBusy(e.currentTarget, async () => {
        await api("/api/files/restore", { method: "POST", body: JSON.stringify({ user_id: fileUser(), trash_name: t.trash_name }) });
        showToast(`Restored ${t.original_name}.`);
        await refreshFiles();
      })
    );
    row.querySelector('[data-tact="purge"]').addEventListener("click", (e) =>
      withBusy(e.currentTarget, async () => {
        if (!confirm(`Permanently delete ${t.original_name}? This cannot be undone.`)) return;
        await api(`/api/files/trash?${new URLSearchParams({ user_id: fileUser(), trash_name: t.trash_name })}`, { method: "DELETE" });
        await refreshFiles();
      })
    );
  });
}

function renderStoreExplorer() {
  const container = $("store-records-container");
  const tab = state.storeTab;
  const search = $("store-search-query").value.trim().toLowerCase();
  const m = state.memories || {};

  if (tab === "files") {
    renderFilesTab(container, search);
    return;
  }

  if (tab === "objects") {
    const objs = (state.storeData.objects || []).filter((o) => !search || o.key.toLowerCase().includes(search));
    container.innerHTML = objs.length
      ? objs
          .map(
            (o) => `<div class="mem-item" style="border-left-color:var(--storage);cursor:pointer" data-obj-key="${escapeHtml(o.key)}" tabindex="0">
          <div><strong>${escapeHtml(o.key)}</strong></div>
          <div class="small muted">${o.size_bytes} bytes • etag=${escapeHtml(o.etag)} • ${escapeHtml(o.updated_at)}</div>
        </div>`
          )
          .join("")
      : '<div class="empty-state">No object-store snapshots yet.</div>';
    container.querySelectorAll("[data-obj-key]").forEach((el) =>
      el.addEventListener("click", () =>
        withBusy(null, async () => {
          // A JSONL segment (`<log>.jsonl.d/<segment>.jsonl`) opens the whole log it belongs to.
          const key = el.dataset.objKey.replace(/\.d\/[^/]+\.jsonl$/, "");
          const data = await api(`/api/storage/object?key=${encodeURIComponent(key)}`);
          $("store-json-preview").textContent = JSON.stringify(data, null, 2);
        })
      )
    );
    return;
  }

  if (tab === "working") {
    const sessions = m.working_sessions || [m.working];
    container.innerHTML = sessions.length
      ? sessions
          .map(
            (s) => `<div class="mem-item working">
        <div><strong>Session:</strong> ${escapeHtml(s.run_id)} (user=${escapeHtml(s.user_id)})</div>
        <div class="small muted">Goal: ${escapeHtml(s.goal || "—")} • Turns: ${s.turn_count || 0} • Tokens: ${s.total_tokens || 0}</div>
      </div>`
          )
          .join("")
      : '<div class="empty-state">No working sessions.</div>';
    return;
  }

  const list = (m[tab] || []).filter((item) => !search || JSON.stringify(item).toLowerCase().includes(search));
  container.innerHTML = list.length
    ? list
        .map(
          (item, idx) => `
      <div class="mem-item ${tab} ${item.superseded ? "superseded" : ""}" data-idx="${idx}">
        ${item.superseded ? '<span class="badge-superseded">superseded</span>' : ""}<span class="mem-text">${escapeHtml(item.memory)}</span>
        <div class="row-gap" style="justify-content:space-between;margin-top:6px">
          <span class="small muted">id=${escapeHtml((item.id || "").slice(0, 12))} • ${escapeHtml(((item.metadata || {}).timestamp || item.created_at || "").slice(0, 19))}${(item.metadata || {}).source ? ` • ${escapeHtml(item.metadata.source)}` : ""}</span>
          <div class="row-gap">
            <button class="btn btn-xs" data-act="inspect" type="button">Inspect</button>
            <button class="btn btn-xs" data-act="edit" type="button">Edit</button>
            <button class="btn btn-xs btn-warn" data-act="delete" type="button">Delete</button>
          </div>
        </div>
      </div>`
        )
        .join("")
    : `<div class="empty-state">No ${escapeHtml(tab)} records stored for this user/agent.</div>`;

  container.querySelectorAll(".mem-item[data-idx]").forEach((row) => {
    const rec = list[parseInt(row.dataset.idx, 10)];
    row.querySelector('[data-act="inspect"]').addEventListener("click", () => {
      $("store-json-preview").textContent = JSON.stringify(rec, null, 2);
    });
    row.querySelector('[data-act="edit"]').addEventListener("click", () => openInlineEditor(row, tab, rec));
    row.querySelector('[data-act="delete"]').addEventListener("click", (e) =>
      withBusy(e.currentTarget, async () => {
        if (!confirm(`Delete this ${tab} memory?\n\n${rec.memory}`)) return;
        await api(`/api/memories/${tab}/${encodeURIComponent(rec.id)}`, { method: "DELETE" });
        await refreshStoreExplorer();
        showToast("Memory deleted.");
      })
    );
  });
}

function openInlineEditor(row, layer, rec) {
  if (row.querySelector(".mem-edit")) return;
  const box = document.createElement("div");
  box.className = "mem-edit";
  box.innerHTML = `<textarea rows="3"></textarea><div class="row-gap"><button class="btn btn-xs btn-primary" type="button">Save</button><button class="btn btn-xs" type="button">Cancel</button></div>`;
  const ta = box.querySelector("textarea");
  ta.value = rec.memory || "";
  const [saveBtn, cancelBtn] = box.querySelectorAll("button");
  cancelBtn.addEventListener("click", () => box.remove());
  saveBtn.addEventListener("click", () =>
    withBusy(saveBtn, async () => {
      const content = ta.value.trim();
      if (!content) throw new Error("Memory text cannot be empty.");
      await api(`/api/memories/${layer}/${encodeURIComponent(rec.id)}`, { method: "PATCH", body: JSON.stringify({ content }) });
      await refreshStoreExplorer();
      showToast("Memory updated.");
    })
  );
  row.appendChild(box);
  ta.focus();
}

on("btn-store-refresh", "click", (e) => withBusy(e.currentTarget, refreshStoreExplorer));
on("store-search-query", "input", renderStoreExplorer);
on("btn-store-snapshot", "click", (e) =>
  withBusy(e.currentTarget, async () => {
    await api("/api/storage/snapshot", { method: "POST", body: JSON.stringify(getIdentity()) });
    await refreshStoreExplorer();
    showToast("Synced snapshots to the object store.");
  })
);

on("btn-add-memory", "click", (e) =>
  withBusy(e.currentTarget, async () => {
    const content = $("add-mem-content").value.trim();
    if (!content) throw new Error("Enter the memory text first.");
    const res = await api("/api/memories/add", {
      method: "POST",
      body: JSON.stringify({ ...getIdentity(), layer: $("add-mem-layer").value, content, infer: $("add-mem-infer").checked }),
    });
    $("add-mem-content").value = "";
    await refreshStoreExplorer();
    showToast(res.events.length ? `Stored ${res.events.length} record(s).` : "Mem0 extracted nothing new to store.");
  })
);

// ---------------- Boot ----------------
async function boot() {
  await loadStatus();
  await loadConfig();
  await Promise.all([loadScenarios(), refreshMemories()]);
  const hist = await api("/api/events/history");
  state.flowEvents = [];
  (hist.events || []).forEach(ingestFlowEvent);
  state.booted = true;
  const hashPage = window.location.hash.replace("#", "");
  if (hashPage) navigateTo(hashPage, false);
  connectSSE();
}

(async function init() {
  try {
    const health = await fetch("/api/health").then((r) => r.json());
    state.authRequired = Boolean(health.auth_required);
    if (state.authRequired && !state.apiKey) {
      showLogin(health.keys_configured === false ? "No API keys exist yet. Run: python scripts/create_api_key.py --admin" : "");
      return;
    }
    await boot();
  } catch (err) {
    if (!(err instanceof ApiError && err.status === 401)) showToast(`Failed to load: ${err.message}`, "error");
  }
})();
