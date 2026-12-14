const state = {
  config: null,
  scenarios: [],
  memories: { working: {}, episodic: [], semantic: [], procedural: [], mutation_log: [] },
  lastChatResult: null,
  studioTab: "working",
  storeTab: "episodic",
  flowEvents: [],
  storeData: { objects: [], stats: {} },
};

const $ = (id) => document.getElementById(id);

function escapeHtml(text) {
  return String(text ?? "")
    .replace(/&/g, "&amp;")
    .replace(/</g, "&lt;")
    .replace(/>/g, "&gt;")
    .replace(/"/g, "&quot;");
}

function renderMarkdown(text) {
  let html = escapeHtml(text || "");
  html = html.replace(/```(\w*)\n([\s\S]*?)```/g, (_, _lang, code) => `<pre><code>${code}</code></pre>`);
  html = html.replace(/`([^`\n]+)`/g, "<code>$1</code>");
  html = html.replace(/\*\*([^*]+)\*\*/g, "<strong>$1</strong>");

  const lines = html.split("\n");
  const out = [];
  let inList = false;
  for (const line of lines) {
    if (/^\s*[-*]\s+/.test(line)) {
      if (!inList) {
        out.push("<ul>");
        inList = true;
      }
      out.push(`<li>${line.replace(/^\s*[-*]\s+/, "")}</li>`);
    } else {
      if (inList) {
        out.push("</ul>");
        inList = false;
      }
      if (line.trim()) out.push(`<p>${line}</p>`);
    }
  }
  if (inList) out.push("</ul>");
  return out.join("");
}

function showToast(msg) {
  const el = $("toast-banner");
  el.textContent = msg;
  el.classList.remove("hidden");
  clearTimeout(showToast._timer);
  showToast._timer = setTimeout(() => el.classList.add("hidden"), 3500);
}

async function api(path, options = {}) {
  const res = await fetch(path, {
    headers: { "Content-Type": "application/json", ...(options.headers || {}) },
    ...options,
  });
  if (!res.ok) {
    const errText = await res.text();
    throw new Error(`${res.status}: ${errText}`);
  }
  return res.json();
}

function getIdentity() {
  return {
    user_id: $("input-user-id").value.trim() || "demo_engineer",
    agent_id: $("input-agent-id").value.trim() || "memory_studio_agent",
    run_id: $("input-run-id").value.trim() || "session_1",
  };
}

function getEnabledLayers() {
  return {
    working: $("ablate-working").checked,
    episodic: $("ablate-episodic").checked,
    semantic: $("ablate-semantic").checked,
    procedural: $("ablate-procedural").checked,
  };
}

// ---------------- Navigation ----------------
function navigateTo(pageName, updateHash = true) {
  const target = $(`page-${pageName}`);
  if (!target) return;
  document.querySelectorAll(".nav-item").forEach((b) => b.classList.toggle("active", b.dataset.page === pageName));
  document.querySelectorAll(".page").forEach((p) => p.classList.toggle("active", p.id === `page-${pageName}`));
  if (updateHash) window.location.hash = `#${pageName}`;
  if (pageName === "store") refreshStoreExplorer();
}

document.querySelectorAll(".nav-item").forEach((btn) => {
  btn.addEventListener("click", () => navigateTo(btn.dataset.page));
});

window.addEventListener("hashchange", () => {
  const page = window.location.hash.replace("#", "");
  if (page) navigateTo(page, false);
});

$("btn-toggle-xray").addEventListener("click", () => {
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

// ---------------- Health & Config ----------------
async function loadHealthAndConfig() {
  const [health, cfgResp] = await Promise.all([api("/api/health"), api("/api/config")]);
  state.config = cfgResp.config;
  const eff = cfgResp.effective || {};

  $("badge-model").textContent = `${eff.chat_model || "?"}`;
  $("badge-model").title = `${eff.chat_provider || ""}: ${eff.chat_model || ""}`;
  $("badge-ctx").textContent = `${eff.total_context_tokens || 4096} tok`;
  $("badge-storage").textContent = (health.storage && health.storage.backend) || "local";
  if (health.mlflow && health.mlflow.ui_url) {
    $("mlflow-link").href = health.mlflow.ui_url;
  }
  populateConfigForm(cfgResp.config);
}

function populateConfigForm(cfg) {
  if (!cfg) return;
  $("cfg-llm-provider").value = cfg.llm.provider;
  $("cfg-llm-base-url").value = cfg.llm.base_url || "";
  $("cfg-llm-model").value = cfg.llm.model_id || "";
  $("cfg-llm-api-key").value = "";
  $("cfg-llm-key-status").textContent = cfg.llm.has_api_key
    ? `Key active: ${cfg.llm.api_key_masked || "local"}`
    : "No key configured";
  $("cfg-llm-thinking").value = cfg.llm.thinking_mode || "off";
  $("cfg-llm-temp").value = cfg.llm.temperature;
  $("cfg-llm-top-p").value = cfg.llm.top_p;
  $("cfg-llm-max-out").value = cfg.llm.max_output_tokens;
  $("cfg-llm-reasoning-budget").value = cfg.llm.reasoning_budget;

  $("cfg-split-extractor").checked = Boolean(cfg.use_separate_extractor);
  $("cfg-extractor-box").classList.toggle("hidden", !cfg.use_separate_extractor);
  $("cfg-ext-provider").value = cfg.extractor_llm.provider;
  $("cfg-ext-base-url").value = cfg.extractor_llm.base_url || "";
  $("cfg-ext-model").value = cfg.extractor_llm.model_id || "";
  $("cfg-ext-api-key").value = "";

  $("cfg-total-ctx").value = cfg.context_budget.total_context_tokens;
  $("cfg-sys-tokens").value = cfg.context_budget.system_prompt_tokens;
  $("cfg-overflow-strategy").value = cfg.context_budget.overflow_strategy;
  $("cfg-priority-order").value = (cfg.context_budget.layer_priority_order || []).join(",");
  $("cfg-sync-num-ctx").checked = Boolean(cfg.context_budget.sync_num_ctx_to_context_length);

  $("cfg-emb-provider").value = cfg.embedder.provider;
  $("cfg-emb-model").value = cfg.embedder.model;
  $("cfg-emb-dims").value = cfg.embedder.embedding_dims;
  $("cfg-emb-base-url").value = cfg.embedder.base_url || "";

  $("cfg-storage-backend").value = cfg.storage.backend;
  $("cfg-s3-bucket").value = cfg.storage.s3_bucket || "";
  $("cfg-s3-prefix").value = cfg.storage.s3_prefix || "agent-memory/";
  $("cfg-s3-endpoint").value = cfg.storage.s3_endpoint_url || "";

  $("cfg-wm-enabled").checked = cfg.working.enabled;
  $("cfg-wm-auto-consolidate").checked = cfg.working.auto_consolidate_on_overflow;
  $("cfg-wm-max-turns").value = cfg.working.max_turns;
  $("cfg-wm-max-tokens").value = cfg.working.max_tokens;
  $("cfg-wm-eviction").value = cfg.working.eviction_policy;
  $("cfg-wm-scratchpad").checked = cfg.working.include_scratchpad;

  $("cfg-em-enabled").checked = cfg.episodic.enabled;
  $("cfg-em-topk").value = cfg.episodic.top_k;
  $("cfg-em-max-tokens").value = cfg.episodic.max_tokens;
  $("cfg-em-threshold").value = cfg.episodic.similarity_threshold;
  $("cfg-em-recency-weight").value = cfg.episodic.recency_weight;
  $("cfg-em-half-life").value = cfg.episodic.decay_half_life_hours;
  $("cfg-em-trigger").value = cfg.episodic.consolidation_trigger;
  $("cfg-em-interval").value = cfg.episodic.consolidation_interval_turns;
  $("cfg-em-prompt").value = cfg.episodic.custom_extraction_prompt || "";

  $("cfg-sm-enabled").checked = cfg.semantic.enabled;
  $("cfg-sm-infer").checked = cfg.semantic.conflict_resolution_infer;
  $("cfg-sm-topk").value = cfg.semantic.top_k;
  $("cfg-sm-max-tokens").value = cfg.semantic.max_tokens;
  $("cfg-sm-threshold").value = cfg.semantic.similarity_threshold;
  $("cfg-sm-mode").value = cfg.semantic.extraction_mode;
  $("cfg-sm-prompt").value = cfg.semantic.custom_fact_extraction_prompt || "";

  $("cfg-pm-enabled").checked = cfg.procedural.enabled;
  $("cfg-pm-autolearn").checked = cfg.procedural.auto_learn_from_feedback;
  $("cfg-pm-topk").value = cfg.procedural.top_k;
  $("cfg-pm-max-tokens").value = cfg.procedural.max_tokens;
  $("cfg-pm-mode").value = cfg.procedural.retrieval_mode;
  $("cfg-pm-infer").checked = cfg.procedural.infer_on_add;
  $("cfg-pm-prompt").value = cfg.procedural.custom_rule_extraction_prompt || "";
}

$("cfg-split-extractor").addEventListener("change", (e) => {
  $("cfg-extractor-box").classList.toggle("hidden", !e.target.checked);
});

$("cfg-llm-provider").addEventListener("change", (e) => {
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

$("btn-discover-models").addEventListener("click", async () => {
  const provider = $("cfg-llm-provider").value;
  const baseUrl = encodeURIComponent($("cfg-llm-base-url").value.trim());
  const apiKey = encodeURIComponent($("cfg-llm-api-key").value.trim());
  const resp = await api(`/api/providers/models?provider=${provider}&base_url=${baseUrl}&api_key=${apiKey}`);
  const sel = $("cfg-discovered-models");
  sel.innerHTML = "";
  if (!resp.models || !resp.models.length) {
    sel.innerHTML = `<option value="">${escapeHtml(resp.error || "No models found")}</option>`;
    return;
  }
  resp.models.forEach((m) => {
    const opt = document.createElement("option");
    opt.value = m.id;
    opt.textContent = m.parameter_size ? `${m.id} (${m.parameter_size})` : m.id;
    sel.appendChild(opt);
  });
});

$("cfg-discovered-models").addEventListener("change", (e) => {
  if (e.target.value) $("cfg-llm-model").value = e.target.value;
});

async function saveAllConfig() {
  const priorityOrder = $("cfg-priority-order")
    .value.split(",")
    .map((s) => s.trim())
    .filter(Boolean);

  const patch = {
    use_separate_extractor: $("cfg-split-extractor").checked,
    llm: {
      provider: $("cfg-llm-provider").value,
      base_url: $("cfg-llm-base-url").value.trim(),
      model_id: $("cfg-llm-model").value.trim(),
      thinking_mode: $("cfg-llm-thinking").value,
      temperature: parseFloat($("cfg-llm-temp").value),
      top_p: parseFloat($("cfg-llm-top-p").value),
      max_output_tokens: parseInt($("cfg-llm-max-out").value, 10),
      reasoning_budget: parseInt($("cfg-llm-reasoning-budget").value, 10),
    },
    extractor_llm: {
      provider: $("cfg-ext-provider").value,
      base_url: $("cfg-ext-base-url").value.trim(),
      model_id: $("cfg-ext-model").value.trim(),
    },
    context_budget: {
      total_context_tokens: parseInt($("cfg-total-ctx").value, 10),
      system_prompt_tokens: parseInt($("cfg-sys-tokens").value, 10),
      overflow_strategy: $("cfg-overflow-strategy").value,
      layer_priority_order: priorityOrder.length ? priorityOrder : ["procedural", "working", "semantic", "episodic"],
      sync_num_ctx_to_context_length: $("cfg-sync-num-ctx").checked,
    },
    embedder: {
      provider: $("cfg-emb-provider").value,
      model: $("cfg-emb-model").value.trim(),
      embedding_dims: parseInt($("cfg-emb-dims").value, 10),
      base_url: $("cfg-emb-base-url").value.trim(),
    },
    storage: {
      backend: $("cfg-storage-backend").value,
      s3_bucket: $("cfg-s3-bucket").value.trim(),
      s3_prefix: $("cfg-s3-prefix").value.trim(),
      s3_endpoint_url: $("cfg-s3-endpoint").value.trim(),
    },
    working: {
      enabled: $("cfg-wm-enabled").checked,
      auto_consolidate_on_overflow: $("cfg-wm-auto-consolidate").checked,
      max_turns: parseInt($("cfg-wm-max-turns").value, 10),
      max_tokens: parseInt($("cfg-wm-max-tokens").value, 10),
      eviction_policy: $("cfg-wm-eviction").value,
      include_scratchpad: $("cfg-wm-scratchpad").checked,
    },
    episodic: {
      enabled: $("cfg-em-enabled").checked,
      top_k: parseInt($("cfg-em-topk").value, 10),
      max_tokens: parseInt($("cfg-em-max-tokens").value, 10),
      similarity_threshold: parseFloat($("cfg-em-threshold").value),
      recency_weight: parseFloat($("cfg-em-recency-weight").value),
      decay_half_life_hours: parseFloat($("cfg-em-half-life").value),
      consolidation_trigger: $("cfg-em-trigger").value,
      consolidation_interval_turns: parseInt($("cfg-em-interval").value, 10),
      custom_extraction_prompt: $("cfg-em-prompt").value,
    },
    semantic: {
      enabled: $("cfg-sm-enabled").checked,
      conflict_resolution_infer: $("cfg-sm-infer").checked,
      top_k: parseInt($("cfg-sm-topk").value, 10),
      max_tokens: parseInt($("cfg-sm-max-tokens").value, 10),
      similarity_threshold: parseFloat($("cfg-sm-threshold").value),
      extraction_mode: $("cfg-sm-mode").value,
      custom_fact_extraction_prompt: $("cfg-sm-prompt").value,
    },
    procedural: {
      enabled: $("cfg-pm-enabled").checked,
      auto_learn_from_feedback: $("cfg-pm-autolearn").checked,
      top_k: parseInt($("cfg-pm-topk").value, 10),
      max_tokens: parseInt($("cfg-pm-max-tokens").value, 10),
      retrieval_mode: $("cfg-pm-mode").value,
      infer_on_add: $("cfg-pm-infer").checked,
      custom_rule_extraction_prompt: $("cfg-pm-prompt").value,
    },
  };
  const keyVal = $("cfg-llm-api-key").value.trim();
  if (keyVal) patch.llm.api_key = keyVal;
  const extKeyVal = $("cfg-ext-api-key").value.trim();
  if (extKeyVal) patch.extractor_llm.api_key = extKeyVal;

  await api("/api/config", { method: "PATCH", body: JSON.stringify(patch) });
  await loadHealthAndConfig();
  showToast("Configuration applied and persisted.");
}

document.querySelectorAll("[data-save-config]").forEach((btn) => {
  btn.addEventListener("click", saveAllConfig);
});

document.querySelectorAll("[data-preset]").forEach((btn) => {
  btn.addEventListener("click", async () => {
    await api(`/api/config/preset/${btn.dataset.preset}`, { method: "POST" });
    await loadHealthAndConfig();
    showToast(`Loaded preset: ${btn.dataset.preset}`);
  });
});

$("btn-reset-config").addEventListener("click", async () => {
  await api("/api/config/reset", { method: "POST" });
  await loadHealthAndConfig();
  showToast("Reset to default preset.");
});

$("btn-export-config").addEventListener("click", () => {
  if (!state.config) return;
  const blob = new Blob([JSON.stringify(state.config, null, 2)], { type: "application/json" });
  const a = document.createElement("a");
  a.href = URL.createObjectURL(blob);
  a.download = "agent_memory_config.json";
  a.click();
});

// ---------------- Page 2: Scenarios & Ablation Lab ----------------
async function loadScenarios() {
  const data = await api("/api/scenarios");
  state.scenarios = data.scenarios || [];
  const sel = $("scenario-select");
  sel.innerHTML = "";
  state.scenarios.forEach((sc) => {
    const opt = document.createElement("option");
    opt.value = sc.id;
    opt.textContent = sc.title;
    sel.appendChild(opt);
  });
  renderScenarioSteps();
}

function renderScenarioSteps() {
  const id = $("scenario-select").value;
  const sc = state.scenarios.find((s) => s.id === id);
  if (!sc) return;
  $("scenario-title").textContent = sc.title;
  $("scenario-desc").textContent = sc.description;
  $("scenario-focus-badge").textContent = sc.memory_focus;

  const container = $("scenario-steps");
  container.innerHTML = "";
  sc.steps.forEach((step) => {
    const card = document.createElement("div");
    card.className = "step-card";
    card.innerHTML = `
      <div>
        <div class="step-title">Step ${step.index + 1}: ${escapeHtml(step.title)}</div>
        <div class="step-prompt">${escapeHtml(step.prompt || step.expected_highlight)}</div>
      </div>
      <div class="row-gap" style="justify-content:space-between">
        <span class="pill small">${escapeHtml(step.action)}</span>
        <button class="btn btn-xs btn-primary">Run Step</button>
      </div>
    `;
    card.querySelector("button").addEventListener("click", () => runScenarioStep(sc, step));
    container.appendChild(card);
  });
}
$("scenario-select").addEventListener("change", renderScenarioSteps);

async function runScenarioStep(sc, step) {
  $("input-user-id").value = sc.user_id;
  $("input-agent-id").value = sc.agent_id;
  if (step.session_id) $("input-run-id").value = step.session_id;

  const outBox = $("scenario-output-box");
  outBox.classList.remove("hidden");
  $("scenario-output-meta").textContent = `Running ${step.title}...`;
  $("scenario-output-body").textContent = "";

  if (step.action === "chat") {
    appendChatBubble("user", step.prompt);
    const res = await api(`/api/scenarios/${sc.id}/step`, {
      method: "POST",
      body: JSON.stringify({ step_index: step.index, enabled_layers: getEnabledLayers() }),
    });
    const r = res.result;
    handleChatResult(r);
    $("scenario-output-meta").textContent = `${step.title} • ${r.latency_ms}ms • E:${r.retrieved.episodic.length} S:${r.retrieved.semantic.length} P:${r.retrieved.procedural.length}`;
    $("scenario-output-body").innerHTML = renderMarkdown(r.reply);
  } else {
    const res = await api(`/api/scenarios/${sc.id}/step`, {
      method: "POST",
      body: JSON.stringify({ step_index: step.index }),
    });
    $("scenario-output-meta").textContent = `${step.title} (${step.action})`;
    $("scenario-output-body").innerHTML = renderMarkdown(
      `**${step.expected_highlight}**\n\n\`\`\`json\n${JSON.stringify(res.result, null, 2)}\n\`\`\``
    );
    await refreshMemories();
  }
  showToast(`Completed: ${step.title}`);
}

$("btn-run-ablation").addEventListener("click", async () => {
  const text = $("ablation-prompt-input").value.trim();
  if (!text) return;
  const id = getIdentity();
  const ablatedLayers = {
    working: $("lab-working").checked,
    episodic: $("lab-episodic").checked,
    semantic: $("lab-semantic").checked,
    procedural: $("lab-procedural").checked,
  };
  const res = await api("/api/ablation", {
    method: "POST",
    body: JSON.stringify({
      ...id,
      message: text,
      baseline_layers: { working: true, episodic: true, semantic: true, procedural: true },
      ablated_layers: ablatedLayers,
    }),
  });
  const grid = $("ablation-result");
  grid.classList.remove("hidden");
  grid.innerHTML = `
    <div class="ablation-col">
      <h4>Baseline (All 4 Layers ON)</h4>
      <p class="small muted">${res.baseline.latency_ms} ms • ${res.baseline.budget_report.used_input_tokens} prompt tok</p>
      <div class="markdown-body">${renderMarkdown(res.baseline.reply)}</div>
    </div>
    <div class="ablation-col">
      <h4>Ablated Subset</h4>
      <p class="small muted">${res.ablated.latency_ms} ms • ${res.ablated.budget_report.used_input_tokens} prompt tok</p>
      <div class="markdown-body">${renderMarkdown(res.ablated.reply)}</div>
    </div>
  `;
});

// ---------------- Page 1: Chat & Turn Context ----------------
function appendChatBubble(role, text, meta = null) {
  const box = $("chat-messages");
  const welcome = box.querySelector(".welcome-card");
  if (welcome) welcome.remove();

  const div = document.createElement("div");
  div.className = `chat-bubble ${role}`;
  if (role === "user") {
    div.textContent = text;
  } else {
    const body = document.createElement("div");
    body.className = "markdown-body";
    body.innerHTML = renderMarkdown(text);
    div.appendChild(body);
  }

  if (role === "assistant" && meta && meta.usage) {
    const metaBar = document.createElement("div");
    metaBar.className = "chat-meta";
    const retrieved = meta.retrieved || {};
    const mutations = meta.mutations || {};
    const semCount = (retrieved.semantic || []).length;
    const epiCount = (retrieved.episodic || []).length;
    const procCount = (retrieved.procedural || []).length;
    const mutCount =
      (mutations.semantic_events || []).length +
      (mutations.episodic_events || []).length +
      (mutations.procedural_events || []).length;

    metaBar.innerHTML = `
      <span class="pill pill-episodic">Episodic: ${epiCount}</span>
      <span class="pill pill-semantic">Semantic: ${semCount}</span>
      <span class="pill pill-procedural">Procedural: ${procCount}</span>
      <span class="pill">Writes: ${mutCount}</span>
      <span class="pill">${meta.latency_ms || 0} ms • ${meta.usage.total_tokens || 0} tok</span>
      ${meta.mlflow_trace_url ? `<a class="btn btn-xs btn-outline" href="${meta.mlflow_trace_url}" target="_blank">Trace ↗</a>` : ""}
    `;
    div.appendChild(metaBar);

    if (meta.reasoning) {
      const det = document.createElement("details");
      det.innerHTML = `<summary class="small muted" style="cursor:pointer;margin-top:6px;">Thinking Trace</summary><pre class="json-preview">${escapeHtml(meta.reasoning)}</pre>`;
      div.appendChild(det);
    }
  }
  box.appendChild(div);
  box.scrollTop = box.scrollHeight;
}

function handleChatResult(result) {
  state.lastChatResult = result;
  appendChatBubble("assistant", result.reply, result);
  renderBudgetMeter(result.budget_report);
  updateLiveDiffPanel(result);
  refreshMemories();
}

async function sendChat(overrideText = null) {
  const text = (overrideText ?? $("chat-input").value).trim();
  if (!text) return;
  if (!overrideText) $("chat-input").value = "";
  appendChatBubble("user", text);

  const id = getIdentity();
  try {
    const res = await api("/api/chat", {
      method: "POST",
      body: JSON.stringify({
        ...id,
        message: text,
        enabled_layers: getEnabledLayers(),
        auto_extract: $("chk-auto-extract").checked,
      }),
    });
    handleChatResult(res);
  } catch (err) {
    appendChatBubble("assistant", `**Error:** ${err.message}`);
  }
}

$("btn-send").addEventListener("click", () => sendChat());
$("chat-input").addEventListener("keydown", (e) => {
  if (e.key === "Enter" && !e.shiftKey) {
    e.preventDefault();
    sendChat();
  }
});
document.querySelectorAll("[data-quick-prompt]").forEach((btn) => {
  btn.addEventListener("click", () => sendChat(btn.dataset.quickPrompt));
});

$("btn-consolidate").addEventListener("click", async () => {
  const id = getIdentity();
  await api("/api/working/consolidate", { method: "POST", body: JSON.stringify(id) });
  await refreshMemories();
  showToast("Consolidated Working Memory into Episodic + Semantic.");
});

$("btn-reset-working").addEventListener("click", async () => {
  const id = getIdentity();
  await api("/api/working/reset", { method: "POST", body: JSON.stringify({ ...id, clear_scratchpad: true }) });
  await refreshMemories();
  showToast("Cleared Working Memory (long-term intact).");
});

async function refreshMemories() {
  const id = getIdentity();
  const q = new URLSearchParams(id).toString();
  state.memories = await api(`/api/memories?${q}`);
  renderStudioInspector();
}

function renderBudgetMeter(report) {
  if (!report) return;
  $("budget-summary-label").textContent = `${report.used_input_tokens} / ${report.available_input_tokens} tok`;
  $("budget-meter-fill").style.width = `${Math.min(100, report.utilization_pct || 0)}%`;
  const bars = $("layer-token-bars");
  bars.innerHTML = "";
  ["system", "procedural", "semantic", "episodic", "working"].forEach((layer) => {
    const s = (report.sections || {})[layer] || { used: 0, budget: 0, trimmed: false };
    const box = document.createElement("div");
    box.className = "tok-box";
    box.innerHTML = `<strong>${layer.slice(0, 4)}</strong><div>${s.used}</div>`;
    bars.appendChild(box);
  });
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
          <summary class="small" style="cursor:pointer;color:var(--working)">Edit Goal / Scratchpad</summary>
          <div style="margin-top:6px;display:flex;flex-direction:column;gap:6px">
            <input id="wm-edit-goal" type="text" value="${escapeHtml(wm.goal || "")}" placeholder="Active goal..." />
            <textarea id="wm-edit-pad" rows="2">${escapeHtml(JSON.stringify(wm.scratchpad || {}, null, 2))}</textarea>
            <button class="btn btn-xs btn-primary" id="btn-save-scratchpad">Save</button>
          </div>
        </details>
      </div>
      ${turns.length ? turns.map((t) => `<div class="mem-item working"><strong>${escapeHtml(t.role)}:</strong> ${escapeHtml(t.content.slice(0, 220))}${t.content.length > 220 ? "…" : ""}</div>`).join("") : '<div class="empty-state">Working Memory is empty.</div>'}
    `;
    const savePadBtn = $("btn-save-scratchpad");
    if (savePadBtn) {
      savePadBtn.addEventListener("click", async () => {
        const id = getIdentity();
        let updates = {};
        try {
          updates = JSON.parse($("wm-edit-pad").value || "{}");
        } catch (err) {
          alert("Scratchpad must be valid JSON: " + err.message);
          return;
        }
        await api("/api/working/scratchpad", {
          method: "POST",
          body: JSON.stringify({
            user_id: id.user_id,
            run_id: id.run_id,
            goal: $("wm-edit-goal").value,
            updates,
            replace_scratchpad: true,
          }),
        });
        await refreshMemories();
        showToast("Updated Working scratchpad.");
      });
    }
  } else if (tab === "episodic") {
    const items = m.episodic || [];
    body.innerHTML = items.length
      ? items.map((x) => `<div class="mem-item episodic">${escapeHtml(x.memory)}</div>`).join("")
      : '<div class="empty-state">No Episodic memories yet.</div>';
  } else if (tab === "semantic") {
    const items = m.semantic || [];
    body.innerHTML = items.length
      ? items.map((x) => `<div class="mem-item semantic">${escapeHtml(x.memory)}</div>`).join("")
      : '<div class="empty-state">No Semantic facts yet.</div>';
  } else if (tab === "procedural") {
    const items = m.procedural || [];
    body.innerHTML = items.length
      ? items.map((x) => `<div class="mem-item procedural">${escapeHtml(x.memory)}</div>`).join("")
      : '<div class="empty-state">No Procedural rules yet.</div>';
  } else if (tab === "prompt") {
    const promptMsgs = (state.lastChatResult && state.lastChatResult.assembled_prompt) || [];
    body.innerHTML = promptMsgs.length
      ? `<pre class="json-preview">${escapeHtml(JSON.stringify(promptMsgs, null, 2))}</pre>`
      : '<div class="empty-state">Send a message to inspect the assembled prompt.</div>';
  }
}

// ---------------- Page 3: Live Data-Flow Monitor (SSE) ----------------
function connectSSE() {
  const es = new EventSource("/api/events/stream");
  es.onopen = () => {
    $("sse-dot").classList.add("online");
    $("sse-status-pill").textContent = "SSE Connected • Live";
  };
  es.onerror = () => {
    $("sse-dot").classList.remove("online");
    $("sse-status-pill").textContent = "Reconnecting SSE...";
  };
  es.onmessage = (msg) => {
    try {
      ingestFlowEvent(JSON.parse(msg.data));
    } catch (_) {}
  };
}

function ingestFlowEvent(ev) {
  state.flowEvents.push(ev);
  if (state.flowEvents.length > 250) state.flowEvents.shift();

  const node = document.querySelector(`.pipe-node[data-stage="${ev.stage}"]`);
  if (node) {
    node.classList.remove("active", "done");
    node.classList.add(ev.status === "started" ? "active" : "done");
    const metricEl = $(`node-metric-${ev.stage}`);
    if (metricEl) {
      const dur = ev.duration_ms != null ? ` (${ev.duration_ms}ms)` : "";
      metricEl.textContent = `${ev.summary}${dur}`;
    }
    if (ev.status !== "started") setTimeout(() => node.classList.remove("active"), 900);
  }
  renderFlowLedger();
}

function renderFlowLedger() {
  const filterStage = $("flow-stage-filter").value;
  const ledger = $("flow-event-ledger");
  const list = state.flowEvents.filter((e) => !filterStage || e.stage === filterStage).slice().reverse();

  ledger.innerHTML = list.length
    ? list
        .map(
          (e) => `
      <div class="event-row">
        <div class="row-gap" style="justify-content:space-between">
          <span><span class="pill pill-${escapeHtml(e.stage)}">${escapeHtml(e.stage)}</span> <strong>${escapeHtml(e.event_type)}</strong></span>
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
  $("flow-context-meta").textContent = `Trace ${res.trace_group_id || "—"} • ${b.used_input_tokens || 0}/${b.total_context_tokens || 0} tok`;
  $("flow-context-diff").innerHTML = `
    <div class="mem-item working"><strong>Context Utilization:</strong> ${b.used_input_tokens || 0} input tokens (${b.utilization_pct || 0}% of ${b.available_input_tokens || 0} available) • Overflow trimmed: <strong>${Boolean(b.overflow_trimmed)}</strong></div>
    <div class="mem-item"><strong>Working Evictions:</strong> ${(muts.working_evicted || []).length} turn(s)</div>
    <div class="mem-item semantic"><strong>Semantic Mem0 Events:</strong> ${escapeHtml(JSON.stringify(muts.semantic_events || []))}</div>
    <div class="mem-item episodic"><strong>Episodic Events:</strong> ${escapeHtml(JSON.stringify(muts.episodic_events || []))}</div>
    <div class="mem-item procedural"><strong>Procedural Events:</strong> ${escapeHtml(JSON.stringify(muts.procedural_events || []))}</div>
  `;
}

$("flow-stage-filter").addEventListener("change", renderFlowLedger);
$("btn-flow-clear").addEventListener("click", () => {
  state.flowEvents = [];
  renderFlowLedger();
});

// ---------------- Page 4: Persistent & Episodic Store Explorer ----------------
async function refreshStoreExplorer() {
  const id = getIdentity();
  const userFilter = $("store-filter-user").value.trim() || id.user_id;
  const [mems, storage] = await Promise.all([
    api(`/api/memories?user_id=${encodeURIComponent(userFilter)}&agent_id=${encodeURIComponent(id.agent_id)}&run_id=${encodeURIComponent(id.run_id)}`),
    api("/api/storage/overview"),
  ]);
  state.memories = mems;
  state.storeData = storage;
  renderStoreStats();
  renderStoreExplorer();
}

function renderStoreStats() {
  const stats = state.storeData.stats || {};
  const m = state.memories || {};
  $("store-stats-pills").innerHTML = `
    <span class="pill pill-episodic">Episodic: ${(m.episodic || []).length}</span>
    <span class="pill pill-semantic">Semantic: ${(m.semantic || []).length}</span>
    <span class="pill pill-procedural">Procedural: ${(m.procedural || []).length}</span>
    <span class="pill pill-storage">${escapeHtml(stats.backend || "local")}: ${stats.object_count || 0} objects (${stats.total_bytes || 0} B)</span>
  `;
}

function renderStoreExplorer() {
  const container = $("store-records-container");
  const tab = state.storeTab;
  const search = $("store-search-query").value.trim().toLowerCase();
  const m = state.memories || {};

  if (tab === "objects") {
    const objs = (state.storeData.objects || []).filter((o) => !search || o.key.toLowerCase().includes(search));
    container.innerHTML = objs.length
      ? objs
          .map(
            (o) => `
        <div class="mem-item" style="border-left-color:var(--storage);cursor:pointer" data-obj-key="${escapeHtml(o.key)}">
          <div><strong>${escapeHtml(o.key)}</strong></div>
          <div class="small muted">${o.size_bytes} bytes • etag=${escapeHtml(o.etag)} • ${escapeHtml(o.updated_at)}</div>
        </div>`
          )
          .join("")
      : '<div class="empty-state">No object-store snapshots written yet.</div>';
    container.querySelectorAll("[data-obj-key]").forEach((el) => {
      el.addEventListener("click", async () => {
        const data = await api(`/api/storage/object?key=${encodeURIComponent(el.dataset.objKey)}`);
        $("store-json-preview").textContent = JSON.stringify(data, null, 2);
      });
    });
    return;
  }

  if (tab === "working") {
    const sessions = m.working_sessions || [m.working];
    container.innerHTML = sessions
      .map(
        (s) => `
      <div class="mem-item working">
        <div><strong>Session:</strong> ${escapeHtml(s.run_id)} (user=${escapeHtml(s.user_id)})</div>
        <div class="small muted">Goal: ${escapeHtml(s.goal || "—")} • Turns: ${s.turn_count || 0} • Tokens: ${s.total_tokens || 0}</div>
      </div>`
      )
      .join("");
    return;
  }

  const list = (m[tab] || []).filter((item) => !search || JSON.stringify(item).toLowerCase().includes(search));
  container.innerHTML = list.length
    ? list
        .map(
          (item, idx) => `
      <div class="mem-item ${tab}">
        <div>${escapeHtml(item.memory)}</div>
        <div class="row-gap" style="justify-content:space-between;margin-top:6px">
          <span class="small muted">id=${escapeHtml((item.id || "").slice(0, 12))} • ${escapeHtml((item.metadata || {}).timestamp || item.created_at || "")}</span>
          <div class="row-gap">
            <button class="btn btn-xs" data-inspect="${idx}">Inspect</button>
            <button class="btn btn-xs" data-edit-idx="${idx}">Edit</button>
            <button class="btn btn-xs btn-warn" data-del-id="${escapeHtml(item.id)}">Delete</button>
          </div>
        </div>
      </div>`
        )
        .join("")
    : `<div class="empty-state">No ${tab} records currently stored.</div>`;

  container.querySelectorAll("[data-inspect]").forEach((btn) => {
    btn.addEventListener("click", () => {
      $("store-json-preview").textContent = JSON.stringify(list[parseInt(btn.dataset.inspect, 10)], null, 2);
    });
  });
  container.querySelectorAll("[data-edit-idx]").forEach((btn) => {
    btn.addEventListener("click", async () => {
      const rec = list[parseInt(btn.dataset.editIdx, 10)];
      const updated = prompt(`Edit ${tab} memory:`, rec.memory || "");
      if (updated === null || !updated.trim()) return;
      await api(`/api/memories/${tab}/${encodeURIComponent(rec.id)}`, {
        method: "PATCH",
        body: JSON.stringify({ content: updated.trim() }),
      });
      await refreshStoreExplorer();
    });
  });
  container.querySelectorAll("[data-del-id]").forEach((btn) => {
    btn.addEventListener("click", async () => {
      await api(`/api/memories/${tab}/${encodeURIComponent(btn.dataset.delId)}`, { method: "DELETE" });
      await refreshStoreExplorer();
    });
  });
}

$("btn-store-refresh").addEventListener("click", refreshStoreExplorer);
$("store-search-query").addEventListener("input", renderStoreExplorer);
$("btn-store-snapshot").addEventListener("click", async () => {
  await api("/api/storage/snapshot", { method: "POST", body: JSON.stringify(getIdentity()) });
  await refreshStoreExplorer();
  showToast("Synced snapshots to Object Store.");
});

$("btn-add-memory").addEventListener("click", async () => {
  const content = $("add-mem-content").value.trim();
  if (!content) return;
  await api("/api/memories/add", {
    method: "POST",
    body: JSON.stringify({
      ...getIdentity(),
      layer: $("add-mem-layer").value,
      content,
      infer: $("add-mem-infer").checked,
    }),
  });
  $("add-mem-content").value = "";
  await refreshStoreExplorer();
  showToast("Saved record to persistent store.");
});

// ---------------- Boot ----------------
(async function init() {
  const hashPage = window.location.hash.replace("#", "");
  if (hashPage) navigateTo(hashPage, false);
  await loadHealthAndConfig();
  await loadScenarios();
  await refreshMemories();
  const hist = await api("/api/events/history");
  (hist.events || []).forEach(ingestFlowEvent);
  connectSSE();
})();
