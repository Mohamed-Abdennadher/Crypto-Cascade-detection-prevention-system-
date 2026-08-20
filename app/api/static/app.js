/**
 * CASCADE Multi-Agent Financial Dashboard & Streaming Client
 * Connects to SSE / WebSocket endpoints and handles real-time reactive UI updates.
 */

// Automatically target FastAPI backend on port 8000 when running from Live Server (5500), Vite (5173), React (3000), or file://
const isDirectPort8000 = window.location.port === "8000" && window.location.hostname !== "";
const API_BASE = isDirectPort8000 ? "" : "http://localhost:8000";
const WS_HOST = isDirectPort8000 ? window.location.host : "localhost:8000";

let eventSource = null;
let wsClient = null;
let allEvents = [];
let currentFilter = { agent: null, act: "ALL" };
let isSwarmRunning = true;
let eventCount = 0;


// Initialize on DOM load
document.addEventListener("DOMContentLoaded", () => {
  initRealtimeStream();
  loadInitialData();
  startPeriodicPolling();
});

// ---------------------------------------------------------------------------
// Realtime Stream Connection (SSE with WebSocket fallback)
// ---------------------------------------------------------------------------

function initRealtimeStream() {
  const statusDot = document.getElementById("stream-status-dot");
  const statusText = document.getElementById("stream-status-text");

  // Attempt Server-Sent Events (SSE)
  if (typeof EventSource !== "undefined") {
    try {
      eventSource = new EventSource(`${API_BASE}/api/stream/all`);

      eventSource.onopen = () => {
        statusDot.className = "status-dot live";
        statusText.textContent = "STREAM LIVE (SSE)";
      };

      eventSource.addEventListener("init", (e) => {
        try {
          const payload = JSON.parse(e.data);
          handleInitPayload(payload);
        } catch (err) {
          console.error("Error parsing init event:", err);
        }
      });

      eventSource.addEventListener("message", (e) => {
        try {
          const payload = JSON.parse(e.data);
          handleStreamPayload(payload);
        } catch (err) {
          console.error("Error parsing stream message:", err);
        }
      });

      eventSource.onerror = () => {
        statusDot.className = "status-dot";
        statusText.textContent = "RECONNECTING...";
      };
      return;
    } catch (e) {
      console.warn("SSE initialization failed, attempting WebSocket fallback:", e);
    }
  }

  // Fallback to WebSocket
  initWebSocket();
}

function initWebSocket() {
  const protocol = window.location.protocol === "https:" ? "wss:" : "ws:";
  const wsUrl = `${protocol}//${WS_HOST}/ws/chat`;
  const statusDot = document.getElementById("stream-status-dot");
  const statusText = document.getElementById("stream-status-text");

  try {
    wsClient = new WebSocket(wsUrl);

    wsClient.onopen = () => {
      statusDot.className = "status-dot live";
      statusText.textContent = "STREAM LIVE (WS)";
    };

    wsClient.onmessage = (msg) => {
      try {
        const payload = JSON.parse(msg.data);
        if (payload.type === "init") {
          handleInitPayload(payload);
        } else if (payload.type === "stream" && payload.payload) {
          handleStreamPayload(payload.payload);
        }
      } catch (err) {
        console.error("WS message parse error:", err);
      }
    };

    wsClient.onclose = () => {
      statusDot.className = "status-dot";
      statusText.textContent = "DISCONNECTED";
      setTimeout(initWebSocket, 3000);
    };
  } catch (e) {
    console.error("WebSocket fallback error:", e);
  }
}

// ---------------------------------------------------------------------------
// Stream Handlers
// ---------------------------------------------------------------------------

function handleInitPayload(payload) {
  if (payload.status) {
    updateSwarmStatus(payload.status);
  }
  if (payload.agent_states) {
    updateAgentStates(payload.agent_states);
  }
  if (payload.latest_verdict) {
    updateVerdictHUD(payload.latest_verdict);
  }
}

function handleStreamPayload(item) {
  // 1. Blackboard event
  if (item.event) {
    appendEvent(item.event);
  }

  // 2. Agent states
  if (item.agent_states) {
    updateAgentStates(item.agent_states);
  }

  // 3. Verdict
  if (item.verdict) {
    updateVerdictHUD(item.verdict);
  }
}

// ---------------------------------------------------------------------------
// Initial REST Snapshot
// ---------------------------------------------------------------------------

async function loadInitialData() {
  try {
    const [eventsRes, agentsRes, verdictRes, statusRes] = await Promise.all([
      fetch(`${API_BASE}/api/blackboard/events?limit=50`).then((r) => r.json()),
      fetch(`${API_BASE}/api/agents`).then((r) => r.json()),
      fetch(`${API_BASE}/api/verdicts/latest`).then((r) => r.json()),
      fetch(`${API_BASE}/api/swarm/status`).then((r) => r.json()),
    ]);


    if (eventsRes && eventsRes.events) {
      allEvents = eventsRes.events;
      renderAllEvents();
    }

    if (agentsRes) {
      const stateMap = {};
      agentsRes.forEach((a) => (stateMap[a.name] = a));
      updateAgentStates(stateMap);
    }

    if (verdictRes && verdictRes.id) {
      updateVerdictHUD(verdictRes);
    }

    if (statusRes) {
      updateSwarmStatus(statusRes);
    }
  } catch (e) {
    console.warn("Initial data load error:", e);
  }
}

function startPeriodicPolling() {
  // Periodic poll every 5s for swarm status & uptime
  setInterval(async () => {
    try {
      const res = await fetch(`${API_BASE}/api/swarm/status`);
      if (res.ok) {
        const data = await res.json();
        updateSwarmStatus(data);
      }
    } catch (e) {}
  }, 5000);
}

// ---------------------------------------------------------------------------
// UI Update Logic
// ---------------------------------------------------------------------------

function updateSwarmStatus(status) {
  isSwarmRunning = status.is_running;
  const btn = document.getElementById("btn-toggle-swarm");
  const icon = document.getElementById("swarm-btn-icon");
  const text = document.getElementById("swarm-btn-text");
  const uptimeBadge = document.getElementById("swarm-uptime");

  if (isSwarmRunning) {
    btn.className = "btn btn-outline";
    icon.textContent = "⏹";
    text.textContent = "Stop Swarm";
    uptimeBadge.textContent = `Uptime: ${Math.round(status.uptime_seconds)}s`;
  } else {
    btn.className = "btn btn-primary";
    icon.textContent = "▶";
    text.textContent = "Start Swarm";
    uptimeBadge.textContent = "Swarm Stopped";
  }

  // Update Ticker
  if (status.current_price) {
    document.getElementById("ticker-price").textContent = `$${Number(status.current_price).toLocaleString("en-US", { minimumFractionDigits: 2, maximumFractionDigits: 2 })}`;
  }
  if (status.current_classification) {
    const regBadge = document.getElementById("ticker-regime");
    regBadge.textContent = status.current_classification.toUpperCase();
    regBadge.className = `regime-badge ${status.current_classification.toLowerCase()}`;
  }
}

let lastTipsHash = "";

function setTextIfChanged(id, newText) {
  const el = document.getElementById(id);
  if (el && el.textContent !== String(newText)) {
    el.textContent = String(newText);
  }
}

function updateAgentStates(states) {
  for (const [name, state] of Object.entries(states)) {
    const card = document.getElementById(`card-${name}`);
    const dot = document.getElementById(`dot-${name}`);
    const thinking = document.getElementById(`thinking-${name}`);

    if (dot) {
      const activeClass = `agent-status-dot ${state.is_active ? "active" : ""}`;
      if (dot.className !== activeClass) dot.className = activeClass;
    }
    if (thinking) {
      const displayVal = state.is_thinking ? "inline-block" : "none";
      if (thinking.style.display !== displayVal) thinking.style.display = displayVal;
    }

    const metrics = state.metrics || {};

    if (name === "oracle") {
      const price = metrics.kucoin_price || state.current_price;
      if (price) setTextIfChanged("m-oracle-price", `$${Number(price).toLocaleString("en-US", { minimumFractionDigits: 2 })}`);
      if (metrics.velocity !== undefined) setTextIfChanged("m-oracle-vel", `${metrics.velocity >= 0 ? "+" : ""}${Number(metrics.velocity).toFixed(5)}`);
      if (metrics.volume_ratio !== undefined) setTextIfChanged("m-oracle-vol", `${Number(metrics.volume_ratio).toFixed(2)}x`);
      if (metrics.confidence !== undefined) setTextIfChanged("m-oracle-conf", Number(metrics.confidence).toFixed(2));
      if (metrics.streak !== undefined) setTextIfChanged("m-oracle-streak", `Streak: ${metrics.streak}`);
    } else if (name === "undertaker") {
      if (metrics.closest_liquidation_price) setTextIfChanged("m-undertaker-wall", `$${Number(metrics.closest_liquidation_price).toLocaleString("en-US", { minimumFractionDigits: 2 })}`);
      if (metrics.loans_at_risk !== undefined) {
        const riskEl = document.getElementById("m-undertaker-risk");
        if (riskEl) {
          if (riskEl.textContent !== String(metrics.loans_at_risk)) riskEl.textContent = String(metrics.loans_at_risk);
          riskEl.className = metrics.loans_at_risk > 0 ? "m-val danger" : "m-val";
        }
      }
      if (metrics.total_loans !== undefined) setTextIfChanged("m-undertaker-total", metrics.total_loans);
      if (metrics.estimated_liquidation_dump_usd !== undefined) setTextIfChanged("m-undertaker-dump", `$${Number(metrics.estimated_liquidation_dump_usd).toLocaleString("en-US", { maximumFractionDigits: 0 })}`);
    } else if (name === "vulture") {
      if (metrics.cascade_risk_score !== undefined) setTextIfChanged("m-vulture-risk-score", `${metrics.cascade_risk_score} / 100`);
      if (metrics.population_size !== undefined) setTextIfChanged("m-vulture-pop", metrics.population_size);
      if (metrics.fastest_latency_ms !== undefined) setTextIfChanged("m-vulture-latency", `${metrics.fastest_latency_ms} ms`);
      if (metrics.median_wealth_usd !== undefined) setTextIfChanged("m-vulture-wealth", `$${Number(metrics.median_wealth_usd).toLocaleString("en-US", { maximumFractionDigits: 0 })}`);
    } else if (name === "general") {
      if (metrics.case_status) setTextIfChanged("m-general-case-status", metrics.case_status);
      if (metrics.closed_cases_count !== undefined) setTextIfChanged("m-general-closed-count", metrics.closed_cases_count);
      if (metrics.active_thread_id) setTextIfChanged("m-general-thread", `Thread: ${metrics.active_thread_id.substring(0, 8)}`);
      if (metrics.trust_scores) {
        updateTrustScores(metrics.trust_scores);
      }
    }
  }
}

function updateVerdictHUD(verdict) {
  const hudCard = document.getElementById("verdict-hud-card");
  const caseBadge = document.getElementById("verdict-case-badge");
  const summaryEl = document.getElementById("hud-verdict-summary");
  const dropPctEl = document.getElementById("hud-drop-pct");
  const expectedPriceEl = document.getElementById("hud-expected-price");
  const willCascadeEl = document.getElementById("hud-will-cascade");
  const healthScoreEl = document.getElementById("hud-health-score");
  const healthBar = document.getElementById("hud-health-bar");
  const tipsList = document.getElementById("hud-tips-list");

  const isCrisis = verdict.status === "OPEN CRISIS" || verdict.will_cascade;
  if (isCrisis) {
    if (hudCard) hudCard.className = "hud-card glass-panel crisis";
    if (caseBadge) {
      caseBadge.className = "hud-badge crisis";
      caseBadge.textContent = "🔴 OPEN CRISIS IN PROGRESS";
    }
  } else if (verdict.status === "CASE RESOLVED & CLOSED") {
    if (hudCard) hudCard.className = "hud-card glass-panel";
    if (caseBadge) {
      caseBadge.className = "hud-badge";
      caseBadge.textContent = "🟢 CASE RESOLVED & CLOSED";
    }
  } else {
    if (hudCard) hudCard.className = "hud-card glass-panel";
    if (caseBadge) {
      caseBadge.className = "hud-badge";
      caseBadge.textContent = "🟢 STABLE / MONITORING";
    }
  }

  if (verdict.summary && summaryEl && summaryEl.textContent !== verdict.summary) {
    summaryEl.textContent = verdict.summary;
  }

  if (verdict.expected_price_drop_pct !== null && verdict.expected_price_drop_pct !== undefined) {
    setTextIfChanged("hud-drop-pct", `${verdict.expected_price_drop_pct}%`);
  }
  if (verdict.expected_price_after_drop) {
    setTextIfChanged("hud-expected-price", `$${Number(verdict.expected_price_after_drop).toLocaleString("en-US", { minimumFractionDigits: 2 })}`);
  }
  if (verdict.price_low_bound) {
    const floor = `$${Number(verdict.price_low_bound).toLocaleString("en-US", { minimumFractionDigits: 2 })}`;
    const trigger = verdict.reopen_trigger_price
      ? ` (reopen ≤ $${Number(verdict.reopen_trigger_price).toLocaleString("en-US", { minimumFractionDigits: 2 })})`
      : "";
    setTextIfChanged("hud-price-floor", `${floor}${trigger}`);
  }
  if (verdict.will_cascade !== null && verdict.will_cascade !== undefined && willCascadeEl) {
    const cascadeText = verdict.will_cascade ? "YES (HIGH RISK)" : "NO";
    if (willCascadeEl.textContent !== cascadeText) {
      willCascadeEl.textContent = cascadeText;
      willCascadeEl.style.color = verdict.will_cascade ? "var(--accent-rose)" : "var(--accent-emerald)";
    }
  }

  if (verdict.health_score !== null && verdict.health_score !== undefined) {
    setTextIfChanged("hud-health-score", verdict.health_score.toFixed(1));
    if (healthBar) healthBar.style.width = `${Math.max(0, Math.min(100, verdict.health_score))}%`;
  }

  if (verdict.tips && verdict.tips.length > 0 && tipsList) {
    const tipsHash = JSON.stringify(verdict.tips);
    if (tipsHash !== lastTipsHash) {
      lastTipsHash = tipsHash;
      tipsList.innerHTML = "";
      verdict.tips.forEach((tip) => {
        const li = document.createElement("li");
        li.innerHTML = `<span class="tip-icon">✓</span> ${escapeHtml(tip)}`;
        tipsList.appendChild(li);
      });
    }
  }

  if (verdict.trust_scores) {
    updateTrustScores(verdict.trust_scores);
  }
}

function updateTrustScores(scores) {
  for (const [agent, score] of Object.entries(scores)) {
    const bar = document.getElementById(`trust-${agent}`);
    const val = document.getElementById(`trust-val-${agent}`);
    if (bar) bar.style.width = `${Math.max(0, Math.min(100, score * 100))}%`;
    if (val && val.textContent !== Number(score).toFixed(2)) val.textContent = Number(score).toFixed(2);
  }
}

// ---------------------------------------------------------------------------
// Blackboard Discussion Feed
// ---------------------------------------------------------------------------

function appendEvent(event) {
  // Deduplicate by ID
  if (allEvents.some((e) => e.id === event.id)) return;
  allEvents.push(event);

  eventCount++;
  setTextIfChanged("event-count-badge", `${allEvents.length} Events`);

  // Check if matches active filters
  if (matchesFilter(event)) {
    const feed = document.getElementById("discussion-feed");
    const emptyMsg = document.getElementById("empty-feed-msg");
    if (emptyMsg) emptyMsg.style.display = "none";

    const card = createEventCard(event);
    feed.appendChild(card);

    // Smooth auto-scroll only if user is already near bottom
    const autoScrollEl = document.getElementById("autoscroll-toggle");
    if (autoScrollEl && autoScrollEl.checked) {
      const isNearBottom = feed.scrollHeight - feed.scrollTop - feed.clientHeight < 120;
      if (isNearBottom) {
        feed.scrollTo({ top: feed.scrollHeight, behavior: "smooth" });
      }
    }
  }
}


function renderAllEvents() {
  const feed = document.getElementById("discussion-feed");
  feed.innerHTML = "";

  const filtered = allEvents.filter(matchesFilter);
  document.getElementById("event-count-badge").textContent = `${allEvents.length} Events`;

  if (filtered.length === 0) {
    feed.innerHTML = `
      <div class="empty-feed-placeholder" id="empty-feed-msg">
        <span class="pulse-icon">📡</span>
        <p>No events match the selected filter.</p>
      </div>`;
    return;
  }

  filtered.forEach((e) => {
    feed.appendChild(createEventCard(e));
  });

  const autoScroll = document.getElementById("autoscroll-toggle").checked;
  if (autoScroll) {
    feed.scrollTop = feed.scrollHeight;
  }
}

function matchesFilter(event) {
  if (currentFilter.agent) {
    const senderMatch = event.sender.toLowerCase() === currentFilter.agent.toLowerCase();
    const targetMatch = event.interact && event.interact.to && event.interact.to.map((t) => t.toLowerCase()).includes(currentFilter.agent.toLowerCase());
    if (!senderMatch && !targetMatch) return false;
  }
  if (currentFilter.act && currentFilter.act !== "ALL") {
    if (event.act.toUpperCase() !== currentFilter.act.toUpperCase()) return false;
  }
  return true;
}

function createEventCard(event) {
  const div = document.createElement("div");
  const urgencyClass = `urgency-${(event.urgency || "normal").toLowerCase()}`;
  const senderClass = `sender-${(event.sender || "system").toLowerCase()}`;
  div.className = `event-card ${urgencyClass} ${senderClass}`;

  const targetStr = event.interact && event.interact.to && event.interact.to.length > 0 ? `➔ @${event.interact.to.join(", ")}` : "➔ @all";
  const replyStr = event.interact && event.interact.replies_to ? `(reply #${event.interact.replies_to.substring(0, 6)})` : "";

  let metricsHtml = "";
  if (event.metrics && Object.keys(event.metrics).length > 0) {
    const metricsItems = Object.entries(event.metrics)
      .filter(([k]) => !["user_prompt"].includes(k))
      .map(([k, v]) => `<span class="metric-tag">${k}: <strong>${typeof v === "number" ? Number(v).toLocaleString("en-US", { maximumFractionDigits: 2 }) : escapeHtml(String(v))}</strong></span>`)
      .join("");
    if (metricsItems) {
      metricsHtml = `<div class="event-metrics-box">📊 ${metricsItems}</div>`;
    }
  }

  div.innerHTML = `
    <div class="event-top-bar">
      <div class="event-meta">
        <span class="act-chip act-${(event.act || "inform").toLowerCase()}">[${(event.act || "INFORM").toUpperCase()}]</span>
        <span class="event-sender ${senderClass}">${event.sender}</span>
        <span class="event-target">${targetStr} ${replyStr}</span>
      </div>
      <div class="event-seq-tick">#seq ${event.seq} | tick #${event.tick}</div>
    </div>
    <div class="event-body">${escapeHtml(event.message || "")}</div>
    ${metricsHtml}
  `;
  return div;
}

// ---------------------------------------------------------------------------
// Filtering & User Controls
// ---------------------------------------------------------------------------

function filterAgentFeed(agentName) {
  currentFilter.agent = agentName;
  const tag = document.getElementById("active-filter-tag");
  document.getElementById("filter-name").textContent = `@${agentName}`;
  tag.style.display = "flex";
  renderAllEvents();
}

function clearFeedFilter() {
  currentFilter.agent = null;
  document.getElementById("active-filter-tag").style.display = "none";
  renderAllEvents();
}

function applyFilters() {
  currentFilter.act = document.getElementById("select-act-filter").value;
  renderAllEvents();
}

// ---------------------------------------------------------------------------
// Full-Duplex User Chat Submission
// ---------------------------------------------------------------------------

async function submitUserChat() {
  const input = document.getElementById("chat-input-field");
  const targetSelect = document.getElementById("chat-target-select");
  const text = input.value.trim();

  if (!text) return;

  const target = targetSelect.value;
  input.value = "";

  try {
    const res = await fetch(`${API_BASE}/api/chat`, {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({
        message: text,
        target: target === "@all" ? null : target,
        topic: "user_query",
        urgency: "high",
      }),
    });

    if (!res.ok) {
      const err = await res.json();
      console.error("Chat submission error:", err);
    }
  } catch (err) {
    console.error("Chat error:", err);
  }
}

function sendQuickPrompt(promptText) {
  const input = document.getElementById("chat-input-field");
  const targetSelect = document.getElementById("chat-target-select");

  if (promptText.startsWith("@oracle")) {
    targetSelect.value = "oracle";
  } else if (promptText.startsWith("@undertaker")) {
    targetSelect.value = "undertaker";
  } else if (promptText.startsWith("@vulture")) {
    targetSelect.value = "vulture";
  } else if (promptText.startsWith("@general")) {
    targetSelect.value = "general";
  } else {
    targetSelect.value = "@all";
  }

  input.value = promptText;
  submitUserChat();
}

function handleChatKeyDown(event) {
  if (event.key === "Enter" && !event.shiftKey) {
    event.preventDefault();
    submitUserChat();
  }
}

// ---------------------------------------------------------------------------
// Swarm Lifecycle Control
// ---------------------------------------------------------------------------

async function toggleSwarm() {
  try {
    if (isSwarmRunning) {
      await fetch(`${API_BASE}/api/swarm/stop`, { method: "POST" });
    } else {
      await fetch(`${API_BASE}/api/swarm/start`, {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({
          oracle_mode: "mock",
          oracle_interval: 5,
          undertaker_interval: 10,
          vulture_interval: 10,
          general_interval: 10,
        }),
      });
    }
    const statusRes = await fetch(`${API_BASE}/api/swarm/status`).then((r) => r.json());
    updateSwarmStatus(statusRes);
  } catch (e) {
    console.error("Toggle swarm error:", e);
  }
}

async function resetBlackboard() {
  if (!confirm("Are you sure you want to reset the blackboard log and verdict history?")) return;
  try {
    await fetch(`${API_BASE}/api/blackboard/reset`, { method: "POST" });
    allEvents = [];
    renderAllEvents();
    loadInitialData();
  } catch (e) {
    console.error("Reset blackboard error:", e);
  }
}

function escapeHtml(str) {
  if (!str) return "";
  return str
    .replace(/&/g, "&amp;")
    .replace(/</g, "&lt;")
    .replace(/>/g, "&gt;")
    .replace(/"/g, "&quot;")
    .replace(/'/g, "&#039;");
}

