// app.js
/**
 * CASCADE — DeFi Blockchain Dark Theme Dashboard
 */

const currentHost = (window.location.hostname && window.location.hostname !== "") ? window.location.hostname :
  "localhost";
const isDirectPort8000 = window.location.port === "8000";
const API_BASE = isDirectPort8000 ? "" : `http://${currentHost}:8000`;
const WS_HOST = isDirectPort8000 ? window.location.host : `${currentHost}:8000`;

let eventSource = null;
let wsClient = null;
let allEvents = [];
let currentFilter = { agent: null, act: "ALL" };
let isSwarmRunning = true;
let eventCount = 0;
let lastTipsHash = "";
let fullVerdictVisible = false;
let lastVerdictId = null; // track the last verdict we displayed

// Case Lifecycle State
let caseLifecycle = {
  isOpen: false,
  openedBy: null,
  detail: 'Monitoring',
  floor: null,
  reopenTrigger: null,
};

function setCaseLifecycleState(isOpen, meta = {}) {
  caseLifecycle.isOpen = isOpen;
  caseLifecycle.openedBy = meta.openedBy || null;
  caseLifecycle.detail = meta.detail || (isOpen ? 'Debate Active' : 'Monitoring');
  caseLifecycle.floor = meta.floor || caseLifecycle.floor;
  caseLifecycle.reopenTrigger = meta.reopenTrigger || caseLifecycle.reopenTrigger;

  // --- Header Pill ---
  const pill = document.getElementById('header-case-pill');
  const pillIcon = document.getElementById('header-case-icon');
  const pillTitle = document.getElementById('header-case-title');
  const pillDetail = document.getElementById('header-case-detail');
  if (pill) {
    pill.className = `case-status-pill ${isOpen ? 'open' : 'closed'}`;
  }
  if (pillIcon) pillIcon.textContent = isOpen ? '🚨' : '🔒';
  if (pillTitle) {
    if (isOpen) {
      pillTitle.textContent = meta.isReopen ? 'CASE REOPENED' : 'CASE OPEN';
    } else {
      pillTitle.textContent = 'CASE CLOSED';
    }
  }
  if (pillDetail) {
    if (isOpen) {
      pillDetail.textContent = meta.detail || 'Oracle Alert · Debate Active';
    } else {
      const floorStr = caseLifecycle.floor
        ? `Floor ≥ $${Number(caseLifecycle.floor).toLocaleString('en-US', { minimumFractionDigits: 2 })}`
        : 'Monitoring';
      pillDetail.textContent = floorStr;
    }
  }

  // --- Verdict Badge ---
  const caseBadge = document.getElementById('verdict-case-badge');
  const badgeText = document.getElementById('badge-text');
  if (isOpen) {
    if (caseBadge) {
      caseBadge.className = 'vp-badge open crisis';
      const dotSpan = caseBadge.querySelector('.vp-dot');
      if (!dotSpan) {
        caseBadge.innerHTML = '<span class="vp-dot"></span> <span id="badge-text">CASE OPEN</span>';
      }
    }
    const bt = document.getElementById('badge-text');
    if (bt) bt.textContent = meta.isReopen ? 'CASE REOPENED' : 'CASE OPEN';
  } else {
    if (caseBadge) {
      caseBadge.className = 'vp-badge closed';
      const dotSpan = caseBadge.querySelector('.vp-dot');
      if (!dotSpan) {
        caseBadge.innerHTML = '<span class="vp-dot"></span> <span id="badge-text">CASE CLOSED</span>';
      }
    }
    const bt = document.getElementById('badge-text');
    if (bt) bt.textContent = 'CASE CLOSED';
  }

  // --- Verdict HUD Card crisis border ---
  const hudCard = document.getElementById('verdict-hud-card');
  if (hudCard) {
    if (isOpen) hudCard.classList.add('crisis');
    else hudCard.classList.remove('crisis');
  }

  // --- General Agent Card Badge ---
  const genStatus = document.getElementById('m-general-case-status');
  if (genStatus) {
    if (isOpen) {
      genStatus.textContent = meta.isReopen ? 'CASE REOPENED' : 'CASE OPEN';
      genStatus.className = 'case-status-badge-open';
    } else {
      genStatus.textContent = 'CASE CLOSED';
      genStatus.className = 'case-status-badge-closed';
    }
  }

  console.log(`[CASCADE] Case lifecycle → ${isOpen ? 'OPEN' : 'CLOSED'}`, meta);
}

function initApp() {
  console.log(`[CASCADE] UI targeting: ${API_BASE || window.location.origin}`);
  initRealtimeStream();
  loadInitialData();
  startPeriodicPolling();
}

if (document.readyState === "loading") {
  document.addEventListener("DOMContentLoaded", initApp);
} else {
  initApp();
}

// ---------------------------------------------------------------------------
// Realtime Stream
// ---------------------------------------------------------------------------

function initRealtimeStream() {
  const statusDot = document.getElementById("stream-status-dot");
  const statusText = document.getElementById("stream-status-text");

  if (typeof EventSource !== "undefined") {
    try {
      if (eventSource) eventSource.close();
      eventSource = new EventSource(`${API_BASE}/api/stream/all`);

      eventSource.onopen = () => {
        if (statusDot) statusDot.className = "status-dot live";
        if (statusText) statusText.textContent = "LIVE";
      };

      eventSource.addEventListener("init", (e) => {
        try { handleInitPayload(JSON.parse(e.data)); } catch (err) {}
      });

      eventSource.addEventListener("heartbeat", (e) => {
        try { handleStreamPayload(JSON.parse(e.data)); } catch (err) {}
      });

      eventSource.addEventListener("message", (e) => {
        try { handleStreamPayload(JSON.parse(e.data)); } catch (err) {}
      });

      eventSource.onmessage = (e) => {
        try { handleStreamPayload(JSON.parse(e.data)); } catch (err) {}
      };

      eventSource.onerror = () => {
        if (statusDot) statusDot.className = "status-dot";
        if (statusText) statusText.textContent = "RECONNECTING";
        if (!wsClient) initWebSocket();
      };
      return;
    } catch (e) {
      console.warn("SSE failed, trying WS:", e);
    }
  }
  initWebSocket();
}

function initWebSocket() {
  const protocol = window.location.protocol === "https:" ? "wss:" : "ws:";
  const wsUrl = `${protocol}//${WS_HOST}/ws/chat`;
  const statusDot = document.getElementById("stream-status-dot");
  const statusText = document.getElementById("stream-status-text");

  try {
    if (wsClient) { try { wsClient.close(); } catch (_) {} }
    wsClient = new WebSocket(wsUrl);

    wsClient.onopen = () => {
      if (statusDot) statusDot.className = "status-dot live";
      if (statusText) statusText.textContent = "LIVE (WS)";
    };

    wsClient.onmessage = (msg) => {
      try {
        const payload = JSON.parse(msg.data);
        if (payload.type === "init") handleInitPayload(payload);
        else if (payload.type === "stream" && payload.payload) handleStreamPayload(payload.payload);
        else if (payload.type === "heartbeat") handleStreamPayload(payload);
      } catch (err) {}
    };

    wsClient.onclose = () => {
      if (statusDot && statusDot.className !== "status-dot live") {
        statusDot.className = "status-dot";
        if (statusText) statusText.textContent = "OFFLINE";
      }
      setTimeout(initWebSocket, 4000);
    };
  } catch (e) {}
}

// ---------------------------------------------------------------------------
// Handlers
// ---------------------------------------------------------------------------

function handleInitPayload(payload) {
  if (payload.status) updateSwarmStatus(payload.status);
  if (payload.agent_states) updateAgentStates(payload.agent_states);
  if (payload.latest_verdict) updateVerdictHUD(payload.latest_verdict);
}

function handleStreamPayload(item) {
  if (!item) return;
  if (item.status) updateSwarmStatus(item.status);
  if (item.event) {
    appendEvent(item.event);
  }
  if (item.agent_states) updateAgentStates(item.agent_states);
  if (item.verdict) {
    updateVerdictHUD(item.verdict);
  } else if (item.latest_verdict) {
    updateVerdictHUD(item.latest_verdict);
  }
}

// ---------------------------------------------------------------------------
// Polling Fallback
// ---------------------------------------------------------------------------

async function loadInitialData() {
  try {
    const res = await fetch(`${API_BASE}/api/blackboard/events?limit=50`);
    if (res.ok) {
      const data = await res.json();
      if (data && Array.isArray(data.events)) {
        allEvents = data.events;
        renderAllEvents();
        updateVerdictFromLatestGeneralEvent();
      }
    }
  } catch (e) {}

  try {
    const res = await fetch(`${API_BASE}/api/agents`);
    if (res.ok) {
      const data = await res.json();
      if (Array.isArray(data)) {
        const stateMap = {};
        data.forEach((a) => (stateMap[a.name] = a));
        updateAgentStates(stateMap);
      }
    }
  } catch (e) {}

  try {
    const res = await fetch(`${API_BASE}/api/verdicts/latest`);
    if (res.ok) {
      const data = await res.json();
      if (data && data.id) {
        updateVerdictHUD(data);
        lastVerdictId = data.id;
      }
    }
  } catch (e) {}

  try {
    const res = await fetch(`${API_BASE}/api/swarm/status`);
    if (res.ok) {
      const data = await res.json();
      if (data) updateSwarmStatus(data);
    }
  } catch (e) {}
}

function startPeriodicPolling() {
  setInterval(async () => {
    try {
      const [statusRes, verdictRes, eventsRes, agentsRes] = await Promise.allSettled([
        fetch(`${API_BASE}/api/swarm/status`).then((r) => r.ok ? r.json() : null),
        fetch(`${API_BASE}/api/verdicts/latest`).then((r) => r.ok ? r.json() : null),
        fetch(`${API_BASE}/api/blackboard/events?limit=50`).then((r) => r.ok ? r.json() : null),
        fetch(`${API_BASE}/api/agents`).then((r) => r.ok ? r.json() : null),
      ]);

      if (statusRes.status === "fulfilled" && statusRes.value) updateSwarmStatus(statusRes.value);

      if (verdictRes.status === "fulfilled" && verdictRes.value && verdictRes.value.id) {
        updateVerdictHUD(verdictRes.value);
        lastVerdictId = verdictRes.value.id;
      }

      if (eventsRes.status === "fulfilled" && eventsRes.value && Array.isArray(eventsRes.value.events)) {
        const incoming = eventsRes.value.events;
        let hadNewVerdict = false;
        incoming.forEach((e) => {
          const isNew = appendEvent(e);
          if (isNew && isVerdictEvent(e) && e.sender === 'general') {
            hadNewVerdict = true;
          }
        });
        if (hadNewVerdict && (!verdictRes.value || !verdictRes.value.id)) {
          updateVerdictFromLatestGeneralEvent();
        }
      }

      if (agentsRes.status === "fulfilled" && Array.isArray(agentsRes.value)) {
        const stateMap = {};
        agentsRes.value.forEach((a) => (stateMap[a.name] = a));
        updateAgentStates(stateMap);
      }
    } catch (_) {}
  }, 2500);
}

// ---------------------------------------------------------------------------
// Verdict extraction from events
// ---------------------------------------------------------------------------

function isVerdictEvent(event) {
  if (!event) return false;
  const sender = String(event.sender || "").toLowerCase();
  if (sender !== "general" && sender !== "system") return false;

  const act = String(event.act || "").toUpperCase();
  const topic = String(event.topic || "").toLowerCase();

  const conversationalActs = ["QUESTION", "CHALLENGE", "ACK", "WITHDRAW"];
  if (conversationalActs.includes(act)) return false;

  const nonVerdictTopics = ["user_query", "user_response", "operator_plan", "specialist_query"];
  if (nonVerdictTopics.includes(topic)) return false;

  const verdictActs = ["INFORM", "PROPOSE", "ALERT"];
  if (verdictActs.includes(act)) return true;

  const verdictTopics = [
    "status_update", "risk_mitigation", "cascade_alert",
    "cascade_forecast", "close_case", "final_summary",
    "rescue_plan", "verdict", "cascade_briefing"
  ];
  return verdictTopics.includes(topic);
}

function constructVerdictFromEvent(event) {
  const metrics = event.metrics || {};
  const status = metrics.health_status ? metrics.health_status.toUpperCase() :
    (metrics.will_cascade ? 'OPEN CRISIS' : 'STABLE');

  let summary = event.message;
  if (summary) {
    const lines = summary.split('\n').filter(l => l.trim().length > 0);
    summary = lines.slice(0, 3).join('\n');
    if (summary.length > 300) summary = summary.substring(0, 300) + '...';
  }

  return {
    id: event.id,
    full_text: event.message,
    summary: summary || event.message,
    status: status,
    health_score: metrics.health_score !== undefined ? metrics.health_score : 100,
    will_cascade: metrics.will_cascade === true,
    expected_price_drop_pct: metrics.expected_price_drop_pct,
    expected_price_after_drop: metrics.expected_price_after_drop,
    price_low_bound: metrics.price_low_bound,
    reopen_trigger_price: metrics.reopen_trigger_price,
    tips: [],
    trust_scores: metrics.trust_scores || {},
  };
}

function updateVerdictFromLatestGeneralEvent() {
  const verdictEvents = allEvents
    .filter(e => isVerdictEvent(e) && e.sender === 'general')
    .sort((a, b) => b.seq - a.seq);

  if (verdictEvents.length > 0) {
    const latest = verdictEvents[0];
    const verdict = constructVerdictFromEvent(latest);
    if (verdict.id !== lastVerdictId) {
      updateVerdictHUD(verdict);
      lastVerdictId = verdict.id;
    }
  }
}

// ---------------------------------------------------------------------------
// UI Updates
// ---------------------------------------------------------------------------

function setText(id, text) {
  const el = document.getElementById(id);
  if (el && el.textContent !== String(text)) el.textContent = String(text);
}

function updateSwarmStatus(status) {
  if (!status) return;
  isSwarmRunning = status.is_running;
  const btn = document.getElementById("btn-toggle-swarm");
  const icon = document.getElementById("swarm-btn-icon");
  const text = document.getElementById("swarm-btn-text");
  const uptimeBadge = document.getElementById("swarm-uptime");

  if (btn && icon && text) {
    if (isSwarmRunning) {
      btn.className = "btn btn-sm";
      icon.textContent = "⏹";
      text.textContent = "Stop";
      if (uptimeBadge) uptimeBadge.textContent = `${Math.round(status.uptime_seconds || 0)}s`;
    } else {
      btn.className = "btn btn-sm btn-send";
      icon.textContent = "▶";
      text.textContent = "Start";
      if (uptimeBadge) uptimeBadge.textContent = "Stopped";
    }
  }

  if (status.current_price !== undefined && status.current_price !== null) {
    const priceEl = document.getElementById("ticker-price");
    if (priceEl) {
      priceEl.textContent =
        `$${Number(status.current_price).toLocaleString("en-US", { minimumFractionDigits: 2, maximumFractionDigits: 2 })}`;
    }
  }

  if (status.current_classification) {
    const regBadge = document.getElementById("ticker-regime");
    if (regBadge) {
      regBadge.textContent = status.current_classification.toUpperCase();
      regBadge.className = `ticker-regime ${status.current_classification.toLowerCase()}`;
    }
  }

  if (status.trust_scores) updateTrustScores(status.trust_scores);
}

function updateAgentStates(states) {
  for (const [name, state] of Object.entries(states)) {
    const dot = document.getElementById(`dot-${name}`);
    const thinking = document.getElementById(`thinking-${name}`);

    if (dot) {
      const activeClass = `ac-dot ${state.is_active ? "active" : ""}`;
      if (dot.className !== activeClass) dot.className = activeClass;
    }
    if (thinking) {
      const displayVal = state.is_thinking ? "inline-flex" : "none";
      if (thinking.style.display !== displayVal) thinking.style.display = displayVal;
    }

    const metrics = state.metrics || {};

    if (name === "oracle") {
      const price = metrics.kucoin_price || state.current_price;
      if (price) setText("m-oracle-price",
        `$${Number(price).toLocaleString("en-US", { minimumFractionDigits: 2 })}`);
      if (metrics.velocity !== undefined) setText("m-oracle-vel",
        `${metrics.velocity >= 0 ? "+" : ""}${Number(metrics.velocity).toFixed(5)}`);
      if (metrics.volume_ratio !== undefined) setText("m-oracle-vol", `${Number(metrics.volume_ratio).toFixed(2)}x`);
      if (metrics.confidence !== undefined) setText("m-oracle-conf", Number(metrics.confidence).toFixed(2));
      if (metrics.streak !== undefined) setText("m-oracle-streak", `Streak: ${metrics.streak}`);
    } else if (name === "undertaker") {
      if (metrics.closest_liquidation_price) setText("m-undertaker-wall",
        `$${Number(metrics.closest_liquidation_price).toLocaleString("en-US", { minimumFractionDigits: 2 })}`);
      if (metrics.loans_at_risk !== undefined) {
        const riskEl = document.getElementById("m-undertaker-risk");
        if (riskEl) {
          if (riskEl.textContent !== String(metrics.loans_at_risk)) riskEl.textContent = String(
            metrics.loans_at_risk);
          riskEl.className = metrics.loans_at_risk > 0 ? "warn" : "";
        }
      }
      if (metrics.total_loans !== undefined) setText("m-undertaker-total", metrics.total_loans);
      if (metrics.estimated_liquidation_dump_usd !== undefined) setText("m-undertaker-dump",
        `$${Number(metrics.estimated_liquidation_dump_usd).toLocaleString("en-US", { maximumFractionDigits: 0 })}`);
    } else if (name === "vulture") {
      if (metrics.cascade_risk_score !== undefined) setText("m-vulture-risk-score",
        `${metrics.cascade_risk_score} / 100`);
      if (metrics.population_size !== undefined) setText("m-vulture-pop", metrics.population_size);
      if (metrics.fastest_latency_ms !== undefined) setText("m-vulture-latency",
        `${metrics.fastest_latency_ms} ms`);
      if (metrics.median_wealth_usd !== undefined) setText("m-vulture-wealth",
        `$${Number(metrics.median_wealth_usd).toLocaleString("en-US", { maximumFractionDigits: 0 })}`);
    } else if (name === "general") {
      if (metrics.case_status) {
        setText("m-general-case-status", metrics.case_status);
        // Sync case lifecycle from General state
        const isClosed = metrics.case_closed === true ||
          String(metrics.case_status).toUpperCase().includes('CLOSED');
        const genStatus = document.getElementById('m-general-case-status');
        if (genStatus) {
          genStatus.className = isClosed ? 'case-status-badge-closed' : 'case-status-badge-open';
        }
        // Keep header pill and verdict badge in sync on heartbeat/poll
        if (isClosed && caseLifecycle.isOpen) {
          setCaseLifecycleState(false, {
            floor: metrics.price_low_bound,
            reopenTrigger: metrics.reopen_trigger_price,
          });
        } else if (!isClosed && !caseLifecycle.isOpen) {
          setCaseLifecycleState(true, { detail: 'Debate Active' });
        }
      }
      if (metrics.closed_cases_count !== undefined) setText("m-general-closed-count", metrics
        .closed_cases_count);
      if (metrics.active_thread_id) setText("m-general-thread",
        `Thread: ${metrics.active_thread_id.substring(0, 8)}`);
      if (metrics.trust_scores) updateTrustScores(metrics.trust_scores);
    }
  }
}

function updateVerdictHUD(verdict) {
  const hudCard = document.getElementById("verdict-hud-card");
  const caseBadge = document.getElementById("verdict-case-badge");
  const badgeText = document.getElementById("badge-text");
  const emptyState = document.getElementById("vp-empty-state");
  const contentArea = document.getElementById("vp-content-area");
  const summaryEl = document.getElementById("hud-verdict-summary");
  const dropPctEl = document.getElementById("hud-drop-pct");
  const expectedPriceEl = document.getElementById("hud-expected-price");
  const willCascadeEl = document.getElementById("hud-will-cascade");
  const healthScoreEl = document.getElementById("hud-health-score");
  const healthBar = document.getElementById("hud-health-bar");
  const tipsList = document.getElementById("hud-tips-list");

  const fullContainer = document.getElementById('full-verdict-container');
  const fullEl = document.getElementById('hud-full-verdict');
  const toggleBtn = document.getElementById('toggle-full-verdict');

  if (!verdict || !verdict.id) {
    emptyState.style.display = 'flex';
    contentArea.style.display = 'none';
    if (badgeText) badgeText.textContent = '—';
    if (healthScoreEl) healthScoreEl.textContent = '—';
    if (healthBar) healthBar.style.width = '0%';
    document.querySelectorAll('.trust-fill').forEach(el => el.style.width = '0%');
    document.querySelectorAll('.trust-val').forEach(el => { el.textContent = '—'; el.style.color = ''; });
    return;
  }

  emptyState.style.display = 'none';
  contentArea.style.display = 'flex';

  const isCrisis = verdict.status === "OPEN CRISIS" || verdict.will_cascade;

  if (isCrisis) {
    if (hudCard) hudCard.classList.add("crisis");
    if (caseBadge) { caseBadge.className = "vp-badge crisis"; caseBadge.innerHTML =
        '<span class="vp-dot"></span> OPEN CRISIS'; }
    if (badgeText) badgeText.textContent = 'OPEN CRISIS';
  } else if (verdict.status === "CASE RESOLVED & CLOSED") {
    if (hudCard) hudCard.classList.remove("crisis");
    if (caseBadge) { caseBadge.className = "vp-badge"; caseBadge.innerHTML =
        '<span class="vp-dot"></span> CASE RESOLVED'; }
    if (badgeText) badgeText.textContent = 'CASE RESOLVED';
  } else {
    if (hudCard) hudCard.classList.remove("crisis");
    if (caseBadge) { caseBadge.className = "vp-badge"; caseBadge.innerHTML =
        '<span class="vp-dot"></span> STABLE / MONITORING'; }
    if (badgeText) badgeText.textContent = verdict.status || 'STABLE / MONITORING';
  }

  if (verdict.summary && summaryEl) {
    summaryEl.innerHTML = renderMarkdown(verdict.summary);
  } else {
    summaryEl.innerHTML = '';
  }

  const fullText = verdict.full_text || verdict.summary || 'No full verdict available.';
  fullEl.innerHTML = renderMarkdown(fullText);
  fullContainer.style.display = 'none';
  fullVerdictVisible = false;
  if (toggleBtn) toggleBtn.textContent = 'Show Full Verdict';

  if (verdict.expected_price_drop_pct !== null && verdict.expected_price_drop_pct !== undefined) {
    const el = document.getElementById("hud-drop-pct");
    if (el) {
      el.textContent = `${verdict.expected_price_drop_pct}%`;
      el.className =
        `vp-stat-val ${verdict.expected_price_drop_pct > 5 ? "danger" : verdict.expected_price_drop_pct > 2 ? "warn" : "safe"}`;
    }
  }
  if (verdict.expected_price_after_drop) {
    setText("hud-expected-price",
      `$${Number(verdict.expected_price_after_drop).toLocaleString("en-US", { minimumFractionDigits: 2 })}`);
  }
  if (verdict.price_low_bound) {
    const floor =
      `$${Number(verdict.price_low_bound).toLocaleString("en-US", { minimumFractionDigits: 2 })}`;
    const trigger = verdict.reopen_trigger_price ?
      ` (reopen ≤ $${Number(verdict.reopen_trigger_price).toLocaleString("en-US", { minimumFractionDigits: 2 })})` :
      "";
    setText("hud-price-floor", `${floor}${trigger}`);
  }
  if (verdict.will_cascade !== null && verdict.will_cascade !== undefined && willCascadeEl) {
    const cascadeText = verdict.will_cascade ? "YES" : "NO";
    if (willCascadeEl.textContent !== cascadeText) {
      willCascadeEl.textContent = cascadeText;
      willCascadeEl.className = `vp-stat-val ${verdict.will_cascade ? "danger" : "safe"}`;
    }
  }

  if (verdict.health_score !== null && verdict.health_score !== undefined) {
    setText("hud-health-score", verdict.health_score.toFixed(1));
    if (healthBar) healthBar.style.width = `${Math.max(0, Math.min(100, verdict.health_score))}%`;
  }

  if (verdict.tips && verdict.tips.length > 0 && tipsList) {
    const tipsHash = JSON.stringify(verdict.tips);
    if (tipsHash !== lastTipsHash) {
      lastTipsHash = tipsHash;
      tipsList.innerHTML = "";
      verdict.tips.forEach((tip) => {
        const li = document.createElement("li");
        li.innerHTML = `<div class="tip-content">${renderMarkdown(tip)}</div>`;
        tipsList.appendChild(li);
      });
    }
  } else {
    tipsList.innerHTML = '<li>No active stabilization actions.</li>';
  }

  if (verdict.trust_scores) updateTrustScores(verdict.trust_scores);
}

function toggleFullVerdict() {
  const container = document.getElementById('full-verdict-container');
  const btn = document.getElementById('toggle-full-verdict');
  fullVerdictVisible = !fullVerdictVisible;
  container.style.display = fullVerdictVisible ? 'block' : 'none';
  btn.textContent = fullVerdictVisible ? 'Hide Full Verdict' : 'Show Full Verdict';
}

function updateTrustScores(scores) {
  for (const [agent, score] of Object.entries(scores)) {
    const bar = document.getElementById(`trust-${agent}`);
    const val = document.getElementById(`trust-val-${agent}`);
    if (!bar) continue;

    const pct = Math.max(0, Math.min(100, score * 100));
    bar.style.width = `${pct}%`;

    let color;
    if (score >= 0.80) color = "var(--emerald)";
    else if (score >= 0.50) color = "var(--amber)";
    else if (score >= 0.30) color = "#fb923c";
    else color = "var(--rose)";
    bar.style.background = color;
    bar.style.boxShadow = `0 0 6px ${color}`;

    if (val) {
      const newText = Number(score).toFixed(2);
      if (val.textContent !== newText) {
        val.textContent = newText;
        val.style.color = color;
      }
    }
  }
}

// ---------------------------------------------------------------------------
// Feed
// ---------------------------------------------------------------------------

function appendEvent(event) {
  if (allEvents.some((e) => e.id === event.id)) return false;
  allEvents.push(event);
  eventCount++;

  const badge = document.getElementById("event-count-badge");
  if (badge) badge.textContent = `${allEvents.length} events`;

  // --- Case Lifecycle Transitions ---
  const topic = String(event.topic || '').toLowerCase();
  if (topic === 'case_open') {
    setCaseLifecycleState(true, {
      openedBy: event.sender,
      detail: 'Oracle Alert · Debate Active',
    });
  } else if (topic === 'case_reopen') {
    setCaseLifecycleState(true, {
      openedBy: event.sender,
      isReopen: true,
      detail: 'Floor Breached · Reopened',
      floor: event.metrics?.price_low_bound,
    });
  } else if (
    topic === 'close_case' ||
    (event.sender === 'general' && event.metrics?.case_closed === true)
  ) {
    setCaseLifecycleState(false, {
      closedBy: event.sender,
      floor: event.metrics?.price_low_bound,
      reopenTrigger: event.metrics?.reopen_trigger_price,
    });
  }

  if (isVerdictEvent(event) && event.sender === 'general') {
    const verdict = constructVerdictFromEvent(event);
    if (verdict.id !== lastVerdictId) {
      updateVerdictHUD(verdict);
      lastVerdictId = verdict.id;
    }
  }

  if (matchesFilter(event)) {
    const feed = document.getElementById("discussion-feed");
    const emptyMsg = document.getElementById("empty-feed-msg");
    if (emptyMsg) emptyMsg.style.display = "none";

    const card = createEventCard(event);
    feed.appendChild(card);

    const autoScroll = document.getElementById("autoscroll-toggle");
    if (autoScroll && autoScroll.checked) {
      const isNearBottom = feed.scrollHeight - feed.scrollTop - feed.clientHeight < 150;
      if (isNearBottom) feed.scrollTo({ top: feed.scrollHeight, behavior: "smooth" });
    }
  }
  return true;
}

function renderAllEvents() {
  const feed = document.getElementById("discussion-feed");
  feed.innerHTML = "";

  const filtered = allEvents.filter(matchesFilter);
  const badge = document.getElementById("event-count-badge");
  if (badge) badge.textContent = `${allEvents.length} events`;

  if (filtered.length === 0) {
    feed.innerHTML = `
          <div class="empty-state" id="empty-feed-msg">
            <div class="empty-ring"></div>
            <p>No events match the selected filter.</p>
          </div>`;
    return;
  }

  filtered.forEach((e) => feed.appendChild(createEventCard(e)));

  const autoScroll = document.getElementById("autoscroll-toggle");
  if (autoScroll && autoScroll.checked) feed.scrollTop = feed.scrollHeight;
}

function matchesFilter(event) {
  if (currentFilter.agent) {
    const senderMatch = event.sender.toLowerCase() === currentFilter.agent.toLowerCase();
    const targetMatch = event.interact && event.interact.to && event.interact.to.map((t) => t.toLowerCase())
      .includes(currentFilter.agent.toLowerCase());
    if (!senderMatch && !targetMatch) return false;
  }
  if (currentFilter.act && currentFilter.act !== "ALL") {
    if (currentFilter.act === "VERDICT" || "INFORM") {
      if (!isVerdictEvent(event)) return false;
    } else {
      if (event.act.toUpperCase() !== currentFilter.act.toUpperCase()) return false;
    }
  }
  return true;
}

function createEventCard(event) {
  const div = document.createElement("div");
  const urgencyClass = `urgency-${(event.urgency || "normal").toLowerCase()}`;
  const senderClass = `sender-${(event.sender || "system").toLowerCase()}`;
  const isVerdict = isVerdictEvent(event);
  const verdictClass = isVerdict ? "verdict-post-card" : "";

  // Topic-based class for case lifecycle events
  const topic = String(event.topic || '').toLowerCase();
  let topicClass = '';
  if (topic === 'case_open') topicClass = 'topic-case-open';
  else if (topic === 'case_reopen') topicClass = 'topic-case-reopen';
  else if (topic === 'close_case') topicClass = 'topic-close-case';

  div.className = `event-card ${urgencyClass} ${senderClass} ${verdictClass} ${topicClass}`.trim();

  const targetStr = event.interact && event.interact.to && event.interact.to.length > 0 ?
    `➔ @${event.interact.to.join(", ")}` :
    "➔ @all";
  const replyStr = event.interact && event.interact.replies_to ?
    `(reply #${event.interact.replies_to.substring(0, 6)})` :
    "";

  let metricsHtml = "";
  if (event.metrics && Object.keys(event.metrics).length > 0) {
    const items = Object.entries(event.metrics)
      .filter(([k]) => !["user_prompt", "tips"].includes(k))
      .map(([k, v]) =>
        `<span class="metric-tag">${k}: <strong>${typeof v === "number" ? Number(v).toLocaleString("en-US", { maximumFractionDigits: 2 }) : escapeHtml(String(v))}</strong></span>`
        )
      .join("");
    if (items) metricsHtml = `<div class="event-metrics">📊 ${items}</div>`;
  }

  // Special act-chip for case lifecycle events
  let actChipClass, actChipLabel;
  if (topic === 'case_open') {
    actChipClass = 'act-chip act-case-open';
    actChipLabel = '🚨 CASE OPEN';
  } else if (topic === 'case_reopen') {
    actChipClass = 'act-chip act-case-reopen';
    actChipLabel = '⚠️ CASE REOPENED';
  } else if (topic === 'close_case') {
    actChipClass = 'act-chip act-case-closed';
    actChipLabel = '🔒 CASE CLOSED';
  } else if (isVerdict) {
    actChipClass = 'act-chip act-verdict';
    actChipLabel = '⚖️ VERDICT';
  } else {
    actChipClass = `act-chip act-${(event.act || "inform").toLowerCase()}`;
    actChipLabel = `[${(event.act || "INFORM").toUpperCase()}]`;
  }

  div.innerHTML = `
        <div class="event-top">
          <div class="event-meta">
            <span class="${actChipClass}">${actChipLabel}</span>
            <span class="event-sender ${senderClass}">${event.sender}</span>
            <span class="event-target">${targetStr} ${replyStr}</span>
          </div>
          <div class="event-seq">#${event.seq} · tick ${event.tick}</div>
        </div>
        <div class="event-body markdown-body">${renderMarkdown(event.message || "")}</div>
        ${metricsHtml}
      `;
  return div;
}

// ---------------------------------------------------------------------------
// Controls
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
// Chat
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
    if (!res.ok) console.error("Chat error:", await res.json());
  } catch (err) {
    console.error("Chat error:", err);
  }
}

function sendQuickPrompt(promptText) {
  const input = document.getElementById("chat-input-field");
  const targetSelect = document.getElementById("chat-target-select");

  if (promptText.startsWith("@oracle")) targetSelect.value = "oracle";
  else if (promptText.startsWith("@undertaker")) targetSelect.value = "undertaker";
  else if (promptText.startsWith("@vulture")) targetSelect.value = "vulture";
  else if (promptText.startsWith("@general")) targetSelect.value = "general";
  else targetSelect.value = "@all";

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
// Swarm Control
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
  if (!confirm("Reset blackboard and verdict history?")) return;
  try {
    await fetch(`${API_BASE}/api/blackboard/reset`, { method: "POST" });
    allEvents = [];
    renderAllEvents();
    loadInitialData();
  } catch (e) {
    console.error("Reset error:", e);
  }
}

// ---------------------------------------------------------------------------
// Markdown
// ---------------------------------------------------------------------------

function renderMarkdown(content) {
  if (!content) return "";
  content = normalizeMarkdownText(content);
  if (typeof marked !== "undefined" && typeof marked.parse === "function") {
    try {
      return marked.parse(String(content), { breaks: true, gfm: true });
    } catch (e) {}
  }

  let text = escapeHtml(String(content));

  text = text.replace(/```([a-zA-Z0-9_-]*)([\s\S]*?)```/g, (match, lang, code) => {
    return `<pre><code>${code.trim()}</code></pre>`;
  });

  text = text.replace(/`([^`]+)`/g, '<code>$1</code>');
  text = text.replace(/^#### (.*$)/gim, '<h4>$1</h4>');
  text = text.replace(/^### (.*$)/gim, '<h3>$1</h3>');
  text = text.replace(/^## (.*$)/gim, '<h2>$1</h2>');
  text = text.replace(/^# (.*$)/gim, '<h1>$1</h1>');
  text = text.replace(/\*\*([^*]+)\*\*/g, '<strong>$1</strong>');
  text = text.replace(/\*([^*]+)\*/g, '<em>$1</em>');
  text = text.replace(/^\s*[-*]\s+(.*)$/gim, '<li>$1</li>');
  text = text.replace(/(<li>[\s\S]*?<\/li>(?:\s*<li>[\s\S]*?<\/li>)*)/gim, '<ul>$1</ul>');
  text = text.replace(/^\s*(\d+)\.\s+(.*)$/gim, '<li><span>$1.</span> $2</li>');
  text = text.replace(/\n\n+/g, '<div class="md-gap"></div>');
  text = text.replace(/\n/g, '<br/>');

  return text;
}

function normalizeMarkdownText(content) {
  let normalized = String(content).replace(/\r\n?/g, "\n");

  normalized = normalized.replace(/\\n/g, "\n");
  normalized = normalized.replace(/##n(?=\s*(?:\*\*|\S))/g, "##\n\n");
  normalized = normalized.replace(/([\])}:.;])n(?=\s*(?:\*\*|\d+\.\s))/g, "$1\n\n");

  return normalized;
}

function escapeHtml(str) {
  if (!str) return "";
  return String(str)
    .replace(/&/g, "&amp;")
    .replace(/</g, "&lt;")
    .replace(/>/g, "&gt;")
    .replace(/"/g, "&quot;")
    .replace(/'/g, "&#039;");
}