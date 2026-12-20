"use strict";

const els = {
  messages: document.getElementById("messages"),
  form: document.getElementById("composer"),
  input: document.getElementById("input"),
  status: document.getElementById("status"),
  debug: document.getElementById("debug"),
  debugBody: document.getElementById("debug-body"),
  mode: document.getElementById("mode"),
};
let sessionId = null;
let busy = false;

// ---- safe markdown: escape everything first, then add a small whitelist of formatting ----

function escapeHtml(text) {
  return text.replace(/[&<>"']/g, (c) => ({ "&": "&amp;", "<": "&lt;", ">": "&gt;", '"': "&quot;", "'": "&#39;" }[c]));
}

function inline(text) {
  return text
    .replace(/\*\*(.+?)\*\*/g, "<strong>$1</strong>")
    .replace(/(^|[^*])\*([^*]+)\*/g, "$1<em>$2</em>")
    .replace(/_([^_]+)_/g, "<em>$1</em>")
    .replace(/`([^`]+)`/g, "<code>$1</code>")
    .replace(/\[([^\]]+)\]\((https?:\/\/[^)\s]+)\)/g, '<a href="$2" target="_blank" rel="noopener noreferrer">$1</a>');
}

function renderMarkdown(markdown) {
  const lines = escapeHtml(markdown).split("\n");
  const out = [];
  let list = false;
  let table = [];

  const flushTable = () => {
    if (!table.length) return;
    const rows = table.filter((r) => !/^\|\s*:?-{2,}/.test(r));
    const cells = (r) => r.replace(/^\||\|$/g, "").split("|").map((c) => inline(c.trim()));
    out.push("<table><thead><tr>" + cells(rows[0]).map((c) => `<th>${c}</th>`).join("") + "</tr></thead><tbody>"
      + rows.slice(1).map((r) => "<tr>" + cells(r).map((c) => `<td>${c}</td>`).join("") + "</tr>").join("")
      + "</tbody></table>");
    table = [];
  };

  for (const raw of lines) {
    const line = raw.trim();
    if (line.startsWith("|")) { table.push(line); continue; }
    flushTable();
    const bullet = line.match(/^([-*]|\d+\.)\s+(.*)$/);
    if (bullet) {
      if (!list) { out.push("<ul>"); list = true; }
      out.push(`<li>${inline(bullet[2])}</li>`);
      continue;
    }
    if (list) { out.push("</ul>"); list = false; }
    if (!line) continue;
    const heading = line.match(/^#{1,4}\s+(.*)$/);
    out.push(heading ? `<p><strong>${inline(heading[1])}</strong></p>` : `<p>${inline(line)}</p>`);
  }
  flushTable();
  if (list) out.push("</ul>");
  return out.join("");
}

// ---- rendering --------------------------------------------------------------------------

function addMessage(role, html, extras = []) {
  const wrap = document.createElement("div");
  wrap.className = `msg ${role}`;
  const bubble = document.createElement("div");
  bubble.className = "bubble";
  bubble.innerHTML = html;
  wrap.appendChild(bubble);
  extras.forEach((node) => node && wrap.appendChild(node));
  els.messages.appendChild(wrap);
  els.messages.scrollTop = els.messages.scrollHeight;
}

const BADGES = { "Active": "active", "Discontinued": "disc", "Coming Soon": "soon", "Temporarily Out of Stock": "oos" };

function productCards(products) {
  if (!products || !products.length) return null;
  const grid = document.createElement("div");
  grid.className = "cards";
  for (const p of products) {
    const card = document.createElement("div");
    card.className = "card";
    const rating = p.rating ? `★ ${p.rating} (${p.reviews})` : "";
    card.innerHTML = `
      <div class="model">${escapeHtml(p.model_number)}<span class="badge ${BADGES[p.status] || ""}">${escapeHtml(p.status)}</span></div>
      <div class="name">${escapeHtml(p.name)}</div>
      <div class="price">MSRP $${Number(p.msrp_usd).toFixed(2)}<span class="tag">${escapeHtml(rating)}</span></div>
      <div class="tag">Catalog info as of ${escapeHtml(p.catalog_info_as_of || "")}</div>
      <a href="${encodeURI(p.url)}" target="_blank" rel="noopener noreferrer">Product page →</a>`;
    grid.appendChild(card);
  }
  return grid;
}

function chips(options) {
  if (!options || !options.length) return null;
  const row = document.createElement("div");
  row.className = "chips";
  for (const option of options) {
    const button = document.createElement("button");
    button.type = "button";
    button.className = "chip";
    button.textContent = option;
    row.appendChild(button);
  }
  return row;
}

function showDebug(reply) {
  const d = reply.debug || {};
  const summary = {
    mode: reply.mode, type: reply.type, latency_ms: d.latency_ms, llm_calls: d.llm_calls,
    models: d.models_used, usage: d.usage, cost_usd: d.cost_usd, input_flags: d.input_flags,
    pii_redacted: d.pii_redacted, validator_violations: d.validator_violations, repaired: d.repaired,
    fallback: d.fallback, tools: (d.tools || []).map((t) => ({ name: t.name, args: t.arguments, ms: t.duration_ms, error: t.error })),
  };
  els.debugBody.textContent = JSON.stringify(summary, null, 2);
}

// ---- networking (Server-Sent Events over fetch) ------------------------------------------

async function send(text) {
  if (busy || !text.trim()) return;
  busy = true;
  els.form.querySelector("button").disabled = true;
  addMessage("user", escapeHtml(text));
  setStatus("Thinking…");

  try {
    const response = await fetch("/api/chat/stream", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ message: text, session_id: sessionId }),
    });
    if (!response.ok) throw new Error(`HTTP ${response.status}`);
    await readEvents(response.body.getReader());
  } catch (err) {
    addMessage("assistant", "<p>Sorry, I couldn't reach the assistant. Please try again.</p>");
  } finally {
    busy = false;
    setStatus(null);
    els.form.querySelector("button").disabled = false;
    els.input.focus();
  }
}

async function readEvents(reader) {
  const decoder = new TextDecoder();
  let buffer = "";
  for (;;) {
    const { value, done } = await reader.read();
    if (done) break;
    buffer += decoder.decode(value, { stream: true });
    let index;
    while ((index = buffer.indexOf("\n\n")) >= 0) {
      handleEvent(buffer.slice(0, index));
      buffer = buffer.slice(index + 2);
    }
  }
}

function handleEvent(block) {
  const kind = (block.match(/^event: (.*)$/m) || [])[1];
  const data = JSON.parse((block.match(/^data: (.*)$/m) || [])[1] || "{}");
  if (kind === "progress" && data.type === "status") setStatus(data.text);
  if (kind === "error") addMessage("assistant", `<p>${escapeHtml(data.message)}</p>`);
  if (kind === "reply") {
    sessionId = data.session_id;
    if (data.session_expired) addMessage("assistant", "<p>Your earlier chat timed out, so I'm starting fresh.</p>");
    addMessage("assistant", renderMarkdown(data.message), [productCards(data.products), chips(data.suggested_replies)]);
    if (data.debug) showDebug(data);
  }
}

function setStatus(text) {
  els.status.hidden = !text;
  els.status.textContent = text || "";
}

// ---- wiring ------------------------------------------------------------------------------

els.form.addEventListener("submit", (event) => {
  event.preventDefault();
  const text = els.input.value;
  els.input.value = "";
  send(text);
});

els.messages.addEventListener("click", (event) => {
  if (event.target.classList.contains("chip")) send(event.target.textContent);
});

document.getElementById("new-chat").addEventListener("click", async () => {
  if (sessionId) await fetch("/api/reset", { method: "POST", headers: { "Content-Type": "application/json" }, body: JSON.stringify({ session_id: sessionId }) });
  sessionId = null;
  [...els.messages.children].slice(1).forEach((node) => node.remove());
});

document.getElementById("debug-toggle").addEventListener("click", () => { els.debug.hidden = !els.debug.hidden; });

fetch("/api/health").then((r) => r.json()).then((h) => {
  document.getElementById("debug-toggle").hidden = !("spent_total_usd" in h);
  els.mode.textContent = h.mode === "agent" ? `model: ${h.model}` : "degraded mode (no LLM key)";
}).catch(() => {});
