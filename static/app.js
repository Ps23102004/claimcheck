// claimcheck frontend. Vanilla JS, no build step, no CDN.
(() => {
  "use strict";

  const VERDICT_META = {
    supported: { label: "Supported", glyph: "✓", color: "var(--verdict-supported)", dim: "var(--verdict-supported-dim)" },
    partial: { label: "Partial", glyph: "±", color: "var(--verdict-partial)", dim: "var(--verdict-partial-dim)" },
    unsupported: { label: "Unsupported — not in sources", glyph: "?", color: "var(--verdict-unsupported)", dim: "var(--verdict-unsupported-dim)" },
    contradicted: { label: "Contradicted", glyph: "✕", color: "var(--verdict-contradicted)", dim: "var(--verdict-contradicted-dim)" },
    not_a_claim: { label: "Not a claim", glyph: "—", color: "var(--verdict-notaclaim)", dim: "var(--verdict-notaclaim-dim)" },
    not_evaluated: { label: "Not evaluated (retrieval only)", glyph: "•", color: "var(--verdict-unevaluated)", dim: "var(--verdict-unevaluated-dim)" },
  };
  const COUNT_ORDER = ["supported", "partial", "unsupported", "contradicted", "not_a_claim", "not_evaluated"];

  const $ = (id) => document.getElementById(id);
  const el = (tag, attrs, ...children) => {
    const node = document.createElement(tag);
    for (const [k, v] of Object.entries(attrs || {})) {
      if (k === "text") node.textContent = v;
      else if (k.startsWith("on")) node.addEventListener(k.slice(2), v);
      else if (v !== false && v != null) node.setAttribute(k, v === true ? "" : v);
    }
    for (const c of children) if (c != null) node.append(c);
    return node;
  };

  const state = {
    sources: [], // {name, text}
    result: null,
    lastFocused: null,
  };

  // ---------- sources ----------

  function renderSources() {
    const list = $("sourcesList");
    list.innerHTML = "";
    state.sources.forEach((s, i) => {
      list.append(
        el("div", { class: "source-chip" },
          el("span", { class: "source-name", text: s.name }),
          el("span", { class: "source-meta", text: `${s.text.length.toLocaleString()} chars` }),
          el("button", { class: "remove-source", type: "button", "aria-label": `Remove ${s.name}`, onclick: () => { state.sources.splice(i, 1); renderSources(); } }, "✕")
        )
      );
    });
  }

  $("addPasteSource").addEventListener("click", () => {
    const name = prompt("Name this source (e.g. 'internal wiki page'):", `pasted-${state.sources.length + 1}`);
    if (name == null) return;
    const text = prompt("Paste the source text:");
    if (!text) return;
    state.sources.push({ name, text });
    renderSources();
  });

  $("fileInput").addEventListener("change", async (e) => {
    for (const file of e.target.files) {
      const text = await file.text();
      state.sources.push({ name: file.name, text });
    }
    renderSources();
    e.target.value = "";
  });

  // ---------- input panel collapse ----------

  function setCollapsed(collapsed) {
    $("inputPanel").dataset.collapsed = String(collapsed);
    $("inputPanelHead").setAttribute("aria-expanded", String(!collapsed));
  }
  $("inputPanelHead").addEventListener("click", () => setCollapsed($("inputPanel").dataset.collapsed !== "true"));
  $("inputPanelHead").addEventListener("keydown", (e) => {
    if (e.key === "Enter" || e.key === " ") { e.preventDefault(); $("inputPanelHead").click(); }
  });

  // ---------- banners ----------

  function showBanner(kind, message) {
    const host = $("bannerHost");
    host.innerHTML = "";
    host.append(el("div", { class: `banner banner-${kind}`, role: "alert", text: message }));
  }
  function clearBanner() { $("bannerHost").innerHTML = ""; }

  // ---------- demo ----------

  $("loadDemoBtn").addEventListener("click", async () => {
    try {
      const resp = await fetch("/api/demo");
      const data = await resp.json();
      $("answerInput").value = data.answer;
      state.sources = data.sources;
      renderSources();
      clearBanner();
    } catch (err) {
      showBanner("error", `Couldn't load the demo fixture: ${err.message}`);
    }
  });

  // ---------- run check ----------

  $("runBtn").addEventListener("click", runCheck);

  async function runCheck() {
    const answer = $("answerInput").value.trim();
    if (!answer) { showBanner("error", "Paste an answer to check first."); return; }
    clearBanner();

    $("documentEmpty").hidden = true;
    $("documentText").hidden = true;
    $("unlocatedNote").hidden = true;
    $("documentLoading").hidden = false;
    $("runBtn").disabled = true;
    $("runBtn").textContent = "Checking…";
    closeEvidence();

    const t0 = performance.now();
    try {
      const resp = await fetch("/api/check", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({ answer, sources: state.sources, no_llm: $("noLlmToggle").checked }),
      });
      const data = await resp.json();
      if (!resp.ok || data.error) {
        throw new Error(data.error || `HTTP ${resp.status}`);
      }
      state.result = data;
      renderCounts(data.counts);
      renderDocument(data);
      renderFooter(data, performance.now() - t0);
      setCollapsed(true);
    } catch (err) {
      $("documentEmpty").hidden = false;
      showBanner("error", `Couldn't finish the check: ${err.message}. Confirm \`ollama serve\` is running with nomic-embed-text and the judge model loaded.`);
    } finally {
      $("documentLoading").hidden = true;
      $("runBtn").disabled = false;
      $("runBtn").textContent = "Check claims";
    }
  }

  // ---------- counts / legend ----------

  function renderCounts(counts) {
    const host = $("counts");
    host.innerHTML = "";
    for (const key of COUNT_ORDER) {
      const n = counts[key] || 0;
      if (n === 0 && !(key in counts)) continue;
      const meta = VERDICT_META[key];
      host.append(
        el("span", { class: "count-pill" },
          el("span", { class: "swatch", style: `background:${meta.color}`, "aria-hidden": "true", text: meta.glyph }),
          el("b", { text: String(n) }),
          document.createTextNode(" " + meta.label.split(" —")[0])
        )
      );
    }
  }

  // ---------- document rendering ----------

  function renderDocument(data) {
    const container = $("documentText");
    container.innerHTML = "";
    container.hidden = false;

    const answer = data.answer;
    const located = data.claims.filter((c) => c.span).sort((a, b) => a.span.start - b.span.start);
    const unlocated = data.claims.filter((c) => !c.span);

    let cursor = 0;
    for (const claim of located) {
      if (claim.span.start > cursor) {
        container.append(document.createTextNode(answer.slice(cursor, claim.span.start)));
      }
      container.append(buildClaimSpan(claim));
      cursor = Math.max(cursor, claim.span.end);
    }
    if (cursor < answer.length) container.append(document.createTextNode(answer.slice(cursor)));

    const note = $("unlocatedNote");
    if (unlocated.length) {
      note.hidden = false;
      note.innerHTML = "";
      note.append(
        el("strong", { text: `${unlocated.length} item(s) couldn't be placed back in the text verbatim — shown here so nothing is silently dropped:` }),
        el("ul", {}, ...unlocated.map((c) => el("li", {}, buildClaimSpan(c))))
      );
    } else {
      note.hidden = true;
    }
  }

  function buildClaimSpan(claim) {
    const verdictKey = claim.verdict || "not_evaluated";
    const meta = VERDICT_META[verdictKey];
    const span = el("span", {
      class: `claim claim--${verdictKey}`,
      tabindex: "0",
      role: "button",
      "data-claim-id": claim.id,
      "aria-label": `${meta.label}: ${claim.text}`,
      onclick: (e) => openEvidence(claim, e.currentTarget),
      onkeydown: (e) => { if (e.key === "Enter" || e.key === " ") { e.preventDefault(); openEvidence(claim, e.currentTarget); } },
    }, claim.text, el("span", { class: "claim-mark", style: `background:${meta.color}`, "aria-hidden": "true", text: meta.glyph }));
    return span;
  }

  function renderFooter(data, clientMs) {
    const t = data.timing || {};
    const parts = [`${data.claims.length} items`];
    if (t.split_ms) parts.push(`split ${t.split_ms}ms`);
    if (t.embed_ms) parts.push(`embed ${t.embed_ms}ms`);
    if (t.judge_ms) parts.push(`judge ${t.judge_ms}ms`);
    parts.push(`total ${Math.round(t.total_ms || clientMs)}ms`);
    $("footerMeta").textContent = parts.join(" · ");
  }

  // ---------- evidence panel ----------

  const panel = $("evidencePanel");
  const scrim = $("scrim");

  function openEvidence(claim, triggerEl) {
    state.lastFocused = triggerEl;
    const content = $("evidenceContent");
    content.innerHTML = "";

    const verdictKey = claim.verdict || "not_evaluated";
    const meta = VERDICT_META[verdictKey];

    content.append(
      el("span", { class: "evidence-badge", style: `background:${meta.dim};color:${meta.color}` },
        el("span", { "aria-hidden": "true" }, meta.glyph + " "), meta.label),
      el("p", { class: "evidence-claim", text: claim.text })
    );

    if (verdictKey === "unsupported") {
      content.append(el("div", { class: "honesty-note" },
        "This means the given sources don't address the claim either way — it is not marked false. ",
        "Retrieval can also simply miss the right passage; check the chunks below, or re-run against the full source."));
    }
    if (claim.not_a_claim_reason) {
      content.append(el("div", { class: "honesty-note", text: `Not judged: ${claim.not_a_claim_reason}.` }));
    }
    if (claim.downgraded) {
      content.append(el("div", { class: "honesty-note", text: "The model's verdict couldn't be backed by a verbatim quote in the retrieved text, so it was downgraded to unsupported rather than shown unverified." }));
    }
    if (claim.reasoning) {
      content.append(el("div", { class: "evidence-section-label", text: "Judge's reasoning" }), el("p", { class: "evidence-reasoning", text: claim.reasoning }));
    }

    content.append(el("div", { class: "evidence-section-label", text: `Retrieved chunks (${claim.retrieved.length}) — what was actually considered` }));
    if (!claim.retrieved.length) {
      content.append(el("p", { class: "no-retrieval", text: "No sources were retrieved for this claim." }));
    } else {
      for (const r of claim.retrieved) {
        const textNode = el("div", { class: "chunk-text" });
        const match = claim.evidence_span && r.source === claim.evidence_source ? findEvidenceMatch(r.text, claim.evidence_span) : null;
        if (match) {
          const [before, after] = splitOnce(r.text, match);
          textNode.append(document.createTextNode(before), el("mark", { text: match }), document.createTextNode(after));
        } else {
          textNode.textContent = r.text;
        }
        content.append(el("div", { class: "chunk" },
          el("div", { class: "chunk-head" },
            el("span", { text: r.source }),
            el("span", { text: `retrieval match ${(r.score * 100).toFixed(0)}%` })),
          textNode));
      }
    }

    if (verdictKey !== "not_a_claim") {
      const btn = el("button", { class: "recheck-btn", type: "button", text: "Re-check against the full source" });
      btn.addEventListener("click", () => recheck(claim, btn, content));
      content.append(btn);
    }

    panel.dataset.open = "true";
    panel.setAttribute("aria-hidden", "false");
    scrim.dataset.open = "true";
    $("evidenceClose").focus();
  }

  function splitOnce(haystack, needle) {
    const i = haystack.indexOf(needle);
    return [haystack.slice(0, i), haystack.slice(i + needle.length)];
  }

  // Judge quotes are verbatim-or-whitespace-equivalent (see judge.py's
  // _find_span_source) - an exact match wins, but fall back to a
  // whitespace-tolerant match so a quote that merely wraps/collapses
  // spaces differently than the chunk still highlights instead of silently
  // showing no highlight.
  function findEvidenceMatch(haystack, needle) {
    if (haystack.includes(needle)) return needle;
    const pattern = needle.trim().split(/\s+/).map((w) => w.replace(/[.*+?^${}()|[\]\\]/g, "\\$&")).join("\\s+");
    if (!pattern) return null;
    const m = haystack.match(new RegExp(pattern));
    return m ? m[0] : null;
  }

  async function recheck(claim, btn, content) {
    btn.disabled = true;
    btn.textContent = "Re-checking against full source…";
    try {
      const resp = await fetch("/api/reevaluate", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({ claim_text: claim.text, sources: state.sources }),
      });
      const data = await resp.json();
      if (!resp.ok || data.error) throw new Error(data.error || `HTTP ${resp.status}`);
      content.append(el("div", { class: "evidence-section-label", text: "Full-source re-check" }),
        el("div", { class: "honesty-note" },
          `${VERDICT_META[data.verdict]?.label || data.verdict}. ${data.reasoning || ""}`,
          data.evidence_span ? el("div", { style: "margin-top:6px" }, "“" + data.evidence_span + "”") : null));
    } catch (err) {
      content.append(el("div", { class: "banner banner-error", text: `Re-check failed: ${err.message}` }));
    } finally {
      btn.disabled = false;
      btn.textContent = "Re-check against the full source";
    }
  }

  function closeEvidence() {
    panel.dataset.open = "false";
    panel.setAttribute("aria-hidden", "true");
    scrim.dataset.open = "false";
    if (state.lastFocused) state.lastFocused.focus();
  }

  $("evidenceClose").addEventListener("click", closeEvidence);
  scrim.addEventListener("click", closeEvidence);
  document.addEventListener("keydown", (e) => {
    if (e.key === "Escape" && panel.dataset.open === "true") closeEvidence();
  });

  // simple focus trap while panel is open
  panel.addEventListener("keydown", (e) => {
    if (e.key !== "Tab") return;
    const focusables = panel.querySelectorAll("button, [tabindex]:not([tabindex='-1'])");
    if (!focusables.length) return;
    const first = focusables[0], last = focusables[focusables.length - 1];
    if (e.shiftKey && document.activeElement === first) { e.preventDefault(); last.focus(); }
    else if (!e.shiftKey && document.activeElement === last) { e.preventDefault(); first.focus(); }
  });
})();
