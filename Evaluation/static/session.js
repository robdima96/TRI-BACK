(() => {
  "use strict";

  const ns = "http://www.w3.org/2000/svg";
  const style = getComputedStyle(document.documentElement);
  const ink = style.getPropertyValue("--ink").trim() || "#1c1b19";
  const muted = style.getPropertyValue("--muted").trim() || "#5c574f";
  const line = style.getPropertyValue("--line").trim() || "#d7d0c4";
  const bot = style.getPropertyValue("--bot").trim() || "#1f3a5f";
  const accent = style.getPropertyValue("--accent").trim() || "#0b6e4f";
  const warn = style.getPropertyValue("--warn").trim() || "#9a4d0a";

  function svgEl(name, attrs) {
    const node = document.createElementNS(ns, name);
    Object.keys(attrs || {}).forEach((key) => node.setAttribute(key, String(attrs[key])));
    return node;
  }

  function ensureTooltip() {
    let tip = document.getElementById("chart-tooltip");
    if (!tip) {
      tip = document.createElement("div");
      tip.id = "chart-tooltip";
      tip.className = "chart-tooltip";
      tip.setAttribute("role", "tooltip");
      document.body.appendChild(tip);
    }
    return tip;
  }

  function bindTooltip(el, html) {
    const tip = ensureTooltip();
    el.style.cursor = "pointer";
    el.addEventListener("mouseenter", (ev) => {
      tip.innerHTML = html;
      tip.classList.add("visible");
      const pad = 12;
      let left = ev.clientX + 12;
      let top = ev.clientY - 10;
      const rect = tip.getBoundingClientRect();
      if (left + rect.width > window.innerWidth - pad) left = ev.clientX - rect.width - 12;
      if (top + rect.height > window.innerHeight - pad) top = window.innerHeight - rect.height - pad;
      tip.style.left = `${Math.max(pad, left)}px`;
      tip.style.top = `${Math.max(pad, top)}px`;
    });
    el.addEventListener("mouseleave", () => tip.classList.remove("visible"));
  }

  function fmtTokens(n) {
    if (n >= 1000000) return `${(n / 1000000).toFixed(1)}M`;
    if (n >= 1000) return `${(n / 1000).toFixed(n >= 10000 ? 0 : 1)}k`;
    return String(Math.round(n));
  }

  function mountSvg(host, width, height, label) {
    host.textContent = "";
    const svg = svgEl("svg", {
      viewBox: `0 0 ${width} ${height}`,
      width,
      height,
      role: "img",
      "aria-label": label,
    });
    host.appendChild(svg);
    return svg;
  }

  function renderBarChart(host, labels, values, opts) {
    if (!host) return;
    if (!labels.length || !values.some((v) => Number(v) > 0)) {
      host.innerHTML = `<p class="chart-empty">${opts.emptyMessage || "No timing data recorded."}</p>`;
      return;
    }
    const peak = Math.max(...values.map((v) => Number(v) || 0), 1);
    const padL = 42;
    const padR = 14;
    const padT = 18;
    const padB = 28;
    const plotW = Math.max(240, labels.length * 42);
    const plotH = 140;
    const width = padL + plotW + padR;
    const height = padT + plotH + padB;
    const svg = mountSvg(host, width, height, opts.title || "Bar chart");

    for (let i = 0; i <= 4; i += 1) {
      const val = (peak * i) / 4;
      const y = padT + plotH - (i / 4) * plotH;
      svg.appendChild(svgEl("line", {
        x1: padL, x2: padL + plotW, y1: y, y2: y,
        stroke: line, "stroke-dasharray": i === 0 ? "none" : "3,3",
      }));
      const tick = svgEl("text", { x: padL - 6, y: y + 3.5, "text-anchor": "end", fill: muted, "font-size": 10 });
      tick.textContent = opts.formatTick ? opts.formatTick(val) : val.toFixed(1);
      svg.appendChild(tick);
    }

    svg.appendChild(svgEl("line", { x1: padL, x2: padL, y1: padT, y2: padT + plotH, stroke: muted }));
    svg.appendChild(svgEl("line", { x1: padL, x2: padL + plotW, y1: padT + plotH, y2: padT + plotH, stroke: muted }));

    const slot = plotW / labels.length;
    const barW = Math.min(34, Math.max(12, slot * 0.62));
    labels.forEach((lbl, idx) => {
      const val = Number(values[idx] || 0);
      const h = (val / peak) * plotH;
      const x = padL + idx * slot + (slot - barW) / 2;
      const y = padT + plotH - h;
      const rect = svgEl("rect", {
        x, y, width: barW, height: Math.max(val > 0 ? 2 : 0, h),
        rx: 4, fill: opts.color || accent, "fill-opacity": "0.88",
      });
      svg.appendChild(rect);

      if (val > 0) {
        const valLbl = svgEl("text", {
          x: x + barW / 2, y: Math.max(padT + 9, y - 4),
          "text-anchor": "middle", fill: ink, "font-size": 9.5, "font-weight": 600,
        });
        valLbl.textContent = opts.formatValue ? opts.formatValue(val) : String(val);
        svg.appendChild(valLbl);
      }

      const xLbl = svgEl("text", {
        x: x + barW / 2, y: padT + plotH + 16,
        "text-anchor": "middle", fill: muted, "font-size": 10,
      });
      xLbl.textContent = lbl;
      svg.appendChild(xLbl);

      bindTooltip(rect, `<strong>${lbl}</strong><br/>${opts.formatTooltip ? opts.formatTooltip(val) : val}`);
    });
  }

  function renderStackedTokens(host, labels, promptVals, outputVals) {
    if (!host) return;
    const totals = labels.map((_, i) => (Number(promptVals[i] || 0) + Number(outputVals[i] || 0)));
    if (!labels.length || !totals.some((v) => v > 0)) {
      host.innerHTML = '<p class="chart-empty">No per-turn token usage logged.</p>';
      return;
    }
    const peak = Math.max(...totals, 1);
    const padL = 44;
    const padR = 14;
    const padT = 26;
    const padB = 28;
    const plotW = Math.max(240, labels.length * 42);
    const plotH = 140;
    const width = padL + plotW + padR;
    const height = padT + plotH + padB;
    const svg = mountSvg(host, width, height, "Per-turn analyzer token usage");

    // Legend
    svg.appendChild(svgEl("rect", { x: padL, y: 6, width: 10, height: 10, rx: 2, fill: bot }));
    const lp = svgEl("text", { x: padL + 14, y: 15, fill: muted, "font-size": 10.5 });
    lp.textContent = "Prompt";
    svg.appendChild(lp);
    svg.appendChild(svgEl("rect", { x: padL + 66, y: 6, width: 10, height: 10, rx: 2, fill: accent }));
    const lo = svgEl("text", { x: padL + 80, y: 15, fill: muted, "font-size": 10.5 });
    lo.textContent = "Output";
    svg.appendChild(lo);

    for (let i = 0; i <= 4; i += 1) {
      const val = (peak * i) / 4;
      const y = padT + plotH - (i / 4) * plotH;
      svg.appendChild(svgEl("line", {
        x1: padL, x2: padL + plotW, y1: y, y2: y,
        stroke: line, "stroke-dasharray": i === 0 ? "none" : "3,3",
      }));
      const tick = svgEl("text", { x: padL - 6, y: y + 3.5, "text-anchor": "end", fill: muted, "font-size": 10 });
      tick.textContent = fmtTokens(val);
      svg.appendChild(tick);
    }

    svg.appendChild(svgEl("line", { x1: padL, x2: padL, y1: padT, y2: padT + plotH, stroke: muted }));
    svg.appendChild(svgEl("line", { x1: padL, x2: padL + plotW, y1: padT + plotH, y2: padT + plotH, stroke: muted }));

    const slot = plotW / labels.length;
    const barW = Math.min(34, Math.max(12, slot * 0.62));
    labels.forEach((lbl, idx) => {
      const p = Number(promptVals[idx] || 0);
      const o = Number(outputVals[idx] || 0);
      const tot = p + o;
      const x = padL + idx * slot + (slot - barW) / 2;
      const ph = (p / peak) * plotH;
      const oh = (o / peak) * plotH;

      const py = padT + plotH - ph;
      const oy = py - oh;

      if (p > 0) {
        svg.appendChild(svgEl("rect", { x, y: py, width: barW, height: ph, fill: bot }));
      }
      if (o > 0) {
        svg.appendChild(svgEl("rect", { x, y: oy, width: barW, height: oh, rx: 3, fill: accent }));
      }
      if (tot > 0) {
        const tl = svgEl("text", {
          x: x + barW / 2, y: Math.max(padT + 9, oy - 4),
          "text-anchor": "middle", fill: ink, "font-size": 9.5, "font-weight": 600,
        });
        tl.textContent = fmtTokens(tot);
        svg.appendChild(tl);
      }

      const xLbl = svgEl("text", {
        x: x + barW / 2, y: padT + plotH + 16,
        "text-anchor": "middle", fill: muted, "font-size": 10,
      });
      xLbl.textContent = lbl;
      svg.appendChild(xLbl);

      const hit = svgEl("rect", { x, y: padT, width: barW, height: plotH, fill: "transparent" });
      bindTooltip(hit, `<strong>${lbl}</strong><br/>Prompt: ${p.toLocaleString()}<br/>Output: ${o.toLocaleString()}<br/>Total: ${tot.toLocaleString()}`);
      svg.appendChild(hit);
    });
  }

  function renderFactorActivity(host, labels, affirmed, denied, words, hasFactors) {
    if (!host) return;
    if (!labels.length) {
      host.innerHTML = '<p class="chart-empty">No turn activity logged.</p>';
      return;
    }
    if (!hasFactors) {
      renderBarChart(host, labels, words, {
        title: "User words per turn",
        color: bot,
        formatTick: (v) => String(Math.round(v)),
        formatValue: (v) => String(Math.round(v)),
        formatTooltip: (v) => `${Math.round(v)} words`,
        emptyMessage: "No user messages logged.",
      });
      return;
    }
    const peak = Math.max(...affirmed, ...denied, 1);
    const padL = 36;
    const padR = 16;
    const padT = 26;
    const padB = 28;
    const plotW = Math.max(240, labels.length * 46);
    const plotH = 140;
    const width = padL + plotW + padR;
    const height = padT + plotH + padB;
    const svg = mountSvg(host, width, height, "Cumulative KG factors across turns");

    svg.appendChild(svgEl("circle", { cx: padL + 5, cy: 11, r: 4, fill: accent }));
    const la = svgEl("text", { x: padL + 14, y: 15, fill: muted, "font-size": 10.5 });
    la.textContent = "Affirmed";
    svg.appendChild(la);
    svg.appendChild(svgEl("circle", { cx: padL + 78, cy: 11, r: 4, fill: warn }));
    const ld = svgEl("text", { x: padL + 87, y: 15, fill: muted, "font-size": 10.5 });
    ld.textContent = "Denied";
    svg.appendChild(ld);

    const steps = Math.min(4, peak);
    for (let i = 0; i <= steps; i += 1) {
      const val = Math.round((peak * i) / steps);
      const y = padT + plotH - (val / peak) * plotH;
      svg.appendChild(svgEl("line", {
        x1: padL, x2: padL + plotW, y1: y, y2: y,
        stroke: line, "stroke-dasharray": i === 0 ? "none" : "3,3",
      }));
      const tick = svgEl("text", { x: padL - 6, y: y + 3.5, "text-anchor": "end", fill: muted, "font-size": 10 });
      tick.textContent = String(val);
      svg.appendChild(tick);
    }

    svg.appendChild(svgEl("line", { x1: padL, x2: padL, y1: padT, y2: padT + plotH, stroke: muted }));
    svg.appendChild(svgEl("line", { x1: padL, x2: padL + plotW, y1: padT + plotH, y2: padT + plotH, stroke: muted }));

    const slot = plotW / labels.length;
    const xAt = (i) => padL + i * slot + slot / 2;
    const yAt = (v) => padT + plotH - (v / peak) * plotH;

    const polyPoints = (arr) => arr.map((v, i) => `${xAt(i)},${yAt(v)}`).join(" ");
    svg.appendChild(svgEl("polyline", { points: polyPoints(affirmed), fill: "none", stroke: accent, "stroke-width": 2.4 }));
    svg.appendChild(svgEl("polyline", { points: polyPoints(denied), fill: "none", stroke: warn, "stroke-width": 2.4, "stroke-dasharray": "5,3" }));

    labels.forEach((lbl, i) => {
      const cx = xAt(i);
      const ya = yAt(affirmed[i]);
      const yd = yAt(denied[i]);
      const da = svgEl("circle", { cx, cy: ya, r: 4, fill: accent, stroke: "#fff", "stroke-width": 1.5 });
      const dd = svgEl("circle", { cx, cy: yd, r: 4, fill: warn, stroke: "#fff", "stroke-width": 1.5 });
      svg.appendChild(da);
      svg.appendChild(dd);

      const xLbl = svgEl("text", { x: cx, y: padT + plotH + 16, "text-anchor": "middle", fill: muted, "font-size": 10 });
      xLbl.textContent = lbl;
      svg.appendChild(xLbl);

      const hit = svgEl("rect", { x: padL + i * slot, y: padT, width: slot, height: plotH, fill: "transparent" });
      bindTooltip(
        hit,
        `<strong>${lbl}</strong><br/>Affirmed factors: ${affirmed[i]}<br/>Denied factors: ${denied[i]}<br/>User words: ${words[i] || 0}`
      );
      svg.appendChild(hit);
    });
  }

  const chartEl = document.getElementById("chart-data");
  if (chartEl) {
    let payload = {};
    try {
      payload = JSON.parse(chartEl.textContent || "{}");
    } catch (_) {
      payload = {};
    }
    const labels = payload.labels || [];
    const latHost = document.getElementById("chart-latency");
    const tokHost = document.getElementById("chart-tokens");
    const actHost = document.getElementById("chart-activity");

    renderBarChart(latHost, labels, payload.latency_sec || [], {
      title: "Per-turn latency (s)",
      color: accent,
      formatTick: (v) => `${v.toFixed(v >= 10 ? 0 : 1)}s`,
      formatValue: (v) => `${v.toFixed(1)}s`,
      formatTooltip: (v) => `${v.toFixed(2)} seconds`,
      emptyMessage: "No per-turn timing available in this log.",
    });
    if (payload.has_turn_tokens) {
      renderStackedTokens(tokHost, labels, payload.prompt_tokens || [], payload.output_tokens || []);
    } else if (payload.has_turn_calls) {
      renderBarChart(tokHost, labels, payload.llm_calls || [], {
        title: "Per-turn LLM calls",
        color: bot,
        formatTick: (v) => String(Math.round(v)),
        formatValue: (v) => String(Math.round(v)),
        formatTooltip: (v) => `${Math.round(v)} LLM call${Math.round(v) === 1 ? "" : "s"}`,
        emptyMessage: "No per-turn LLM calls logged.",
      });
    } else {
      renderStackedTokens(tokHost, labels, payload.prompt_tokens || [], payload.output_tokens || []);
    }
    renderFactorActivity(
      actHost,
      labels,
      payload.affirmed_factors || [],
      payload.denied_factors || [],
      payload.user_words || [],
      Boolean(payload.has_factor_series)
    );
  }

  // Lazy-load raw JSON sections on session.html when expanded
  const rawPanelGroup = document.getElementById("raw-payloads");
  if (rawPanelGroup) {
    const apiUrl = rawPanelGroup.getAttribute("data-api-url");
    let cachedPromise = null;
    function fetchSessionJson() {
      if (!cachedPromise && apiUrl) {
        cachedPromise = fetch(apiUrl, { cache: "no-store" }).then((r) => {
          if (!r.ok) throw new Error(`HTTP ${r.status}`);
          return r.json();
        });
      }
      return cachedPromise;
    }

    rawPanelGroup.querySelectorAll("details[data-json-key]").forEach((detailsEl) => {
      detailsEl.addEventListener("toggle", () => {
        if (!detailsEl.open) return;
        const pre = detailsEl.querySelector("pre.raw");
        if (!pre || pre.getAttribute("data-loaded") === "1") return;
        const key = detailsEl.getAttribute("data-json-key");
        pre.textContent = "Loading…";
        fetchSessionJson()
          .then((full) => {
            let value;
            if (key === "__all__") {
              value = {};
              Object.keys(full).forEach((k) => {
                if (!k.startsWith("_")) value[k] = full[k];
              });
            } else {
              value = full[key];
              if (key === "agent_trace" && !value) {
                if (full.orchestrator && full.orchestrator.agent_trace) {
                  value = full.orchestrator.agent_trace;
                } else if (Array.isArray(full.orchestrator_history)) {
                  for (let i = full.orchestrator_history.length - 1; i >= 0; i -= 1) {
                    if (full.orchestrator_history[i] && full.orchestrator_history[i].agent_trace) {
                      value = full.orchestrator_history[i].agent_trace;
                      break;
                    }
                  }
                }
              }
            }
            pre.textContent = JSON.stringify(value ?? null, null, 2);
            pre.setAttribute("data-loaded", "1");
          })
          .catch((err) => {
            pre.textContent = `Failed to load payload: ${err.message}`;
          });
      });
    });
  }

  // Turn audit toggle popup (scrollable, click-to-open with explicit Close button)
  const popup = document.getElementById("turn-popup");
  if (!popup) return;

  function esc(text) {
    return String(text ?? "")
      .replaceAll("&", "&amp;")
      .replaceAll("<", "&lt;")
      .replaceAll(">", "&gt;")
      .replaceAll('"', "&quot;");
  }

  function cleanLabel(text) {
    if (!text) return "—";
    return String(text).replaceAll("_", " ");
  }

  function yesNo(val) {
    return val ? "Yes" : "No";
  }

  function itemList(items) {
    if (!items || !items.length) {
      return '<p class="empty">None logged for this turn.</p>';
    }
    return (
      "<ul>" +
      items
        .map((it) => {
          const text = esc(it.text || "");
          const meta = esc([it.label || it.kind, it.source].filter(Boolean).join(" · "));
          return `<li><strong>${text}</strong><br/><span style="color:#5c574f;font-size:0.8rem">${meta}</span></li>`;
        })
        .join("") +
      "</ul>"
    );
  }

  const MODE_LABELS = {
    amie_kg: "AMIE-KG",
    llm: "AMIE-KG",
    amie_llm: "AMIE LLM",
    free_llm: "Free LLM",
    bayesian: "Bayesian",
  };

  function normMode(raw) {
    const v = String(raw || "").trim().toLowerCase();
    if (!v) return "";
    if (v === "llm") return "amie_kg";
    return v;
  }

  function formatMode(raw) {
    const k = normMode(raw);
    return MODE_LABELS[k] || (raw ? String(raw) : "—");
  }

  function isNonKgMode(raw) {
    const k = normMode(raw);
    return k === "amie_llm" || k === "free_llm";
  }

  function turnMode(turn) {
    if (!turn) return "";
    return normMode(
      (turn.reasoning && turn.reasoning.mode) ||
      (turn.orchestrator && turn.orchestrator.disposition_mode) ||
      ""
    );
  }

  function stringBulletList(items) {
    if (!Array.isArray(items) || !items.length) return "";
    return "<ul>" + items.map((item) => `<li>${esc(item)}</li>`).join("") + "</ul>";
  }

  function wordingCheckHtml(wc) {
    if (!wc || typeof wc !== "object") return "";
    const status = wc.status || (wc.passed === true ? "ok" : wc.passed === false ? "failed" : "");
    const repairs = Number(wc.repair_attempts || 0);
    const initFail = Array.isArray(wc.initial_failures) ? wc.initial_failures : [];
    const finalFail = Array.isArray(wc.final_failures) ? wc.final_failures : [];
    const cls = wc.passed === false || finalFail.length ? "coverage-box incomplete" : "coverage-box step-box";
    return `
      <div class="${cls}">
        <div><strong>Wording check:</strong> ${esc(status || "—")} · Passed: ${yesNo(wc.passed !== false)}${repairs ? ` · Repairs: ${esc(repairs)}` : ""}</div>
        ${initFail.length ? `<div><strong>Initial failures:</strong> ${esc(initFail.join("; "))}</div>` : ""}
        ${finalFail.length ? `<div><strong>Final failures:</strong> ${esc(finalFail.join("; "))}</div>` : ""}
      </div>
    `;
  }

  function pendingDispositionHtml(pd, mode) {
    if (!pd || typeof pd !== "object") return "";
    const floorLabel = isNonKgMode(mode) ? "Condition floor" : "KG floor";
    const chips = [];
    if (pd.triage_escalated_by_agent) {
      chips.push(`<span class="chip warn">Escalated above ${floorLabel}</span>`);
    }
    if (pd.agent_below_floor_clamped) {
      chips.push(`<span class="chip rail-flag">Clamped up to ${floorLabel}</span>`);
    }
    return `
      <div class="coverage-box step-box">
        <div><strong>Provisional disposition (closing prompt):</strong> ${chips.join(" ")}</div>
        ${pd.concluded_condition ? `<div><strong>Provisional condition:</strong> ${esc(pd.concluded_condition)}</div>` : ""}
        ${pd.graph_minimum_triage_level ? `<div><strong>${floorLabel}:</strong> ${esc(cleanLabel(pd.graph_minimum_triage_level))}</div>` : ""}
        ${pd.agent_triage_level ? `<div><strong>Reasoner choice:</strong> ${esc(cleanLabel(pd.agent_triage_level))}</div>` : ""}
        ${pd.triage_level ? `<div><strong>Provisional triage:</strong> ${esc(cleanLabel(pd.triage_level))}</div>` : ""}
        ${pd.rationale ? `<div><strong>Rationale:</strong> ${esc(pd.rationale)}</div>` : ""}
      </div>
    `;
  }

  function traceMetaHtml(r) {
    if (!r || typeof r !== "object") return "";
    const parts = [];
    if (r.steps_taken !== undefined && r.steps_taken !== null) {
      parts.push(`<div><strong>LLM calls (steps taken):</strong> ${esc(r.steps_taken)}</div>`);
    }
    if (Array.isArray(r.notes) && r.notes.length) {
      parts.push(`<div><strong>Trace notes:</strong> ${r.notes.map((n) => `<code>${esc(n)}</code>`).join(" ")}</div>`);
    }
    if (Array.isArray(r.out_of_ontology_events) && r.out_of_ontology_events.length) {
      const evRows = r.out_of_ontology_events
        .map((ev) => `${esc(ev.stage || "stage")}: ${esc(ev.name || "")}`)
        .join("; ");
      parts.push(`<div><strong>Out-of-ontology events:</strong> ${evRows}</div>`);
    }
    if (!parts.length) return "";
    return `<div class="coverage-box step-box">${parts.join("")}</div>`;
  }

  function amieLlmAnalysisHtml(turn) {
    const r = (turn && turn.reasoning) || {};
    const blocks = [];

    const hasStep1 = Boolean(
      r.clinical_summary ||
      (Array.isArray(r.differential_diagnosis) && r.differential_diagnosis.length) ||
      (Array.isArray(r.missing_information) && r.missing_information.length)
    );
    if (hasStep1) {
      blocks.push(`
        <div class="coverage-box">
          <div><strong>Step 1 — Clinical analysis</strong></div>
          ${r.clinical_summary ? `<div style="margin-top:4px">${esc(r.clinical_summary)}</div>` : ""}
          ${Array.isArray(r.differential_diagnosis) && r.differential_diagnosis.length ? `<div style="margin-top:6px"><strong>Differential diagnosis:</strong>${stringBulletList(r.differential_diagnosis)}</div>` : ""}
          ${Array.isArray(r.missing_information) && r.missing_information.length ? `<div style="margin-top:6px"><strong>Missing information:</strong>${stringBulletList(r.missing_information)}</div>` : ""}
        </div>
      `);
    }

    const decideText = String(
      r.decide_thought ||
      (turn && turn.decide_thought) ||
      (r.pending_disposition && r.pending_disposition.thought) ||
      ""
    ).trim();
    const hasStep2 = Boolean(decideText || r.action || r.concluded_condition || r.triage_level);
    if (hasStep2) {
      const metaBits = [
        r.action ? `Action: ${cleanLabel(r.action)}` : "",
        r.concluded_condition ? `Condition: ${r.concluded_condition}` : "",
        r.agent_triage_level ? `Reasoner choice: ${cleanLabel(r.agent_triage_level)}` : "",
        r.triage_level ? `Triage: ${cleanLabel(r.triage_level)}` : "",
      ].filter(Boolean);
      blocks.push(`
        <div class="coverage-box decision-thought">
          <div><strong>Step 2 — Clinical decision</strong></div>
          ${decideText ? `<div style="margin-top:4px">${esc(decideText)}</div>` : ""}
          ${metaBits.length ? `<div class="sub" style="margin-top:4px">${esc(metaBits.join(" · "))}</div>` : ""}
        </div>
      `);
    }

    const critiqueText = String(
      r.critique_thought ||
      (turn && turn.critique_thought) ||
      ""
    ).trim();
    if (critiqueText) {
      blocks.push(`
        <div class="coverage-box step-box step-critique">
          <div><strong>Step 3 — Self-critique</strong></div>
          <div style="margin-top:4px">${esc(critiqueText)}</div>
        </div>
      `);
    }

    if (!blocks.length && Array.isArray(r.reasoning_steps) && r.reasoning_steps.length) {
      r.reasoning_steps.forEach((step, idx) => {
        blocks.push(`
          <div class="coverage-box step-box">
            <div><strong>${esc(step.title || `Step ${idx + 1}`)}</strong></div>
            <div style="margin-top:4px">${esc(step.summary || "")}</div>
          </div>
        `);
      });
    }

    if (Array.isArray(r.error_steps) && r.error_steps.length) {
      r.error_steps.forEach((es) => {
        blocks.push(`
          <div class="coverage-box incomplete" style="margin-top:6px">
            <strong>Step ${esc(es.step ?? "?")} error:</strong> ${esc(es.thought || "Unknown error")}
          </div>
        `);
      });
    }

    if (r.pending_disposition) {
      blocks.push(pendingDispositionHtml(r.pending_disposition, "amie_llm"));
    }
    if (r.wording_check) {
      blocks.push(wordingCheckHtml(r.wording_check));
    }
    const metaBox = traceMetaHtml(r);
    if (metaBox) blocks.push(metaBox);

    return blocks.length
      ? blocks.join("")
      : '<p class="empty">No AMIE LLM reasoning logged for this turn.</p>';
  }

  function freeLlmAnalysisHtml(turn) {
    const r = (turn && turn.reasoning) || {};
    const blocks = [];
    const decideText = String(
      r.decide_thought ||
      (turn && turn.decide_thought) ||
      (r.pending_disposition && r.pending_disposition.thought) ||
      ""
    ).trim();

    if (decideText) {
      blocks.push(`
        <div class="coverage-box decision-thought">
          <div><strong>Clinical reasoning (CoT)</strong></div>
          <div style="margin-top:4px">${esc(decideText)}</div>
        </div>
      `);
    } else {
      blocks.push(
        '<div class="coverage-box mode-note"><strong>No CoT thought logged for this turn.</strong> (Legacy pre-CoT Free LLM session or error turn.)</div>'
      );
    }

    const summaryRows = [];
    if (r.action) summaryRows.push(`<div><strong>Decision action:</strong> ${esc(cleanLabel(r.action))}</div>`);
    if (r.concluded_condition) summaryRows.push(`<div><strong>Concluded condition:</strong> ${esc(r.concluded_condition)}</div>`);
    if (r.graph_minimum_triage_level) summaryRows.push(`<div><strong>Condition floor:</strong> ${esc(cleanLabel(r.graph_minimum_triage_level))}</div>`);
    if (r.agent_triage_level) summaryRows.push(`<div><strong>Reasoner choice:</strong> ${esc(cleanLabel(r.agent_triage_level))}</div>`);
    if (r.triage_level) summaryRows.push(`<div><strong>Triage level:</strong> ${esc(cleanLabel(r.triage_level))}</div>`);
    if (r.trace_status && r.trace_status !== "ok") {
      summaryRows.push(`<div><strong>Trace status:</strong> ${esc(r.trace_status)}</div>`);
    }
    if (summaryRows.length) {
      blocks.push(`<div class="coverage-box">${summaryRows.join("")}</div>`);
    }

    if (Array.isArray(r.steps) && r.steps.length) {
      const items = r.steps
        .map((st) => {
          const bits = [
            st.action ? `action=${st.action}` : "",
            st.concluded_condition ? `condition=${st.concluded_condition}` : "",
            st.triage_level ? `triage=${cleanLabel(st.triage_level)}` : "",
            st.status ? `status=${st.status}` : "",
          ].filter(Boolean);
          const stStatus = String(st.status || "").toLowerCase();
          const isErrorStep = stStatus === "error" || stStatus === "invalid";
          const stThought = String(st.thought || "").trim();
          let note = "";
          if (stThought && isErrorStep) {
            note = `<br/><span style="color:#9a4d0a;font-size:0.8rem">${esc(stThought)}</span>`;
          } else if (stThought && stThought !== decideText) {
            note = `<br/><span style="color:#5c574f;font-size:0.8rem">${esc(stThought)}</span>`;
          }
          return `<li><strong>Step ${esc(st.step ?? "?")}:</strong> ${esc(bits.join(" · ") || "—")}${note}</li>`;
        })
        .join("");
      blocks.push(`<div class="coverage-box step-box"><div><strong>Structured step trace</strong></div><ul>${items}</ul></div>`);
    }

    if (r.pending_disposition) {
      blocks.push(pendingDispositionHtml(r.pending_disposition, "free_llm"));
    }
    if (r.wording_check) {
      blocks.push(wordingCheckHtml(r.wording_check));
    }
    const metaBox = traceMetaHtml(r);
    if (metaBox) blocks.push(metaBox);

    return blocks.join("");
  }

  function decideThoughtHtml(turn) {
    const thought = String(
      (turn && turn.decide_thought) ||
      (turn && turn.orchestrator && turn.orchestrator.decide_thought) ||
      ""
    ).trim();
    if (!thought) return "";
    const isConclusion =
      Boolean(turn && turn.disposition) ||
      Boolean(turn && turn.orchestrator && turn.orchestrator.question_mode === false);
    const label = isConclusion ? "Conclusion thought:" : "Next-question thought:";
    return `<div class="coverage-box decision-thought"><strong>${label}</strong> ${esc(thought)}</div>`;
  }

  function critiqueThoughtHtml(turn) {
    const critique = String(
      (turn && turn.critique_thought) ||
      (turn && turn.reasoning && turn.reasoning.critique_thought) ||
      (turn && turn.orchestrator && turn.orchestrator.critique_thought) ||
      ""
    ).trim();
    if (!critique) return "";
    return `
      <div class="coverage-box step-box step-critique">
        <div><strong>Step 3 — Self-critique</strong></div>
        <div style="margin-top:4px">${esc(critique)}</div>
      </div>
    `;
  }

  function analyzerHtml(extraction, turn) {
    const mode = turnMode(turn);
    if (mode === "amie_llm") {
      return amieLlmAnalysisHtml(turn);
    }
    if (mode === "free_llm") {
      return freeLlmAnalysisHtml(turn);
    }
    const decisionHtml = decideThoughtHtml(turn);
    const critiqueHtml = critiqueThoughtHtml(turn);
    const thoughtBlocks = decisionHtml + critiqueHtml;
    if (!extraction || !Object.keys(extraction).length) {
      return thoughtBlocks || '<p class="empty">No turn analysis logged.</p>';
    }
    const isAmie =
      extraction.source === "amie_kg_analyzer" ||
      "accepted_factors" in extraction ||
      "rejected_factors" in extraction ||
      "chart_updates" in extraction;
    if (isAmie) {
      const accepted = extraction.accepted_factors || [];
      const rejected = extraction.rejected_factors || [];
      const chartUpdates = extraction.chart_updates || [];
      const usage = extraction.usage || {};
      const factorRows = (rows, showReason) =>
        rows.length
          ? "<ul>" +
            rows
              .map((row) => {
                const name = esc(row.factor || "(unknown)");
                const state = row.state || row.proposed_state || "";
                const metaParts = [
                  state,
                  row.source || "",
                  showReason ? row.reason || "" : "",
                  row.evidence_span ? `"${row.evidence_span}"` : "",
                ].filter(Boolean);
                return `<li><strong>${name}</strong><br/><span style="color:#5c574f;font-size:0.8rem">${esc(metaParts.join(" · "))}</span></li>`;
              })
              .join("") +
            "</ul>"
          : '<p class="empty">None.</p>';
      const chartHtml = chartUpdates.length
        ? "<ul>" +
          chartUpdates
            .map((row) => {
              const text = esc(row.text || "");
              const meta = esc([row.slot, row.verbatim ? `"${row.verbatim}"` : ""].filter(Boolean).join(" · "));
              return `<li><strong>${text}</strong><br/><span style="color:#5c574f;font-size:0.8rem">${meta}</span></li>`;
            })
            .join("") +
          "</ul>"
        : '<p class="empty">None.</p>';
      const usageHtml = usage.total_tokens
        ? `<div class="sub" style="margin-top:4px">Analyzer tokens: ${esc(usage.total_tokens)} (Prompt ${esc(usage.prompt_tokens ?? "—")} · Output ${esc(usage.output_tokens ?? "—")})</div>`
        : "";
      return `
        ${extraction.thought ? `<div class="coverage-box"><strong>Analyzer reasoning:</strong> ${esc(extraction.thought)}</div>` : ""}
        ${decisionHtml}
        ${critiqueHtml}
        ${usageHtml}
        <div style="margin-top:6px"><strong>Chart updates</strong> (${chartUpdates.length})</div>
        ${chartHtml}
        <div style="margin-top:6px"><strong>Accepted KG factors</strong> (${accepted.length})</div>
        ${factorRows(accepted, false)}
        ${rejected.length ? `<div style="margin-top:6px"><strong>Rejected KG factors</strong> (${rejected.length})</div>${factorRows(rejected, true)}` : ""}
      `;
    }

    return thoughtBlocks || '<p class="empty">No turn analysis logged.</p>';
  }

  function orchestratorHtml(orch, mode) {
    if (!orch) {
      return '<p class="empty">No orchestrator snapshot for this turn.</p>';
    }
    const resolvedMode = normMode(mode || orch.disposition_mode);
    const askedFactors = Array.isArray(orch.asked_factors) ? orch.asked_factors : [];
    const askedSlots = Array.isArray(orch.slots_being_asked) ? orch.slots_being_asked : [];
    const cls = orch.escalated ? "coverage-box incomplete" : "coverage-box";
    return `
      <div class="${cls}">
        ${resolvedMode ? `<div><strong>Disposition mode:</strong> ${esc(formatMode(resolvedMode))}</div>` : ""}
        ${orch.consultation_phase ? `<div><strong>Consultation phase:</strong> ${esc(cleanLabel(orch.consultation_phase))}</div>` : ""}
        <div><strong>Question mode:</strong> ${orch.question_mode ? "Active (asking follow-up)" : "Closed"}</div>
        ${orch.question_reason ? `<div><strong>Decision / stop reason:</strong> ${esc(orch.question_reason)}</div>` : ""}
        ${askedFactors.length ? `<div><strong>Asked KG factors:</strong> ${esc(askedFactors.join(", "))}</div>` : ""}
        ${orch.asked_bundle_condition ? `<div><strong>Bundled condition:</strong> ${esc(orch.asked_bundle_condition)}</div>` : ""}
        ${askedSlots.length ? `<div><strong>Asked intake slots:</strong> ${esc(askedSlots.join(", "))}</div>` : ""}
        <div><strong>Questions asked so far:</strong> ${esc(orch.questions_asked ?? "—")}</div>
        <div><strong>Safety escalation triggered:</strong> ${yesNo(orch.escalated)}</div>
        ${orch.safety_reason ? `<div><strong>Safety reason:</strong> ${esc(orch.safety_reason)}</div>` : ""}
      </div>
    `;
  }

  function interventionsHtml(interventions) {
    const list = Array.isArray(interventions) ? interventions : [];
    if (!list.length) {
      return '<p class="empty">None — clean LLM turn.</p>';
    }
    const hasRail = list.some((item) => Boolean(item && item.is_rail_or_clamp));
    const rows = list
      .map((item) => {
        const key = esc(item.key || "");
        const label = esc(item.label || item.key || "");
        const detail = item.detail
          ? `<span class="intervention-detail">— ${esc(item.detail)}</span>`
          : "";
        const chipCls = item.is_rail_or_clamp ? "chip rail-flag" : "chip";
        return `<li class="intervention-item"><span class="${chipCls}">${label}</span> <code>${key}</code> ${detail}</li>`;
      })
      .join("");
    return `<div class="${hasRail ? "intervention-box" : "coverage-box"}"><ul class="intervention-list">${rows}</ul></div>`;
  }

  function dispositionHtml(disposition, mode, turn) {
    if (!disposition) return "";
    const brief = disposition.disposition_brief || {};
    const nonKg = isNonKgMode(mode);
    const floorLabel = nonKg ? "Condition floor" : "KG floor";
    const chips = [];
    if (brief.triage_escalated_by_agent) {
      chips.push(`<span class="chip warn">Escalated above ${floorLabel}</span>`);
    }
    if (brief.agent_below_floor_clamped) {
      chips.push(`<span class="chip rail-flag">Clamped up to ${floorLabel}</span>`);
    }
    const chipLine = chips.length ? `<div style="margin-bottom:6px">${chips.join(" ")}</div>` : "";
    const reasoning = (turn && turn.reasoning) || {};
    const rationale = String(
      brief.agent_triage_reason ||
      (turn && turn.decide_thought) ||
      reasoning.decide_thought ||
      ""
    ).trim();
    const rationaleHtml = rationale
      ? esc(rationale)
      : normMode(mode) === "free_llm"
        ? '<span class="empty">No CoT rationale logged for this turn.</span>'
        : "—";
    return `
      <h5>Disposition decision</h5>
      <div class="coverage-box">
        ${chipLine}
        <div><strong>Primary condition:</strong> ${esc(brief.primary_condition || "—")}</div>
        <div><strong>${floorLabel}:</strong> ${esc(cleanLabel(brief.graph_minimum_triage_level))}</div>
        <div><strong>Reasoner choice:</strong> ${esc(cleanLabel(brief.agent_triage_level))}</div>
        <div><strong>Final disposition:</strong> ${esc(cleanLabel(brief.minimum_triage_level))}</div>
        <div><strong>Stop / convergence reason:</strong> ${esc(disposition.question_reason || "—")}</div>
        <div><strong>Reasoner rationale:</strong> ${rationaleHtml}</div>
      </div>
    `;
  }

  let activeTrigger = null;

  function renderPopup(turn) {
    const extraction = turn.extraction || {};
    const newItems = extraction.new_items || [];
    const mode = turnMode(turn);
    const nonKg = isNonKgMode(mode);
    const modeBadge = mode
      ? `<span class="tag mode-tag mode-${esc(mode)}">${esc(formatMode(mode))}</span>`
      : "";
    const checklistSection =
      !nonKg || newItems.length
        ? `<h5>Checklist items added</h5>${itemList(newItems)}`
        : "";
    const analysisHeading =
      mode === "amie_llm"
        ? "Clinical reasoning (AMIE LLM)"
        : mode === "free_llm"
          ? "Clinical reasoning &amp; trace (Free LLM)"
          : "Turn analysis";
    const orchHeading = nonKg ? "Orchestrator state" : "Orchestrator &amp; KG state";
    popup.innerHTML = `
      <div class="popup-header">
        <h4>Turn ${esc(turn.turn_index)} — Audit ${modeBadge}</h4>
        <button type="button" class="popup-close" id="turn-popup-close" aria-label="Close turn audit">× Close</button>
      </div>
      <div class="popup-body">
        <h5>Safety rails &amp; interventions</h5>
        ${interventionsHtml(turn.interventions)}
        ${dispositionHtml(turn.disposition, mode, turn)}
        ${checklistSection}
        <h5>${analysisHeading}</h5>
        ${analyzerHtml(extraction, turn)}
        <h5>${orchHeading}</h5>
        ${orchestratorHtml(turn.orchestrator, mode)}
      </div>
    `;
    const closeBtn = popup.querySelector("#turn-popup-close");
    if (closeBtn) {
      closeBtn.addEventListener("click", hidePopup);
    }
  }

  function placePopup(anchor) {
    const pad = 14;
    popup.classList.add("visible");
    popup.setAttribute("aria-hidden", "false");
    const anchorRect = anchor.getBoundingClientRect();
    const rect = popup.getBoundingClientRect();
    let left = anchorRect.right + 12;
    let top = anchorRect.top;
    if (left + rect.width > window.innerWidth - pad) {
      left = anchorRect.left - rect.width - 12;
    }
    if (left < pad) {
      left = Math.max(pad, Math.round((window.innerWidth - rect.width) / 2));
    }
    if (top + rect.height > window.innerHeight - pad) {
      top = window.innerHeight - rect.height - pad;
    }
    top = Math.max(pad, top);
    popup.style.left = `${left}px`;
    popup.style.top = `${top}px`;
  }

  function hidePopup() {
    popup.classList.remove("visible");
    popup.setAttribute("aria-hidden", "true");
    if (activeTrigger) {
      activeTrigger.setAttribute("aria-expanded", "false");
      activeTrigger.classList.remove("on");
      activeTrigger = null;
    }
  }

  document.querySelectorAll("[data-turn-toggle]").forEach((btn) => {
    let turn;
    try {
      turn = JSON.parse(btn.getAttribute("data-turn") || "{}");
    } catch (_) {
      turn = {};
    }
    btn.addEventListener("click", (ev) => {
      ev.stopPropagation();
      if (activeTrigger === btn && popup.classList.contains("visible")) {
        hidePopup();
        return;
      }
      if (activeTrigger && activeTrigger !== btn) {
        activeTrigger.setAttribute("aria-expanded", "false");
        activeTrigger.classList.remove("on");
      }
      activeTrigger = btn;
      btn.setAttribute("aria-expanded", "true");
      btn.classList.add("on");
      renderPopup(turn);
      placePopup(btn);
    });
  });

  document.addEventListener("keydown", (ev) => {
    if (ev.key === "Escape" && popup.classList.contains("visible")) {
      hidePopup();
    }
  });

  document.addEventListener("click", (ev) => {
    if (!popup.classList.contains("visible")) return;
    if (popup.contains(ev.target)) return;
    if (activeTrigger && activeTrigger.contains(ev.target)) return;
    hidePopup();
  });
})();
