/* Study Arm 3 & Evaluation: Interactive GraphRAG traversal orchestrator.
 * Supports Basic (grouped radial), Tree (turn-by-turn narrowing), and Replay
 * (turn-by-turn scrubber) views, click-to-expand gray condition neighborhoods,
 * zoom controls, and a clickable Evidence & DOI Inspector Drawer.
 *
 * Presentation kernel: shared TriBackCy (colors, metrics, stylesheet, prepareElements).
 */
(function () {
  "use strict";

  const VALID_STYLES = { basic: true, tree: true, replay: true };

  const REL_LABELS = {
    RISK_FACTOR_FOR: "Risk factor for",
    SUGGESTIVE_OF: "Suggestive of",
    ASSOCIATED_WITH: "Associated with",
    TRIGGER_FOR: "Trigger for",
    CONFIRM_AGAINST: "Screened to check against",
    CONTRIBUTES_TO: "Contributes to",
  };

  const DEFAULT_HINT =
    "Click any symptom, connection, or condition to see why it was checked and view the medical evidence.";

  function escHtml(value) {
    return String(value == null ? "" : value)
      .replace(/&/g, "&amp;")
      .replace(/</g, "&lt;")
      .replace(/>/g, "&gt;")
      .replace(/"/g, "&quot;")
      .replace(/'/g, "&#39;");
  }

  function safeHref(url) {
    const cleaned = String(url == null ? "" : url).trim();
    if (/^https?:\/\/\S+$/i.test(cleaned)) {
      return cleaned;
    }
    return "";
  }

  function coerceTurn(value, fallback) {
    const n = Number(value);
    if (Number.isFinite(n) && n >= 1) {
      return Math.floor(n);
    }
    return fallback;
  }

  function isConcludedConditionData(d) {
    return d && d.nodeType === "Condition" && d.scope !== "other";
  }

  function formatRelLabel(rel) {
    const key = String(rel || "").trim().toUpperCase();
    if (REL_LABELS[key]) return REL_LABELS[key];
    if (!key) return "Related to";
    return key
      .toLowerCase()
      .replace(/_/g, " ")
      .replace(/^\w/, function (ch) {
        return ch.toUpperCase();
      });
  }

  function polarityMeta(polarity) {
    const p = String(polarity || "").toLowerCase();
    if (p === "affirmed") return { label: "Affirmed", cls: "affirmed" };
    if (p === "denied") return { label: "Asked & denied", cls: "denied" };
    if (p === "asked") return { label: "Asked during exam", cls: "asked" };
    return { label: "Pathway mediator", cls: "mediator" };
  }

  function dedupeCitations(lists) {
    const out = [];
    const seen = Object.create(null);
    (lists || []).forEach(function (cit) {
      if (!cit || typeof cit !== "object") return;
      const chunkId = String(cit.chunk_id || "").trim();
      const prose = String(cit.chunk_string || "").trim();
      const doi = String(cit.doi_url || "").trim();
      const title = String(cit.title || "").trim();
      const author = String(cit.author || "").trim();
      const year = String(cit.year || "").trim();
      const authority = String(cit.authority || "").trim();
      const evidenceLevel = String(cit.evidence_level || "").trim();
      if (!prose && !title && !doi && !author) return;
      const key = [chunkId, prose, doi, title].join("|").toLowerCase();
      if (seen[key]) return;
      seen[key] = true;
      out.push({
        chunk_id: chunkId,
        chunk_string: prose,
        doi_url: doi,
        title: title,
        author: author,
        year: year,
        authority: authority,
        evidence_level: evidenceLevel,
      });
    });
    return out;
  }

  function formatCitationLabel(cit) {
    const leadParts = [];
    if (cit.author) {
      leadParts.push(cit.year ? cit.author + " (" + cit.year + ")" : cit.author);
    } else if (cit.year) {
      leadParts.push("(" + cit.year + ")");
    }
    const lead = leadParts.join(" ");
    let text = "";
    if (lead && cit.title) {
      text = lead + " — " + cit.title;
    } else {
      text = lead || cit.title || cit.authority || "";
    }
    if (cit.authority && text && text.indexOf(cit.authority) === -1) {
      text += " (" + cit.authority + ")";
    }
    return text;
  }

  function renderCitationsHtml(citations) {
    const items = dedupeCitations(citations);
    if (!items.length) {
      return '<p class="inspector-note">No published evidence reference attached to this item.</p>';
    }
    const cards = items
      .map(function (cit) {
        const proseHtml = cit.chunk_string
          ? '<p class="citation-prose">' + escHtml(cit.chunk_string) + "</p>"
          : "";
        const label = formatCitationLabel(cit);
        const href = safeHref(cit.doi_url);
        let sourceHtml = "";
        if (href) {
          sourceHtml =
            '<a class="citation-link" href="' +
            escHtml(href) +
            '" target="_blank" rel="noopener noreferrer">' +
            escHtml(label || href) +
            " &#8599;</a>";
        } else if (label) {
          sourceHtml = '<div class="citation-meta">' + escHtml(label) + "</div>";
        }
        const levelHtml = cit.evidence_level
          ? '<div class="citation-meta">Evidence level: ' +
            escHtml(cit.evidence_level) +
            "</div>"
          : "";
        return '<div class="citation-card">' + proseHtml + sourceHtml + levelHtml + "</div>";
      })
      .join("");
    return '<div class="citation-list">' + cards + "</div>";
  }

  function computeTimelineMeta(payload, allElements) {
    const rawTl = Array.isArray(payload && payload.turnTimeline)
      ? payload.turnTimeline
      : [];
    const byTurn = Object.create(null);
    let maxTurn = 0;

    rawTl.forEach(function (entry, idx) {
      if (!entry || typeof entry !== "object") return;
      const t = coerceTurn(entry.turn, idx + 1);
      if (t > maxTurn) maxTurn = t;
      byTurn[t] = {
        turn: t,
        recordedFactors: Array.isArray(entry.recordedFactors)
          ? entry.recordedFactors
          : [],
        askedFactors: Array.isArray(entry.askedFactors) ? entry.askedFactors : [],
        newConditions: Array.isArray(entry.newConditions) ? entry.newConditions : [],
        caption: String(entry.caption || "").trim(),
      };
    });

    let hasNonConcludedNodes = false;
    (allElements || []).forEach(function (el) {
      const d = (el && el.data) || {};
      if (d.source && d.target) return;
      if (d.nodeType === "TurnLabel") return;
      if (isConcludedConditionData(d)) return;
      hasNonConcludedNodes = true;
      const ft = coerceTurn(d.firstTurn, 1);
      if (ft > maxTurn) maxTurn = ft;
    });

    if (!hasNonConcludedNodes && rawTl.length === 0) {
      return { maxTurn: 0, byTurn: byTurn };
    }

    if (maxTurn < 1) maxTurn = 1;

    for (let t = 1; t <= maxTurn; t += 1) {
      if (!byTurn[t]) {
        byTurn[t] = {
          turn: t,
          recordedFactors: [],
          askedFactors: [],
          newConditions: [],
          caption: "Exam turn " + t + ".",
        };
      } else if (!byTurn[t].caption) {
        byTurn[t].caption = "Exam turn " + t + ".";
      }
    }

    return { maxTurn: maxTurn, byTurn: byTurn };
  }

  function sortNodesDeterministically(list) {
    const polRank = { affirmed: 0, denied: 1, asked: 2, mediator: 3, "": 4 };
    return list.slice().sort(function (a, b) {
      const da = a.data || {};
      const db = b.data || {};
      const ra = polRank[String(da.polarity || "").toLowerCase()] ?? 4;
      const rb = polRank[String(db.polarity || "").toLowerCase()] ?? 4;
      if (ra !== rb) return ra - rb;
      return String(da.label || da.id || "").localeCompare(
        String(db.label || db.id || "")
      );
    });
  }

  function relaxOverlaps(positions, nodesById, pinnedIds, iterations) {
    const ids = Object.keys(positions);
    const n = ids.length;
    if (n < 2) return;
    const iters = iterations || 18;
    for (let step = 0; step < iters; step += 1) {
      let moved = false;
      for (let i = 0; i < n; i += 1) {
        const idA = ids[i];
        const posA = positions[idA];
        const sizeA = ((nodesById[idA] && nodesById[idA].data && nodesById[idA].data.size) || 120);
        for (let j = i + 1; j < n; j += 1) {
          const idB = ids[j];
          const posB = positions[idB];
          const sizeB = ((nodesById[idB] && nodesById[idB].data && nodesById[idB].data.size) || 120);
          const minDist = (sizeA + sizeB) / 2 + 34;
          let dx = posB.x - posA.x;
          let dy = posB.y - posA.y;
          let dist = Math.hypot(dx, dy);
          if (dist < minDist) {
            if (dist < 0.01) {
              const angle = ((i * 7 + j * 13) % 360) * (Math.PI / 180);
              dx = Math.cos(angle);
              dy = Math.sin(angle);
              dist = 1;
            }
            const overlap = minDist - dist;
            const ux = dx / dist;
            const uy = dy / dist;
            const pinA = Boolean(pinnedIds[idA]);
            const pinB = Boolean(pinnedIds[idB]);
            if (pinA && !pinB) {
              posB.x += ux * overlap;
              posB.y += uy * overlap;
            } else if (!pinA && pinB) {
              posA.x -= ux * overlap;
              posA.y -= uy * overlap;
            } else if (!pinA && !pinB) {
              posA.x -= ux * (overlap * 0.5);
              posA.y -= uy * (overlap * 0.5);
              posB.x += ux * (overlap * 0.5);
              posB.y += uy * (overlap * 0.5);
            }
            moved = true;
          }
        }
      }
      if (!moved) break;
    }
  }

  /**
   * Grouped Radial Layout (used by Basic and Replay).
   * Concluded condition at center, mediators inner ring, concluded factors
   * inner-mid ring, grey conditions outer ring ordered by neighbor angle,
   * grey factors fanned around their grey conditions + overlap relaxation.
   */
  function computeRadialLayout(preparedElements) {
    const nodes = [];
    const edges = [];
    const nodesById = Object.create(null);
    const adj = Object.create(null);

    preparedElements.forEach(function (el) {
      const d = el.data || {};
      if (d.source && d.target) {
        edges.push(el);
        (adj[d.source] = adj[d.source] || []).push(d.target);
        (adj[d.target] = adj[d.target] || []).push(d.source);
      } else {
        nodes.push(el);
        nodesById[d.id] = el;
      }
    });

    const concludedConds = [];
    const concludedMediators = [];
    const concludedFactors = [];
    const otherConds = [];
    const otherFactors = [];
    const restNodes = [];

    nodes.forEach(function (el) {
      const d = el.data || {};
      if (d.nodeType === "Condition") {
        if (d.scope === "other") otherConds.push(el);
        else concludedConds.push(el);
      } else if (d.nodeType === "Factor") {
        if (d.scope === "other") {
          otherFactors.push(el);
        } else if (String(d.polarity || "").toLowerCase() === "mediator") {
          concludedMediators.push(el);
        } else {
          concludedFactors.push(el);
        }
      } else {
        restNodes.push(el);
      }
    });

    const positions = Object.create(null);
    const pinnedIds = Object.create(null);

    // 1. Center concluded Condition(s)
    if (concludedConds.length === 1) {
      const cid = concludedConds[0].data.id;
      positions[cid] = { x: 0, y: 0 };
      pinnedIds[cid] = true;
    } else {
      concludedConds.forEach(function (el, idx) {
        const offset = (idx - (concludedConds.length - 1) / 2) * 220;
        positions[el.data.id] = { x: offset, y: 0 };
        pinnedIds[el.data.id] = true;
      });
    }

    // 2. Inner ring: concluded mediators
    const sortedMed = sortNodesDeterministically(concludedMediators);
    const rMed = sortedMed.length > 0 ? Math.max(190, Math.round((sortedMed.length * 165) / (2 * Math.PI))) : 0;
    const medAngles = Object.create(null);
    sortedMed.forEach(function (el, idx) {
      const theta = -Math.PI / 2 + (idx * 2 * Math.PI) / sortedMed.length;
      positions[el.data.id] = {
        x: Math.cos(theta) * rMed,
        y: Math.sin(theta) * rMed,
      };
      medAngles[el.data.id] = theta;
    });

    // 3. Mid ring: concluded factors
    const sortedFac = sortNodesDeterministically(concludedFactors);
    const minFacRadius = sortedMed.length > 0 ? rMed + 175 : 250;
    const rFac = Math.max(
      minFacRadius,
      Math.round((Math.max(1, sortedFac.length) * 185) / (2 * Math.PI))
    );
    const facAngles = Object.create(null);
    if (sortedFac.length === 1) {
      const fid = sortedFac[0].data.id;
      positions[fid] = { x: 0, y: rFac };
      facAngles[fid] = Math.PI / 2;
    } else {
      // Group factors connected to a mediator near that mediator's angle when possible
      const withPreferred = sortedFac.map(function (el, idx) {
        const neighbors = adj[el.data.id] || [];
        let pref = null;
        for (let k = 0; k < neighbors.length; k += 1) {
          if (medAngles[neighbors[k]] != null) {
            pref = medAngles[neighbors[k]];
            break;
          }
        }
        return { el: el, pref: pref, idx: idx };
      });
      withPreferred.sort(function (a, b) {
        if (a.pref != null && b.pref != null && a.pref !== b.pref) return a.pref - b.pref;
        if (a.pref != null && b.pref == null) return -1;
        if (a.pref == null && b.pref != null) return 1;
        return a.idx - b.idx;
      });
      withPreferred.forEach(function (item, idx) {
        const theta = -Math.PI / 2 + (idx * 2 * Math.PI) / withPreferred.length;
        positions[item.el.data.id] = {
          x: Math.cos(theta) * rFac,
          y: Math.sin(theta) * rFac,
        };
        facAngles[item.el.data.id] = theta;
      });
    }

    // 4. Outer ring: non-concluded (scope='other') Conditions ordered by neighbor angle
    const sortedOtherConds = otherConds.slice().sort(function (a, b) {
      return String(a.data.label || "").localeCompare(String(b.data.label || ""));
    });
    const innerRingBase =
      sortedFac.length > 0 ? rFac : sortedMed.length > 0 ? rMed : 140;
    const rOtherCond = Math.max(
      innerRingBase + 225,
      Math.round((Math.max(1, sortedOtherConds.length) * 230) / (2 * Math.PI))
    );
    const otherCondAngles = Object.create(null);

    if (sortedOtherConds.length > 0) {
      const scored = sortedOtherConds.map(function (el, idx) {
        const neighbors = adj[el.data.id] || [];
        let sumCos = 0;
        let sumSin = 0;
        let count = 0;
        neighbors.forEach(function (nid) {
          if (facAngles[nid] != null) {
            sumCos += Math.cos(facAngles[nid]);
            sumSin += Math.sin(facAngles[nid]);
            count += 1;
          }
        });
        const prefAngle =
          count > 0
            ? Math.atan2(sumSin, sumCos)
            : -Math.PI / 2 + (idx * 2 * Math.PI) / sortedOtherConds.length;
        return { el: el, prefAngle: prefAngle };
      });
      scored.sort(function (a, b) {
        return a.prefAngle - b.prefAngle;
      });
      const startAngle = scored[0].prefAngle;
      scored.forEach(function (item, idx) {
        const theta = startAngle + (idx * 2 * Math.PI) / scored.length;
        positions[item.el.data.id] = {
          x: Math.cos(theta) * rOtherCond,
          y: Math.sin(theta) * rOtherCond,
        };
        otherCondAngles[item.el.data.id] = theta;
      });
    }

    // 5. Fan scope='other' Factors around their connected grey condition(s)
    const sortedOtherFac = sortNodesDeterministically(otherFactors);
    const bySingleCond = Object.create(null);
    const sharedOrLoose = [];

    sortedOtherFac.forEach(function (el) {
      const linkedConds = (adj[el.data.id] || []).filter(function (nid) {
        return otherCondAngles[nid] != null;
      });
      if (linkedConds.length === 1) {
        (bySingleCond[linkedConds[0]] = bySingleCond[linkedConds[0]] || []).push(el);
      } else {
        sharedOrLoose.push({ el: el, linkedConds: linkedConds });
      }
    });

    Object.keys(bySingleCond).forEach(function (condId) {
      const group = bySingleCond[condId];
      const baseTheta = otherCondAngles[condId];
      const rFan = rOtherCond + 185;
      const spread = 0.24;
      group.forEach(function (el, idx) {
        const offset = (idx - (group.length - 1) / 2) * spread;
        const theta = baseTheta + offset;
        positions[el.data.id] = {
          x: Math.cos(theta) * rFan,
          y: Math.sin(theta) * rFan,
        };
      });
    });

    sharedOrLoose.forEach(function (item, idx) {
      let theta;
      if (item.linkedConds.length > 0) {
        let sumCos = 0;
        let sumSin = 0;
        item.linkedConds.forEach(function (cid) {
          sumCos += Math.cos(otherCondAngles[cid]);
          sumSin += Math.sin(otherCondAngles[cid]);
        });
        theta = Math.atan2(sumSin, sumCos);
      } else {
        theta = -Math.PI / 2 + (idx * 2 * Math.PI) / Math.max(1, sharedOrLoose.length);
      }
      const rShared = rOtherCond + 175;
      positions[item.el.data.id] = {
        x: Math.cos(theta) * rShared,
        y: Math.sin(theta) * rShared,
      };
    });

    // 6. Any remaining nodes (e.g., Chunk)
    restNodes.forEach(function (el, idx) {
      const theta = (idx * 2 * Math.PI) / Math.max(1, restNodes.length);
      const r = rOtherCond + 240;
      positions[el.data.id] = { x: Math.cos(theta) * r, y: Math.sin(theta) * r };
    });

    // 7. Deterministic overlap-separation relaxation pass
    relaxOverlaps(positions, nodesById, pinnedIds, 30);

    return preparedElements.map(function (el) {
      if (el.data && el.data.source && el.data.target) return el;
      const pos = positions[el.data.id] || { x: 0, y: 0 };
      return Object.assign({}, el, { position: { x: Math.round(pos.x), y: Math.round(pos.y) } });
    });
  }

  /**
   * Progressively Narrowing Turn-by-Turn Tree Layout (used by Tree).
   * Bottom row = Turn 1 (widest base) -> upward turn by turn -> optional Mediator row
   * -> top Apex = Concluded Condition diamond centered at x = 0.
   * Non-interactive TurnLabel nodes sit cleanly along the left margin of each row.
   */
  function computeTreeLayout(preparedElements, timelineMeta) {
    const nodes = [];
    const edges = [];
    const adj = Object.create(null);

    preparedElements.forEach(function (el) {
      const d = el.data || {};
      if (d.source && d.target) {
        edges.push(el);
        (adj[d.source] = adj[d.source] || []).push(d.target);
        (adj[d.target] = adj[d.target] || []).push(d.source);
      } else {
        nodes.push(el);
      }
    });

    const apexNodes = [];
    const mediatorNodes = [];
    const byTurn = Object.create(null);

    nodes.forEach(function (el) {
      const d = el.data || {};
      if (isConcludedConditionData(d)) {
        apexNodes.push(el);
        return;
      }
      if (
        d.nodeType === "Factor" &&
        d.scope !== "other" &&
        String(d.polarity || "").toLowerCase() === "mediator"
      ) {
        mediatorNodes.push(el);
        return;
      }
      const t = coerceTurn(d.firstTurn, 1);
      (byTurn[t] = byTurn[t] || []).push(el);
    });

    const activeTurns = Object.keys(byTurn)
      .map(function (k) {
        return Number(k);
      })
      .sort(function (a, b) {
        return a - b;
      });

    // Build ordered list of rows from TOP (Apex, y = 0) down to BOTTOM (Turn 1)
    const rows = [];
    if (apexNodes.length > 0) {
      rows.push({
        label: "Final match",
        nodes: sortNodesDeterministically(apexNodes),
        isApex: true,
      });
    }
    if (mediatorNodes.length > 0) {
      rows.push({
        label: "Pathway",
        nodes: sortNodesDeterministically(mediatorNodes),
        isApex: false,
      });
    }
    // Descending turns so highest turn sits nearest Apex and Turn 1 forms the wide base
    for (let i = activeTurns.length - 1; i >= 0; i -= 1) {
      const t = activeTurns[i];
      const rawRow = byTurn[t] || [];
      // Put concluded-slice factors near center, scope='other' conditions/factors on flanks
      const core = sortNodesDeterministically(
        rawRow.filter(function (el) {
          return (el.data && el.data.scope) !== "other";
        })
      );
      const otherCond = rawRow
        .filter(function (el) {
          return el.data && el.data.scope === "other" && el.data.nodeType === "Condition";
        })
        .sort(function (a, b) {
          return String(a.data.label || "").localeCompare(String(b.data.label || ""));
        });
      const otherFac = sortNodesDeterministically(
        rawRow.filter(function (el) {
          return el.data && el.data.scope === "other" && el.data.nodeType !== "Condition";
        })
      );

      // Pair each non-concluded factor beside its linked non-concluded condition on the same flank
      const rowOtherCondById = Object.create(null);
      otherCond.forEach(function (el) {
        rowOtherCondById[el.data.id] = el;
      });
      const facByCond = Object.create(null);
      const looseOtherFac = [];
      otherFac.forEach(function (el) {
        const neighbors = adj[el.data.id] || [];
        let matchedCondId = null;
        for (let k = 0; k < neighbors.length; k += 1) {
          if (rowOtherCondById[neighbors[k]]) {
            matchedCondId = neighbors[k];
            break;
          }
        }
        if (matchedCondId) {
          (facByCond[matchedCondId] = facByCond[matchedCondId] || []).push(el);
        } else {
          looseOtherFac.push(el);
        }
      });

      const clusters = [];
      otherCond.forEach(function (condEl) {
        const attached = facByCond[condEl.data.id] || [];
        clusters.push(attached.concat([condEl]));
      });
      looseOtherFac.forEach(function (facEl) {
        clusters.push([facEl]);
      });

      const leftFlank = [];
      const rightFlank = [];
      clusters.forEach(function (cluster, idx) {
        if (idx % 2 === 0) {
          cluster.forEach(function (el) {
            leftFlank.push(el);
          });
        } else {
          cluster.forEach(function (el) {
            rightFlank.push(el);
          });
        }
      });
      const ordered = leftFlank.reverse().concat(core, rightFlank);
      rows.push({
        label: "Turn " + t,
        nodes: ordered,
        isApex: false,
      });
    }

    const rowGap = 250;
    const totalRows = Math.max(1, rows.length);
    const positions = Object.create(null);
    let minLeftX = 0;

    rows.forEach(function (row, rowIdx) {
      const y = rowIdx * rowGap;
      const list = row.nodes;
      if (!list.length) return;
      // Progressive narrowing: bottom rows have slightly roomier gap than near-apex rows
      const depthRatio = totalRows > 1 ? rowIdx / (totalRows - 1) : 0;
      const baseGap = 36 + Math.round(depthRatio * 24);

      const sizes = list.map(function (el) {
        return (el.data && el.data.size) || 120;
      });
      let totalWidth = 0;
      sizes.forEach(function (s, idx) {
        totalWidth += s;
        if (idx > 0) totalWidth += baseGap;
      });

      let cursorX = -totalWidth / 2;
      list.forEach(function (el, idx) {
        const s = sizes[idx];
        const centerX = cursorX + s / 2;
        positions[el.data.id] = { x: Math.round(centerX), y: Math.round(y) };
        if (centerX - s / 2 < minLeftX) {
          minLeftX = centerX - s / 2;
        }
        cursorX += s + baseGap;
      });
    });

    const positioned = preparedElements.map(function (el) {
      if (el.data && el.data.source && el.data.target) return el;
      const pos = positions[el.data.id] || { x: 0, y: 0 };
      return Object.assign({}, el, { position: pos });
    });

    // Add non-interactive TurnLabel nodes aligned along the left margin
    const labelX = Math.round(minLeftX - 110);
    const labelEls = rows.map(function (row, rowIdx) {
      return {
        data: {
          id: "__turn_label_" + rowIdx,
          label: row.label,
          nodeType: "TurnLabel",
          color: "transparent",
          borderColor: "transparent",
          textColor: "#475569",
          size: 24,
          textMaxWidth: 140,
        },
        position: { x: labelX, y: Math.round(rowIdx * rowGap) },
        selectable: false,
        grabbable: false,
      };
    });

    return positioned.concat(labelEls);
  }

  function fitGraph(cy, targetCollection) {
    if (!cy) return;
    const col =
      targetCollection && targetCollection.length > 0
        ? targetCollection
        : cy.elements(":visible");
    if (!col || col.length === 0) return;
    cy.fit(col, 28);
    if (cy.zoom() > 1.25) {
      cy.zoom(1.25);
      cy.center(col);
    }
  }

  function createTraversalInstance(root, payload) {
    const allElements = Array.isArray(payload && payload.elements)
      ? payload.elements
      : [];
    const styleConfig = (payload && payload.styleConfig) || {};
    const allowSwitch = styleConfig.allowSwitch !== false;
    const initialStyle = VALID_STYLES[styleConfig.defaultStyle]
      ? styleConfig.defaultStyle
      : "basic";
    const hasOtherPaths =
      Boolean(payload && payload.hasOtherPaths) ||
      allElements.some(function (el) {
        return el && el.data && !el.data.source && el.data.scope === "other";
      });
    const hasMediators = Boolean(payload && payload.hasMediators);
    const timelineMeta = computeTimelineMeta(payload, allElements);
    const totalReplaySteps = timelineMeta.maxTurn + 1;

    const state = {
      style: initialStyle,
      replayStep: 1,
      isPlaying: false,
      playTimer: null,
      selectedId: null,
      expandedConditionId: null,
      cy: null,
      destroyed: false,
    };

    const styleSwitcherHtml = allowSwitch
      ? '<div class="traversal-pill-group" role="tablist" aria-label="Graph view mode">' +
        '<button type="button" class="traversal-pill-btn" data-style="basic">Basic</button>' +
        '<button type="button" class="traversal-pill-btn" data-style="tree">Tree</button>' +
        '<button type="button" class="traversal-pill-btn" data-style="replay">Replay</button>' +
        "</div>"
      : "";

    const otherLegendHtml = hasOtherPaths
      ? '<span class="legend-item"><span class="legend-swatch legend-other"></span>Other screened paths</span>'
      : "";
    const mediatorLegendHtml = hasMediators
      ? '<span class="legend-item"><span class="legend-swatch legend-mediator"></span>Pathway mediator</span>'
      : "";

    root.innerHTML =
      '<div class="traversal-panel">' +
      '  <div class="traversal-toolbar">' +
      '    <div class="traversal-toolbar-group">' +
      styleSwitcherHtml +
      "    </div>" +
      '    <div class="traversal-zoom-group" aria-label="Zoom controls">' +
      '      <button type="button" class="traversal-zoom-btn" data-zoom="in" title="Zoom in">+</button>' +
      '      <button type="button" class="traversal-zoom-btn" data-zoom="out" title="Zoom out">&minus;</button>' +
      '      <button type="button" class="traversal-zoom-btn" data-zoom="reset" title="Reset view">Reset</button>' +
      "    </div>" +
      "  </div>" +
      '  <div class="traversal-legend">' +
      '    <span class="legend-item"><span class="legend-swatch legend-condition"></span>Closest symptom match</span>' +
      '    <span class="legend-item"><span class="legend-swatch legend-affirmed"></span>Affirmed</span>' +
      '    <span class="legend-item"><span class="legend-swatch legend-asked"></span>Uncertain</span>' +
      '    <span class="legend-item"><span class="legend-swatch legend-denied"></span>Asked &amp; denied</span>' +
      otherLegendHtml +
      mediatorLegendHtml +
      "  </div>" +
      '  <div class="traversal-replay-bar" hidden>' +
      '    <div class="replay-controls">' +
      '      <button type="button" class="replay-btn" data-replay="prev">Prev</button>' +
      '      <button type="button" class="replay-btn primary" data-replay="play">Play</button>' +
      '      <button type="button" class="replay-btn" data-replay="next">Next</button>' +
      '      <button type="button" class="replay-btn" data-replay="reset">Reset</button>' +
      "    </div>" +
      '    <span class="replay-step-badge"></span>' +
      '    <span class="replay-caption"></span>' +
      "  </div>" +
      '  <div class="traversal-body">' +
      '    <div class="traversal-graph-wrap">' +
      '      <div class="traversal-graph"></div>' +
      "    </div>" +
      '    <aside class="traversal-inspector" aria-live="polite">' +
      '      <div class="inspector-empty">' +
      escHtml(DEFAULT_HINT) +
      "</div>" +
      "    </aside>" +
      "  </div>" +
      "</div>";

    const graphEl = root.querySelector(".traversal-graph");
    const inspectorEl = root.querySelector(".traversal-inspector");
    const replayBarEl = root.querySelector(".traversal-replay-bar");
    const replayBadgeEl = root.querySelector(".replay-step-badge");
    const replayCaptionEl = root.querySelector(".replay-caption");

    function stopPlayback() {
      if (state.playTimer !== null) {
        clearInterval(state.playTimer);
        state.playTimer = null;
      }
      state.isPlaying = false;
      const playBtn = root.querySelector('[data-replay="play"]');
      if (playBtn) playBtn.textContent = "Play";
    }

    function updateToolbarUI() {
      root.querySelectorAll("[data-style]").forEach(function (btn) {
        btn.classList.toggle("active", btn.getAttribute("data-style") === state.style);
      });
      if (replayBarEl) {
        replayBarEl.hidden = state.style !== "replay";
      }
    }

    function setInspectorHint() {
      if (!inspectorEl) return;
      inspectorEl.innerHTML =
        '<div class="inspector-empty">' + escHtml(DEFAULT_HINT) + "</div>";
    }

    function clearFocusAndDimming() {
      if (!state.cy) return;
      state.cy.batch(function () {
        state.cy.elements().forEach(function (ele) {
          ele.data("focus", "no");
          ele.data("dimmed", "no");
        });
      });
    }

    function computeConcludedScreenTurn(condNode, fallbackTurn) {
      let earliest = null;
      condNode.connectedEdges().forEach(function (edge) {
        if (edge.data("preview") === "yes") return;
        const other =
          edge.source().id() === condNode.id() ? edge.target() : edge.source();
        if (!other || !other.isNode()) return;
        const od = other.data();
        if (od.nodeType === "TurnLabel" || od.preview === "yes") return;
        const t = coerceTurn(od.firstTurn, 1);
        if (earliest === null || t < earliest) earliest = t;
      });
      return earliest !== null ? earliest : fallbackTurn;
    }

    function applyReplayVisibility(step) {
      if (!state.cy) return;
      const maxTurn = timelineMeta.maxTurn;
      const clamped = Math.max(1, Math.min(totalReplaySteps, step));
      state.replayStep = clamped;
      const isFinalStep = clamped >= totalReplaySteps;

      state.cy.batch(function () {
        const visibleNodeIds = Object.create(null);
        const changedOnTurnIds = Object.create(null);

        state.cy.nodes().forEach(function (node) {
          const d = node.data();
          if (d.nodeType === "TurnLabel") return;

          if (d.nodeType === "Factor") {
            if (d._finalPolarity == null) {
              node.data("_finalPolarity", String(d.polarity || ""));
            }
            const finalPol = String(
              node.data("_finalPolarity") || ""
            ).toLowerCase();
            const effTurn = coerceTurn(d.firstTurn, 1);
            const recT = coerceTurn(d.recordedTurn, null);
            const askT = coerceTurn(d.askedTurn, null);
            const show = effTurn <= clamped;
            node.style("display", show ? "element" : "none");
            node.data("replayPending", "no");

            // While replaying earlier turns before a factor was affirmed/denied,
            // display it as blue ("asked") from askedTurn until recordedTurn.
            let effectivePol = finalPol;
            if (
              !isFinalStep &&
              (finalPol === "affirmed" || finalPol === "denied") &&
              recT !== null &&
              clamped < recT &&
              askT !== null &&
              askT <= clamped
            ) {
              effectivePol = "asked";
            }
            node.data("polarity", effectivePol);

            if (show) {
              visibleNodeIds[node.id()] = effTurn;
              if (
                effTurn === clamped ||
                (recT !== null && recT === clamped && askT !== null && askT < recT)
              ) {
                changedOnTurnIds[node.id()] = true;
              }
            }
            return;
          }

          if (isConcludedConditionData(d)) {
            if (d._screenTurn == null) {
              node.data(
                "_screenTurn",
                computeConcludedScreenTurn(node, maxTurn + 1)
              );
            }
            const screenTurn = coerceTurn(node.data("_screenTurn"), maxTurn + 1);
            const show = isFinalStep || screenTurn <= clamped;
            node.style("display", show ? "element" : "none");
            // Keep the concluded condition visually neutral (grey screened candidate)
            // until the final reveal step so factors connected to it never float
            // disconnected while still avoiding spoiling the match early.
            node.data("replayPending", isFinalStep ? "no" : "yes");
            if (show) {
              visibleNodeIds[node.id()] = screenTurn;
              if (!isFinalStep && screenTurn === clamped) {
                changedOnTurnIds[node.id()] = true;
              }
            }
            return;
          }

          const effTurn = coerceTurn(d.firstTurn, 1);
          const show = effTurn <= clamped;
          node.style("display", show ? "element" : "none");
          node.data("replayPending", "no");
          if (show) {
            visibleNodeIds[node.id()] = effTurn;
            if (effTurn === clamped) {
              changedOnTurnIds[node.id()] = true;
            }
          }
        });

        state.cy.edges().forEach(function (edge) {
          const srcVis = visibleNodeIds[edge.source().id()] != null;
          const tgtVis = visibleNodeIds[edge.target().id()] != null;
          edge.style("display", srcVis && tgtVis ? "element" : "none");
          const isConcludedEdge = edge.data("scope") !== "other";
          edge.data("replayPending", !isFinalStep && isConcludedEdge ? "yes" : "no");
        });

        if (!state.selectedId) {
          state.cy.elements().forEach(function (ele) {
            ele.data("focus", "no");
            ele.data("dimmed", "no");
          });
          if (isFinalStep) {
            state.cy.nodes().forEach(function (node) {
              if (isConcludedConditionData(node.data())) {
                node.data("focus", "yes");
              }
            });
            state.cy.edges(":visible").forEach(function (e) {
              if (e.data("scope") !== "other") {
                e.data("focus", "yes");
              }
            });
          } else {
            state.cy.nodes(":visible").forEach(function (node) {
              if (changedOnTurnIds[node.id()]) {
                node.data("focus", "yes");
              }
            });
          }
        }
      });

      if (replayBadgeEl) {
        replayBadgeEl.textContent = "Step " + clamped + " / " + totalReplaySteps;
      }
      if (replayCaptionEl) {
        if (isFinalStep) {
          const cond = String((payload && payload.condition) || "Closest symptom match");
          replayCaptionEl.textContent =
            "Final match: " + cond + " — full screening map revealed.";
        } else {
          const entry = timelineMeta.byTurn[clamped];
          replayCaptionEl.textContent =
            (entry && entry.caption) || "Exam turn " + clamped + ".";
        }
      }

      const prevBtn = root.querySelector('[data-replay="prev"]');
      const nextBtn = root.querySelector('[data-replay="next"]');
      if (prevBtn) prevBtn.disabled = clamped <= 1;
      if (nextBtn) nextBtn.disabled = clamped >= totalReplaySteps;
    }

    function isGrayConditionNode(ele) {
      return Boolean(
        ele &&
          typeof ele.isNode === "function" &&
          ele.isNode() &&
          ele.data("nodeType") === "Condition" &&
          ele.data("scope") === "other"
      );
    }

    function collapseConditionNeighborhood() {
      state.expandedConditionId = null;
      if (!state.cy) return;
      const previewEls = state.cy.elements('[preview = "yes"]');
      if (previewEls && previewEls.length > 0) {
        state.cy.batch(function () {
          previewEls.remove();
        });
      }
    }

    function expandConditionNeighborhood(condNode) {
      collapseConditionNeighborhood();
      if (!state.cy || !isGrayConditionNode(condNode)) return;
      const hood = condNode.data("neighborhood");
      if (!Array.isArray(hood) || !hood.length) return;

      const condId = condNode.id();
      const visibleFactorByLabel = Object.create(null);
      state.cy.nodes(":visible").forEach(function (n) {
        if (n.data("preview") === "yes" || n.data("nodeType") !== "Factor") return;
        const key = String(n.data("label") || "").trim().toLowerCase();
        if (key) visibleFactorByLabel[key] = n;
      });

      const connectedVisibleIds = Object.create(null);
      condNode.connectedEdges(":visible").forEach(function (e) {
        if (e.data("preview") === "yes") return;
        const other = e.source().id() === condId ? e.target() : e.source();
        if (other && other.isNode()) connectedVisibleIds[other.id()] = true;
      });

      const previewFactorItems = [];
      const seenPreviewLabels = Object.create(null);
      const previewLinkEdges = [];
      const seenLinkEdges = Object.create(null);

      hood.forEach(function (entry) {
        if (!entry || typeof entry !== "object") return;
        const factorName = String(entry.factor || "").trim();
        const rel = String(entry.relationship || "").trim();
        if (!factorName) return;
        const key = factorName.toLowerCase();
        const existingNode = visibleFactorByLabel[key];
        if (existingNode) {
          if (connectedVisibleIds[existingNode.id()]) return;
          const linkKey = existingNode.id() + "|" + rel;
          if (seenLinkEdges[linkKey]) return;
          seenLinkEdges[linkKey] = true;
          previewLinkEdges.push({
            sourceId: existingNode.id(),
            relationship: rel,
          });
          return;
        }
        if (seenPreviewLabels[key]) return;
        seenPreviewLabels[key] = true;
        previewFactorItems.push({
          factor: factorName,
          relationship: rel,
        });
      });

      if (!previewFactorItems.length && !previewLinkEdges.length) return;

      const condPos = condNode.position();
      let baseAngle;
      if (state.style === "tree") {
        if (condPos.x < -10) baseAngle = Math.PI;
        else if (condPos.x > 10) baseAngle = 0;
        else baseAngle = Math.PI / 2;
      } else {
        baseAngle =
          Math.hypot(condPos.x, condPos.y) > 10
            ? Math.atan2(condPos.y, condPos.x)
            : -Math.PI / 2;
      }

      const rawPreviewNodes = [];
      const rawPreviewEdges = [];
      const previewIdPrefix = "__preview_" + condId + "_";

      previewFactorItems.forEach(function (item, idx) {
        const nid = previewIdPrefix + idx;
        rawPreviewNodes.push({
          data: {
            id: nid,
            label: item.factor,
            nodeType: "Factor",
            scope: "other",
            polarity: "preview",
            preview: "yes",
          },
          selectable: false,
          grabbable: false,
        });
        rawPreviewEdges.push({
          data: {
            id: previewIdPrefix + "edge_" + idx,
            source: nid,
            target: condId,
            label: item.relationship,
            edgeType: item.relationship,
            scope: "other",
            preview: "yes",
          },
          selectable: false,
        });
      });

      previewLinkEdges.forEach(function (item, idx) {
        rawPreviewEdges.push({
          data: {
            id: previewIdPrefix + "link_" + idx,
            source: item.sourceId,
            target: condId,
            label: item.relationship,
            edgeType: item.relationship,
            scope: "other",
            preview: "yes",
          },
          selectable: false,
        });
      });

      const preparedPreviewNodes = TriBackCy.prepareElements(rawPreviewNodes, {
        variant: "arm3",
      });
      const preparedPreviewEdges = TriBackCy.prepareElements(rawPreviewEdges, {
        variant: "arm3",
      });

      // Place preview nodes in 1 or 2 staggered arcs around the gray condition node
      const allPositions = Object.create(null);
      const allNodesById = Object.create(null);
      const pinnedIds = Object.create(null);

      state.cy.nodes(":visible").forEach(function (n) {
        const pos = n.position();
        allPositions[n.id()] = { x: pos.x, y: pos.y };
        allNodesById[n.id()] = { data: { size: n.data("size") || 120 } };
        pinnedIds[n.id()] = true;
      });

      const count = preparedPreviewNodes.length;
      const innerCount = count > 7 ? Math.ceil(count / 2) : count;
      const outerCount = count - innerCount;
      const innerRadius = Math.max(185, Math.min(245, 155 + innerCount * 11));
      const outerRadius = innerRadius + 155;
      const innerSpan = Math.min(Math.PI * 1.25, Math.max(0.55, (innerCount - 1) * 0.42));
      const outerSpan = Math.min(Math.PI * 1.35, Math.max(0.55, (outerCount - 1) * 0.36));

      preparedPreviewNodes.forEach(function (el, idx) {
        let theta;
        let radius;
        if (idx < innerCount) {
          const frac = innerCount > 1 ? idx / (innerCount - 1) - 0.5 : 0;
          theta = baseAngle + frac * innerSpan;
          radius = innerRadius;
        } else {
          const outerIdx = idx - innerCount;
          const frac = outerCount > 1 ? outerIdx / (outerCount - 1) - 0.5 : 0;
          theta = baseAngle + frac * outerSpan;
          radius = outerRadius;
        }
        allPositions[el.data.id] = {
          x: condPos.x + Math.cos(theta) * radius,
          y: condPos.y + Math.sin(theta) * radius,
        };
        allNodesById[el.data.id] = el;
      });

      if (count > 0) {
        relaxOverlaps(allPositions, allNodesById, pinnedIds, 22);
      }

      const positionedPreviewNodes = preparedPreviewNodes.map(function (el) {
        const pos = allPositions[el.data.id] || { x: condPos.x, y: condPos.y };
        return Object.assign({}, el, {
          position: { x: Math.round(pos.x), y: Math.round(pos.y) },
        });
      });

      state.cy.batch(function () {
        state.cy.add(positionedPreviewNodes.concat(preparedPreviewEdges));
      });
      state.expandedConditionId = condId;

      // Gently ensure expanded preview nodes are visible in viewport without zooming in
      const ext = state.cy.extent();
      const addedNodes = state.cy.nodes('[preview = "yes"]');
      let needsViewAdjust = false;
      addedNodes.forEach(function (n) {
        const p = n.position();
        const pad = ((n.data("size") || 120) / 2) + 12;
        if (
          p.x - pad < ext.x1 ||
          p.x + pad > ext.x2 ||
          p.y - pad < ext.y1 ||
          p.y + pad > ext.y2
        ) {
          needsViewAdjust = true;
        }
      });
      if (needsViewAdjust) {
        const prevZoom = state.cy.zoom();
        const focusTargets = condNode
          .union(addedNodes)
          .union(condNode.connectedEdges(":visible").connectedNodes(":visible"));
        state.cy.fit(focusTargets, 32);
        if (state.cy.zoom() > prevZoom) {
          state.cy.zoom(prevZoom);
          state.cy.center(focusTargets);
        }
      }
    }

    function clearSelection() {
      collapseConditionNeighborhood();
      state.selectedId = null;
      if (state.style === "replay") {
        applyReplayVisibility(state.replayStep);
      } else {
        clearFocusAndDimming();
      }
      setInspectorHint();
    }

    function highlightNeighborhood(ele) {
      if (!state.cy || !ele || ele.empty()) return;
      state.cy.batch(function () {
        state.cy.elements().forEach(function (item) {
          if (item.isNode() && item.data("nodeType") === "TurnLabel") return;
          item.data("focus", "no");
          item.data("dimmed", "yes");
        });

        let focusSet;
        if (ele.isNode()) {
          const visibleEdges = ele.connectedEdges(":visible");
          const visibleNeighbors = visibleEdges.connectedNodes(":visible");
          focusSet = ele.union(visibleEdges).union(visibleNeighbors);
        } else {
          focusSet = ele.union(ele.source()).union(ele.target());
        }

        focusSet.forEach(function (item) {
          if (item.isNode() && item.data("nodeType") === "TurnLabel") return;
          item.data("dimmed", "no");
          if (item.data("preview") !== "yes") {
            item.data("focus", "yes");
          }
        });
      });
    }

    function renderNodeInspector(node) {
      if (!inspectorEl) return;
      const d = node.data();
      const scopeIsOther = d.scope === "other";

      if (d.nodeType === "Condition") {
        const isPendingReveal = d.replayPending === "yes";
        const scopeBadge = isPendingReveal
          ? '<span class="status-pill other">Screened candidate</span>'
          : scopeIsOther
            ? '<span class="status-pill other">Screened alternative</span>'
            : '<span class="status-pill concluded">Closest symptom match</span>';

        const intro = isPendingReveal
          ? "This condition is being screened during the exam because one or more features connect to it in the clinical knowledge graph."
          : scopeIsOther
            ? "This condition was also screened during your check because one or more features connect to it in the clinical knowledge graph."
            : "This condition is the closest match to the symptoms and risk factors discussed during your check. It guides urgency, not a formal diagnosis.";

        const visibleEdges = node.connectedEdges(":visible");
        const edgeCits = [];

        visibleEdges.forEach(function (edge) {
          if (edge.data("preview") === "yes") return;
          const ec = edge.data("citations");
          if (Array.isArray(ec)) {
            ec.forEach(function (c) {
              edgeCits.push(c);
            });
          }
        });

        const cits =
          Array.isArray(d.citations) && d.citations.length > 0 ? d.citations : edgeCits;

        inspectorEl.innerHTML =
          '<div class="inspector-header">' +
          '  <h4 class="inspector-title">' +
          escHtml(d.label) +
          "</h4>" +
          '  <button type="button" class="inspector-clear-btn" data-clear-selection>Clear</button>' +
          "</div>" +
          '<div class="inspector-badges">' +
          scopeBadge +
          "</div>" +
          '<p class="inspector-note">' +
          escHtml(intro) +
          "</p>" +
          '<div class="inspector-section"><div class="inspector-section-label">Medical evidence</div>' +
          renderCitationsHtml(cits) +
          "</div>";
        return;
      }

      // Factor node
      const pm = polarityMeta(d.polarity);
      const scopeBadge = scopeIsOther
        ? '<span class="status-pill other">Other screened path</span>'
        : "";

      const turnReason = String(d.turnReason || "").trim();
      const turnSection = turnReason
        ? '<div class="inspector-section"><div class="inspector-section-label">Why this was checked</div><p class="inspector-note">' +
          escHtml(turnReason) +
          "</p></div>"
        : "";

      // Connected conditions (1-hop or via mediator)
      const condChips = [];
      const seenCondIds = Object.create(null);
      const edgeCits = [];
      node.connectedEdges(":visible").forEach(function (edge) {
        if (edge.data("preview") === "yes") return;
        const ec = edge.data("citations");
        if (Array.isArray(ec)) {
          ec.forEach(function (c) {
            edgeCits.push(c);
          });
        }
        const other = edge.source().id() === node.id() ? edge.target() : edge.source();
        if (!other.isNode() || other.data("preview") === "yes") return;
        if (other.data("nodeType") === "Condition" && !seenCondIds[other.id()]) {
          seenCondIds[other.id()] = true;
          const cls =
            other.data("scope") === "other" || other.data("replayPending") === "yes"
              ? "other"
              : "concluded";
          condChips.push(
            '<button type="button" class="inspector-chip ' +
              cls +
              '" data-jump-id="' +
              escHtml(other.id()) +
              '">' +
              escHtml(other.data("label")) +
              "</button>"
          );
        } else if (other.data("nodeType") === "Factor") {
          other.connectedEdges(":visible").forEach(function (e2) {
            if (e2.data("preview") === "yes") return;
            const next = e2.source().id() === other.id() ? e2.target() : e2.source();
            if (
              next.isNode() &&
              next.data("preview") !== "yes" &&
              next.data("nodeType") === "Condition" &&
              !seenCondIds[next.id()]
            ) {
              seenCondIds[next.id()] = true;
              const cls =
                next.data("scope") === "other" || next.data("replayPending") === "yes"
                  ? "other"
                  : "concluded";
              condChips.push(
                '<button type="button" class="inspector-chip ' +
                  cls +
                  '" data-jump-id="' +
                  escHtml(next.id()) +
                  '">' +
                  escHtml(next.data("label")) +
                  "</button>"
              );
            }
          });
        }
      });

      const cits =
        Array.isArray(d.citations) && d.citations.length > 0 ? d.citations : edgeCits;

      inspectorEl.innerHTML =
        '<div class="inspector-header">' +
        '  <h4 class="inspector-title">' +
        escHtml(d.label) +
        "</h4>" +
        '  <button type="button" class="inspector-clear-btn" data-clear-selection>Clear</button>' +
        "</div>" +
        '<div class="inspector-badges">' +
        '  <span class="status-pill ' +
        pm.cls +
        '">' +
        escHtml(pm.label) +
        "</span>" +
        scopeBadge +
        "</div>" +
        turnSection +
        (condChips.length
          ? '<div class="inspector-section"><div class="inspector-section-label">Connected conditions</div><div class="inspector-chips">' +
            condChips.join("") +
            "</div></div>"
          : "") +
        '<div class="inspector-section"><div class="inspector-section-label">Medical evidence</div>' +
        renderCitationsHtml(cits) +
        "</div>";
    }

    function renderEdgeInspector(edge) {
      if (!inspectorEl) return;
      const d = edge.data();
      const src = edge.source();
      const tgt = edge.target();
      const srcLabel = src && src.data ? src.data("label") : "";
      const tgtLabel = tgt && tgt.data ? tgt.data("label") : "";
      const relText = formatRelLabel(d.edgeType || d.label);
      const scopeBadge =
        d.scope === "other"
          ? '<span class="status-pill other">Other screened path</span>'
          : "";
      const badgesSection = scopeBadge
        ? '<div class="inspector-badges">' + scopeBadge + "</div>"
        : "";
      const medNote =
        d.viaMediation && d.mediator
          ? '<p class="inspector-note">Mediated pathway via <strong>' +
            escHtml(d.mediator) +
            "</strong>.</p>"
          : "";

      const jumpChips = [];
      if (src && !src.empty()) {
        jumpChips.push(
          '<button type="button" class="inspector-chip" data-jump-id="' +
            escHtml(src.id()) +
            '">' +
            escHtml(srcLabel) +
            "</button>"
        );
      }
      if (tgt && !tgt.empty()) {
        jumpChips.push(
          '<button type="button" class="inspector-chip" data-jump-id="' +
            escHtml(tgt.id()) +
            '">' +
            escHtml(tgtLabel) +
            "</button>"
        );
      }

      inspectorEl.innerHTML =
        '<div class="inspector-header">' +
        '  <h4 class="inspector-title inspector-title-edge">' +
        '    <span class="inspector-title-endpoint">' +
        escHtml(srcLabel) +
        "</span>" +
        '    <span class="status-pill asked inspector-title-rel">' +
        escHtml(relText) +
        "</span>" +
        '    <span class="inspector-title-endpoint">' +
        escHtml(tgtLabel) +
        "</span>" +
        "  </h4>" +
        '  <button type="button" class="inspector-clear-btn" data-clear-selection>Clear</button>' +
        "</div>" +
        badgesSection +
        medNote +
        (jumpChips.length
          ? '<div class="inspector-section"><div class="inspector-section-label">Endpoints</div><div class="inspector-chips">' +
            jumpChips.join("") +
            "</div></div>"
          : "") +
        '<div class="inspector-section"><div class="inspector-section-label">Medical evidence</div>' +
        renderCitationsHtml(d.citations || []) +
        "</div>";
    }

    function selectElementById(id) {
      if (!state.cy || !id) return;
      const ele = state.cy.getElementById(id);
      if (!ele || ele.empty()) return;
      if (ele.style("display") === "none") return;
      if (ele.data("preview") === "yes") return;
      if (ele.isNode() && ele.data("nodeType") === "TurnLabel") return;
      if (state.isPlaying) stopPlayback();
      state.selectedId = ele.id();
      if (isGrayConditionNode(ele)) {
        expandConditionNeighborhood(ele);
      } else {
        collapseConditionNeighborhood();
      }
      highlightNeighborhood(ele);
      if (ele.isNode()) {
        renderNodeInspector(ele);
      } else {
        renderEdgeInspector(ele);
      }
    }

    function mountCurrentView() {
      stopPlayback();
      state.selectedId = null;
      state.expandedConditionId = null;
      setInspectorHint();
      updateToolbarUI();

      if (state.cy) {
        try {
          state.cy.destroy();
        } catch (_) {
          // ignore
        }
        state.cy = null;
      }

      if (typeof cytoscape === "undefined") {
        graphEl.textContent = "Cytoscape is not loaded.";
        return;
      }
      if (typeof TriBackCy === "undefined") {
        graphEl.textContent = "TriBackCy presentation module is not loaded.";
        return;
      }

      graphEl.innerHTML = "";

      const prepared = TriBackCy.prepareElements(allElements, { variant: "arm3" });
      const positioned =
        state.style === "tree"
          ? computeTreeLayout(prepared, timelineMeta)
          : computeRadialLayout(prepared);

      const cy = cytoscape({
        container: graphEl,
        elements: positioned,
        style: TriBackCy.cytoscapeStyle({
          variant: "arm3",
          conditionFontSize: 13,
          baseFontSize: 12,
        }),
        minZoom: 0.18,
        maxZoom: 3,
        wheelSensitivity: 0.2,
        layout: { name: "preset", fit: false },
      });

      state.cy = cy;

      cy.on("tap", "node", function (evt) {
        const target = evt.target;
        if (target.data("nodeType") === "TurnLabel") return;
        if (target.data("preview") === "yes") {
          clearSelection();
          return;
        }
        selectElementById(target.id());
      });

      cy.on("tap", "edge", function (evt) {
        if (evt.target.data("preview") === "yes") {
          clearSelection();
          return;
        }
        selectElementById(evt.target.id());
      });

      cy.on("tap", function (evt) {
        if (evt.target === cy) {
          clearSelection();
        }
      });

      if (state.style === "replay") {
        // Fit the full graph coordinates once so nodes remain spatially stable across steps
        fitGraph(cy, cy.elements());
        state.replayStep = 1;
        applyReplayVisibility(1);
      } else {
        fitGraph(cy, cy.elements());
      }
    }

    function startPlayback() {
      if (state.style !== "replay") return;
      stopPlayback();
      collapseConditionNeighborhood();
      if (state.replayStep >= totalReplaySteps) {
        state.replayStep = 1;
        applyReplayVisibility(1);
      } else {
        applyReplayVisibility(state.replayStep);
      }
      if (totalReplaySteps <= 1) return;
      state.isPlaying = true;
      const playBtn = root.querySelector('[data-replay="play"]');
      if (playBtn) playBtn.textContent = "Pause";

      state.playTimer = setInterval(function () {
        if (state.destroyed || !document.body.contains(root)) {
          destroy();
          return;
        }
        if (state.replayStep >= totalReplaySteps) {
          stopPlayback();
          return;
        }
        applyReplayVisibility(state.replayStep + 1);
        if (state.replayStep >= totalReplaySteps) {
          stopPlayback();
        }
      }, 1400);
    }

    // Delegated click handler inside this panel (cleaned up on destroy)
    function onRootClick(evt) {
      const target = evt.target;
      if (!target || typeof target.closest !== "function") return;

      const styleBtn = target.closest("[data-style]");
      if (styleBtn) {
        const nextStyle = styleBtn.getAttribute("data-style");
        if (VALID_STYLES[nextStyle] && nextStyle !== state.style) {
          state.style = nextStyle;
          mountCurrentView();
        }
        return;
      }

      const zoomBtn = target.closest("[data-zoom]");
      if (zoomBtn && state.cy) {
        const action = zoomBtn.getAttribute("data-zoom");
        const center = { x: state.cy.width() / 2, y: state.cy.height() / 2 };
        if (action === "in") {
          state.cy.zoom({
            level: Math.min(state.cy.maxZoom(), state.cy.zoom() * 1.25),
            renderedPosition: center,
          });
        } else if (action === "out") {
          state.cy.zoom({
            level: Math.max(state.cy.minZoom(), state.cy.zoom() / 1.25),
            renderedPosition: center,
          });
        } else if (action === "reset") {
          clearSelection();
          fitGraph(state.cy, state.style === "replay" ? state.cy.elements() : state.cy.elements(":visible"));
        }
        return;
      }

      const replayBtn = target.closest("[data-replay]");
      if (replayBtn && state.style === "replay") {
        const action = replayBtn.getAttribute("data-replay");
        if (action === "prev") {
          stopPlayback();
          collapseConditionNeighborhood();
          state.selectedId = null;
          setInspectorHint();
          applyReplayVisibility(state.replayStep - 1);
        } else if (action === "next") {
          stopPlayback();
          collapseConditionNeighborhood();
          state.selectedId = null;
          setInspectorHint();
          applyReplayVisibility(state.replayStep + 1);
        } else if (action === "play") {
          if (state.isPlaying) {
            stopPlayback();
          } else {
            collapseConditionNeighborhood();
            state.selectedId = null;
            setInspectorHint();
            startPlayback();
          }
        } else if (action === "reset") {
          stopPlayback();
          collapseConditionNeighborhood();
          state.selectedId = null;
          setInspectorHint();
          applyReplayVisibility(1);
          fitGraph(state.cy, state.cy.elements());
        }
        return;
      }

      const clearBtn = target.closest("[data-clear-selection]");
      if (clearBtn) {
        clearSelection();
        return;
      }

      const jumpBtn = target.closest("[data-jump-id]");
      if (jumpBtn) {
        const jumpId = jumpBtn.getAttribute("data-jump-id");
        selectElementById(jumpId);
      }
    }

    root.addEventListener("click", onRootClick);

    function destroy() {
      state.destroyed = true;
      root.removeEventListener("click", onRootClick);
      stopPlayback();
      if (state.cy) {
        try {
          state.cy.destroy();
        } catch (_) {
          // ignore
        }
        state.cy = null;
      }
    }

    mountCurrentView();

    return { destroy: destroy };
  }

  const mountedRoots = [];

  function pruneDetachedRoots() {
    for (let i = mountedRoots.length - 1; i >= 0; i -= 1) {
      const root = mountedRoots[i];
      if (!root || !document.body || !document.body.contains(root)) {
        if (root && root.__triBackInstance) {
          try {
            root.__triBackInstance.destroy();
          } catch (_) {
            // ignore
          }
          root.__triBackInstance = null;
          root.__triBackRaw = null;
        }
        mountedRoots.splice(i, 1);
      }
    }
  }

  function renderTraversalPanel(root) {
    const raw = root.getAttribute("data-traversal");
    if (!raw) return;
    if (root.__triBackRaw === raw && root.__triBackInstance) {
      return;
    }
    if (root.__triBackInstance) {
      try {
        root.__triBackInstance.destroy();
      } catch (_) {
        // ignore
      }
      root.__triBackInstance = null;
    }

    let payload;
    try {
      payload = JSON.parse(raw);
    } catch (_) {
      root.__triBackRaw = raw;
      root.textContent = "Invalid traversal payload.";
      return;
    }

    const elements = Array.isArray(payload && payload.elements)
      ? payload.elements
      : [];

    if (!elements.length) {
      root.__triBackRaw = raw;
      root.textContent = "No traversal data available.";
      return;
    }

    root.__triBackRaw = raw;
    root.setAttribute("data-rendered", "1");
    root.__triBackInstance = createTraversalInstance(root, payload);
    if (mountedRoots.indexOf(root) === -1) {
      mountedRoots.push(root);
    }
  }

  function boot() {
    pruneDetachedRoots();
    document.querySelectorAll(".traversal-debug[data-traversal]").forEach(function (el) {
      renderTraversalPanel(el);
    });
  }

  function startObserver() {
    boot();
    if (typeof MutationObserver !== "undefined" && document.body) {
      const obs = new MutationObserver(boot);
      obs.observe(document.body, {
        childList: true,
        subtree: true,
        attributes: true,
        attributeFilter: ["data-traversal"],
      });
    }
  }

  if (document.readyState === "loading") {
    document.addEventListener("DOMContentLoaded", startObserver);
  } else {
    startObserver();
  }
})();
