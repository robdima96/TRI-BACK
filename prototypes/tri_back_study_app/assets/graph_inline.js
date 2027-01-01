/* Study Arm 3 & Evaluation: Interactive GraphRAG traversal panel.
 * Renders the grouped radial knowledge-graph view with click-to-expand gray
 * condition neighborhoods, zoom controls, and a clickable Evidence & DOI
 * Inspector Drawer.
 *
 * Presentation kernel: shared TriBackCy (colors, metrics, stylesheet, prepareElements).
 *
 * Archived Tree (turn-by-turn narrowing) and Replay (step-by-step scrubber)
 * views are preserved in prototypes/tri_back_study_app/archive/graph_inline_multiview.js.
 */
(function () {
  "use strict";

  // Archived multi-view style registry (see archive/graph_inline_multiview.js):
  // const VALID_STYLES = { basic: true, tree: true, replay: true };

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
   * Grouped Radial Layout.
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

  // Archived: computeTimelineMeta and computeTreeLayout moved to
  // prototypes/tri_back_study_app/archive/graph_inline_multiview.js.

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
    const hasOtherPaths =
      Boolean(payload && payload.hasOtherPaths) ||
      allElements.some(function (el) {
        return el && el.data && !el.data.source && el.data.scope === "other";
      });
    const hasMediators = Boolean(payload && payload.hasMediators);

    const state = {
      selectedId: null,
      expandedConditionId: null,
      cy: null,
      destroyed: false,
    };

    const otherLegendHtml = hasOtherPaths
      ? '<span class="legend-item"><span class="legend-swatch legend-other"></span>Other screened paths</span>'
      : "";
    const mediatorLegendHtml = hasMediators
      ? '<span class="legend-item"><span class="legend-swatch legend-mediator"></span>Pathway mediator</span>'
      : "";

    // Archived view-mode switcher (Basic / Tree / Replay) and step-by-step
    // replay bar are preserved in archive/graph_inline_multiview.js.
    root.innerHTML =
      '<div class="traversal-panel">' +
      '  <div class="traversal-toolbar">' +
      '    <div class="traversal-legend">' +
      '      <span class="legend-item"><span class="legend-swatch legend-condition"></span>Closest symptom match</span>' +
      '      <span class="legend-item"><span class="legend-swatch legend-affirmed"></span>Affirmed</span>' +
      '      <span class="legend-item"><span class="legend-swatch legend-asked"></span>Uncertain</span>' +
      '      <span class="legend-item"><span class="legend-swatch legend-denied"></span>Asked &amp; denied</span>' +
      otherLegendHtml +
      mediatorLegendHtml +
      "    </div>" +
      '    <div class="traversal-zoom-group" aria-label="Zoom controls">' +
      '      <button type="button" class="traversal-zoom-btn" data-zoom="in" title="Zoom in">+</button>' +
      '      <button type="button" class="traversal-zoom-btn" data-zoom="out" title="Zoom out">&minus;</button>' +
      '      <button type="button" class="traversal-zoom-btn" data-zoom="reset" title="Reset view">Reset</button>' +
      "    </div>" +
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
      const baseAngle =
        Math.hypot(condPos.x, condPos.y) > 10
          ? Math.atan2(condPos.y, condPos.x)
          : -Math.PI / 2;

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
      clearFocusAndDimming();
      setInspectorHint();
    }

    function highlightNeighborhood(ele) {
      if (!state.cy || !ele || ele.empty()) return;
      state.cy.batch(function () {
        state.cy.elements().forEach(function (item) {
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
        const scopeBadge = scopeIsOther
          ? '<span class="status-pill other">Screened alternative</span>'
          : '<span class="status-pill concluded">Closest symptom match</span>';

        const intro = scopeIsOther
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
          const cls = other.data("scope") === "other" ? "other" : "concluded";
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
              const cls = next.data("scope") === "other" ? "other" : "concluded";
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

    function mountView() {
      state.selectedId = null;
      state.expandedConditionId = null;
      setInspectorHint();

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
      // Archived layout switch (Tree / Replay) — see archive/graph_inline_multiview.js:
      // const positioned = state.style === "tree" ? computeTreeLayout(prepared, timelineMeta) : computeRadialLayout(prepared);
      const positioned = computeRadialLayout(prepared);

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

      fitGraph(cy, cy.elements());
    }

    // Delegated click handler inside this panel (cleaned up on destroy)
    function onRootClick(evt) {
      const target = evt.target;
      if (!target || typeof target.closest !== "function") return;

      // Archived [data-style] and [data-replay] click handlers live in
      // archive/graph_inline_multiview.js.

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
          fitGraph(state.cy, state.cy.elements(":visible"));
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
      if (state.cy) {
        try {
          state.cy.destroy();
        } catch (_) {
          // ignore
        }
        state.cy = null;
      }
    }

    mountView();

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
