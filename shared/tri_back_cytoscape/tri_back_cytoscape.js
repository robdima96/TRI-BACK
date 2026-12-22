/**
 * TRI-BACK shared Cytoscape presentation kernel.
 *
 * Style, colors, label→size metrics, and element mapping only.
 * Study Arm 3 orchestration and Neo4j explorer chrome stay in their apps.
 *
 * Source of truth: shared/tri_back_cytoscape/tri_back_cytoscape.js
 * Sync copies into study assets + Graphs/app public via scripts/sync_tri_back_cytoscape.py
 *
 * Global: window.TriBackCy
 */
(function (global) {
  "use strict";

  const NODE_COLORS = {
    Factor: { background: "#2563eb", border: "#1d4ed8", text: "#ffffff" },
    Condition: { background: "#1e40af", border: "#1e3a8a", text: "#ffffff" },
    Chunk: { background: "#dbeafe", border: "#60a5fa", text: "#1e3a8a" },
  };

  /**
   * @param {string} nodeType Factor | Condition | Chunk
   * @param {string} name Display label
   * @param {boolean} [roomy] Wider boxes so Arm 3 labels fit inside the shape
   * @returns {{ size: number, textMaxWidth: number }}
   */
  function nodeMetrics(nodeType, name, roomy) {
    const text = String(name || nodeType || "").trim() || String(nodeType || "Node");
    const n = text.length;
    if (nodeType === "TurnLabel") {
      return { size: 24, textMaxWidth: 140 };
    }
    if (nodeType === "Chunk") {
      return { size: 44, textMaxWidth: 40 };
    }
    let base;
    let perChar;
    let minS;
    let maxS;
    let widthRatio;
    if (nodeType === "Condition") {
      base = roomy ? 120 : 56;
      perChar = roomy ? 3.4 : 2.2;
      minS = roomy ? 120 : 56;
      maxS = roomy ? 200 : 120;
      widthRatio = roomy ? 0.7 : 0.58;
    } else {
      base = roomy ? 110 : 44;
      perChar = roomy ? 2.6 : 1.8;
      minS = roomy ? 110 : 42;
      maxS = roomy ? 170 : 100;
      widthRatio = roomy ? 0.88 : 0.72;
    }
    let size = Math.round(base + Math.max(0, n - 8) * perChar);
    size = Math.max(minS, Math.min(maxS, size));
    const textMaxWidth = Math.max(roomy ? 72 : 36, Math.round(size * widthRatio));
    return { size, textMaxWidth };
  }

  function colorsFor(nodeType) {
    return NODE_COLORS[nodeType] || NODE_COLORS.Factor;
  }

  /**
   * Cytoscape stylesheet shared by study Arm 3 and the Neo4j explorer.
   * Pass variant "arm3" for the study subgraph (polarity fills, red condition,
   * black relationship labels). The explorer omits that variant.
   * @param {{ edgeWidth?: number, conditionFontSize?: number, baseFontSize?: number, variant?: string }} [opts]
   */
  function cytoscapeStyle(opts) {
    const edgeWidth = (opts && opts.edgeWidth) || 2;
    const conditionFontSize = (opts && opts.conditionFontSize) || 8;
    const baseFontSize = (opts && opts.baseFontSize) || 9;
    const arm3 = Boolean(opts && opts.variant === "arm3");
    const style = [
      {
        selector: "node",
        style: {
          label: "data(label)",
          "text-valign": "center",
          "text-halign": "center",
          "text-margin-x": 0,
          "text-margin-y": 0,
          "text-justification": "center",
          "text-wrap": "wrap",
          "text-max-width": "data(textMaxWidth)",
          "font-size": baseFontSize,
          "font-weight": 600,
          "line-height": 1.1,
          "background-color": "data(color)",
          "border-color": "data(borderColor)",
          "border-width": 2,
          color: "data(textColor)",
          width: "data(size)",
          height: "data(size)",
        },
      },
      {
        selector: "node[nodeType = 'Chunk']",
        style: {
          shape: "round-rectangle",
          width: "data(size)",
          height: "data(size)",
          "font-size": 8,
          "text-max-width": "data(textMaxWidth)",
        },
      },
      {
        selector: "node[nodeType = 'Condition']",
        style: {
          shape: "diamond",
          width: "data(size)",
          height: "data(size)",
          "font-size": conditionFontSize,
          "text-max-width": "data(textMaxWidth)",
        },
      },
      {
        selector: "node:selected",
        style: { "border-width": 4, "border-color": "#0f172a" },
      },
      {
        selector: "edge",
        style: {
          width: edgeWidth,
          "line-color": "#94a3b8",
          "target-arrow-color": "#94a3b8",
          "target-arrow-shape": "triangle",
          "curve-style": "bezier",
          label: "data(label)",
          "font-size": 8,
          color: "#334155",
          "text-rotation": "autorotate",
          "text-margin-y": -6,
          "text-wrap": "none",
          "text-background-opacity": 0,
          "text-outline-width": 0,
        },
      },
      {
        selector: "edge:selected",
        style: {
          width: Math.max(3, edgeWidth + 1),
          "line-color": "#1d4ed8",
          "target-arrow-color": "#1d4ed8",
          color: "#1e40af",
        },
      },
      {
        selector: "node[highlighted = 'yes']",
        style: { "border-width": 4, "border-color": "#f59e0b" },
      },
      {
        selector: "edge[highlighted = 'yes']",
        style: { width: 4, "line-color": "#f59e0b" },
      },
      {
        selector: "node[dimmed = 'yes']",
        style: { opacity: 0.35 },
      },
      {
        selector: "node[askTarget = 'yes']",
        style: {
          "border-width": 4,
          "border-style": "dashed",
          "border-color": "#f59e0b",
        },
      },
      {
        selector: "edge[confirmAgainst = 'yes']",
        style: {
          "line-style": "dashed",
        },
      },
      {
        selector: "node[active = 'yes']",
        style: { "border-width": 5, "border-color": "#0f172a" },
      },
      {
        selector: "edge[active = 'yes']",
        style: {
          width: 5,
          "line-color": "#1d4ed8",
          "target-arrow-color": "#1d4ed8",
        },
      },
    ];
    if (!arm3) return style;

    const opaqueText = {
      "text-opacity": 1,
      opacity: 1,
    };
    style.push(
      {
        selector: "node[scope = 'other'][nodeType = 'Factor']",
        style: {
          "background-color": "#e2e8f0",
          "background-opacity": 0.92,
          "border-color": "#94a3b8",
          "border-width": 2,
          "border-style": "solid",
          color: "#334155",
          ...opaqueText,
        },
      },
      {
        selector: "node[polarity = 'mediator'], node[polarity = 'unknown'], node[polarity = '']",
        style: {
          "background-color": "#f1f5f9",
          "background-opacity": 1,
          "border-color": "#64748b",
          "border-width": 2,
          "border-style": "solid",
          color: "#0f172a",
          ...opaqueText,
        },
      },
      {
        selector: "node[polarity = 'affirmed']",
        style: {
          "background-color": "#86efac",
          "background-opacity": 0.85,
          "border-color": "#15803d",
          "border-width": 2,
          "border-style": "solid",
          color: "#000000",
          ...opaqueText,
        },
      },
      {
        selector: "node[polarity = 'denied']",
        style: {
          "background-color": "#fdba74",
          "background-opacity": 0.85,
          "border-color": "#c2410c",
          "border-width": 2,
          "border-style": "solid",
          color: "#000000",
          ...opaqueText,
        },
      },
      {
        selector: "node[polarity = 'asked']",
        style: {
          "background-color": "#e0f2fe",
          "background-opacity": 0.9,
          "border-color": "#0284c7",
          "border-width": 2,
          "border-style": "solid",
          color: "#0f172a",
          ...opaqueText,
        },
      },
      {
        selector: "node[nodeType = 'Condition']",
        style: {
          "background-color": "#dc2626",
          "background-opacity": 0.85,
          "border-color": "#7f1d1d",
          "border-width": 2,
          "border-style": "solid",
          color: "#ffffff",
          "text-outline-width": 2,
          "text-outline-color": "#000000",
          "text-outline-opacity": 1,
          ...opaqueText,
        },
      },
      {
        selector: "edge, edge:selected, edge[confirmAgainst = 'yes'], edge[active = 'yes']",
        style: {
          color: "#000000",
          "text-opacity": 1,
        },
      },
      {
        selector: "node[scope = 'other'][nodeType = 'Condition']",
        style: {
          "background-color": "#cbd5e1",
          "background-opacity": 0.92,
          "border-color": "#64748b",
          "border-width": 2,
          "border-style": "solid",
          color: "#0f172a",
          "text-outline-width": 0,
          ...opaqueText,
        },
      },
      {
        selector: "edge[scope = 'other']",
        style: {
          "line-color": "#cbd5e1",
          "target-arrow-color": "#cbd5e1",
          color: "#64748b",
          "text-opacity": 0.9,
          width: 1.5,
        },
      },
      {
        selector: "node[replayPending = 'yes'][nodeType = 'Condition']",
        style: {
          "background-color": "#cbd5e1",
          "background-opacity": 0.92,
          "border-color": "#64748b",
          "border-width": 2,
          "border-style": "solid",
          color: "#0f172a",
          "text-outline-width": 0,
          ...opaqueText,
        },
      },
      {
        selector: "edge[replayPending = 'yes']",
        style: {
          "line-color": "#cbd5e1",
          "target-arrow-color": "#cbd5e1",
          color: "#64748b",
          "text-opacity": 0.9,
          width: 1.5,
        },
      },
      {
        selector: "node[preview = 'yes']",
        style: {
          "background-color": "#f1f5f9",
          "background-opacity": 0.92,
          "border-color": "#cbd5e1",
          "border-width": 1.5,
          "border-style": "solid",
          color: "#64748b",
          "text-outline-width": 0,
          events: "no",
          ...opaqueText,
        },
      },
      {
        selector: "edge[preview = 'yes']",
        style: {
          "line-style": "dotted",
          "line-color": "#cbd5e1",
          "target-arrow-color": "#cbd5e1",
          color: "#94a3b8",
          "text-opacity": 0.85,
          width: 1.5,
          events: "no",
        },
      },
      {
        selector: "node[nodeType = 'TurnLabel']",
        style: {
          shape: "rectangle",
          "background-color": "#ffffff",
          "background-opacity": 0,
          "border-width": 0,
          "border-opacity": 0,
          color: "#475569",
          "font-size": 11,
          "font-weight": 700,
          "text-valign": "center",
          "text-halign": "center",
          "text-wrap": "none",
          "text-max-width": 140,
          width: 96,
          height: 24,
          events: "no",
        },
      },
      {
        selector: "node[active = 'yes']",
        style: {
          "border-width": 5,
          "border-style": "solid",
          "border-color": "#0f172a",
        },
      },
      {
        selector: "edge[active = 'yes']",
        style: {
          width: 5,
          "line-color": "#1d4ed8",
          "target-arrow-color": "#1d4ed8",
        },
      },
      {
        selector: "node[focus = 'yes']",
        style: {
          "border-width": 4,
          "border-style": "solid",
          "border-color": "#1d4ed8",
          "z-index": 20,
        },
      },
      {
        selector: "edge[focus = 'yes']",
        style: {
          width: 3.5,
          "line-color": "#1d4ed8",
          "target-arrow-color": "#1d4ed8",
          color: "#1e3a8a",
          "text-opacity": 1,
          "z-index": 15,
        },
      },
      {
        selector: "node[dimmed = 'yes']",
        style: {
          opacity: 0.22,
        },
      },
      {
        selector: "edge[dimmed = 'yes']",
        style: {
          opacity: 0.18,
        },
      }
    );
    return style;
  }

  function truncate(text, max) {
    const s = String(text || "");
    if (s.length <= max) return s;
    return `${s.slice(0, max - 1)}…`;
  }

  /**
   * Build Cytoscape elements from a neutral graph schema.
   * @param {{ nodes: Array<{id:string,name:string,label:string}>, edges: Array<{id:string,source:string,target:string,type:string}>, options?: { truncateChunk?: number } }} graph
   */
  function toElements(graph) {
    const nodesIn = (graph && graph.nodes) || [];
    const edgesIn = (graph && graph.edges) || [];
    const truncateChunk =
      graph && graph.options && graph.options.truncateChunk != null
        ? graph.options.truncateChunk
        : 40;

    const nodes = nodesIn.map((node) => {
      const nodeType = node.label || "Factor";
      const displayLabel =
        nodeType === "Chunk" ? truncate(node.name, truncateChunk) : node.name;
      const metrics = nodeMetrics(nodeType, displayLabel);
      const colors = colorsFor(nodeType);
      return {
        data: {
          id: node.id,
          label: displayLabel,
          fullLabel: node.name,
          nodeType,
          color: colors.background,
          borderColor: colors.border,
          textColor: colors.text,
          size: metrics.size,
          textMaxWidth: metrics.textMaxWidth,
        },
      };
    });

    const edges = edgesIn.map((edge) => ({
      data: {
        id: edge.id,
        source: edge.source,
        target: edge.target,
        label: edge.type,
        edgeType: edge.type,
      },
    }));

    return nodes.concat(edges);
  }

  /**
   * Enrich study/traversal Cytoscape elements that already have
   * data.label + data.nodeType (and optional highlight flags).
   * Fills colors, size, and textMaxWidth from the shared metrics.
   */
  function prepareElements(elements, opts) {
    const list = elements || [];
    const roomy = Boolean(opts && opts.variant === "arm3");
    return list.map((el) => {
      const data = (el && el.data) || {};
      if (data.source && data.target) {
        return {
          ...el,
          data: {
            ...data,
            focus: "no",
            dimmed: "no",
            replayPending: "no",
          },
        };
      }
      const nodeType = data.nodeType || "Factor";
      if (nodeType === "TurnLabel") {
        return {
          ...el,
          data: {
            ...data,
            nodeType: "TurnLabel",
            color: "transparent",
            borderColor: "transparent",
            textColor: "#475569",
            size: 24,
            textMaxWidth: 140,
            focus: "no",
            dimmed: "no",
            replayPending: "no",
          },
        };
      }
      const name = data.label || data.fullLabel || nodeType;
      const metrics = nodeMetrics(nodeType, name, roomy);
      const colors = colorsFor(nodeType);
      return {
        ...el,
        data: {
          ...data,
          color: colors.background,
          borderColor: colors.border,
          textColor: colors.text,
          size: metrics.size,
          textMaxWidth: metrics.textMaxWidth,
          focus: "no",
          dimmed: "no",
          replayPending: "no",
        },
      };
    });
  }

  const api = {
    NODE_COLORS,
    nodeMetrics,
    colorsFor,
    cytoscapeStyle,
    toElements,
    prepareElements,
    truncate,
  };

  global.TriBackCy = api;
  if (typeof module !== "undefined" && module.exports) {
    module.exports = api;
  }
})(typeof window !== "undefined" ? window : globalThis);
