/** Unit checks for shared TriBackCy presentation kernel (Node). */
const path = require("path");
const assert = require("assert");

const TriBackCy = require(path.join(__dirname, "tri_back_cytoscape.js"));

const short = TriBackCy.nodeMetrics("Condition", "Fracture");
const long = TriBackCy.nodeMetrics(
  "Condition",
  "Non-specific Mechanical Cause"
);
assert.ok(long.size > short.size, "long condition should be larger");
assert.ok(long.textMaxWidth > short.textMaxWidth);
assert.ok(long.size >= 90);

const prepared = TriBackCy.prepareElements([
  { data: { id: "c1", label: "Non-specific Mechanical Cause", nodeType: "Condition" } },
  { data: { id: "e1", source: "a", target: "b", label: "RISK_FACTOR_FOR" } },
]);
assert.strictEqual(prepared[0].data.size, long.size);
assert.ok(prepared[0].data.color);
assert.strictEqual(prepared[1].data.source, "a");

const els = TriBackCy.toElements({
  nodes: [{ id: "f1", name: "Age over 50", label: "Factor" }],
  edges: [{ id: "e1", source: "f1", target: "c1", type: "RISK_FACTOR_FOR" }],
});
assert.strictEqual(els.length, 2);
assert.ok(els[0].data.size);
assert.strictEqual(els[1].data.label, "RISK_FACTOR_FOR");

const style = TriBackCy.cytoscapeStyle();
const confirmAgainstRule = style.find(
  (r) => r.selector === "edge[confirmAgainst = 'yes']"
);
assert.ok(confirmAgainstRule);
assert.strictEqual(confirmAgainstRule.style["line-style"], "dashed");
assert.strictEqual(confirmAgainstRule.style["line-color"], undefined);
assert.strictEqual(confirmAgainstRule.style["target-arrow-color"], undefined);
assert.strictEqual(confirmAgainstRule.style.color, undefined);
assert.ok(style.some((r) => r.selector === "node[askTarget = 'yes']"));
assert.ok(style.some((r) => r.selector === "node[dimmed = 'yes']"));
const edgeRule = style.find((r) => r.selector === "edge");
assert.strictEqual(edgeRule.style["text-rotation"], "autorotate");
assert.strictEqual(edgeRule.style["text-background-opacity"], 0);
assert.strictEqual(edgeRule.style.color, "#334155");
assert.strictEqual(
  style.find((r) => r.selector === "node[dimmed = 'yes']").style.opacity,
  0.35
);

const arm3 = TriBackCy.cytoscapeStyle({
  variant: "arm3",
  conditionFontSize: 13,
  baseFontSize: 12,
});
const arm3Suffix = arm3.slice(style.length);
const affirmed = arm3Suffix.find((r) => r.selector === "node[polarity = 'affirmed']");
const denied = arm3Suffix.find((r) => r.selector === "node[polarity = 'denied']");
const mediator = arm3Suffix.find(
  (r) =>
    r.selector ===
    "node[polarity = 'mediator'], node[polarity = 'unknown'], node[polarity = '']"
);
const arm3Condition = arm3Suffix.find(
  (r) => r.selector === "node[nodeType = 'Condition']"
);
assert.ok(affirmed && denied && mediator && arm3Condition);
assert.strictEqual(affirmed.style["background-color"], "#86efac");
assert.strictEqual(affirmed.style["background-opacity"], 0.85);
assert.strictEqual(affirmed.style["border-color"], "#15803d");
assert.strictEqual(affirmed.style.color, "#000000");
assert.strictEqual(affirmed.style["text-opacity"], 1);
assert.strictEqual(affirmed.style.opacity, 1);

assert.strictEqual(denied.style["background-color"], "#fdba74");
assert.strictEqual(denied.style["background-opacity"], 0.85);
assert.strictEqual(denied.style["border-color"], "#c2410c");
assert.strictEqual(denied.style.color, "#000000");
assert.strictEqual(denied.style["text-opacity"], 1);
assert.strictEqual(denied.style.opacity, 1);

assert.strictEqual(mediator.style["background-color"], "#f1f5f9");
assert.strictEqual(mediator.style["background-opacity"], 1);
assert.strictEqual(mediator.style["border-color"], "#64748b");
assert.strictEqual(mediator.style.color, "#0f172a");
assert.strictEqual(mediator.style["text-opacity"], 1);
assert.strictEqual(mediator.style.opacity, 1);

assert.strictEqual(arm3Condition.style["background-color"], "#dc2626");
assert.strictEqual(arm3Condition.style["background-opacity"], 0.85);
assert.strictEqual(arm3Condition.style["border-color"], "#7f1d1d");
assert.strictEqual(arm3Condition.style.color, "#ffffff");
assert.ok(
  arm3.indexOf(arm3Condition) > arm3.indexOf(affirmed),
  "condition fill must follow polarity rules"
);

const edgeLabelRule = arm3Suffix.find((r) =>
  String(r.selector).includes("edge[confirmAgainst = 'yes']")
);
assert.ok(edgeLabelRule);
assert.strictEqual(edgeLabelRule.style.color, "#000000");
assert.ok(
  arm3.indexOf(edgeLabelRule) >
    arm3.findIndex((r) => r.selector === "edge[confirmAgainst = 'yes']")
);

const activeNodeRule = arm3Suffix.find((r) => r.selector === "node[active = 'yes']");
assert.ok(activeNodeRule);
assert.strictEqual(activeNodeRule.style["border-color"], "#0f172a");

assert.ok(
  !arm3Suffix.some((r) => String(r.selector).includes("askTarget")),
  "arm3 suffix must not include askTarget rules"
);

const otherFactor = arm3Suffix.find(
  (r) => r.selector === "node[scope = 'other'][nodeType = 'Factor']"
);
const otherCondition = arm3Suffix.find(
  (r) => r.selector === "node[scope = 'other'][nodeType = 'Condition']"
);
const otherEdge = arm3Suffix.find((r) => r.selector === "edge[scope = 'other']");
const replayPendingCond = arm3Suffix.find(
  (r) => r.selector === "node[replayPending = 'yes'][nodeType = 'Condition']"
);
const replayPendingEdge = arm3Suffix.find(
  (r) => r.selector === "edge[replayPending = 'yes']"
);
const previewNode = arm3Suffix.find((r) => r.selector === "node[preview = 'yes']");
const previewEdge = arm3Suffix.find((r) => r.selector === "edge[preview = 'yes']");
const turnLabelRule = arm3Suffix.find(
  (r) => r.selector === "node[nodeType = 'TurnLabel']"
);
const focusNodeRule = arm3Suffix.find((r) => r.selector === "node[focus = 'yes']");
const focusEdgeRule = arm3Suffix.find((r) => r.selector === "edge[focus = 'yes']");
const dimmedNodeRule = arm3Suffix.find((r) => r.selector === "node[dimmed = 'yes']");
const dimmedEdgeRule = arm3Suffix.find((r) => r.selector === "edge[dimmed = 'yes']");

assert.ok(otherFactor && otherCondition && otherEdge, "scope='other' rules must exist");
assert.ok(
  arm3.indexOf(affirmed) > arm3.indexOf(otherFactor) &&
    arm3.indexOf(denied) > arm3.indexOf(otherFactor),
  "affirmed/denied polarity rules must override scope='other' on factors"
);
assert.ok(
  arm3.indexOf(otherCondition) > arm3.indexOf(arm3Condition),
  "scope='other' Condition must follow concluded Condition rule"
);
assert.strictEqual(otherFactor.style["background-color"], "#e2e8f0");
assert.strictEqual(otherCondition.style["background-color"], "#cbd5e1");
assert.strictEqual(otherCondition.style["text-outline-width"], 0);
assert.strictEqual(otherEdge.style["line-color"], "#cbd5e1");
assert.ok(replayPendingCond && replayPendingEdge, "replayPending rules must exist");
assert.strictEqual(replayPendingCond.style["background-color"], "#cbd5e1");
assert.strictEqual(replayPendingCond.style["text-outline-width"], 0);
assert.strictEqual(replayPendingEdge.style["line-color"], "#cbd5e1");

assert.ok(previewNode && previewEdge, "neighborhood preview rules must exist");
assert.strictEqual(previewNode.style["background-color"], "#f1f5f9");
assert.strictEqual(previewNode.style["border-color"], "#cbd5e1");
assert.strictEqual(previewNode.style.events, "no");
assert.strictEqual(previewEdge.style["line-style"], "dotted");
assert.strictEqual(previewEdge.style.events, "no");
assert.ok(
  arm3.indexOf(previewNode) > arm3.indexOf(denied),
  "preview node rule must follow polarity rules"
);

assert.ok(turnLabelRule, "TurnLabel style rule must exist");
assert.strictEqual(turnLabelRule.style.events, "no");

assert.ok(focusNodeRule && focusEdgeRule, "focus highlight rules must exist");
assert.strictEqual(focusNodeRule.style["border-color"], "#1d4ed8");
assert.strictEqual(focusEdgeRule.style["line-color"], "#1d4ed8");

assert.ok(dimmedNodeRule && dimmedEdgeRule, "interactive dimming rules must exist");
assert.strictEqual(dimmedNodeRule.style.opacity, 0.22);
assert.strictEqual(dimmedEdgeRule.style.opacity, 0.18);
assert.ok(
  arm3.indexOf(dimmedNodeRule) > arm3.indexOf(previewNode),
  "dimmed rules must override scope/polarity/preview rules"
);

const roomy = TriBackCy.prepareElements(
  [
    {
      data: {
        id: "c1",
        label: "Fracture",
        nodeType: "Condition",
        scope: "concluded",
        citations: [{ chunk_id: "r_1" }],
        firstTurn: 3,
      },
    },
    { data: { id: "tl_1", label: "Turn 1", nodeType: "TurnLabel" } },
  ],
  { variant: "arm3" }
);
const plainFracture = TriBackCy.prepareElements([
  { data: { id: "c1", label: "Fracture", nodeType: "Condition" } },
]);
assert.ok(roomy[0].data.textMaxWidth > plainFracture[0].data.textMaxWidth);
assert.ok(roomy[0].data.size > plainFracture[0].data.size);
assert.strictEqual(roomy[0].data.scope, "concluded");
assert.strictEqual(roomy[0].data.firstTurn, 3);
assert.strictEqual(roomy[0].data.citations.length, 1);
assert.strictEqual(roomy[1].data.size, 24);

console.log("tri_back_cytoscape tests OK");
