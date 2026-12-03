/** Unit checks for shared TriBackCy presentation kernel (Node). */
const path = require("path");
const assert = require("assert");

const TriBackCy = require(path.join(__dirname, "tri_back_cytoscape.js"));
const DigiMskCy = TriBackCy;

const short = TriBackCy.nodeMetrics("Condition", "Fracture");
const long = TriBackCy.nodeMetrics(
  "Condition",
  "Non-specific Mechanical Cause"
);
assert.ok(long.size > short.size, "long condition should be larger");
assert.ok(long.textMaxWidth > short.textMaxWidth);
assert.ok(long.size >= 90);
assert.strictEqual(DigiMskCy, TriBackCy, "legacy DigiMskCy alias");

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
assert.ok(style.some((r) => r.selector === "edge[confirmAgainst = 'yes']"));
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
const affirmed = arm3.find((r) => r.selector === "node[polarity = 'affirmed']");
const denied = arm3.find((r) => r.selector === "node[polarity = 'denied']");
const unknown = arm3.find(
  (r) => r.selector === "node[polarity = 'unknown'], node[polarity = '']"
);
const conditionRules = arm3.filter(
  (r) => r.selector === "node[nodeType = 'Condition']"
);
const arm3Condition = conditionRules[conditionRules.length - 1];
assert.strictEqual(affirmed.style["background-color"], "#bbf7d0");
assert.strictEqual(affirmed.style["background-opacity"], 0.5);
assert.strictEqual(affirmed.style.color, "#000000");
assert.strictEqual(affirmed.style["text-opacity"], 1);
assert.strictEqual(affirmed.style.opacity, 1);
assert.strictEqual(denied.style["background-color"], "#fecdd3");
assert.strictEqual(denied.style["background-opacity"], 0.5);
assert.strictEqual(denied.style.opacity, 1);
assert.strictEqual(unknown.style["background-color"], "#ffffff");
assert.strictEqual(unknown.style["background-opacity"], 1);
assert.strictEqual(arm3Condition.style["background-color"], "#dc2626");
assert.strictEqual(arm3Condition.style["background-opacity"], 0.5);
assert.strictEqual(arm3Condition.style.color, "#ffffff");
assert.ok(
  arm3.indexOf(arm3Condition) > arm3.indexOf(affirmed),
  "condition fill must follow polarity rules"
);
const dimmedRules = arm3.filter((r) => r.selector === "node[dimmed = 'yes']");
assert.strictEqual(dimmedRules[dimmedRules.length - 1].style.opacity, 1);
const edgeLabel = arm3.filter((r) =>
  String(r.selector).includes("edge[confirmAgainst = 'yes']")
);
const blackLabels = edgeLabel[edgeLabel.length - 1];
assert.strictEqual(blackLabels.style.color, "#000000");
assert.ok(
  arm3.indexOf(blackLabels) >
    arm3.findIndex((r) => r.selector === "edge[confirmAgainst = 'yes']")
);
const askRules = arm3.filter((r) => r.selector === "node[askTarget = 'yes']");
assert.strictEqual(askRules[askRules.length - 1].style["border-style"], "solid");

const roomy = TriBackCy.prepareElements(
  [{ data: { id: "c1", label: "Fracture", nodeType: "Condition" } }],
  { variant: "arm3" }
);
const plainFracture = TriBackCy.prepareElements([
  { data: { id: "c1", label: "Fracture", nodeType: "Condition" } },
]);
assert.ok(roomy[0].data.textMaxWidth > plainFracture[0].data.textMaxWidth);
assert.ok(roomy[0].data.size > plainFracture[0].data.size);

console.log("tri_back_cytoscape tests OK");
