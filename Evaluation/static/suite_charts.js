(function () {
  var dataNode = document.getElementById("suite-data");
  if (!dataNode) return;
  var data;
  try {
    data = JSON.parse(dataNode.textContent || "{}");
  } catch (err) {
    return;
  }

  var style = getComputedStyle(document.documentElement);
  var ink = style.getPropertyValue("--ink").trim() || "#1c1b19";
  var muted = style.getPropertyValue("--muted").trim() || "#5c574f";
  var line = style.getPropertyValue("--line").trim() || "#d7d0c4";
  var bot = style.getPropertyValue("--bot").trim() || "#1f3a5f";
  var patient = style.getPropertyValue("--accent").trim() || "#0b6e4f";
  var soft = style.getPropertyValue("--bot-soft").trim() || "#e4ebf5";
  var ns = "http://www.w3.org/2000/svg";

  function svgEl(name, attrs) {
    var node = document.createElementNS(ns, name);
    Object.keys(attrs || {}).forEach(function (key) {
      node.setAttribute(key, String(attrs[key]));
    });
    return node;
  }

  function empty(host, message) {
    host.textContent = message;
  }

  function mount(host, width, height) {
    host.textContent = "";
    var svg = svgEl("svg", {
      viewBox: "0 0 " + width + " " + height,
      width: width,
      height: height,
      role: "img",
    });
    host.appendChild(svg);
    return svg;
  }

  function drawTask(host, task) {
    if (!task || !task.matrix || !task.matrix.length) {
      empty(host, "No finished dialogues.");
      return;
    }
    var rows = task.row_labels || [];
    var cols = task.column_labels || [];
    var matrix = task.matrix;
    var cell = 44;
    var labelW = 118;
    var labelH = 78;
    var width = labelW + cols.length * cell + 72;
    var height = labelH + rows.length * cell + 8;
    var maxCount = 0;
    matrix.forEach(function (row) {
      row.forEach(function (count) {
        if (count > maxCount) maxCount = count;
      });
    });
    var svg = mount(host, width, height);
    cols.forEach(function (label, index) {
      var x = labelW + index * cell + cell / 2;
      var y = labelH - 8;
      var text = svgEl("text", {
        x: x,
        y: y,
        "text-anchor": "start",
        fill: muted,
        "font-size": 11,
        transform: "rotate(-55 " + x + " " + y + ")",
      });
      text.textContent = label;
      svg.appendChild(text);
    });
    rows.forEach(function (label, rowIndex) {
      var text = svgEl("text", {
        x: labelW - 6,
        y: labelH + rowIndex * cell + cell / 2 + 4,
        "text-anchor": "end",
        fill: ink,
        "font-size": 11,
      });
      text.textContent = label;
      svg.appendChild(text);
      (matrix[rowIndex] || []).forEach(function (count, colIndex) {
        var shade = maxCount ? 0.15 + 0.85 * (count / maxCount) : 0.15;
        var rect = svgEl("rect", {
          x: labelW + colIndex * cell + 2,
          y: labelH + rowIndex * cell + 2,
          width: cell - 4,
          height: cell - 4,
          rx: 4,
          fill: bot,
          "fill-opacity": count ? shade.toFixed(3) : "0.08",
          stroke: line,
        });
        svg.appendChild(rect);
        var countText = svgEl("text", {
          x: labelW + colIndex * cell + cell / 2,
          y: labelH + rowIndex * cell + cell / 2 + 4,
          "text-anchor": "middle",
          fill: ink,
          "font-size": 12,
        });
        countText.textContent = String(count);
        svg.appendChild(countText);
      });
    });

    if (!task.classes || !task.classes.length) return;
    var barTop = height + 18;
    var barH = 14;
    var barW = Math.max(160, width - labelW);
    var chartH = barTop + task.classes.length * (barH + 8);
    svg.setAttribute("viewBox", "0 0 " + width + " " + chartH);
    svg.setAttribute("height", chartH);
    task.classes.forEach(function (row, index) {
      var y = barTop + index * (barH + 8);
      var name = svgEl("text", {
        x: labelW - 6,
        y: y + 11,
        "text-anchor": "end",
        fill: ink,
        "font-size": 11,
      });
      name.textContent = row.label;
      svg.appendChild(name);
      svg.appendChild(svgEl("rect", {
        x: labelW,
        y: y,
        width: barW,
        height: barH,
        rx: 3,
        fill: soft,
      }));
      svg.appendChild(svgEl("rect", {
        x: labelW,
        y: y,
        width: Math.max(0, barW * (row.f1 || 0)),
        height: barH,
        rx: 3,
        fill: bot,
      }));
    });
  }

  function histogram(host, values, integer) {
    if (!values || !values.length) {
      empty(host, "No dialogues.");
      return;
    }
    var min = Math.min.apply(null, values);
    var max = Math.max.apply(null, values);
    var widthSize;
    var start;
    var count;
    if (integer && max - min <= 16) {
      start = Math.floor(min);
      var end = Math.ceil(max);
      widthSize = 1;
      count = Math.max(1, end - start + 1);
    } else {
      count = Math.min(8, Math.max(1, values.length));
      widthSize = max === min ? 1 : (max - min) / count;
      start = min;
      if (max === min) count = 1;
    }
    var counts = [];
    var i;
    for (i = 0; i < count; i += 1) counts.push(0);
    values.forEach(function (value) {
      var index = widthSize === 0 ? 0 : Math.floor((value - start) / widthSize);
      if (index >= count) index = count - 1;
      if (index < 0) index = 0;
      counts[index] += 1;
    });
    var peak = Math.max.apply(null, counts.concat([1]));
    var plotW = 280;
    var plotH = 110;
    var padL = 28;
    var padB = 22;
    var svg = mount(host, padL + plotW + 8, plotH + padB + 8);
    var barW = plotW / count;
    counts.forEach(function (n, index) {
      var h = (n / peak) * plotH;
      svg.appendChild(svgEl("rect", {
        x: padL + index * barW + 1,
        y: 8 + plotH - h,
        width: Math.max(1, barW - 2),
        height: h,
        fill: bot,
        "fill-opacity": "0.85",
      }));
    });
    var mean = values.reduce(function (sum, value) { return sum + value; }, 0) / values.length;
    var meanX = padL + ((mean - start) / (widthSize * count)) * plotW;
    if (count === 1) meanX = padL + plotW / 2;
    svg.appendChild(svgEl("line", {
      x1: meanX,
      x2: meanX,
      y1: 4,
      y2: 8 + plotH,
      stroke: patient,
      "stroke-width": 2,
    }));
    var caption = svgEl("text", {
      x: meanX + 4,
      y: 14,
      fill: patient,
      "font-size": 10,
    });
    caption.textContent = "mean";
    svg.appendChild(caption);
  }

  var condition = document.querySelector("#suite-condition .suite-plot");
  var disposition = document.querySelector("#suite-disposition .suite-plot");
  var questions = document.querySelector("#suite-questions .suite-plot");
  var duration = document.querySelector("#suite-duration .suite-plot");
  var tokens = document.querySelector("#suite-tokens .suite-plot");
  if (condition) drawTask(condition, data.condition);
  if (disposition) drawTask(disposition, data.disposition);
  if (questions) histogram(questions, (data.questions || {}).values || [], true);
  if (duration) histogram(duration, (data.duration_sec || {}).values || [], false);
  if (tokens) histogram(tokens, (data.tokens || {}).values || [], false);
})();
