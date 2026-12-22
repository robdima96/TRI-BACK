(function () {
  "use strict";

  // Case table filtering & search
  var caseTable = document.getElementById("case-table");
  if (!caseTable) return;

  var rows = Array.prototype.slice.call(caseTable.querySelectorAll("tbody tr"));
  var searchInput = document.getElementById("case-search");
  var filterButtons = Array.prototype.slice.call(
    document.querySelectorAll("[data-case-filter], [data-filter]")
  );
  var countBadge = document.getElementById("case-filter-count");
  var activeFilter = "all";

  function applyFilters() {
    var q = (searchInput ? searchInput.value : "").trim().toLowerCase();
    var shown = 0;
    rows.forEach(function (tr) {
      var condStatus = tr.getAttribute("data-cond-status") || "";
      var dispStatus = tr.getAttribute("data-disp-status") || "";
      var railInvolved = tr.getAttribute("data-rail-involved") === "1";
      var text = (tr.getAttribute("data-search") || tr.textContent || "").toLowerCase();
      var matchFilter = true;
      if (activeFilter === "cond_mismatch") {
        matchFilter = condStatus === "mismatch" || condStatus === "declined";
      } else if (activeFilter === "disp_mismatch") {
        matchFilter =
          dispStatus === "over_triage" ||
          dispStatus === "under_triage" ||
          dispStatus === "mismatch" ||
          dispStatus === "declined";
      } else if (activeFilter === "under_triage") {
        matchFilter = dispStatus === "under_triage";
      } else if (activeFilter === "incomplete") {
        matchFilter =
          condStatus === "incomplete" ||
          condStatus === "declined" ||
          dispStatus === "incomplete" ||
          dispStatus === "declined";
      } else if (activeFilter === "rail_involved") {
        matchFilter = railInvolved;
      }
      var matchSearch = !q || text.indexOf(q) !== -1;
      var visible = matchFilter && matchSearch;
      tr.style.display = visible ? "" : "none";
      if (visible) shown += 1;
    });
    if (countBadge) {
      countBadge.textContent = shown + " of " + rows.length + " shown";
    }
  }

  filterButtons.forEach(function (btn) {
    btn.addEventListener("click", function () {
      activeFilter =
        btn.getAttribute("data-case-filter") || btn.getAttribute("data-filter") || "all";
      filterButtons.forEach(function (b) {
        b.classList.toggle("on", b === btn);
      });
      applyFilters();
    });
  });
  if (searchInput) {
    searchInput.addEventListener("input", applyFilters);
  }
  applyFilters();
})();
