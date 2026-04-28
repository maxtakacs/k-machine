(() => {
  const copyPicksRoot = document.querySelector("[data-copy-picks-root]");
  if (copyPicksRoot) {
    const copyButton = copyPicksRoot.querySelector("[data-copy-picks-button]");
    const toggleButton = copyPicksRoot.querySelector("[data-copy-picks-toggle]");
    const panel = document.querySelector("[data-copy-picks-panel]");
    const originalButtonText = copyButton ? copyButton.textContent : "";

    const setPanelOpen = (open) => {
      if (!toggleButton || !panel) return;
      toggleButton.setAttribute("aria-expanded", open ? "true" : "false");
      toggleButton.textContent = open ? "▴" : "▾";
      panel.hidden = !open;
    };

    const revealFallbackToggle = () => {
      if (!toggleButton) return;
      toggleButton.hidden = false;
      if (!toggleButton.dataset.bound) {
        toggleButton.dataset.bound = "1";
        toggleButton.addEventListener("click", () => {
          const expanded = toggleButton.getAttribute("aria-expanded") === "true";
          setPanelOpen(!expanded);
        });
      }
    };

    const setCopyFeedback = (label) => {
      if (!copyButton) return;
      copyButton.textContent = label;
      window.setTimeout(() => {
        copyButton.textContent = originalButtonText;
      }, 1800);
    };

    const fallbackCopy = async (text) => {
      const helper = document.createElement("textarea");
      helper.value = text;
      helper.setAttribute("readonly", "");
      helper.style.position = "absolute";
      helper.style.left = "-9999px";
      document.body.appendChild(helper);
      helper.select();
      helper.setSelectionRange(0, helper.value.length);
      const copied = document.execCommand("copy");
      document.body.removeChild(helper);
      if (!copied) {
        throw new Error("copy failed");
      }
    };

    if (copyButton) {
      copyButton.addEventListener("click", async () => {
        const text = copyButton.dataset.copyPicksText || "";
        revealFallbackToggle();
        try {
          if (navigator.clipboard && navigator.clipboard.writeText) {
            await navigator.clipboard.writeText(text);
          } else {
            await fallbackCopy(text);
          }
          setCopyFeedback("Copied");
        } catch (_error) {
          setPanelOpen(true);
          setCopyFeedback("Copy failed");
        }
      });
    }
  }

  const projectionTable = document.querySelector(".slate-table[data-line-discrepancy-sort]");
  if (projectionTable && projectionTable.dataset.lineDiscrepancySort === "1") {
    const projectionBody = projectionTable.querySelector("tbody");
    const modelSortHeaders = Array.from(
      projectionTable.querySelectorAll("[data-model-sort-header][data-spec-name]")
    );
    const originalRows = projectionBody ? Array.from(projectionBody.querySelectorAll("tr")) : [];
    originalRows.forEach((row, index) => {
      row.dataset.originalSortIndex = String(index);
    });

    const parseRowDiscrepancy = (row, specName) => {
      const cell = Array.from(row.querySelectorAll("[data-model-projection-cell]")).find(
        (entry) => entry.dataset.specName === specName
      );
      if (!cell) return Number.NEGATIVE_INFINITY;
      const numeric = Number(cell.dataset.lineDiscrepancy);
      return Number.isFinite(numeric) ? numeric : Number.NEGATIVE_INFINITY;
    };

    const sortState = { specName: null, direction: "desc" };
    const renderSortIndicators = () => {
      modelSortHeaders.forEach((header) => {
        const active = header.dataset.specName === sortState.specName;
        const indicator = header.querySelector(".model-sort-indicator");
        if (indicator) {
          indicator.textContent = active
            ? (sortState.direction === "desc" ? "↓" : "↑")
            : "↕";
        }
        header.setAttribute("aria-pressed", active ? "true" : "false");
      });
    };

    const sortRowsForSpec = (specName, direction) => {
      if (!projectionBody) return;
      const rows = Array.from(projectionBody.querySelectorAll("tr"));
      rows.sort((left, right) => {
        const leftValue = parseRowDiscrepancy(left, specName);
        const rightValue = parseRowDiscrepancy(right, specName);
        if (leftValue === rightValue) {
          return (
            Number(left.dataset.originalSortIndex || 0) -
            Number(right.dataset.originalSortIndex || 0)
          );
        }
        return direction === "desc"
          ? rightValue - leftValue
          : leftValue - rightValue;
      });
      rows.forEach((row) => projectionBody.appendChild(row));
    };

    modelSortHeaders.forEach((header) => {
      header.addEventListener("click", () => {
        const specName = header.dataset.specName;
        if (!specName) return;
        if (sortState.specName === specName) {
          sortState.direction = sortState.direction === "desc" ? "asc" : "desc";
        } else {
          sortState.specName = specName;
          sortState.direction = "desc";
        }
        sortRowsForSpec(specName, sortState.direction);
        renderSortIndicators();
      });
    });
  }

  const settingsForm = document.querySelector("#slate-custom-form");
  if (!settingsForm) return;

  const navForms = Array.from(document.querySelectorAll("[data-slate-nav-form]"));
  if (!navForms.length) return;

  const selectedSpecNames = () =>
    Array.from(
      settingsForm.querySelectorAll('input[name="slate_spec_names"]:checked')
    ).map((input) => input.value);

  const compareToLineChecked = () =>
    Boolean(settingsForm.querySelector('input[name="slate_compare_to_line"]:checked'));

  const syncNavForm = (form) => {
    form
      .querySelectorAll('input[name="game_date"], input[name="slate_spec_names"], input[name="slate_compare_to_line"]')
      .forEach((input) => input.remove());

    const selectedGameDate = settingsForm.querySelector('input[name="game_date"]')?.value;
    if (selectedGameDate) {
      const hiddenDate = document.createElement("input");
      hiddenDate.type = "hidden";
      hiddenDate.name = "game_date";
      hiddenDate.value = selectedGameDate;
      form.appendChild(hiddenDate);
    }

    selectedSpecNames().forEach((specName) => {
      const hidden = document.createElement("input");
      hidden.type = "hidden";
      hidden.name = "slate_spec_names";
      hidden.value = specName;
      form.appendChild(hidden);
    });

    if (compareToLineChecked()) {
      const hidden = document.createElement("input");
      hidden.type = "hidden";
      hidden.name = "slate_compare_to_line";
      hidden.value = "1";
      form.appendChild(hidden);
    }
  };

  const syncAllNavForms = () => {
    navForms.forEach(syncNavForm);
  };

  settingsForm.addEventListener("change", syncAllNavForms);
  navForms.forEach((form) => {
    form.addEventListener("submit", () => syncNavForm(form));
  });

  syncAllNavForms();
})();
