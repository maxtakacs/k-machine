(() => {
  const form = document.querySelector("[data-model-tuner-form]");
  const modelTypeSelect = document.querySelector("[data-model-type-select]");
  if (form && modelTypeSelect) {
    const sections = Array.from(document.querySelectorAll("[data-model-params-section]"));
    if (sections.length) {
      const syncModelSections = () => {
        const selectedModelType = modelTypeSelect.value;
        for (const section of sections) {
          const sectionModelType = section.getAttribute("data-model-params-section");
          section.hidden = sectionModelType !== selectedModelType;
        }
      };

      modelTypeSelect.addEventListener("change", syncModelSections);
      syncModelSections();
    }
  }

  const refreshForm = document.querySelector("[data-feature-impact-refresh-form]");
  const refreshButton = document.querySelector("[data-feature-impact-refresh-button]");
  if (refreshForm && refreshButton) {
    refreshForm.addEventListener("submit", () => {
      refreshButton.disabled = true;
      refreshButton.textContent = "Running feature impact...";
      refreshButton.setAttribute("aria-busy", "true");
      refreshButton.classList.add("is-loading");
    });
  }
})();
