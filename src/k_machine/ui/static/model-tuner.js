(() => {
  const form = document.querySelector("[data-model-tuner-form]");
  const modelTypeSelect = document.querySelector("[data-model-type-select]");
  if (!form || !modelTypeSelect) return;

  const sections = Array.from(document.querySelectorAll("[data-model-params-section]"));
  if (!sections.length) return;

  const syncModelSections = () => {
    const selectedModelType = modelTypeSelect.value;
    for (const section of sections) {
      const sectionModelType = section.getAttribute("data-model-params-section");
      section.hidden = sectionModelType !== selectedModelType;
    }
  };

  modelTypeSelect.addEventListener("change", syncModelSections);
  syncModelSections();
})();
