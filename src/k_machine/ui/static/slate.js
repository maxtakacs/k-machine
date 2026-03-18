(() => {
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
