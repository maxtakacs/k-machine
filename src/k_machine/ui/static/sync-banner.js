(() => {
  const banner = document.querySelector("[data-sync-banner]");
  if (!banner) return;

  const textNode = banner.querySelector("[data-sync-banner-text]");
  const closeButton = banner.querySelector("[data-sync-banner-close]");
  const watchedForms = document.querySelectorAll(
    ".predict-form, .slate-form, .tuner-form, .load-form"
  );

  closeButton?.addEventListener("click", () => {
    banner.remove();
  });

  const setRefreshing = () => {
    banner.classList.remove("sync-banner-current");
    banner.classList.add("sync-banner-refreshing");
    if (textNode) {
      textNode.textContent = "Refreshing selected model set...";
    }
  };

  watchedForms.forEach((form) => {
    form.addEventListener("submit", setRefreshing);
  });
})();
