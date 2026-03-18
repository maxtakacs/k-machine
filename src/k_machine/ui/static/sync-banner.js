(() => {
  const dismissAfterDelay = (element) => {
    window.setTimeout(() => {
      element.classList.add("notice-fading");
    }, 10000);

    window.setTimeout(() => {
      element.remove();
    }, 15000);
  };

  document.querySelectorAll("[data-banner], .message").forEach((element) => {
    dismissAfterDelay(element);
  });

  document.querySelectorAll("[data-banner-close]").forEach((button) => {
    button.addEventListener("click", () => {
      button.closest("[data-banner]")?.remove();
    });
  });

  const banner = document.querySelector('[data-sync-banner="auto-refresh"]');
  if (!banner) return;

  const textNode = banner.querySelector("[data-sync-banner-text]");
  const watchedForms = document.querySelectorAll("form");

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
