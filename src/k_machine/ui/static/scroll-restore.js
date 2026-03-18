(() => {
  const storageKey = "k-machine:scroll-restore";

  const readPathname = (value) => {
    try {
      return new URL(value || window.location.href, window.location.href).pathname;
    } catch {
      return window.location.pathname;
    }
  };

  const restoreScroll = () => {
    const raw = window.sessionStorage.getItem(storageKey);
    if (!raw) return;

    let payload;
    try {
      payload = JSON.parse(raw);
    } catch {
      window.sessionStorage.removeItem(storageKey);
      return;
    }

    if (!payload || payload.pathname !== window.location.pathname) {
      return;
    }

    window.sessionStorage.removeItem(storageKey);
    const targetY = Number(payload.scrollY || 0);
    window.requestAnimationFrame(() => {
      window.scrollTo(0, targetY);
      window.setTimeout(() => window.scrollTo(0, targetY), 60);
    });
  };

  window.history.scrollRestoration = "manual";
  window.addEventListener("pageshow", restoreScroll);
  restoreScroll();

  document.querySelectorAll("form").forEach((form) => {
    form.addEventListener("submit", (event) => {
      const submitterAction =
        event.submitter && "formAction" in event.submitter ? event.submitter.formAction : "";
      const pathname = readPathname(submitterAction || form.getAttribute("action") || window.location.href);
      window.sessionStorage.setItem(
        storageKey,
        JSON.stringify({
          pathname,
          scrollY: window.scrollY,
        }),
      );
    });
  });
})();
