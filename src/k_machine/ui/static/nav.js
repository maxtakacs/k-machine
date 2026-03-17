(() => {
  const topbarShell = document.querySelector(".topbar-shell");
  if (!topbarShell) return;

  let lastScrollY = window.scrollY;
  let ticking = false;

  const updateTopbar = () => {
    const currentScrollY = window.scrollY;
    const scrollingDown = currentScrollY > lastScrollY;
    const farEnoughDown = currentScrollY > 96;

    if (scrollingDown && farEnoughDown) {
      topbarShell.classList.add("nav-hidden");
    } else {
      topbarShell.classList.remove("nav-hidden");
    }

    lastScrollY = currentScrollY;
    ticking = false;
  };

  window.addEventListener(
    "scroll",
    () => {
      if (!ticking) {
        window.requestAnimationFrame(updateTopbar);
        ticking = true;
      }
    },
    { passive: true },
  );
})();
