/* Progressive interactions for the Titanic EDA editorial publication. */
(function () {
  "use strict";

  const prefersReducedMotion = window.matchMedia("(prefers-reduced-motion: reduce)");

  // Mobile navigation drawer
  const navToggle = document.querySelector(".nav-toggle");
  const primaryNav = document.getElementById("primary-nav");

  function closeNav() {
    if (!navToggle || !primaryNav) return;
    primaryNav.classList.remove("is-open");
    navToggle.setAttribute("aria-expanded", "false");
  }

  if (navToggle && primaryNav) {
    navToggle.addEventListener("click", () => {
      const expanded = navToggle.getAttribute("aria-expanded") === "true";
      primaryNav.classList.toggle("is-open", !expanded);
      navToggle.setAttribute("aria-expanded", String(!expanded));
    });

    primaryNav.querySelectorAll("a").forEach((link) => {
      link.addEventListener("click", closeNav);
    });

    document.addEventListener("keydown", (event) => {
      if (event.key === "Escape" && primaryNav.classList.contains("is-open")) {
        closeNav();
        navToggle.focus();
      }
    });
  }

  // Active section spy
  const navLinks = Array.from(document.querySelectorAll(".nav-list a[href^='#']"));
  const sections = navLinks
    .map((link) => {
      const targetId = link.getAttribute("href").slice(1);
      const section = document.getElementById(targetId);
      return section ? { link, section } : null;
    })
    .filter(Boolean);

  function setActiveLink(id) {
    navLinks.forEach((link) => {
      const active = link.getAttribute("href") === `#${id}`;
      link.classList.toggle("is-active", active);
      if (active) {
        link.setAttribute("aria-current", "true");
      } else {
        link.removeAttribute("aria-current");
      }
    });
  }

  if (sections.length > 0) {
    let ticking = false;
    const updateActiveSection = () => {
      ticking = false;
      const docHeight = document.documentElement.scrollHeight;
      if (window.innerHeight + window.scrollY >= docHeight - 64) {
        setActiveLink(sections[sections.length - 1].section.id);
        return;
      }
      const readingLine = window.scrollY + 140;
      let currentId = sections[0].section.id;
      for (const { section } of sections) {
        if (section.offsetTop <= readingLine) {
          currentId = section.id;
        } else {
          break;
        }
      }
      setActiveLink(currentId);
    };

    window.addEventListener(
      "scroll",
      () => {
        if (!ticking) {
          ticking = true;
          window.requestAnimationFrame(updateActiveSection);
        }
      },
      { passive: true }
    );
    window.addEventListener("resize", updateActiveSection, { passive: true });
    updateActiveSection();
  }

  // Back-to-top control
  const backToTop = document.querySelector(".back-to-top");
  if (backToTop) {
    const updateVisibility = () => {
      backToTop.classList.toggle("is-visible", window.scrollY > 520);
    };
    window.addEventListener("scroll", updateVisibility, { passive: true });
    updateVisibility();

    backToTop.addEventListener("click", () => {
      window.scrollTo({
        top: 0,
        behavior: prefersReducedMotion.matches ? "auto" : "smooth",
      });
    });
  }

  // Accessible chart enlargement modal (<dialog>)
  const dialog = document.getElementById("chart-lightbox");
  const lightboxImg = document.getElementById("lightbox-img");
  const lightboxTitle = document.getElementById("lightbox-title");
  const lightboxCaption = document.getElementById("lightbox-caption");
  const prevBtn = document.getElementById("lightbox-prev");
  const nextBtn = document.getElementById("lightbox-next");
  const closeBtn = document.getElementById("lightbox-close");

  const triggers = Array.from(document.querySelectorAll("[data-lightbox-src]"));
  const figureItems = [];
  const seenSrcs = new Map();

  triggers.forEach((btn) => {
    const src = btn.getAttribute("data-lightbox-src");
    if (!seenSrcs.has(src)) {
      seenSrcs.set(src, figureItems.length);
      figureItems.push({
        src,
        alt: btn.getAttribute("data-lightbox-alt") || "",
        title: btn.getAttribute("data-lightbox-title") || "Chart preview",
        caption: btn.getAttribute("data-lightbox-caption") || "",
      });
    }
  });

  let activeIndex = 0;
  let lastTrigger = null;

  function renderSlide(index) {
    if (!dialog || !lightboxImg || !lightboxTitle || !lightboxCaption || figureItems.length === 0) {
      return;
    }
    activeIndex = (index + figureItems.length) % figureItems.length;
    const item = figureItems[activeIndex];
    lightboxImg.src = item.src;
    lightboxImg.alt = item.alt;
    lightboxTitle.textContent = `${activeIndex + 1} / ${figureItems.length} — ${item.title}`;
    lightboxCaption.textContent = item.caption;
  }

  function openLightbox(index, opener) {
    if (!dialog || typeof dialog.showModal !== "function") return;
    lastTrigger = opener || null;
    renderSlide(index);
    dialog.showModal();
    if (closeBtn) closeBtn.focus();
  }

  triggers.forEach((btn) => {
    btn.addEventListener("click", () => {
      const idx = seenSrcs.get(btn.getAttribute("data-lightbox-src")) || 0;
      openLightbox(idx, btn);
    });
  });

  if (prevBtn) {
    prevBtn.addEventListener("click", () => renderSlide(activeIndex - 1));
  }
  if (nextBtn) {
    nextBtn.addEventListener("click", () => renderSlide(activeIndex + 1));
  }
  if (closeBtn && dialog) {
    closeBtn.addEventListener("click", () => dialog.close());
  }

  if (dialog) {
    dialog.addEventListener("click", (event) => {
      if (event.target === dialog) {
        dialog.close();
      }
    });

    dialog.addEventListener("keydown", (event) => {
      if (event.key === "ArrowLeft") {
        event.preventDefault();
        renderSlide(activeIndex - 1);
      } else if (event.key === "ArrowRight") {
        event.preventDefault();
        renderSlide(activeIndex + 1);
      }
    });

    dialog.addEventListener("close", () => {
      if (lastTrigger && typeof lastTrigger.focus === "function") {
        lastTrigger.focus();
      }
    });
  }
})();
