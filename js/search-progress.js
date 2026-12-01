/**
 * Attentio — Global Search, Personal Learning Dashboard, Bookmarks,
 * Notes Persistence, Reading Preferences & Keyboard Shortcuts.
 */
(function () {
  "use strict";

  const STORAGE_KEYS = {
    completed: "attentio-completed-sections",
    bookmarks: "attentio-bookmarks",
    notes: "attentio-notes",
    recent: "attentio-recent-chapters",
    lastVisited: "attentio-last-visited",
    prefs: "attentio-reading-prefs",
  };

  function loadJSON(key, fallback) {
    try {
      const raw = localStorage.getItem(key);
      return raw ? JSON.parse(raw) : fallback;
    } catch (e) {
      return fallback;
    }
  }

  function saveJSON(key, val) {
    try {
      localStorage.setItem(key, JSON.stringify(val));
    } catch (e) {
      // ignore storage quota / privacy mode errors
    }
  }

  /* ========================================================================
     1. GLOBAL CLIENT-SIDE SEARCH
     ======================================================================== */

  function buildSearchIndex() {
    const entries = [];
    const chapters = window.ATTENTIO_ALL_CHAPTERS || [];
    chapters.forEach((ch) => {
      entries.push({
        type: `Chapter ${ch.num}`,
        title: ch.title,
        snippet: `${ch.group} · ${ch.difficulty} · ${ch.readTime}`,
        targetId: ch.sectionId,
        mode: "learn",
      });
      ch.blocks.forEach((b) => {
        const plain = b.html.replace(/<[^>]+>/g, " ").replace(/\[\[[^|\]]+\|([^\]]+)\]\]/g, "$1");
        entries.push({
          type: `Ch ${ch.num} (${b.letter})`,
          title: b.title,
          snippet: plain.slice(0, 140) + "…",
          targetId: `${ch.id}-blk-${b.letter}`,
          fallbackSection: ch.sectionId,
          mode: "learn",
        });
      });
    });

    (window.ATTENTIO_GLOSSARY || []).forEach((g) => {
      entries.push({
        type: "Glossary",
        title: g.term,
        snippet: g.beginner,
        targetId: `gloss-${g.id}`,
        fallbackSection: "glossary-section",
        mode: null,
      });
    });

    (window.ATTENTIO_FORMULAS || []).forEach((f) => {
      entries.push({
        type: "Formula",
        title: f.name,
        snippet: f.explain,
        targetId: "formula-explorer",
        mode: null,
      });
    });

    return entries;
  }

  function renderSearchResults(query) {
    const container = document.getElementById("global-search-results");
    if (!container) return;
    const q = query.trim().toLowerCase();
    const index = buildSearchIndex();
    const matches = (
      q
        ? index.filter(
            (e) =>
              e.title.toLowerCase().includes(q) ||
              e.snippet.toLowerCase().includes(q) ||
              e.type.toLowerCase().includes(q)
          )
        : index.filter((e) => e.type.startsWith("Chapter"))
    ).slice(0, 18);

    if (matches.length === 0) {
      container.innerHTML = `<p style="color:var(--text-muted);">No matching chapters, subsections, formulas, or glossary terms found.</p>`;
      return;
    }

    container.innerHTML = matches
      .map(
        (m, i) => `
      <button type="button" class="search-result-btn" data-search-idx="${i}" data-target="${m.targetId}" data-fallback="${m.fallbackSection || ""}" data-mode="${m.mode || ""}">
        <div style="display:flex;justify-content:space-between;align-items:center;gap:8px;">
          <strong>${m.title}</strong>
          <span class="pill pill-cyan">${m.type}</span>
        </div>
        <small style="color:var(--text-secondary);">${m.snippet}</small>
      </button>`
      )
      .join("");
  }

  /* ========================================================================
     2. READING PREFERENCES & PROGRESS STRIP
     ======================================================================== */

  let readingPrefs = {
    fontSize: "md",
    readingWidth: "comfort",
    tocCollapsed: false,
  };

  function applyReadingPrefs() {
    document.body.dataset.fontSize = readingPrefs.fontSize;
    document.body.dataset.readingWidth = readingPrefs.readingWidth;
    document.body.classList.toggle("sidebar-toc-collapsed", Boolean(readingPrefs.tocCollapsed));
    saveJSON(STORAGE_KEYS.prefs, readingPrefs);
  }

  function renderReadingPrefsDialog() {
    const body = document.getElementById("reading-prefs-body");
    if (!body) return;
    body.innerHTML = `
      <div style="display:flex;flex-direction:column;gap:14px;">
        <div>
          <strong>Reading Font Size:</strong>
          <div class="toolbar-actions" style="margin-top:6px;">
            ${["sm", "md", "lg"]
              .map(
                (sz) =>
                  `<button type="button" class="btn btn-sm ${readingPrefs.fontSize === sz ? "btn-primary" : "btn-outline"}" data-pref-font="${sz}">${sz === "sm" ? "Compact" : sz === "md" ? "Standard" : "Large"}</button>`
              )
              .join("")}
          </div>
        </div>
        <div>
          <strong>Reading Line Width:</strong>
          <div class="toolbar-actions" style="margin-top:6px;">
            <button type="button" class="btn btn-sm ${readingPrefs.readingWidth === "comfort" ? "btn-primary" : "btn-outline"}" data-pref-width="comfort">Comfortable (74ch)</button>
            <button type="button" class="btn btn-sm ${readingPrefs.readingWidth === "wide" ? "btn-primary" : "btn-outline"}" data-pref-width="wide">Full Width</button>
          </div>
        </div>
        <div>
          <label class="toggle-chip">
            <input type="checkbox" id="pref-toc-collapse" ${readingPrefs.tocCollapsed ? "checked" : ""}>
            <span>Collapse Left Curriculum Sidebar for Focused Reading</span>
          </label>
        </div>
        <div class="cell-math-breakdown" style="margin:0;">
          <strong>Keyboard Shortcuts:</strong><br>
          <code>/</code> Open Global Search &nbsp;|&nbsp;
          <code>Esc</code> Close Dialogs &nbsp;|&nbsp;
          <code>Alt + M</code> Cycle Learn / Playground / Full Mode
        </div>
      </div>`;
  }

  /* ========================================================================
     3. PERSONAL LEARNING DASHBOARD, BOOKMARKS & NOTES
     ======================================================================== */

  function renderPersonalDashboard() {
    const root = document.getElementById("personal-dashboard-root");
    if (!root || !window.Attentio) return;

    const chapters = window.ATTENTIO_ALL_CHAPTERS || [];
    const completedSet = window.Attentio.state.completedSections;
    const bookmarks = loadJSON(STORAGE_KEYS.bookmarks, []);
    const notes = loadJSON(STORAGE_KEYS.notes, {});
    const recent = loadJSON(STORAGE_KEYS.recent, []);
    const chalState = loadJSON("attentio-challenges", {});
    const totalChal = (window.ATTENTIO_CHALLENGES || []).length || 15;
    const chalAttempted = Object.keys(chalState).length;
    const chalSolved = Object.values(chalState).filter((s) => s.solved).length;
    const chalRate = chalAttempted ? Math.round((chalSolved / chalAttempted) * 100) : 0;

    const chDoneCount = chapters.filter((c) => completedSet.has(c.sectionId)).length;
    const noteEntries = Object.entries(notes).filter(([, txt]) => txt && txt.trim().length > 0);

    root.innerHTML = `
      <div class="two-col-cards">
        <article class="info-card">
          <h4><i data-lucide="award" aria-hidden="true"></i> Curriculum &amp; Challenges</h4>
          <p><strong>Chapters Completed:</strong> ${chDoneCount} / ${chapters.length} (${chapters.length ? Math.round((chDoneCount / chapters.length) * 100) : 0}%)</p>
          <p><strong>Challenges Attempted:</strong> ${chalAttempted} / ${totalChal}</p>
          <p style="margin-bottom:0;"><strong>Challenge Success Rate:</strong> ${chalRate}% (${chalSolved} solved)</p>
        </article>

        <article class="info-card">
          <h4><i data-lucide="bookmark" aria-hidden="true"></i> Bookmarked Topics (${bookmarks.length})</h4>
          ${
            bookmarks.length === 0
              ? `<p style="color:var(--text-muted);margin-bottom:0;">Click “☆ Bookmark” on any chapter header to save it here.</p>`
              : `<ul class="takeaways-list">${bookmarks
                  .map((secId) => {
                    const ch = chapters.find((c) => c.sectionId === secId);
                    return `<li><a href="#${secId}">${ch ? `Ch ${ch.num}: ${ch.title}` : secId}</a></li>`;
                  })
                  .join("")}</ul>`
          }
        </article>

        <article class="info-card">
          <h4><i data-lucide="history" aria-hidden="true"></i> Recently Visited Chapters</h4>
          ${
            recent.length === 0
              ? `<p style="color:var(--text-muted);margin-bottom:0;">Scroll or click chapters to build your recent history.</p>`
              : `<ul class="takeaways-list">${recent
                  .map((secId) => {
                    const ch = chapters.find((c) => c.sectionId === secId);
                    return `<li><a href="#${secId}">${ch ? `Ch ${ch.num}: ${ch.title}` : secId}</a></li>`;
                  })
                  .join("")}</ul>`
          }
        </article>

        <article class="info-card">
          <h4><i data-lucide="sticky-note" aria-hidden="true"></i> Saved Personal Notes (${noteEntries.length})</h4>
          ${
            noteEntries.length === 0
              ? `<p style="color:var(--text-muted);margin-bottom:0;">Notes written at the bottom of any chapter appear here automatically.</p>`
              : `<ul class="takeaways-list">${noteEntries
                  .map(([secId, txt]) => {
                    const ch = chapters.find((c) => c.sectionId === secId);
                    return `<li><a href="#${secId}"><strong>${ch ? `Ch ${ch.num}` : secId}:</strong></a> ${txt.slice(0, 90).replace(/</g, "&lt;")}${txt.length > 90 ? "…" : ""}</li>`;
                  })
                  .join("")}</ul>`
          }
        </article>
      </div>`;

    if (window.lucide) window.lucide.createIcons();
  }

  function restorePersistedProgress() {
    if (!window.Attentio) return;
    const savedCompleted = loadJSON(STORAGE_KEYS.completed, []);
    savedCompleted.forEach((id) => window.Attentio.state.completedSections.add(id));
    window.Attentio.renderers.updateProgressUI();

    const last = localStorage.getItem(STORAGE_KEYS.lastVisited);
    const resumeBtn = document.getElementById("resume-reading-btn");
    if (last && resumeBtn) {
      resumeBtn.hidden = false;
      resumeBtn.dataset.resumeTarget = last;
    }
  }

  function recordVisit(sectionId) {
    if (!sectionId || !sectionId.startsWith("module-") && !sectionId.startsWith("chapter-") && sectionId !== "e2e-calculator" && sectionId !== "self-vs-cross" && sectionId !== "causal-masking" && sectionId !== "multi-head") {
      return;
    }
    try {
      localStorage.setItem(STORAGE_KEYS.lastVisited, sectionId);
    } catch (e) {
      // ignore
    }
    const recent = loadJSON(STORAGE_KEYS.recent, []).filter((id) => id !== sectionId);
    recent.unshift(sectionId);
    saveJSON(STORAGE_KEYS.recent, recent.slice(0, 5));
    renderPersonalDashboard();
  }

  /* ========================================================================
     4. EVENT LISTENERS & SCROLL TRACKING
     ======================================================================== */

  document.addEventListener("click", (e) => {
    const t = e.target;

    // Search Dialog
    if (t.closest("#search-open-btn")) {
      const dlg = document.getElementById("search-dialog");
      const inp = document.getElementById("global-search-input");
      renderSearchResults(inp?.value || "");
      dlg?.showModal();
      inp?.focus();
      return;
    }
    if (t.closest("#search-dialog-close")) {
      document.getElementById("search-dialog")?.close();
      return;
    }
    const sr = t.closest(".search-result-btn");
    if (sr) {
      const targetId = sr.dataset.target;
      const fallback = sr.dataset.fallback;
      const mode = sr.dataset.mode;
      if (mode && document.body.dataset.learningMode === "playground" && window.setAttentioMode) {
        window.setAttentioMode("learn");
      }
      document.getElementById("search-dialog")?.close();
      const el = document.getElementById(targetId) || (fallback ? document.getElementById(fallback) : null);
      if (el) {
        el.scrollIntoView({ behavior: "smooth", block: "start" });
        el.classList.remove("search-highlight-flash");
        void el.offsetWidth;
        el.classList.add("search-highlight-flash");
      }
      return;
    }

    // Reading Preferences Dialog
    if (t.closest("#reading-prefs-open")) {
      renderReadingPrefsDialog();
      document.getElementById("reading-prefs-dialog")?.showModal();
      return;
    }
    if (t.closest("#prefs-dialog-close")) {
      document.getElementById("reading-prefs-dialog")?.close();
      return;
    }
    const fontBtn = t.closest("[data-pref-font]");
    if (fontBtn) {
      readingPrefs.fontSize = fontBtn.dataset.prefFont;
      applyReadingPrefs();
      renderReadingPrefsDialog();
      return;
    }
    const widthBtn = t.closest("[data-pref-width]");
    if (widthBtn) {
      readingPrefs.readingWidth = widthBtn.dataset.prefWidth;
      applyReadingPrefs();
      renderReadingPrefsDialog();
      return;
    }

    // Bookmarks
    const bmBtn = t.closest("[data-bookmark-section]");
    if (bmBtn) {
      const secId = bmBtn.dataset.bookmarkSection;
      const list = new Set(loadJSON(STORAGE_KEYS.bookmarks, []));
      if (list.has(secId)) list.delete(secId);
      else list.add(secId);
      saveJSON(STORAGE_KEYS.bookmarks, [...list]);
      const isBm = list.has(secId);
      bmBtn.classList.toggle("is-bookmarked", isBm);
      bmBtn.setAttribute("aria-pressed", String(isBm));
      bmBtn.innerHTML = `<span>${isBm ? "★ Bookmarked" : "☆ Bookmark"}</span>`;
      renderPersonalDashboard();
      return;
    }

    // Resume last chapter
    if (t.closest("#resume-reading-btn")) {
      const sec = t.closest("#resume-reading-btn").dataset.resumeTarget;
      document.getElementById(sec)?.scrollIntoView({ behavior: "smooth", block: "start" });
      return;
    }

    // Back to top
    if (t.closest("#back-to-top-btn")) {
      window.scrollTo({ top: 0, behavior: "smooth" });
      return;
    }

    // Sidebar link click records visit
    const navLink = t.closest(".nav-link[data-section]");
    if (navLink) {
      recordVisit(navLink.dataset.section);
    }
  });

  document.addEventListener("input", (e) => {
    const t = e.target;
    if (t.id === "global-search-input") {
      renderSearchResults(t.value);
      return;
    }
    if (t.dataset.chapterNote) {
      const notes = loadJSON(STORAGE_KEYS.notes, {});
      notes[t.dataset.chapterNote] = t.value;
      saveJSON(STORAGE_KEYS.notes, notes);
      renderPersonalDashboard();
    }
  });

  document.addEventListener("change", (e) => {
    if (e.target.id === "pref-toc-collapse") {
      readingPrefs.tocCollapsed = e.target.checked;
      applyReadingPrefs();
    }
  });

  // Save completed sections whenever progress updates
  document.addEventListener("attentio:progress-updated", () => {
    if (window.Attentio) {
      saveJSON(STORAGE_KEYS.completed, [...window.Attentio.state.completedSections]);
      renderPersonalDashboard();
    }
  });
  document.addEventListener("attentio:quiz-updated", renderPersonalDashboard);

  // Keyboard shortcuts
  document.addEventListener("keydown", (e) => {
    const tag = document.activeElement?.tagName;
    const typing = tag === "INPUT" || tag === "TEXTAREA" || tag === "SELECT";
    if (e.key === "/" && !typing) {
      e.preventDefault();
      document.getElementById("search-open-btn")?.click();
    } else if (e.altKey && (e.key === "m" || e.key === "M") && window.setAttentioMode) {
      e.preventDefault();
      const order = ["full", "learn", "playground"];
      const idx = order.indexOf(document.body.dataset.learningMode || "full");
      window.setAttentioMode(order[(idx + 1) % order.length]);
    }
  });

  // Reading scroll progress bar & Back-to-top button
  window.addEventListener(
    "scroll",
    () => {
      const doc = document.documentElement;
      const scrollTop = doc.scrollTop || document.body.scrollTop;
      const maxScroll = Math.max(1, doc.scrollHeight - doc.clientHeight);
      const pct = Math.min(100, Math.round((scrollTop / maxScroll) * 100));
      const strip = document.getElementById("reading-progress-strip-fill");
      if (strip) strip.style.width = `${pct}%`;

      const topBtn = document.getElementById("back-to-top-btn");
      if (topBtn) topBtn.classList.toggle("visible", scrollTop > 420);
    },
    { passive: true }
  );

  document.addEventListener("DOMContentLoaded", () => {
    readingPrefs = { ...readingPrefs, ...loadJSON(STORAGE_KEYS.prefs, {}) };
    applyReadingPrefs();
    restorePersistedProgress();
    renderPersonalDashboard();
  });
})();
