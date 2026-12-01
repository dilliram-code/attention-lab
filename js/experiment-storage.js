/**
 * Attentio — Feature 8: My Experiments (Local History, Reproducibility & Safe JSON Import/Export)
 */
(function () {
  "use strict";

  const STORAGE_KEY = "attentio-saved-experiments-v1";
  let experiments = [];
  let importStatus = "";

  function loadExperiments() {
    try {
      const raw = localStorage.getItem(STORAGE_KEY);
      const parsed = raw ? JSON.parse(raw) : [];
      experiments = Array.isArray(parsed) ? parsed : [];
    } catch (e) {
      experiments = [];
    }
  }

  function persist() {
    try {
      localStorage.setItem(STORAGE_KEY, JSON.stringify(experiments));
    } catch (e) {
      // ignore storage errors
    }
    document.dispatchEvent(new CustomEvent("attentio:experiments-updated"));
  }

  function isFinite2DMatrix(m) {
    if (!Array.isArray(m) || m.length === 0 || m.length > 16) return false;
    const cols = m[0]?.length;
    if (!cols || cols > 16) return false;
    return m.every(
      (row) =>
        Array.isArray(row) &&
        row.length === cols &&
        row.every((v) => typeof v === "number" && Number.isFinite(v))
    );
  }

  function validateImportedExperiment(obj) {
    if (!obj || typeof obj !== "object" || Array.isArray(obj)) {
      return "Root JSON must be a single experiment object or an array of experiment objects.";
    }
    if (
      Object.prototype.hasOwnProperty.call(obj, "__proto__") ||
      Object.prototype.hasOwnProperty.call(obj, "constructor")
    ) {
      return "Unsafe object keys detected.";
    }
    if (typeof obj.name !== "string" || !obj.name.trim()) {
      return "Missing valid string field: name.";
    }
    const allowedTypes = ["e2e-calculator", "break-transformer", "transformer-builder"];
    if (!allowedTypes.includes(obj.type)) {
      return `Unsupported experiment type "${obj.type}". Expected one of: ${allowedTypes.join(", ")}.`;
    }
    if (obj.matrices) {
      for (const k of ["X", "W_Q", "W_K", "W_V"]) {
        if (obj.matrices[k] && !isFinite2DMatrix(obj.matrices[k])) {
          return `Invalid matrix shape or non-numeric entries in matrices.${k}.`;
        }
      }
    }
    if (obj.builderNodes && !Array.isArray(obj.builderNodes)) {
      return "builderNodes must be an array.";
    }
    return null;
  }

  function saveExperimentRecord(record) {
    const entry = {
      id: "exp-" + Date.now() + "-" + Math.floor(Math.random() * 1000),
      name: String(record.name || "Untitled Experiment").slice(0, 80),
      type: record.type || "e2e-calculator",
      sentence: String(record.sentence || "The cat sat"),
      matrices: record.matrices || null,
      weights: record.weights || null,
      params: record.params || {},
      description: String(record.description || ""),
      prediction: record.prediction ?? null,
      outcome: record.outcome ?? "",
      builderNodes: record.builderNodes || null,
      timestamp: new Date().toISOString(),
    };
    experiments.unshift(entry);
    persist();
    renderMyExperiments();
    return entry;
  }

  function restoreExperiment(exp) {
    const A = window.Attentio;
    if (!A) return;

    if (exp.type === "e2e-calculator" && exp.matrices) {
      const { cloneMatrix } = A.helpers;
      if (exp.matrices.X) A.state.e2e.X = cloneMatrix(exp.matrices.X);
      if (exp.matrices.W_Q) A.state.e2e.W_Q = cloneMatrix(exp.matrices.W_Q);
      if (exp.matrices.W_K) A.state.e2e.W_K = cloneMatrix(exp.matrices.W_K);
      if (exp.matrices.W_V) A.state.e2e.W_V = cloneMatrix(exp.matrices.W_V);
      A.renderers.renderE2EInputs();
      A.renderers.updateAttentionVisualization();
      document.getElementById("e2e-calculator")?.scrollIntoView({ behavior: "smooth" });
    } else if (exp.type === "break-transformer" && window.restoreBreakExperiment) {
      window.restoreBreakExperiment(exp);
      document.getElementById("break-transformer")?.scrollIntoView({ behavior: "smooth" });
    } else if (exp.type === "transformer-builder" && exp.builderNodes && window.restoreBuilderArchitecture) {
      window.restoreBuilderArchitecture(exp.builderNodes);
      document.getElementById("transformer-builder")?.scrollIntoView({ behavior: "smooth" });
    }
  }

  function renderMyExperiments() {
    const root = document.getElementById("my-experiments-root");
    if (!root) return;
    const esc = window.Attentio?.helpers?.escapeHtml || ((s) => String(s));

    root.innerHTML = `
      <div class="interactive-panel">
        <div class="panel-toolbar">
          <span class="toolbar-title"><i data-lucide="archive" aria-hidden="true"></i> Saved Experiment History (${experiments.length})</span>
          <div class="toolbar-actions">
            <button type="button" class="btn btn-primary btn-sm" id="exp-save-current-e2e">Save Current Calculator State</button>
            <button type="button" class="btn btn-secondary btn-sm" id="exp-export-all" ${experiments.length === 0 ? "disabled" : ""}>Export JSON</button>
            <label class="btn btn-outline btn-sm" style="cursor:pointer;">
              Import JSON
              <input type="file" id="exp-import-file" accept=".json,application/json" style="display:none;">
            </label>
          </div>
        </div>
        ${importStatus ? `<div class="dim-calc-line" style="margin-bottom:10px;">${esc(importStatus)}</div>` : ""}
        ${
          experiments.length === 0
            ? `<p style="color:var(--text-muted);margin-bottom:0;">No experiments saved yet. Save the current End-to-End Calculator state, save a Break the Transformer run, or save a custom architecture in Transformer Builder Studio.</p>`
            : `<div class="saved-exp-grid">
                ${experiments
                  .map(
                    (exp) => `
                  <article class="saved-exp-card">
                    <div style="display:flex;justify-content:space-between;align-items:center;gap:8px;">
                      <strong style="color:var(--cyan);">${esc(exp.name)}</strong>
                      <span class="pill pill-purple">${esc(exp.type)}</span>
                    </div>
                    <div style="font-size:0.78rem;color:var(--text-muted);">${new Date(exp.timestamp).toLocaleString()}</div>
                    <div><strong>Sentence:</strong> <code>${esc(exp.sentence)}</code></div>
                    ${exp.description ? `<div style="color:var(--text-secondary);">${esc(exp.description)}</div>` : ""}
                    ${exp.prediction ? `<div><strong>Prediction:</strong> ${esc(exp.prediction)}</div>` : ""}
                    ${exp.outcome ? `<div><strong>Outcome:</strong> ${esc(exp.outcome)}</div>` : ""}
                    <div class="toolbar-actions" style="margin-top:auto;padding-top:6px;">
                      <button type="button" class="btn btn-primary btn-sm" data-exp-restore="${exp.id}">Restore This Experiment</button>
                      <button type="button" class="btn btn-ghost btn-sm" data-exp-rename="${exp.id}">Rename</button>
                      <button type="button" class="btn btn-ghost btn-sm" data-exp-dup="${exp.id}">Duplicate</button>
                      <button type="button" class="btn btn-outline btn-sm" data-exp-del="${exp.id}">Delete</button>
                    </div>
                  </article>`
                  )
                  .join("")}
              </div>`
        }
      </div>`;
    if (window.lucide) window.lucide.createIcons();
  }

  document.addEventListener("click", (e) => {
    const t = e.target;

    if (t.closest("#exp-save-current-e2e")) {
      const A = window.Attentio;
      if (!A) return;
      const { X, W_Q, W_K, W_V, tokens } = A.state.e2e;
      const res = A.math.calculateFullSelfAttention(X, W_Q, W_K, W_V, { dk: W_K[0].length });
      saveExperimentRecord({
        name: `Calculator Snapshot (${tokens.join(" ")})`,
        type: "e2e-calculator",
        sentence: tokens.join(" "),
        matrices: {
          X: A.helpers.cloneMatrix(X),
          W_Q: A.helpers.cloneMatrix(W_Q),
          W_K: A.helpers.cloneMatrix(W_K),
          W_V: A.helpers.cloneMatrix(W_V),
        },
        weights: res.weights,
        params: { d_model: X[0].length, d_k: W_K[0].length },
        description: "Saved full self-attention matrix configuration.",
        outcome: `Row 1 output = [${res.output[0].map((v) => A.helpers.fmt(v, 2)).join(", ")}]`,
      });
      importStatus = "Saved current End-to-End Calculator configuration.";
      renderMyExperiments();
      return;
    }

    if (t.closest("#exp-export-all")) {
      const blob = new Blob([JSON.stringify(experiments, null, 2)], { type: "application/json" });
      const url = URL.createObjectURL(blob);
      const a = document.createElement("a");
      a.href = url;
      a.download = "attentio-experiments.json";
      a.click();
      URL.revokeObjectURL(url);
      return;
    }

    const resBtn = t.closest("[data-exp-restore]");
    if (resBtn) {
      const exp = experiments.find((x) => x.id === resBtn.dataset.expRestore);
      if (exp) restoreExperiment(exp);
      return;
    }

    const renBtn = t.closest("[data-exp-rename]");
    if (renBtn) {
      const exp = experiments.find((x) => x.id === renBtn.dataset.expRename);
      if (exp) {
        const nextName = window.prompt("Rename experiment:", exp.name);
        if (nextName && nextName.trim()) {
          exp.name = nextName.trim().slice(0, 80);
          persist();
          renderMyExperiments();
        }
      }
      return;
    }

    const dupBtn = t.closest("[data-exp-dup]");
    if (dupBtn) {
      const exp = experiments.find((x) => x.id === dupBtn.dataset.expDup);
      if (exp) {
        saveExperimentRecord({ ...JSON.parse(JSON.stringify(exp)), name: `${exp.name} (Copy)` });
      }
      return;
    }

    const delBtn = t.closest("[data-exp-del]");
    if (delBtn) {
      experiments = experiments.filter((x) => x.id !== delBtn.dataset.expDel);
      persist();
      renderMyExperiments();
    }
  });

  document.addEventListener("change", (e) => {
    if (e.target.id === "exp-import-file") {
      const file = e.target.files?.[0];
      if (!file) return;
      const reader = new FileReader();
      reader.onload = () => {
        try {
          const parsed = JSON.parse(String(reader.result));
          const list = Array.isArray(parsed) ? parsed : [parsed];
          for (const item of list) {
            const err = validateImportedExperiment(item);
            if (err) {
              importStatus = `Import rejected: ${err}`;
              renderMyExperiments();
              return;
            }
          }
          list.forEach((item) => saveExperimentRecord(item));
          importStatus = `Successfully imported ${list.length} validated experiment(s).`;
          renderMyExperiments();
        } catch (err) {
          importStatus = "Import rejected: file is not valid JSON.";
          renderMyExperiments();
        }
      };
      reader.readAsText(file);
    }
  });

  window.AttentioStorage = {
    saveExperimentRecord,
    getExperiments: () => experiments,
    validateImportedExperiment,
    renderMyExperiments,
  };

  document.addEventListener("DOMContentLoaded", () => {
    loadExperiments();
    renderMyExperiments();
  });
})();
