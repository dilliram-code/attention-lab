/**
 * Attentio — Feature 7: Attention Performance Laboratory
 * Theoretical O(n²d_k) compute, memory scaling with explicit assumptions,
 * implementation comparison, and conceptual FlashAttention SRAM tiling simulator.
 */
(function () {
  "use strict";

  const perfState = {
    n: 2048,
    heads: 16,
    dHead: 64,
    batch: 1,
    bytesPerElem: 2, // FP16/BF16
    impl: "dense", // 'dense' | 'causal' | 'window' | 'sparse' | 'flash'
    windowSize: 512,
    flashTile: 0,
  };

  function calcMetrics(s) {
    const { n, heads, dHead, batch, bytesPerElem, impl, windowSize } = s;
    const dModel = heads * dHead;

    let activeFraction = 1.0;
    let peakMatrixBytes = batch * heads * n * n * bytesPerElem;
    let implNote = "Computes and materializes full (B × h × n × n) matrix.";

    if (impl === "causal") {
      activeFraction = 0.5;
      implNote = "Masks upper triangle, though naive dense kernels still allocate (B × h × n × n).";
    } else if (impl === "window") {
      activeFraction = Math.min(1, windowSize / n);
      peakMatrixBytes = batch * heads * n * Math.min(n, windowSize) * bytesPerElem;
      implNote = `Each token attends only to a local window of w = ${windowSize} tokens (O(n·w)).`;
    } else if (impl === "sparse") {
      activeFraction = 0.25;
      peakMatrixBytes = batch * heads * n * n * 0.25 * bytesPerElem;
      implNote = "Illustrative 25% active block-sparse mask skipping zeroed blocks.";
    } else if (impl === "flash") {
      activeFraction = 0.5;
      // FlashAttention avoids materializing n x n in HBM; stores O(B * n * dModel) activations + small SRAM tile
      peakMatrixBytes = batch * n * dModel * bytesPerElem;
      implNote = "IO-aware tiling + online softmax avoids writing the (n × n) matrix to HBM (O(n) HBM activation memory).";
    }

    const totalScoreEntries = batch * heads * n * n * (impl === "window" ? activeFraction : impl === "sparse" ? 0.25 : 1);
    const theoreticalDenseEntries = batch * heads * n * n;
    // Main score FLOPs ~ 2 * B * h * n^2 * d_head * activeFraction (multiply + add), plus projections & AV
    const scoreFlops = 2 * batch * heads * n * n * dHead * activeFraction;
    const projAndAggFlops = 8 * batch * n * dModel * dModel + 2 * batch * heads * n * n * dHead * activeFraction;
    const totalGflops = (scoreFlops + projAndAggFlops) / 1e9;
    const relScale = Math.pow(n / 512, 2);

    return {
      dModel,
      theoreticalDenseEntries,
      totalScoreEntries,
      peakMatrixMB: peakMatrixBytes / (1024 * 1024),
      denseMB: (theoreticalDenseEntries * bytesPerElem) / (1024 * 1024),
      scoreGflops: scoreFlops / 1e9,
      totalGflops,
      relScale,
      implNote,
    };
  }

  function renderPerfLab() {
    const root = document.getElementById("performance-lab-root");
    if (!root) return;
    const m = calcMetrics(perfState);
    const tileIdx = perfState.flashTile;

    const implRows = [
      ["Standard Dense", "O(n² d_k)", "O(n²)", "Full all-to-all bidirectional context"],
      ["Causal Dense", "O(n² d_k)", "O(n²)", "Autoregressive masking (lower triangle active)"],
      ["Sliding-Window", "O(n · w · d_k)", "O(n · w)", "Local neighborhood attention of fixed width w"],
      ["Block-Sparse", "O(s · n² d_k)", "O(s · n²)", "Skips masked tiles with sparsity factor s < 1"],
      ["FlashAttention Tiled", "O(n² d_k)", "O(n) HBM", "Exact dense attention fused inside fast on-chip SRAM"],
    ];

    root.innerHTML = `
      <div class="interactive-panel">
        <div class="panel-toolbar">
          <span class="toolbar-title"><i data-lucide="gauge" aria-hidden="true"></i> Theoretical Attention Performance &amp; Memory Estimator</span>
          <span class="pill pill-cyan">d_model = ${m.dModel}</span>
        </div>

        <div class="m4-controls-grid">
          <div class="control-box">
            <label for="pl-n">Sequence Length (n): <strong id="pl-n-lbl">${perfState.n}</strong></label>
            <input id="pl-n" type="range" min="256" max="16384" step="256" value="${perfState.n}">
          </div>
          <div class="control-box">
            <label for="pl-h">Heads (h): <strong>${perfState.heads}</strong></label>
            <select id="pl-h" class="select-input select-sm">
              ${[4, 8, 16, 32, 64].map((v) => `<option value="${v}" ${v === perfState.heads ? "selected" : ""}>${v} heads</option>`).join("")}
            </select>
          </div>
          <div class="control-box">
            <label for="pl-dh">Head Dim (d_head):</label>
            <select id="pl-dh" class="select-input select-sm">
              ${[32, 64, 128].map((v) => `<option value="${v}" ${v === perfState.dHead ? "selected" : ""}>${v}</option>`).join("")}
            </select>
          </div>
          <div class="control-box">
            <label for="pl-b">Batch Size (B):</label>
            <select id="pl-b" class="select-input select-sm">
              ${[1, 4, 8, 16].map((v) => `<option value="${v}" ${v === perfState.batch ? "selected" : ""}>B = ${v}</option>`).join("")}
            </select>
          </div>
          <div class="control-box">
            <label for="pl-prec">Precision:</label>
            <select id="pl-prec" class="select-input select-sm">
              <option value="4" ${perfState.bytesPerElem === 4 ? "selected" : ""}>FP32 (4 bytes)</option>
              <option value="2" ${perfState.bytesPerElem === 2 ? "selected" : ""}>FP16 / BF16 (2 bytes)</option>
            </select>
          </div>
          <div class="control-box">
            <label for="pl-impl">Implementation:</label>
            <select id="pl-impl" class="select-input select-sm">
              <option value="dense" ${perfState.impl === "dense" ? "selected" : ""}>Standard Dense</option>
              <option value="causal" ${perfState.impl === "causal" ? "selected" : ""}>Causal Dense</option>
              <option value="window" ${perfState.impl === "window" ? "selected" : ""}>Sliding-Window (w=512)</option>
              <option value="sparse" ${perfState.impl === "sparse" ? "selected" : ""}>Block-Sparse (25%)</option>
              <option value="flash" ${perfState.impl === "flash" ? "selected" : ""}>FlashAttention-Style Tiled</option>
            </select>
          </div>
        </div>

        <div id="pl-metrics-box" class="quiz-dashboard" style="margin-top:10px;">
          <div class="stat-card"><div class="stat-big">${Math.round(m.totalScoreEntries).toLocaleString()}</div><div>Active Score Entries (1 Layer)</div></div>
          <div class="stat-card"><div class="stat-big">${m.peakMatrixMB.toFixed(2)} MB</div><div>Estimated Peak Attention Buffer (Dense Math: ${m.denseMB.toFixed(2)} MB)</div></div>
          <div class="stat-card"><div class="stat-big">${m.scoreGflops.toFixed(2)} GF</div><div>Score O(n²d_k) Estimate (Full Layer w/ Proj+AV: ${m.totalGflops.toFixed(2)} GF)</div></div>
          <div class="stat-card"><div class="stat-big">${m.relScale.toFixed(1)}×</div><div>Quadratic Growth vs. n = 512</div></div>
        </div>

        <div class="cell-math-breakdown" style="margin-top:10px;">
          <strong>Assumptions:</strong> Batch <code>B=${perfState.batch}</code>, Heads <code>h=${perfState.heads}</code>, <code>d_head=${perfState.dHead}</code>, Dtype <code>${perfState.bytesPerElem} bytes/elem</code> (1 layer). ${m.implNote}
        </div>

        <div class="m6-pipeline-table-wrap" style="margin-top:14px;">
          <table class="data-table">
            <caption>Attention Implementation Trade-Offs</caption>
            <thead><tr><th>Strategy</th><th>Score Compute</th><th>Attention Memory</th><th>Notes</th></tr></thead>
            <tbody>
              ${implRows.map((r) => `<tr><td><strong>${r[0]}</strong></td><td><code>${r[1]}</code></td><td><code>${r[2]}</code></td><td>${r[3]}</td></tr>`).join("")}
            </tbody>
          </table>
        </div>
      </div>

      <div class="interactive-panel">
        <div class="panel-toolbar">
          <span class="toolbar-title"><i data-lucide="cpu" aria-hidden="true"></i> FlashAttention Tiled SRAM Simulator (Conceptual)</span>
          <div class="toolbar-actions">
            <button type="button" id="pl-flash-step" class="btn btn-primary btn-sm">Next Block (${tileIdx + 1}/16)</button>
            <button type="button" id="pl-flash-reset" class="btn btn-ghost btn-sm">Reset</button>
          </div>
        </div>
        <div class="heatmap-layout">
          <div class="flash-tile-grid">
            ${Array.from({ length: 16 }, (_, i) => {
              const cls = i === tileIdx ? "active-tile" : i < tileIdx ? "done-tile" : "";
              return `<div class="flash-tile ${cls}">Q${Math.floor(i / 4) + 1}·KV${(i % 4) + 1}</div>`;
            }).join("")}
          </div>
          <div class="cell-math-breakdown" style="margin:0;">
            <strong>SRAM Tile (${Math.floor(tileIdx / 4) + 1}, ${(tileIdx % 4) + 1}):</strong><br>
            1. Load small Query block Q<sub>${Math.floor(tileIdx / 4) + 1}</sub> and Key/Value blocks K<sub>${(tileIdx % 4) + 1}</sub>, V<sub>${(tileIdx % 4) + 1}</sub> from HBM → fast SRAM.<br>
            2. Compute local tile dot products and update online softmax running max <code>m</code> and sum <code>ℓ</code>.<br>
            3. Accumulate rescaled partial output directly without ever storing the full n×n matrix in HBM.<br>
            <small style="color:var(--text-muted);">Conceptual animation illustrating memory-hierarchy tiling — not a real GPU hardware benchmark.</small>
          </div>
        </div>
      </div>`;
    if (window.lucide) window.lucide.createIcons();
  }

  document.addEventListener("click", (e) => {
    if (e.target.closest("#pl-flash-step")) {
      perfState.flashTile = (perfState.flashTile + 1) % 16;
      renderPerfLab();
    } else if (e.target.closest("#pl-flash-reset")) {
      perfState.flashTile = 0;
      renderPerfLab();
    }
  });

  document.addEventListener("input", (e) => {
    if (e.target.id === "pl-n") {
      perfState.n = Number(e.target.value);
      const m = calcMetrics(perfState);
      const lbl = document.getElementById("pl-n-lbl");
      const box = document.getElementById("pl-metrics-box");
      if (lbl) lbl.textContent = String(perfState.n);
      if (box) {
        box.innerHTML = `
          <div class="stat-card"><div class="stat-big">${Math.round(m.totalScoreEntries).toLocaleString()}</div><div>Active Score Entries (1 Layer)</div></div>
          <div class="stat-card"><div class="stat-big">${m.peakMatrixMB.toFixed(2)} MB</div><div>Estimated Peak Attention Buffer (Dense Math: ${m.denseMB.toFixed(2)} MB)</div></div>
          <div class="stat-card"><div class="stat-big">${m.scoreGflops.toFixed(2)} GF</div><div>Score O(n²d_k) Estimate (Full Layer w/ Proj+AV: ${m.totalGflops.toFixed(2)} GF)</div></div>
          <div class="stat-card"><div class="stat-big">${m.relScale.toFixed(1)}×</div><div>Quadratic Growth vs. n = 512</div></div>`;
      }
    }
  });

  document.addEventListener("change", (e) => {
    const t = e.target;
    if (t.id === "pl-h") { perfState.heads = Number(t.value); renderPerfLab(); }
    else if (t.id === "pl-dh") { perfState.dHead = Number(t.value); renderPerfLab(); }
    else if (t.id === "pl-b") { perfState.batch = Number(t.value); renderPerfLab(); }
    else if (t.id === "pl-prec") { perfState.bytesPerElem = Number(t.value); renderPerfLab(); }
    else if (t.id === "pl-impl") { perfState.impl = t.value; renderPerfLab(); }
  });

  document.addEventListener("DOMContentLoaded", renderPerfLab);
})();
