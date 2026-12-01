/**
 * Attentio — Feature 5: Attention X-Ray
 * Multi-layer, Multi-head Inspector with Heatmap, Token Connections,
 * Head Comparison, Layer Comparison, Distribution, and Numerical Table.
 */
(function () {
  "use strict";

  const A = () => window.Attentio;

  const xrayState = {
    layer: 0, // 0..2 (3 toy layers)
    head: 0,  // 0..3 (4 toy heads)
    queryIdx: 0,
    vizMode: "heatmap", // 'heatmap' | 'connections' | 'heads' | 'layers' | 'dist'
    threshold: 0.1,
  };

  // Distinct illustrative head projection matrices for Toy X-Ray (computed via Attentio.math)
  const HEAD_PROJ = [
    [[1, 0], [0, 1], [0, 0]],
    [[0, 1], [1, 0], [0.5, 0]],
    [[1, 1], [0, 0.5], [1, 0]],
    [[0.4, 0.6], [0.6, 0.4], [0.5, 0.5]],
  ];

  function computeToyLayers() {
    const math = A().math;
    const { X, W_Q, W_K, W_V, tokens } = A().state.e2e;
    let curX = A().helpers.cloneMatrix(X);
    const layers = [];

    for (let l = 0; l < 3; l += 1) {
      const Q_base = math.matrixMultiply(curX, W_Q);
      const K_base = math.matrixMultiply(curX, W_K);
      const V_base = math.matrixMultiply(curX, W_V);

      const heads = HEAD_PROJ.map((hp, hIdx) => {
        // Layer-dependent subtle rotation/scaling so layers differ mathematically
        const scaledHp = hp.map((row) => row.map((v) => v * (1 + l * 0.25 - hIdx * 0.05)));
        const Qh = math.matrixMultiply(Q_base, scaledHp);
        const Kh = math.matrixMultiply(K_base, scaledHp);
        const Vh = math.matrixMultiply(V_base, scaledHp);
        return math.calculateAttention(Qh, Kh, Vh, { dk: 2 });
      });
      layers.push(heads);
      // Feed Layer l Head 0 output + residual into next layer's first 2 columns
      curX = curX.map((row, r) => [
        row[0] + heads[0].output[r][0] * 0.3,
        row[1] + heads[0].output[r][1] * 0.3,
        row[2],
        row[3],
      ]);
    }
    return { tokens, layers };
  }

  function renderAttentionXRay() {
    const root = document.getElementById("attention-xray-root");
    if (!root || !A()) return;
    const { tokens, layers } = computeToyLayers();
    const { fmt, escapeHtml, renderHeatmap, drawAttentionArcs } = A().helpers;
    const activeWeights = layers[xrayState.layer][xrayState.head].weights;
    const qIdx = Math.min(xrayState.queryIdx, tokens.length - 1);

    const realState = window.AttentioRealModel?.getState?.();
    const realNote = realState?.lastResult
      ? `<div class="disclaimer-banner" style="margin-top:0;margin-bottom:12px;"><i data-lucide="info" aria-hidden="true"></i><div><strong>Real Model Status:</strong> Loaded <code>${escapeHtml(realState.lastResult.modelId)}</code> (${realState.lastResult.numLayers} layers, ${realState.lastResult.numHeads} heads). Because its standard ONNX export does not expose internal <code>attentions</code> tensors, Attention X-Ray below displays live <strong>Toy Transformer</strong> multi-layer matrices computed by our JS engine rather than fabricating real model attention.</div></div>`
      : "";

    let mainView = "";
    if (xrayState.vizMode === "heatmap") {
      mainView = `<div style="overflow-x:auto;">${renderHeatmap(activeWeights, tokens, { interactive: false })}</div>`;
    } else if (xrayState.vizMode === "connections") {
      const rowW = activeWeights[qIdx];
      const filteredW = rowW.map((w) => (w >= xrayState.threshold ? w : 0));
      mainView = `
        <div class="slider-control-row">
          <label for="xray-thresh">Connection Threshold: <strong id="xray-thresh-val">${fmt(xrayState.threshold, 2)}</strong></label>
          <input id="xray-thresh" type="range" min="0" max="0.6" step="0.05" value="${xrayState.threshold}">
        </div>
        <div class="arc-stage">
          <svg id="xray-arc-svg" class="xray-connections-svg" viewBox="0 0 600 150"></svg>
          <div class="token-row" style="grid-template-columns:repeat(${tokens.length}, 1fr);min-inline-size:320px;">
            ${tokens
              .map(
                (t, i) => `
              <div class="token-pill-btn ${i === qIdx ? "is-query" : filteredW[i] > 0 ? "is-target-high" : ""}">
                <span>${escapeHtml(t)}</span>
                <span class="token-score-tag">${fmt(rowW[i], 2)}</span>
              </div>`
              )
              .join("")}
          </div>
        </div>`;
    } else if (xrayState.vizMode === "heads") {
      mainView = `
        <div class="heads-compare-grid">
          ${layers[xrayState.layer]
            .map(
              (h, idx) => `
            <div class="head-mini-card">
              <h4>Layer ${xrayState.layer + 1} · Head ${idx + 1}</h4>
              ${renderHeatmap(h.weights, tokens, { interactive: false })}
            </div>`
            )
            .join("")}
        </div>`;
    } else if (xrayState.vizMode === "layers") {
      mainView = `
        <div class="heads-compare-grid">
          ${layers
            .map(
              (layerHeads, lIdx) => `
            <div class="head-mini-card">
              <h4>Layer ${lIdx + 1} · Head ${xrayState.head + 1}</h4>
              ${renderHeatmap(layerHeads[xrayState.head].weights, tokens, { interactive: false })}
            </div>`
            )
            .join("")}
        </div>`;
    } else {
      const rowW = activeWeights[qIdx];
      mainView = `
        <h4>Attention Distribution for Query “${escapeHtml(tokens[qIdx])}” (Layer ${xrayState.layer + 1}, Head ${xrayState.head + 1})</h4>
        <div class="bars-container">
          ${rowW
            .map(
              (w, c) => `
            <div class="prob-bar-row">
              <span>→ ${escapeHtml(tokens[c])}</span>
              <div class="bar-track"><div class="bar-fill" style="width:${(w * 100).toFixed(1)}%;background:var(--purple-k);"></div></div>
              <span>${fmt(w, 3)}</span>
            </div>`
            )
            .join("")}
        </div>`;
    }

    root.innerHTML = `
      <div class="interactive-panel">
        ${realNote}
        <div class="panel-toolbar">
          <span class="toolbar-title"><i data-lucide="scan-eye" aria-hidden="true"></i> Toy Multi-Layer &amp; Multi-Head X-Ray</span>
          <span class="pill pill-cyan">Calculated Live by Attentio JS Engine</span>
        </div>

        <div class="m4-controls-grid" style="margin-bottom:12px;">
          <div class="control-box">
            <label for="xray-layer"><strong>Layer:</strong></label>
            <select id="xray-layer" class="select-input select-sm">
              ${[0, 1, 2].map((l) => `<option value="${l}" ${l === xrayState.layer ? "selected" : ""}>Layer ${l + 1}</option>`).join("")}
            </select>
          </div>
          <div class="control-box">
            <label for="xray-head"><strong>Attention Head:</strong></label>
            <select id="xray-head" class="select-input select-sm">
              ${[0, 1, 2, 3].map((h) => `<option value="${h}" ${h === xrayState.head ? "selected" : ""}>Head ${h + 1}</option>`).join("")}
            </select>
          </div>
          <div class="control-box">
            <label for="xray-query"><strong>Query Token:</strong></label>
            <select id="xray-query" class="select-input select-sm">
              ${tokens.map((t, i) => `<option value="${i}" ${i === qIdx ? "selected" : ""}>${escapeHtml(t)}</option>`).join("")}
            </select>
          </div>
        </div>

        <div class="toolbar-actions" style="margin-bottom:14px;">
          ${[
            ["heatmap", "Mode A: Heatmap"],
            ["connections", "Mode B: Token Connections"],
            ["heads", "Mode C: Head Comparison"],
            ["layers", "Mode D: Layer Comparison"],
            ["dist", "Mode E: Distribution"],
          ]
            .map(
              ([id, lbl]) =>
                `<button type="button" class="adv-tab-btn ${xrayState.vizMode === id ? "active" : ""}" data-xray-mode="${id}">${lbl}</button>`
            )
            .join("")}
        </div>

        ${mainView}

        <div class="disclaimer-banner" style="margin-top:14px;">
          <i data-lucide="alert-circle" aria-hidden="true"></i>
          <div>
            Different heads can produce distinct weighting patterns, yet head specialization should not be inferred from a colorful heatmap alone, and attention weights are not complete causal explanations.
          </div>
        </div>
      </div>`;

    if (xrayState.vizMode === "connections") {
      const filteredW = activeWeights[qIdx].map((w) => (w >= xrayState.threshold ? w : 0));
      drawAttentionArcs(document.getElementById("xray-arc-svg"), tokens, qIdx, filteredW);
    }
    if (window.lucide) window.lucide.createIcons();
  }

  document.addEventListener("click", (e) => {
    const mBtn = e.target.closest("[data-xray-mode]");
    if (mBtn) {
      xrayState.vizMode = mBtn.dataset.xrayMode;
      renderAttentionXRay();
    }
  });

  document.addEventListener("change", (e) => {
    const t = e.target;
    if (t.id === "xray-layer") { xrayState.layer = Number(t.value); renderAttentionXRay(); }
    else if (t.id === "xray-head") { xrayState.head = Number(t.value); renderAttentionXRay(); }
    else if (t.id === "xray-query") { xrayState.queryIdx = Number(t.value); renderAttentionXRay(); }
  });

  document.addEventListener("input", (e) => {
    if (e.target.id === "xray-thresh") {
      xrayState.threshold = Number(e.target.value);
      const lbl = document.getElementById("xray-thresh-val");
      if (lbl) lbl.textContent = xrayState.threshold.toFixed(2);
      const { tokens, layers } = computeToyLayers();
      const rowW = layers[xrayState.layer][xrayState.head].weights[xrayState.queryIdx];
      const filteredW = rowW.map((w) => (w >= xrayState.threshold ? w : 0));
      A()?.helpers?.drawAttentionArcs(document.getElementById("xray-arc-svg"), tokens, xrayState.queryIdx, filteredW);
    }
  });

  window.renderAttentionXRay = renderAttentionXRay;
  document.addEventListener("DOMContentLoaded", renderAttentionXRay);
})();
