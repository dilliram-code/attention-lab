/**
 * Attentio — Feature 6: Tensor Inspector, Operations Lab,
 * Matrix Dimension Debugger & Numerical Precision Explorer (FP32 / FP16 / BF16)
 */
(function () {
  "use strict";

  const tiState = {
    selectedTensor: "Q",
    selectedOp: "matmul",
    dimA: [3, 4],
    dimB: [3, 3],
    precisionVal: 3.1415927,
  };

  // Simulated IEEE-754 mantissa truncation in pure JS (educational simulation only)
  function simulatePrecision(num, bitsMantissa) {
    if (!Number.isFinite(num) || num === 0) return 0;
    const sign = num < 0 ? -1 : 1;
    const abs = Math.abs(num);
    const exp = Math.floor(Math.log2(abs));
    const factor = Math.pow(2, bitsMantissa - exp);
    return sign * (Math.round(abs * factor) / factor);
  }

  function renderTensorInspector() {
    const root = document.getElementById("tensor-inspector-root");
    const A = window.Attentio;
    if (!root || !A) return;

    const { X, W_Q, W_K, W_V } = A.state.e2e;
    const res = A.math.calculateFullSelfAttention(X, W_Q, W_K, W_V, { dk: W_K[0].length });
    const { fmt, renderMatrix } = A.helpers;

    const catalog = [
      { id: "X", data: X, dtype: "Float64 (JS Number)", src: "Input Embeddings", op: "Token lookup", desc: "Initial embedding vectors stacked by token", chapter: "module-2" },
      { id: "Q", data: res.Q, dtype: "Float64 (JS Number)", src: "X, W_Q", op: "matrixMultiply(X, W_Q)", desc: "Query search vectors (Blue)", chapter: "module-3" },
      { id: "K", data: res.K, dtype: "Float64 (JS Number)", src: "X, W_K", op: "matrixMultiply(X, W_K)", desc: "Key label vectors (Purple)", chapter: "module-3" },
      { id: "V", data: res.V, dtype: "Float64 (JS Number)", src: "X, W_V", op: "matrixMultiply(X, W_V)", desc: "Value payload vectors (Orange)", chapter: "module-3" },
      { id: "S", data: res.scaledScores, dtype: "Float64 (JS Number)", src: "Q, K", op: "scaleScores(QKᵀ, d_k)", desc: "Scaled pairwise dot-product scores", chapter: "module-4" },
      { id: "A", data: res.weights, dtype: "Float64 (JS Number)", src: "S", op: "softmaxMatrix(S)", desc: "Row-normalized attention weights (Σ=1)", chapter: "module-6" },
      { id: "O", data: res.output, dtype: "Float64 (JS Number)", src: "A, V", op: "matrixMultiply(A, V)", desc: "Contextual output vectors", chapter: "module-7" },
    ];

    const activeT = catalog.find((c) => c.id === tiState.selectedTensor) || catalog[1];
    const shapeStr = `${activeT.data.length} × ${activeT.data[0].length}`;

    // Supported operations live demos
    const vecA = res.Q[0];
    const vecB = res.K[1];
    const ops = {
      vector: { name: "Vector Addition", expr: "Q₁ + K₂", out: JSON.stringify(vecA.map((v, i) => v + vecB[i])) },
      dot: { name: "Dot Product", expr: "Q₁ · K₂", out: String(A.math.dotProduct(vecA, vecB)) },
      transpose: { name: "Matrix Transpose", expr: "Kᵀ (3×3 → 3×3)", out: JSON.stringify(res.K_T) },
      matmul: { name: "Matrix Multiplication", expr: "Q(3×3) × Kᵀ(3×3)", out: JSON.stringify(res.rawScores) },
      softmax: { name: "Softmax", expr: "softmax(S[0])", out: JSON.stringify(res.weights[0].map((v) => Number(v.toFixed(3)))) },
      elemwise: { name: "Element-wise Multiply", expr: "Q₁ ⊙ K₂", out: JSON.stringify(vecA.map((v, i) => v * vecB[i])) },
      weighted: { name: "Weighted Aggregation", expr: "A[0] · V", out: JSON.stringify(A.math.calculateWeightedSum(res.weights[0], res.V).map((v) => Number(v.toFixed(3)))) },
      reshape: { name: "Reshape", expr: "Q(3×3) → (1×9)", out: JSON.stringify([res.Q.flat()]) },
      concat: { name: "Concatenation", expr: "Concat(Q₁, K₁)", out: JSON.stringify([...res.Q[0], ...res.K[0]]) },
      slice: { name: "Slicing", expr: "V.slice(0, 2)", out: JSON.stringify(res.V.slice(0, 2)) },
    };
    const curOp = ops[tiState.selectedOp] || ops.matmul;

    // Matrix Dimension Debugger
    const [rA, cA] = tiState.dimA;
    const [rB, cB] = tiState.dimB;
    const dimValid = cA === rB;

    // Numerical Precision Explorer
    const pVal = tiState.precisionVal;
    const fp32 = simulatePrecision(pVal, 23);
    const fp16 = simulatePrecision(pVal, 10);
    const bf16 = simulatePrecision(pVal, 7);

    root.innerHTML = `
      <div class="interactive-panel">
        <div class="panel-toolbar">
          <span class="toolbar-title"><i data-lucide="microscope" aria-hidden="true"></i> Live Tensor Table (Connected to End-to-End Engine)</span>
          <a href="#${activeT.chapter}" class="btn btn-ghost btn-sm">Open Related Chapter (${activeT.id}) →</a>
        </div>
        <div class="toolbar-actions" style="margin-bottom:10px;">
          ${catalog
            .map(
              (c) =>
                `<button type="button" class="btn btn-sm ${c.id === activeT.id ? "btn-primary" : "btn-outline"}" data-ti-tensor="${c.id}">${c.id} (${c.data.length}×${c.data[0].length})</button>`
            )
            .join("")}
        </div>
        <div class="tensor-table-wrap">
          <table class="data-table">
            <thead><tr><th>Attribute</th><th>Inspected Value</th></tr></thead>
            <tbody>
              <tr><td><strong>Variable Name</strong></td><td><code>${activeT.id}</code></td></tr>
              <tr><td><strong>Shape</strong></td><td><code>(${shapeStr})</code> — 2D Matrix</td></tr>
              <tr><td><strong>Data Type</strong></td><td>${activeT.dtype}</td></tr>
              <tr><td><strong>Source</strong></td><td>${activeT.src}</td></tr>
              <tr><td><strong>Operation Applied</strong></td><td><code>${activeT.op}</code></td></tr>
              <tr><td><strong>Description</strong></td><td>${activeT.desc}</td></tr>
            </tbody>
          </table>
        </div>
        <div style="margin-top:12px;">${renderMatrix(activeT.data, { label: `${activeT.id} (${shapeStr})`, decimals: activeT.id === "X" ? 0 : 3 })}</div>
      </div>

      <div class="interactive-panel">
        <div class="panel-toolbar"><span class="toolbar-title"><i data-lucide="wrench" aria-hidden="true"></i> Supported Tensor Operations (Live Output)</span></div>
        <div class="toolbar-actions" style="margin-bottom:10px;">
          ${Object.entries(ops)
            .map(
              ([id, o]) =>
                `<button type="button" class="adv-tab-btn ${id === tiState.selectedOp ? "active" : ""}" data-ti-op="${id}">${o.name}</button>`
            )
            .join("")}
        </div>
        <div class="dim-calc-line"><strong>${curOp.name}:</strong> <code>${curOp.expr}</code> → <code>${curOp.out}</code></div>
      </div>

      <div class="two-col-cards">
        <article class="interactive-panel" style="margin:0;">
          <div class="panel-toolbar"><span class="toolbar-title">Matrix Dimension Debugger (A × B)</span></div>
          <div class="m4-controls-grid">
            <div class="control-box">
              <label><strong>Matrix A Shape:</strong></label>
              <div style="display:flex;gap:6px;align-items:center;">
                <input type="number" min="1" max="12" value="${rA}" id="ti-ra" style="width:60px;" aria-label="Matrix A rows"> ×
                <input type="number" min="1" max="12" value="${cA}" id="ti-ca" style="width:60px;" aria-label="Matrix A cols">
              </div>
            </div>
            <div class="control-box">
              <label><strong>Matrix B Shape:</strong></label>
              <div style="display:flex;gap:6px;align-items:center;">
                <input type="number" min="1" max="12" value="${rB}" id="ti-rb" style="width:60px;" aria-label="Matrix B rows"> ×
                <input type="number" min="1" max="12" value="${cB}" id="ti-cb" style="width:60px;" aria-label="Matrix B cols">
              </div>
            </div>
          </div>
          <div class="toolbar-actions" style="margin-bottom:8px;">
            <button type="button" class="btn btn-ghost btn-sm" id="ti-dim-valid-btn">Test Valid (3×4 · 4×3)</button>
            <button type="button" class="btn btn-ghost btn-sm" id="ti-dim-invalid-btn">Test Invalid (3×4 · 3×3)</button>
          </div>
          <div class="validation-panel ${dimValid ? "valid" : "invalid"}">
            ${
              dimValid
                ? `<strong>✓ Compatible!</strong> Inner dimensions match (<code>${cA} === ${rB}</code>). Output shape = <strong>(${rA} × ${cB})</strong>.`
                : `<strong>✗ Dimension Mismatch!</strong><br>Expected Matrix B rows = <code>${cA}</code> (to match Matrix A columns), got <code>${rB}</code>.<br><em>Suggested fix:</em> Transpose Matrix B (if its columns equal ${cA}) or adjust projection width to (${cA} × ${cB}).`
            }
          </div>
        </article>

        <article class="interactive-panel" style="margin:0;">
          <div class="panel-toolbar"><span class="toolbar-title">Simulated Numerical Precision Explorer</span></div>
          <label class="field-label" for="ti-prec-input">Test scalar value:</label>
          <input id="ti-prec-input" type="number" step="any" value="${pVal}" style="width:100%;margin-bottom:10px;">
          <div class="precision-compare-grid">
            <div class="precision-card"><strong>FP32 (23-bit mantissa)</strong><br><code>${fp32}</code><br><small>High precision baseline</small></div>
            <div class="precision-card"><strong>FP16 (10-bit mantissa)</strong><br><code>${fp16}</code><br><small>Narrower range, 2 bytes</small></div>
            <div class="precision-card"><strong>BF16 (7-bit mantissa)</strong><br><code>${bf16}</code><br><small>FP32 range, coarser steps</small></div>
          </div>
          <p class="field-hint" style="margin-top:8px;margin-bottom:0;">Clearly labeled JS mantissa rounding simulation — JavaScript natively uses IEEE-754 Float64 rather than GPU FP16/BF16 hardware.</p>
        </article>
      </div>
    `;
    if (window.lucide) window.lucide.createIcons();
  }

  document.addEventListener("click", (e) => {
    const t = e.target;
    const tBtn = t.closest("[data-ti-tensor]");
    if (tBtn) {
      tiState.selectedTensor = tBtn.dataset.tiTensor;
      renderTensorInspector();
      return;
    }
    const opBtn = t.closest("[data-ti-op]");
    if (opBtn) {
      tiState.selectedOp = opBtn.dataset.tiOp;
      renderTensorInspector();
      return;
    }
    if (t.closest("#ti-dim-valid-btn")) {
      tiState.dimA = [3, 4];
      tiState.dimB = [4, 3];
      renderTensorInspector();
      return;
    }
    if (t.closest("#ti-dim-invalid-btn")) {
      tiState.dimA = [3, 4];
      tiState.dimB = [3, 3];
      renderTensorInspector();
    }
  });

  document.addEventListener("input", (e) => {
    const t = e.target;
    if (["ti-ra", "ti-ca", "ti-rb", "ti-cb"].includes(t.id)) {
      const v = Math.max(1, Math.min(12, Number(t.value) || 1));
      if (t.id === "ti-ra") tiState.dimA[0] = v;
      if (t.id === "ti-ca") tiState.dimA[1] = v;
      if (t.id === "ti-rb") tiState.dimB[0] = v;
      if (t.id === "ti-cb") tiState.dimB[1] = v;
      renderTensorInspector();
      return;
    }
    if (t.id === "ti-prec-input") {
      const v = Number(t.value);
      if (Number.isFinite(v)) {
        tiState.precisionVal = v;
        renderTensorInspector();
      }
      return;
    }
    if (t.dataset.e2eMat) {
      renderTensorInspector();
    }
  });

  window.renderTensorInspector = renderTensorInspector;
  document.addEventListener("DOMContentLoaded", renderTensorInspector);
})();
