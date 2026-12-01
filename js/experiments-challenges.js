/**
 * Attentio — Connected Learn/Playground Modes, Simulators, What-If Labs,
 * Architecture Explorer, and Beginner/Intermediate/Advanced Challenges.
 * Reuses window.Attentio.math & state with zero math duplication.
 */
(function () {
  "use strict";

  const A = () => window.Attentio;

  const simState = {
    ch1Preset: "tired", // 'tired' | 'narrow' | 'custom'
    ch1CustomText: "The robot picked up the cup because it was empty",
    ch1SelectedIdx: 7,

    ch2Tokens: ["The", "cat", "sat"],
    ch2Dim: 4,

    ch3X: [
      [1, 0, 2],
      [0, 1, 1],
    ],
    ch3W: [
      [1, 0],
      [0, 1],
      [1, -1],
    ],

    ch4Q: [2, 1],
    ch4K: [1, 2],

    ch5Temp: 1.0,

    flowStep: 0,

    ch9PadLast: false,
    ch9CustomMask: [
      [0, -Infinity, -Infinity],
      [0, 0, -Infinity],
      [0, 0, 0],
    ],

    ch10Dmodel: 16,
    ch10Heads: 4,

    ch11Pos: 2,
    ch11Dmodel: 8,

    ch12Arch: "decoder",
    ch12Norm: "prenorm",
    ch12SelectedPart: "mha",

    ch13N: 2048,
    ch13Heads: 16,
    ch13Bytes: 2,

    ch14Step: 3,

    ch15Hq: 8,
    ch15Hkv: 2,

    ch16TileIdx: 0,

    archSelected: "mha",

    challengeLevel: "all",
    challengeState: {}, // { id: { input, solved, attempts, hintShown, solutionShown } }
  };

  /* ========================================================================
     MODE SWITCHING & CONNECTED NAVIGATION
     ======================================================================== */

  function setLearningMode(mode, scrollTargetId = null) {
    document.body.dataset.learningMode = mode;
    document.querySelectorAll(".mode-btn[data-mode]").forEach((btn) => {
      const active = btn.dataset.mode === mode;
      btn.classList.toggle("active", active);
      btn.setAttribute("aria-pressed", String(active));
    });
    try {
      localStorage.setItem("attentio-mode", mode);
    } catch (e) {
      // ignore
    }
    if (scrollTargetId) {
      const el = document.getElementById(scrollTargetId);
      if (el) el.scrollIntoView({ behavior: "smooth", block: "start" });
    }
  }

  /* ========================================================================
     CH 1 SENTENCE CONTRAST & CUSTOM EXPLORER
     ======================================================================== */

  function renderCh1Explorer() {
    const root = document.getElementById("ch1-sentence-explorer");
    if (!root || !A()) return;
    const { fmt, escapeHtml, drawAttentionArcs, getM1WeightsForToken } = A().helpers;

    const presets = {
      tired: {
        tokens: ["The", "animal", "didn't", "cross", "the", "street", "because", "it", "was", "too", "tired"],
        itWeights: [0.02, 0.56, 0.03, 0.04, 0.01, 0.08, 0.04, 0.06, 0.02, 0.02, 0.12],
        note: 'With ending "tired", illustrative attention places high weight on "animal" (0.56) and "tired" (0.12).',
      },
      narrow: {
        tokens: ["The", "animal", "didn't", "cross", "the", "street", "because", "it", "was", "too", "narrow"],
        itWeights: [0.01, 0.09, 0.03, 0.05, 0.03, 0.54, 0.04, 0.06, 0.02, 0.02, 0.11],
        note: 'Changing only the final word to "narrow" shifts illustrative weight for "it" onto "street" (0.54) and "narrow" (0.11).',
      },
    };

    let tokens, weights, note;
    if (simState.ch1Preset === "custom") {
      tokens = simState.ch1CustomText.trim().split(/\s+/).filter(Boolean).slice(0, 12);
      if (tokens.length === 0) tokens = ["Type", "a", "sentence"];
      if (simState.ch1SelectedIdx >= tokens.length) simState.ch1SelectedIdx = 0;
      const raw = tokens.map((_, j) => {
        const d = Math.abs(j - simState.ch1SelectedIdx);
        return d === 0 ? 2.1 : d === 1 ? 1.3 : 0.3;
      });
      weights = A().math.softmax(raw);
      note = `Custom sentence exploration for token "${tokens[simState.ch1SelectedIdx]}" (position ${simState.ch1SelectedIdx}).`;
    } else {
      const p = presets[simState.ch1Preset];
      tokens = p.tokens;
      if (simState.ch1SelectedIdx >= tokens.length) simState.ch1SelectedIdx = 7;
      weights =
        simState.ch1SelectedIdx === 7
          ? p.itWeights
          : A().math.softmax(
              tokens.map((_, j) => (j === simState.ch1SelectedIdx ? 2.2 : Math.abs(j - simState.ch1SelectedIdx) <= 2 ? 1.1 : 0.2))
            );
      note = simState.ch1SelectedIdx === 7 ? p.note : `Inspecting token "${tokens[simState.ch1SelectedIdx]}" at position ${simState.ch1SelectedIdx}.`;
    }

    root.innerHTML = `
      <div class="panel-toolbar">
        <span class="toolbar-title"><i data-lucide="split" aria-hidden="true"></i> Context Contrast &amp; Custom Sentence Explorer</span>
        <div class="toolbar-actions">
          <button type="button" class="btn btn-sm ${simState.ch1Preset === "tired" ? "btn-primary" : "btn-ghost"}" data-ch1-preset="tired">“…too tired”</button>
          <button type="button" class="btn btn-sm ${simState.ch1Preset === "narrow" ? "btn-primary" : "btn-ghost"}" data-ch1-preset="narrow">“…too narrow”</button>
          <button type="button" class="btn btn-sm ${simState.ch1Preset === "custom" ? "btn-primary" : "btn-ghost"}" data-ch1-preset="custom">Custom Sentence</button>
        </div>
      </div>
      ${
        simState.ch1Preset === "custom"
          ? `<div class="input-row"><label for="ch1-custom-input" class="field-label">Enter your own sentence (max 12 tokens):</label><input id="ch1-custom-input" type="text" value="${escapeHtml(simState.ch1CustomText)}" maxlength="120"></div>`
          : ""
      }
      <div class="arc-stage">
        <svg id="ch1-contrast-svg" class="arc-svg" viewBox="0 0 920 140" role="img" aria-label="Sentence attention arcs"></svg>
        <div class="token-row" style="grid-template-columns:repeat(${tokens.length}, minmax(56px, 1fr));">
          ${tokens
            .map(
              (tok, idx) => `
            <button type="button" class="token-pill-btn ${idx === simState.ch1SelectedIdx ? "is-query" : weights[idx] >= 0.2 ? "is-target-high" : ""}" data-ch1-tok="${idx}">
              <span>${escapeHtml(tok)}</span>
              <span class="token-score-tag">pos ${idx} · ${fmt(weights[idx], 2)}</span>
            </button>`
            )
            .join("")}
        </div>
      </div>
      <div class="m1-readout" style="margin-top:10px;">${note} <em>(Illustrative calculation — not extracted from a trained LLM.)</em></div>
    `;
    drawAttentionArcs(document.getElementById("ch1-contrast-svg"), tokens, simState.ch1SelectedIdx, weights);
    if (window.lucide) window.lucide.createIcons();
  }

  /* ========================================================================
     CH 2 EMBEDDING EXPLORER
     ======================================================================== */

  function renderCh2Explorer() {
    const root = document.getElementById("ch2-embedding-explorer");
    if (!root || !A()) return;
    const { fmt, escapeHtml, renderMatrix } = A().helpers;
    const n = simState.ch2Tokens.length;
    const dModel = simState.ch2Dim;

    const matrix = simState.ch2Tokens.map((word, pos) =>
      Array.from({ length: dModel }, (_, d) => {
        const seed = word.split("").reduce((s, ch) => s + ch.charCodeAt(0), 17 + pos * 11);
        return Number((((seed * (d + 3)) % 89) / 100 + 0.08).toFixed(2));
      })
    );

    root.innerHTML = `
      <div style="padding:14px;border-radius:var(--radius-md);background:rgba(11,18,32,0.45);border:1px solid var(--border-subtle);">
        <div class="panel-toolbar">
          <span class="toolbar-title">Embedding Matrix Shape Explorer: X ∈ ℝ<sup>(${n} × ${dModel})</sup></span>
          <div class="toolbar-actions">
            <button type="button" class="btn btn-secondary btn-sm" id="ch2-add-tok">+ Add Token</button>
            <button type="button" class="btn btn-ghost btn-sm" id="ch2-rem-tok" ${n <= 2 ? "disabled" : ""}>− Remove Token</button>
            <label class="field-label-inline">d<sub>model</sub>:
              <select id="ch2-dim-select" class="select-input select-sm">
                ${[2, 3, 4, 6].map((d) => `<option value="${d}" ${d === dModel ? "selected" : ""}>${d}</option>`).join("")}
              </select>
            </label>
          </div>
        </div>
        <div style="overflow-x:auto;">
          ${renderMatrix(matrix, { label: `X (${n} tokens × ${dModel} dims)`, decimals: 2, rowLabels: simState.ch2Tokens })}
        </div>
      </div>`;
  }

  /* ========================================================================
     CH 3 PROJECTION LABORATORY
     ======================================================================== */

  function renderCh3Lab() {
    const root = document.getElementById("ch3-projection-lab");
    if (!root || !A()) return;
    const { matrixMultiply } = A().math;
    const { renderMatrix } = A().helpers;

    const baseX = [
      [1, 0, 2],
      [0, 1, 1],
    ];
    const baseW = [
      [1, 0],
      [0, 1],
      [1, -1],
    ];
    const baseOut = matrixMultiply(baseX, baseW);
    const liveOut = matrixMultiply(simState.ch3X, simState.ch3W);

    root.innerHTML = `
      <div class="panel-toolbar">
        <span class="toolbar-title"><i data-lucide="sliders" aria-hidden="true"></i> Projection Laboratory: Edit X (2×3) and W (3×2)</span>
        <button type="button" id="ch3-lab-reset" class="btn btn-ghost btn-sm">Reset Matrices</button>
      </div>
      <div class="e2e-inputs-grid">
        <div class="editable-matrix-card">
          <h4>Editable Input X (2×3)</h4>
          <div class="editable-grid" style="grid-template-columns:repeat(3, 1fr);">
            ${simState.ch3X
              .map((row, r) =>
                row
                  .map(
                    (val, c) =>
                      `<input type="number" step="1" min="-5" max="5" value="${val}" data-ch3-mat="X" data-r="${r}" data-c="${c}" aria-label="X row ${r + 1} col ${c + 1}">`
                  )
                  .join("")
              )
              .join("")}
          </div>
        </div>
        <div class="editable-matrix-card">
          <h4 class="c-q">Editable Weight W (3×2)</h4>
          <div class="editable-grid" style="grid-template-columns:repeat(2, 1fr);">
            ${simState.ch3W
              .map((row, r) =>
                row
                  .map(
                    (val, c) =>
                      `<input type="number" step="1" min="-5" max="5" value="${val}" data-ch3-mat="W" data-r="${r}" data-c="${c}" aria-label="W row ${r + 1} col ${c + 1}">`
                  )
                  .join("")
              )
              .join("")}
          </div>
        </div>
      </div>
      <div class="stage-matrices-flex">
        ${renderMatrix(baseOut, { label: "Baseline Output (2×2)", decimals: 0 })}
        ${renderMatrix(liveOut, { label: "Your Modified Output (2×2)", labelClass: "c-q", decimals: 0 })}
      </div>
      <p class="field-hint" style="margin-top:8px;margin-bottom:0;">Note: Manually editing weights demonstrates linear projection algebra; real Transformer weights W_Q, W_K, W_V are learned by gradient descent.</p>
    `;
    if (window.lucide) window.lucide.createIcons();
  }

  /* ========================================================================
     CH 4 2D VECTOR ALIGNMENT SVG
     ======================================================================== */

  function renderCh4Alignment() {
    const root = document.getElementById("ch4-2d-alignment");
    if (!root || !A()) return;
    const { dotProduct } = A().math;
    const { fmt } = A().helpers;

    const q = simState.ch4Q;
    const k = simState.ch4K;
    const dot = dotProduct(q, k);
    const normQ = Math.hypot(q[0], q[1]) || 1e-6;
    const normK = Math.hypot(k[0], k[1]) || 1e-6;
    const cosSim = Math.max(-1, Math.min(1, dot / (normQ * normK)));
    const angleDeg = (Math.acos(cosSim) * 180) / Math.PI;
    const scaled = dot / Math.sqrt(2);

    const cx = 130;
    const cy = 130;
    const scale = 28;
    const qx = cx + q[0] * scale;
    const qy = cy - q[1] * scale;
    const kx = cx + k[0] * scale;
    const ky = cy - k[1] * scale;

    root.innerHTML = `
      <div class="panel-toolbar">
        <span class="toolbar-title"><i data-lucide="compass" aria-hidden="true"></i> 2D Vector Alignment: Dot Product vs. Cosine Similarity</span>
      </div>
      <div class="heatmap-layout">
        <svg viewBox="0 0 260 260" style="width:100%;max-width:260px;background:var(--bg-dark);border:1px solid var(--border-subtle);border-radius:10px;display:block;margin-inline:auto;" role="img" aria-label="2D vector alignment diagram">
          <line x1="0" y1="${cy}" x2="260" y2="${cy}" stroke="rgba(148,163,184,0.25)" />
          <line x1="${cx}" y1="0" x2="${cx}" y2="260" stroke="rgba(148,163,184,0.25)" />
          <line x1="${cx}" y1="${cy}" x2="${qx}" y2="${qy}" stroke="#3B82F6" stroke-width="3.5" stroke-linecap="round" />
          <circle cx="${qx}" cy="${qy}" r="5" fill="#3B82F6" />
          <text x="${qx + 6}" y="${qy - 4}" fill="#3B82F6" font-size="12" font-weight="700">q</text>
          <line x1="${cx}" y1="${cy}" x2="${kx}" y2="${ky}" stroke="#A78BFA" stroke-width="3.5" stroke-linecap="round" />
          <circle cx="${kx}" cy="${ky}" r="5" fill="#A78BFA" />
          <text x="${kx + 6}" y="${ky + 12}" fill="#A78BFA" font-size="12" font-weight="700">k</text>
        </svg>
        <div>
          <div class="m4-vector-sliders" style="margin-bottom:10px;">
            <div class="vec-editor-card">
              <div class="c-q"><strong>q = [<span id="ch4-q-lbl">${q.join(", ")}</span>]</strong></div>
              <div class="slider-mini-row"><span>q₁</span><input type="range" min="-3" max="3" step="0.5" value="${q[0]}" data-ch4-vec="q" data-dim="0"></div>
              <div class="slider-mini-row"><span>q₂</span><input type="range" min="-3" max="3" step="0.5" value="${q[1]}" data-ch4-vec="q" data-dim="1"></div>
            </div>
            <div class="vec-editor-card">
              <div class="c-k"><strong>k = [<span id="ch4-k-lbl">${k.join(", ")}</span>]</strong></div>
              <div class="slider-mini-row"><span>k₁</span><input type="range" min="-3" max="3" step="0.5" value="${k[0]}" data-ch4-vec="k" data-dim="0"></div>
              <div class="slider-mini-row"><span>k₂</span><input type="range" min="-3" max="3" step="0.5" value="${k[1]}" data-ch4-vec="k" data-dim="1"></div>
            </div>
          </div>
          <div id="ch4-align-metrics" class="dim-calc-line">
            Dot Product: <strong>${fmt(dot, 2)}</strong> | Scaled (÷√2): <strong>${fmt(scaled, 2)}</strong><br>
            Cosine Similarity: <strong>${fmt(cosSim, 3)}</strong> | Angle θ: <strong>${fmt(angleDeg, 1)}°</strong>
          </div>
        </div>
      </div>`;
    if (window.lucide) window.lucide.createIcons();
  }

  /* ========================================================================
     CH 5 TEMPERATURE & ENTROPY SOFTMAX LAB
     ======================================================================== */

  function renderCh5TempLab() {
    const root = document.getElementById("ch5-temp-lab");
    if (!root || !A()) return;
    const { softmax } = A().math;
    const { fmt } = A().helpers;

    const scores = A().state.m6Scores;
    const T = simState.ch5Temp;
    const probs = softmax(scores.map((s) => s / T));
    const maxVal = Math.max(...scores);
    const entropy = -probs.reduce((acc, p) => (p > 1e-12 ? acc + p * Math.log2(p) : acc), 0);

    root.innerHTML = `
      <div class="panel-toolbar">
        <span class="toolbar-title"><i data-lucide="thermometer" aria-hidden="true"></i> Temperature &amp; Entropy Explorer (Connected to [${scores.join(", ")}])</span>
        <span class="mono-badge">Entropy H = ${fmt(entropy, 3)} bits</span>
      </div>
      <div class="slider-control-row">
        <label for="ch5-temp-slider">Softmax Temperature <strong>T</strong>: <span id="ch5-temp-val" class="mono-badge">${fmt(T, 2)}</span></label>
        <input id="ch5-temp-slider" type="range" min="0.2" max="3.0" step="0.1" value="${T}">
      </div>
      <div id="ch5-temp-bars" class="bars-container">
        ${probs
          .map(
            (p, i) => `
          <div class="prob-bar-row" style="grid-template-columns:130px 1fr 64px;">
            <span>Score ${scores[i]} ${scores[i] === maxVal ? "★max" : ""}</span>
            <div class="bar-track"><div class="bar-fill" style="width:${(p * 100).toFixed(1)}%;background:var(--purple-k);"></div></div>
            <span>${(p * 100).toFixed(1)}%</span>
          </div>`
          )
          .join("")}
      </div>
      <p class="field-hint" style="margin-top:8px;margin-bottom:0;">Note: Temperature $T$ is a general softmax sharpness knob used in sampling/experiments and is distinct from the fixed $1/\\sqrt{d_k}$ scaling inside standard self-attention.</p>
    `;
    A().helpers.typesetMath(root);
  }

  /* ========================================================================
     FLOW EXPLORER & SYNCHRONIZED 4-MATRIX COMPARISON
     ======================================================================== */

  function renderFlowAndComparison() {
    const flowRoot = document.getElementById("flow-explorer-root");
    const cmpRoot = document.getElementById("matrix-comparison-root");
    if (!flowRoot || !cmpRoot || !A()) return;

    const { X, W_Q, W_K, W_V, tokens } = A().state.e2e;
    const res = A().math.calculateFullSelfAttention(X, W_Q, W_K, W_V, { dk: W_K[0].length });
    const masked = A().math.calculateFullSelfAttention(X, W_Q, W_K, W_V, { dk: W_K[0].length, causalMask: true });
    const { fmt, renderMatrix, renderHeatmap } = A().helpers;

    const steps = [
      { label: "1. Token Embedding", val: `X₁ ("${tokens[0]}") = [${X[0].join(", ")}]`, desc: "Raw 4D input embedding for Token 1." },
      { label: "2. Query Projection", val: `Q₁ = [${res.Q[0].join(", ")}]`, desc: "Projected via W_Q to represent what Token 1 seeks." },
      { label: "3. Key Projection", val: `K = [${res.K.map((r) => `[${r.join(",")}]`).join(", ")}]`, desc: "Keys produced by all tokens for matching." },
      { label: "4. Value Projection", val: `V = [${res.V.map((r) => `[${r.join(",")}]`).join(", ")}]`, desc: "Values carrying content to blend." },
      { label: "5. Attention Score", val: `S₁ = [${res.scaledScores[0].map((v) => fmt(v, 3)).join(", ")}]`, desc: "Dot products Q₁·Kᵀ divided by √d_k." },
      { label: "6. Softmax", val: `α₁ = [${res.weights[0].map((v) => fmt(v, 3)).join(", ")}]`, desc: "Normalized weights summing to 1.000." },
      { label: "7. Weighted Info", val: `${res.weights[0].map((w, j) => `${fmt(w, 2)}·V${j + 1}`).join(" + ")}`, desc: "Each Value vector scaled by its attention weight." },
      { label: "8. Contextual Output", val: `O₁ = [${res.output[0].map((v) => fmt(v, 3)).join(", ")}]`, desc: "Final updated representation for Token 1." },
    ];

    const cur = steps[simState.flowStep];
    flowRoot.innerHTML = `
      <div class="interactive-panel">
        <div class="panel-toolbar"><span class="toolbar-title"><i data-lucide="route" aria-hidden="true"></i> Attention Flow Explorer (Token 1 Journey)</span></div>
        <div class="flow-track">
          ${steps
            .map(
              (s, i) =>
                `<button type="button" class="flow-step-btn ${i === simState.flowStep ? "active" : ""}" data-flow-step="${i}">${s.label}</button>`
            )
            .join("")}
        </div>
        <div class="cell-math-breakdown">
          <strong>${cur.label}:</strong> ${cur.desc}<br>
          <code>${cur.val}</code>
        </div>
      </div>`;

    cmpRoot.innerHTML = `
      <div class="interactive-panel">
        <div class="panel-toolbar"><span class="toolbar-title"><i data-lucide="columns-4" aria-hidden="true"></i> Synchronized Attention Matrix Comparison (Live from Ch.7 Calculator)</span></div>
        <div class="heads-compare-grid">
          <div class="head-mini-card"><h4>1. Raw Scores (QKᵀ)</h4>${renderMatrix(res.rawScores, { decimals: 1, rowLabels: tokens, colLabels: tokens })}</div>
          <div class="head-mini-card"><h4>2. Scaled (QKᵀ/√d_k)</h4>${renderMatrix(res.scaledScores, { decimals: 2, rowLabels: tokens, colLabels: tokens })}</div>
          <div class="head-mini-card"><h4>3. Softmax Weights</h4>${renderHeatmap(res.weights, tokens, { interactive: false })}</div>
          <div class="head-mini-card"><h4>4. Causal Masked</h4>${renderHeatmap(masked.weights, tokens, { interactive: false, maskedFuture: true })}</div>
        </div>
      </div>`;
    if (window.lucide) window.lucide.createIcons();
  }

  /* ========================================================================
     CHAPTER 9–16 SIMULATORS
     ======================================================================== */

  function renderCh9MaskEditor() {
    const root = document.getElementById("ch9-mask-editor");
    if (!root || !A()) return;
    const { X, W_Q, W_K, W_V, tokens } = A().state.e2e;
    const res = A().math.calculateFullSelfAttention(X, W_Q, W_K, W_V, { dk: W_K[0].length });

    // Apply custom mask + optional pad on token 3
    const maskedScores = res.scaledScores.map((row, r) =>
      row.map((val, c) => {
        if (simState.ch9PadLast && c === 2) return -Infinity;
        return simState.ch9CustomMask[r][c] === -Infinity ? -Infinity : val;
      })
    );
    const weights = A().math.softmaxMatrix(maskedScores);
    const { fmt, renderHeatmap } = A().helpers;

    root.innerHTML = `
      <div class="panel-toolbar">
        <span class="toolbar-title"><i data-lucide="edit-3" aria-hidden="true"></i> Interactive Causal &amp; Padding Mask Editor (Click Cells to Toggle Block)</span>
        <div class="toolbar-actions">
          <label class="toggle-chip"><input type="checkbox" id="ch9-pad-toggle" ${simState.ch9PadLast ? "checked" : ""}><span>Mask Token 3 as &lt;PAD&gt;</span></label>
          <button type="button" id="ch9-mask-reset" class="btn btn-ghost btn-sm">Reset Causal Mask</button>
        </div>
      </div>
      <div class="s9-grid">
        <div class="matrix-card">
          <h4>Editable Mask M (Click to Allow / Block)</h4>
          <table class="hm-table">
            <thead><tr><th>Q\\K</th>${tokens.map((t) => `<th>${t}</th>`).join("")}</tr></thead>
            <tbody>
              ${tokens
                .map(
                  (rt, r) => `<tr><th>${rt}</th>${tokens
                    .map((_, c) => {
                      const padBlocked = simState.ch9PadLast && c === 2;
                      const blocked = padBlocked || simState.ch9CustomMask[r][c] === -Infinity;
                      return `<td><button type="button" class="hm-cell-btn ${blocked ? "mask-cell-blocked" : "mask-cell-allowed"}" data-ch9-cell="1" data-r="${r}" data-c="${c}">${blocked ? "−∞" : "0"}</button></td>`;
                    })
                    .join("")}</tr>`
                )
                .join("")}
            </tbody>
          </table>
        </div>
        <div class="matrix-card">
          <h4>Resulting Softmax Weights (Live)</h4>
          ${renderHeatmap(weights, tokens, { interactive: false })}
        </div>
      </div>`;
    if (window.lucide) window.lucide.createIcons();
  }

  function renderCh10HeadCountSim() {
    const root = document.getElementById("ch10-headcount-sim");
    if (!root) return;
    const dModel = simState.ch10Dmodel;
    const h = simState.ch10Heads;
    const dHead = dModel / h;
    root.innerHTML = `
      <div class="panel-toolbar"><span class="toolbar-title"><i data-lucide="cpu" aria-hidden="true"></i> Multi-Head Dimension Explorer ($d_{\\text{model}} = h \\times d_{\\text{head}}$)</span></div>
      <div class="toolbar-actions" style="margin-bottom:10px;">
        <label class="field-label-inline">d<sub>model</sub>:
          <select id="ch10-dmodel" class="select-input select-sm">
            ${[8, 16, 32, 64].map((v) => `<option value="${v}" ${v === dModel ? "selected" : ""}>${v}</option>`).join("")}
          </select>
        </label>
        <label class="field-label-inline">Heads (h):
          <select id="ch10-h" class="select-input select-sm">
            ${[1, 2, 4, 8].map((v) => `<option value="${v}" ${v === h ? "selected" : ""}>${v}</option>`).join("")}
          </select>
        </label>
      </div>
      <div class="dim-calc-line">
        <strong>${h}</strong> heads × <strong>d<sub>head</sub> = ${dHead}</strong> → Concat width = <strong>${h * dHead}</strong> → W<sub>O</sub> shape <strong>(${h * dHead} × ${dModel})</strong> → Output <strong>(n × ${dModel})</strong>
      </div>`;
    A()?.helpers?.typesetMath(root);
  }

  function renderCh11PeSim() {
    const root = document.getElementById("ch11-pe-sim");
    if (!root || !A()) return;
    const { fmt } = A().helpers;
    const pos = simState.ch11Pos;
    const dModel = simState.ch11Dmodel;

    const pe = Array.from({ length: dModel }, (_, idx) => {
      const i = Math.floor(idx / 2);
      const angle = pos / Math.pow(10000, (2 * i) / dModel);
      return idx % 2 === 0 ? Math.sin(angle) : Math.cos(angle);
    });

    // Plot sin wave for i=0 across pos=0..16
    const pts = Array.from({ length: 17 }, (_, p) => {
      const x = 20 + p * 26;
      const y = 55 - Math.sin(p) * 35;
      return `${x},${y.toFixed(1)}`;
    }).join(" ");

    root.innerHTML = `
      <div class="panel-toolbar"><span class="toolbar-title"><i data-lucide="waves" aria-hidden="true"></i> Sinusoidal Positional Encoding &amp; RoPE Angle Visualizer</span></div>
      <div class="m4-controls-grid">
        <div class="slider-control-row">
          <label for="ch11-pos-slider">Token Position <strong>pos</strong>: <span id="ch11-pos-val" class="mono-badge">${pos}</span></label>
          <input id="ch11-pos-slider" type="range" min="0" max="16" step="1" value="${pos}">
        </div>
        <div class="control-box">
          <label for="ch11-dim-sel"><strong>Embedding Width d<sub>model</sub>:</strong></label>
          <select id="ch11-dim-sel" class="select-input select-sm">
            ${[4, 8, 12].map((d) => `<option value="${d}" ${d === dModel ? "selected" : ""}>${d}</option>`).join("")}
          </select>
        </div>
      </div>
      <svg viewBox="0 0 460 110" style="width:100%;max-width:520px;background:var(--bg-dark);border-radius:8px;border:1px solid var(--border-subtle);margin-bottom:10px;" role="img" aria-label="Sinusoidal positional wave">
        <line x1="20" y1="55" x2="440" y2="55" stroke="rgba(148,163,184,0.25)" />
        <polyline fill="none" stroke="#22D3EE" stroke-width="2.5" points="${pts}" />
        <circle cx="${20 + pos * 26}" cy="${(55 - Math.sin(pos) * 35).toFixed(1)}" r="6" fill="#FB923C" />
      </svg>
      <div class="dim-calc-line"><strong>PE(pos=${pos}):</strong> [${pe.map((v) => fmt(v, 3)).join(", ")}]</div>
      <div class="dim-calc-line"><strong>RoPE conceptual rotation (plane i=0):</strong> angle = ${pos} rad (${fmt((pos * 180) / Math.PI, 1)}°) — relative offset between pos ${pos} and pos 0 is ${(pos - 0)} steps.</div>
    `;
  }

  function renderCh12BlockSim() {
    const root = document.getElementById("ch12-block-sim");
    if (!root) return;
    const parts = {
      attn: "Multi-Head Self-Attention lets every token collect context across positions.",
      cross: "Cross-Attention (Decoder only) reads K & V from the Encoder output.",
      ln: `LayerNorm (${simState.ch12Norm === "prenorm" ? "Pre-Norm: applied BEFORE sublayer" : "Post-Norm: applied AFTER residual add"}) keeps feature scales stable.`,
      res: "Residual Connection (x + SubLayer(x)) lets gradients flow directly without vanishing.",
      ffn: "Position-wise Feed-Forward Network (FFN) applies nonlinear GELU/SwiGLU transforms to each token independently.",
    };
    const isDec = simState.ch12Arch === "decoder";
    root.innerHTML = `
      <div class="panel-toolbar">
        <span class="toolbar-title"><i data-lucide="boxes" aria-hidden="true"></i> Interactive Transformer Block Explorer</span>
        <div class="toolbar-actions">
          <button type="button" class="btn btn-sm ${!isDec ? "btn-primary" : "btn-ghost"}" data-ch12-arch="encoder">Encoder Block</button>
          <button type="button" class="btn btn-sm ${isDec ? "btn-primary" : "btn-ghost"}" data-ch12-arch="decoder">Decoder Block</button>
          <button type="button" class="btn btn-sm btn-secondary" id="ch12-norm-toggle">${simState.ch12Norm === "prenorm" ? "Pre-Norm" : "Post-Norm"}</button>
        </div>
      </div>
      <div class="arch-interactive-grid">
        <div class="arch-stack">
          <button type="button" class="arch-node-btn ${simState.ch12SelectedPart === "attn" ? "active" : ""}" data-ch12-part="attn">1. ${isDec ? "Causal " : ""}Multi-Head Attention</button>
          ${isDec ? `<button type="button" class="arch-node-btn ${simState.ch12SelectedPart === "cross" ? "active" : ""}" data-ch12-part="cross">2. Cross-Attention (Enc-Dec)</button>` : ""}
          <button type="button" class="arch-node-btn ${simState.ch12SelectedPart === "res" ? "active" : ""}" data-ch12-part="res">Residual Connection (+)</button>
          <button type="button" class="arch-node-btn ${simState.ch12SelectedPart === "ln" ? "active" : ""}" data-ch12-part="ln">Layer Normalization (${simState.ch12Norm})</button>
          <button type="button" class="arch-node-btn ${simState.ch12SelectedPart === "ffn" ? "active" : ""}" data-ch12-part="ffn">Feed-Forward Network (MLP)</button>
        </div>
        <div class="cell-math-breakdown" style="margin:0;">${parts[simState.ch12SelectedPart] || parts.attn}</div>
      </div>`;
  }

  function renderCh13ComplexitySim() {
    const root = document.getElementById("ch13-complexity-sim");
    if (!root) return;
    const n = simState.ch13N;
    const h = simState.ch13Heads;
    const bytes = simState.ch13Bytes;
    const perHead = n * n;
    const totalEntries = h * perHead;
    const mb = (totalEntries * bytes) / (1024 * 1024);
    const relGrowth = Math.pow(n / 128, 2);

    root.innerHTML = `
      <div class="panel-toolbar"><span class="toolbar-title"><i data-lucide="trending-up" aria-hidden="true"></i> Quadratic Complexity &amp; Memory Explorer</span></div>
      <div class="m4-controls-grid">
        <div class="slider-control-row">
          <label for="ch13-n-slider">Sequence Length <strong>n</strong>: <span id="ch13-n-val" class="mono-badge">${n} tokens</span></label>
          <input id="ch13-n-slider" type="range" min="128" max="16384" step="128" value="${n}">
        </div>
        <div class="control-box">
          <label for="ch13-h-sel"><strong>Attention Heads (h):</strong></label>
          <select id="ch13-h-sel" class="select-input select-sm">
            ${[1, 8, 16, 32, 64].map((v) => `<option value="${v}" ${v === h ? "selected" : ""}>${v} heads</option>`).join("")}
          </select>
        </div>
        <div class="control-box">
          <label for="ch13-b-sel"><strong>Data Type:</strong></label>
          <select id="ch13-b-sel" class="select-input select-sm">
            <option value="2" ${bytes === 2 ? "selected" : ""}>FP16 / BF16 (2 bytes)</option>
            <option value="4" ${bytes === 4 ? "selected" : ""}>FP32 (4 bytes)</option>
          </select>
        </div>
      </div>
      <div id="ch13-stats" class="dim-calc-line">
        Per-head entries (n²): <strong>${perHead.toLocaleString()}</strong> | Total across ${h} heads: <strong>${totalEntries.toLocaleString()}</strong><br>
        Growth vs. 128 tokens: <strong>${relGrowth.toFixed(1)}×</strong> | Illustrative materialized score memory (1 layer): <strong>${mb.toFixed(2)} MB</strong>
      </div>
      <p class="field-hint" style="margin-top:6px;margin-bottom:0;">Assumption: Explicit materialized score matrix of shape (h × n × n) without FlashAttention tiling.</p>
    `;
  }

  function renderCh14KvSim() {
    const root = document.getElementById("ch14-kv-sim");
    if (!root) return;
    const seq = ["The", "cat", "sat", "on", "the", "mat", "and", "slept"];
    const step = simState.ch14Step;
    const visible = seq.slice(0, step);
    const cachedCount = step - 1;
    const noCacheTotal = (step * (step + 1)) / 2;
    const withCacheTotal = step;

    root.innerHTML = `
      <div class="panel-toolbar">
        <span class="toolbar-title"><i data-lucide="database" aria-hidden="true"></i> Interactive KV Cache Token Generation Simulator</span>
        <div class="toolbar-actions">
          <button type="button" class="btn btn-primary btn-sm" id="ch14-next-tok" ${step >= seq.length ? "disabled" : ""}>Generate Next Token (${step}/${seq.length})</button>
          <button type="button" class="btn btn-ghost btn-sm" id="ch14-reset-tok">Reset</button>
        </div>
      </div>
      <div class="dim-calc-line">
        <span class="c-k">Cached K, V (${cachedCount} past tokens):</span> ${visible.slice(0, -1).map((t) => `[${t}]`).join(" ") || "(empty)"}
        &nbsp;→&nbsp; <strong class="c-q">New Query q_${step} (“${visible[visible.length - 1]}”)</strong> attends to all ${step} keys!
      </div>
      <div class="dim-calc-line" style="margin-top:6px;">
        Cumulative K/V projections computed so far — Without Cache: <strong>${noCacheTotal}</strong> | With KV Cache: <strong>${withCacheTotal}</strong>
      </div>
      <p class="field-hint" style="margin-top:6px;margin-bottom:0;">Educational simulation illustrating cache reuse; production inference engines additionally manage paged GPU memory blocks and batching.</p>
    `;
  }

  function renderCh15GqaSim() {
    const root = document.getElementById("ch15-gqa-sim");
    if (!root) return;
    const hq = simState.ch15Hq;
    const hkv = Math.min(hq, simState.ch15Hkv);
    const ratio = hq / hkv;
    const modeName = hkv === 1 ? "MQA (Multi-Query)" : hkv === hq ? "MHA (Standard Multi-Head)" : `GQA (Groups of ${ratio})`;
    const savings = ((1 - hkv / hq) * 100).toFixed(0);

    root.innerHTML = `
      <div class="panel-toolbar"><span class="toolbar-title"><i data-lucide="git-merge" aria-hidden="true"></i> MQA &amp; GQA Head-Sharing Mapper</span></div>
      <div class="toolbar-actions" style="margin-bottom:10px;">
        <label class="field-label-inline">Query Heads (h<sub>q</sub>):
          <select id="ch15-hq-sel" class="select-input select-sm">
            ${[4, 8, 16].map((v) => `<option value="${v}" ${v === hq ? "selected" : ""}>${v}</option>`).join("")}
          </select>
        </label>
        <label class="field-label-inline">KV Heads (h<sub>kv</sub>):
          <select id="ch15-hkv-sel" class="select-input select-sm">
            ${[1, 2, 4, 8, 16].filter((v) => v <= hq && hq % v === 0).map((v) => `<option value="${v}" ${v === hkv ? "selected" : ""}>${v}</option>`).join("")}
          </select>
        </label>
        <span class="pill pill-green">${modeName} · ${savings}% KV Cache Saved</span>
      </div>
      <div style="display:flex;flex-wrap:wrap;gap:8px;">
        ${Array.from({ length: hq }, (_, q) => {
          const kvIdx = Math.floor(q / ratio) + 1;
          return `<span class="pill-q" style="font-size:0.78rem;">Q${q + 1} → <strong class="c-k">KV${kvIdx}</strong></span>`;
        }).join("")}
      </div>`;
  }

  function renderCh16FlashSim() {
    const root = document.getElementById("ch16-flash-sim");
    if (!root) return;
    const idx = simState.ch16TileIdx;
    const tiles = Array.from({ length: 16 }, (_, i) => i);
    root.innerHTML = `
      <div class="panel-toolbar">
        <span class="toolbar-title"><i data-lucide="zap" aria-hidden="true"></i> Conceptual FlashAttention SRAM Tiling</span>
        <div class="toolbar-actions">
          <button type="button" class="btn btn-primary btn-sm" id="ch16-next-tile">Next SRAM Tile (${idx + 1}/16)</button>
          <button type="button" class="btn btn-ghost btn-sm" id="ch16-reset-tile">Reset</button>
        </div>
      </div>
      <div class="heatmap-layout">
        <div class="flash-tile-grid">
          ${tiles
            .map((t) => {
              const cls = t === idx ? "active-tile" : t < idx ? "done-tile" : "";
              return `<div class="flash-tile ${cls}">Tile (${Math.floor(t / 4) + 1},${(t % 4) + 1})</div>`;
            })
            .join("")}
        </div>
        <div class="cell-math-breakdown" style="margin:0;">
          <strong>Active Tile:</strong> Q-block ${Math.floor(idx / 4) + 1} × K/V-block ${(idx % 4) + 1} inside fast on-chip SRAM.<br>
          Online softmax updates running max $m$ and denominator $\\ell$ for Q-block ${Math.floor(idx / 4) + 1} without ever storing the full 4×4 matrix in HBM.<br>
          <small style="color:var(--text-muted);">Conceptual visualization only — does not benchmark GPU hardware.</small>
        </div>
      </div>`;
    A()?.helpers?.typesetMath(root);
  }

  /* ========================================================================
     WHAT-IF EXPERIMENTS (ALL 9 SCENARIOS)
     ======================================================================== */

  const WHAT_IF_EXPERIMENTS = [
    { id: 1, title: "1. Query Vector Changes", init: "Q₂ = [0, 1, 1]", mod: "Increase Q₂[0] to 3", math: "Dot product with K₁ increases sharply", visual: "Row 2 heatmap shifts toward Token 1", interp: "Changing what a token looks for redirects its attention.", lesson: "Q controls search targets.", apply: () => { A().state.m4QueryIdx = 1; A().state.m4Q[1] = [3, 1, 1]; A().renderers.renderModule4(); setLearningMode("playground", "module-4"); } },
    { id: 2, title: "2. Key Vector Changes", init: "K₃ = [1, 1, 0]", mod: "Boost K₃ = [3, 3, 2]", math: "Every Query dot product with Token 3 increases", visual: "Column 3 darkens across all rows", interp: "A Key advertises a token to every Query in the sequence.", lesson: "K broadcasts matchability.", apply: () => { A().state.m4KeyIdx = 2; A().state.m4K[2] = [3, 3, 2]; A().renderers.renderModule4(); setLearningMode("playground", "module-4"); } },
    { id: 3, title: "3. One Score Becomes Much Larger", init: "Scores [2, 4, 4]", mod: "Raise score 2 to [2, 9, 4]", math: "exp(9) dominates exp(2) and exp(4)", visual: "Bar 2 jumps near 99%", interp: "Softmax amplifies large score gaps exponentially.", lesson: "Extreme scores approach winner-take-all.", apply: () => { A().state.m6Scores = [2, 9, 4]; A().renderers.renderModule6(); setLearningMode("playground", "module-6"); } },
    { id: 4, title: "4. All Scores Are Identical", init: "Scores [2, 4, 4]", mod: "Set scores to [3, 3, 3]", math: "exp(3)/3·exp(3) = 1/3 each", visual: "All three bars equalize at 33.3%", interp: "Equal scores produce a uniform average over Values.", lesson: "Zero score differences = uniform weights.", apply: () => { A().state.m6Scores = [3, 3, 3]; A().renderers.renderModule6(); setLearningMode("playground", "module-6"); } },
    { id: 5, title: "5. d_k Increases (1 → 64)", init: "d_k = 1", mod: "Slide d_k to 64", math: "Divisor √64 = 8 shrinks score spread", visual: "Scaled bars soften while unscaled stays spiked", interp: "Scaling prevents softmax saturation in high dimensions.", lesson: "√d_k stabilizes gradients.", apply: () => { A().state.m5Dk = 64; const sl = document.getElementById("m5-dk-slider"); if (sl) sl.value = "64"; A().renderers.renderModule5(); setLearningMode("playground", "module-5"); } },
    { id: 6, title: "6. Future Token Is Masked", init: "Bidirectional scores", mod: "Enable Causal Mask", math: "Adds −∞ to j > i before softmax", visual: "Upper triangle locks at 0.00", interp: "Past tokens can no longer read future answers.", lesson: "Causal mask enforces left-to-right causality.", apply: () => { A().state.s9MaskEnabled = true; A().renderers.renderCausalMasking(); setLearningMode("playground", "causal-masking"); } },
    { id: 7, title: "7. A Value Vector Becomes Zero", init: "V₂ = [3, 5, 7]", mod: "Set V₂ = [0, 0, 0] with α₂ = 0.43", math: "0.43 × [0, 0, 0] = [0, 0, 0]", visual: "Output drops despite high weight", interp: "High attention weight contributes zero if V is zero.", lesson: "Attention weight alone ≠ output impact.", apply: () => { A().state.m7Values[1] = [0, 0, 0]; A().renderers.renderModule7(); setLearningMode("playground", "module-7"); } },
    { id: 8, title: "8. Sequence Length Doubles", init: "n = 2048", mod: "Double n to 4096", math: "Matrix entries rise 4× (n²)", visual: "Memory bar quadruples", interp: "Dense attention scales quadratically with length.", lesson: "Long sequences need FlashAttention or KV optimization.", apply: () => { simState.ch13N = 4096; renderCh13ComplexitySim(); setLearningMode("playground", "chapter-13"); } },
    { id: 9, title: "9. Head Count Changes", init: "h = 4, d_model = 16", mod: "Switch to h = 8 heads", math: "d_head halves from 4 to 2", visual: "More parallel heads, narrower subspaces", interp: "d_model = h × d_head trades subspace width for diversity.", lesson: "Heads divide model width.", apply: () => { simState.ch10Heads = 8; renderCh10HeadCountSim(); setLearningMode("playground", "multi-head"); } },
  ];

  function renderWhatIfLab() {
    const root = document.getElementById("what-if-root");
    if (!root) return;
    root.innerHTML = `
      <div class="experiments-grid">
        ${WHAT_IF_EXPERIMENTS.map(
          (ex) => `
          <article class="experiment-card">
            <h3 style="font-size:0.98rem;color:var(--cyan);margin:0;">${ex.title}</h3>
            <div style="font-size:0.82rem;"><strong>Initial:</strong> ${ex.init}</div>
            <div style="font-size:0.82rem;"><strong>Change:</strong> ${ex.mod}</div>
            <div style="font-size:0.82rem;"><strong>Math:</strong> ${ex.math}</div>
            <div style="font-size:0.82rem;"><strong>Visual:</strong> ${ex.visual}</div>
            <div style="font-size:0.82rem;color:var(--text-secondary);"><strong>Interpretation:</strong> ${ex.interp}</div>
            <div style="font-size:0.82rem;"><strong>Lesson:</strong> <em>${ex.lesson}</em></div>
            <button type="button" class="btn btn-primary btn-sm" style="margin-top:auto;" data-run-whatif="${ex.id}">Run Live Experiment →</button>
          </article>`
        ).join("")}
      </div>`;
  }

  /* ========================================================================
     ARCHITECTURE EXPLORER
     ======================================================================== */

  const ARCH_PARTS = [
    { id: "emb", title: "Embedding Layer", role: "Maps discrete Token IDs to dense vectors of width d_model.", chapter: "module-2" },
    { id: "pos", title: "Positional Information", role: "Adds sinusoidal/learned position vectors or applies RoPE rotations to Q and K.", chapter: "chapter-11" },
    { id: "mha", title: "Multi-Head Self-Attention", role: "Runs h parallel attention heads across the same sequence (masked causally in decoders).", chapter: "multi-head" },
    { id: "cross", title: "Cross-Attention (Encoder-Decoder)", role: "Decoder Queries attend to Encoder Keys and Values.", chapter: "self-vs-cross" },
    { id: "res", title: "Residual Connections", role: "Adds sub-layer inputs directly to outputs (x + SubLayer(x)) to preserve gradient flow.", chapter: "chapter-12" },
    { id: "ln", title: "Layer Normalization", role: "Stabilizes activation mean and variance per token.", chapter: "chapter-12" },
    { id: "ffn", title: "Feed-Forward Network (FFN)", role: "Expands and nonlinearly transforms each token independently.", chapter: "chapter-12" },
    { id: "out", title: "Output Projection & Softmax Head", role: "Projects final hidden states back to vocabulary logits for next-token probabilities.", chapter: "module-6" },
  ];

  function renderArchitectureExplorer() {
    const root = document.getElementById("architecture-explorer-root");
    if (!root) return;
    const active = ARCH_PARTS.find((p) => p.id === simState.archSelected) || ARCH_PARTS[0];
    root.innerHTML = `
      <div class="arch-interactive-grid">
        <div class="arch-stack">
          ${ARCH_PARTS.map(
            (p) =>
              `<button type="button" class="arch-node-btn ${p.id === active.id ? "active" : ""}" data-arch-part="${p.id}"><span>${p.title}</span><span>→</span></button>`
          ).join("")}
        </div>
        <div class="interactive-panel" style="margin:0;">
          <span class="pill pill-purple">Selected Component</span>
          <h3 style="margin-top:8px;">${active.title}</h3>
          <p>${active.role}</p>
          <a href="#${active.chapter}" class="btn btn-primary btn-sm">Read Full Chapter →</a>
        </div>
      </div>`;
  }

  /* ========================================================================
     ATTENTION CHALLENGES (BEGINNER / INTERMEDIATE / ADVANCED)
     ======================================================================== */

  const CHALLENGES = [
    // Beginner
    { id: "c1", level: "beginner", type: "mcq", q: "Which vector acts like the spine label on a library book?", opts: ["Query", "Key", "Value"], ans: 1, hint: "Think: you compare your search request against book labels.", explain: "Key (K) advertises what information a token contains so Queries can match it." },
    { id: "c2", level: "beginner", type: "num", q: "Compute the dot product [2, 1, 3] · [1, 4, 0]:", ans: 6, tol: 0.01, hint: "Multiply matching slots: (2×1) + (1×4) + (3×0).", explain: "2 + 4 + 0 = 6." },
    { id: "c3", level: "beginner", type: "mcq", q: "If matrix K has shape (3 × 4), what is the shape of its transpose Kᵀ?", opts: ["(3 × 4)", "(4 × 3)", "(3 × 3)"], ans: 1, hint: "Transpose swaps rows and columns.", explain: "Swapping 3 rows and 4 columns yields shape (4 × 3)." },
    { id: "c4", level: "beginner", type: "num", q: "In an attention matrix, row 2 has weights [0.15, 0.55, ?]. What must the missing weight be?", ans: 0.3, tol: 0.01, hint: "Each row of an attention matrix sums to 1.00.", explain: "1.00 − (0.15 + 0.55) = 0.30." },
    { id: "c5", level: "beginner", type: "mcq", q: "What is softmax([5, 5])?", opts: ["[1.0, 0.0]", "[0.5, 0.5]", "[5.0, 5.0]"], ans: 1, hint: "Identical scores always produce identical weights summing to 1.", explain: "e⁵ / (e⁵ + e⁵) = 0.5 for each." },

    // Intermediate
    { id: "c6", level: "intermediate", type: "num", q: "Given Q·Kᵀ entry = 8 and d_k = 16, what is the scaled score S = (Q·Kᵀ)/√d_k?", ans: 2, tol: 0.01, hint: "First find √16, then divide 8 by it.", explain: "√16 = 4, and 8 / 4 = 2." },
    { id: "c7", level: "intermediate", type: "num", q: "With weights [0.5, 0.5] and V₁=[2, 4], V₂=[6, 8], what is Dim 1 of Output = 0.5·V₁ + 0.5·V₂?", ans: 4, tol: 0.01, hint: "Compute (0.5 × 2) + (0.5 × 6).", explain: "1 + 3 = 4." },
    { id: "c8", level: "intermediate", type: "num", q: "For X (3×4) and W_Q (4×3) from Chapter 7, Q₁=[1,0,2] and K₁=[1,0,2]. What is raw dot product Q₁·K₁?", ans: 5, tol: 0.01, hint: "(1×1) + (0×0) + (2×2).", explain: "1 + 0 + 4 = 5." },
    { id: "c9", level: "intermediate", type: "mcq", q: "In a 3×3 causal mask matrix M, what value is placed at row 1, column 3 (j > i)?", opts: ["0", "+1", "−∞"], ans: 2, hint: "We need exp(score) to become 0 in softmax.", explain: "Setting future entries to −∞ makes exp(−∞) = 0." },
    { id: "c10", level: "intermediate", type: "mcq", q: "If Key vector K₂ doubles in all positive entries while Q₁ has positive entries, what happens to raw score Q₁·K₂?", opts: ["It doubles", "It becomes zero", "It stays unchanged"], ans: 0, hint: "Dot product is linear in K.", explain: "q · (2k) = 2(q · k)." },

    // Advanced
    { id: "c11", level: "advanced", type: "num", q: "A model has d_model = 768 and h = 12 equal heads. What is d_head?", ans: 64, tol: 0.01, hint: "Use d_model = h × d_head.", explain: "768 / 12 = 64." },
    { id: "c12", level: "advanced", type: "num", q: "If GQA uses 32 Query heads and 8 KV heads, by what factor does KV cache shrink compared to MHA? (Enter integer factor)", ans: 4, tol: 0.01, hint: "Compute h_q / h_kv.", explain: "32 / 8 = 4× reduction." },
    { id: "c13", level: "advanced", type: "num", q: "How many entries are in ONE attention score matrix (1 head) for sequence length n = 1000?", ans: 1000000, tol: 1, hint: "Score matrix shape is n × n.", explain: "1000 × 1000 = 1,000,000 entries." },
    { id: "c14", level: "advanced", type: "mcq", q: "Which tensors are stored across decoding steps in a KV Cache?", opts: ["Only Q", "K and V for past tokens", "W_Q and W_K"], ans: 1, hint: "Past tokens never need new Queries, but future tokens attend to their Keys and Values.", explain: "K and V of past tokens stay unchanged under causal masking." },
    { id: "c15", level: "advanced", type: "mcq", q: "How does FlashAttention reduce HBM memory from O(n²) to O(n)?", opts: ["It drops 90% of tokens randomly", "It tiles Q, K, V in fast SRAM and uses online softmax rescaling", "It removes softmax completely"], ans: 1, hint: "FlashAttention computes exact dense attention using memory hierarchy tiling.", explain: "Tiling + online softmax avoids writing the n×n matrix to HBM." },
  ];

  function loadChallenges() {
    try {
      simState.challengeState = JSON.parse(localStorage.getItem("attentio-challenges") || "{}");
    } catch (e) {
      simState.challengeState = {};
    }
  }

  function saveChallenges() {
    try {
      localStorage.setItem("attentio-challenges", JSON.stringify(simState.challengeState));
    } catch (e) {
      // ignore
    }
    document.dispatchEvent(new CustomEvent("attentio:progress-updated"));
  }

  function renderChallenges() {
    const root = document.getElementById("challenges-root");
    if (!root) return;

    const levels = [
      ["all", "All Levels (15)"],
      ["beginner", "Beginner (5)"],
      ["intermediate", "Intermediate (5)"],
      ["advanced", "Advanced (5)"],
    ];
    const items = CHALLENGES.filter(
      (c) => simState.challengeLevel === "all" || c.level === simState.challengeLevel
    );

    const solvedCount = Object.values(simState.challengeState).filter((s) => s.solved).length;

    root.innerHTML = `
      <div class="filter-bar">
        ${levels
          .map(
            ([id, label]) =>
              `<button type="button" class="adv-tab-btn ${simState.challengeLevel === id ? "active" : ""}" data-chal-level="${id}">${label}</button>`
          )
          .join("")}
        <span class="mono-badge" style="margin-left:auto;">Solved: ${solvedCount} / ${CHALLENGES.length}</span>
      </div>
      <div class="challenges-grid">
        ${items
          .map((c) => {
            const st = simState.challengeState[c.id] || {};
            return `
              <article class="challenge-card ${st.solved ? "solved" : ""}">
                <div style="display:flex;justify-content:space-between;align-items:center;">
                  <span class="pill ${c.level === "beginner" ? "pill-green" : c.level === "intermediate" ? "pill-cyan" : "pill-purple"}">${c.level}</span>
                  ${st.solved ? `<span class="pill pill-green">✓ Solved</span>` : ""}
                </div>
                <div style="font-weight:600;font-size:0.92rem;">${c.q}</div>
                ${
                  c.type === "mcq"
                    ? `<div class="quiz-options">
                        ${c.opts
                          .map((opt, idx) => {
                            let cls = "quiz-opt-btn";
                            if (st.selectedIdx !== undefined) {
                              if (st.solved && idx === c.ans) cls += " is-correct";
                              else if (idx === st.selectedIdx && idx !== c.ans) cls += " is-wrong";
                            }
                            return `<button type="button" class="${cls}" data-chal-mcq="${c.id}" data-opt="${idx}">${opt}</button>`;
                          })
                          .join("")}
                      </div>`
                    : `<div class="challenge-input-row">
                        <input type="number" step="any" placeholder="Enter number…" value="${st.input ?? ""}" id="chal-in-${c.id}" aria-label="Answer for ${c.id}">
                        <button type="button" class="btn btn-primary btn-sm" data-chal-check="${c.id}">Check</button>
                      </div>`
                }
                <div class="toolbar-actions">
                  <button type="button" class="btn btn-ghost btn-sm" data-chal-hint="${c.id}">Hint</button>
                  <button type="button" class="btn btn-outline btn-sm" data-chal-sol="${c.id}">Show Solution</button>
                </div>
                ${st.hintShown ? `<div class="quiz-feedback ok"><strong>Hint:</strong> ${c.hint}</div>` : ""}
                ${
                  st.feedback
                    ? `<div class="quiz-feedback ${st.solved ? "ok" : "bad"}">${st.feedback}</div>`
                    : ""
                }
                ${st.solutionShown ? `<div class="quiz-feedback ok"><strong>Solution:</strong> ${c.explain}</div>` : ""}
              </article>`;
          })
          .join("")}
      </div>`;
  }

  /* ========================================================================
     EVENT WIRING
     ======================================================================== */

  document.addEventListener("click", (e) => {
    const t = e.target;

    const modeBtn = t.closest(".mode-btn[data-mode]");
    if (modeBtn) {
      setLearningMode(modeBtn.dataset.mode);
      return;
    }

    const openPg = t.closest("[data-open-playground]");
    if (openPg) {
      const cur = document.body.dataset.learningMode;
      const next = cur === "learn" ? "playground" : cur;
      setLearningMode(next, openPg.dataset.openPlayground);
      return;
    }

    const openLearn = t.closest("[data-open-learn]");
    if (openLearn) {
      const cur = document.body.dataset.learningMode;
      const next = cur === "playground" ? "learn" : cur;
      setLearningMode(next, openLearn.dataset.openLearn);
      return;
    }

    // Ch 1
    const ch1Pre = t.closest("[data-ch1-preset]");
    if (ch1Pre) {
      simState.ch1Preset = ch1Pre.dataset.ch1Preset;
      renderCh1Explorer();
      return;
    }
    const ch1Tok = t.closest("[data-ch1-tok]");
    if (ch1Tok) {
      simState.ch1SelectedIdx = Number(ch1Tok.dataset.ch1Tok);
      renderCh1Explorer();
      return;
    }

    // Ch 2
    if (t.closest("#ch2-add-tok")) {
      const extras = ["on", "the", "soft", "mat", "fast"];
      const next = extras[simState.ch2Tokens.length % extras.length];
      if (simState.ch2Tokens.length < 7) {
        simState.ch2Tokens.push(next);
        renderCh2Explorer();
      }
      return;
    }
    if (t.closest("#ch2-rem-tok")) {
      if (simState.ch2Tokens.length > 2) {
        simState.ch2Tokens.pop();
        renderCh2Explorer();
      }
      return;
    }

    // Ch 3 lab reset
    if (t.closest("#ch3-lab-reset")) {
      simState.ch3X = [[1, 0, 2], [0, 1, 1]];
      simState.ch3W = [[1, 0], [0, 1], [1, -1]];
      renderCh3Lab();
      return;
    }

    // Ch 6 preset in Module 7
    if (t.closest("#m7-chapter-preset-btn")) {
      A().state.m7Weights = [0.2, 0.5, 0.3];
      A().state.m7Values = [[1, 2, 3], [4, 1, 2], [2, 5, 1]];
      A().renderers.renderModule7(true);
      return;
    }

    // Flow step
    const flowBtn = t.closest("[data-flow-step]");
    if (flowBtn) {
      simState.flowStep = Number(flowBtn.dataset.flowStep);
      renderFlowAndComparison();
      return;
    }

    // Ch 9 mask cell & reset
    const ch9Cell = t.closest("[data-ch9-cell]");
    if (ch9Cell) {
      const r = Number(ch9Cell.dataset.r);
      const c = Number(ch9Cell.dataset.c);
      simState.ch9CustomMask[r][c] = simState.ch9CustomMask[r][c] === 0 ? -Infinity : 0;
      renderCh9MaskEditor();
      return;
    }
    if (t.closest("#ch9-mask-reset")) {
      simState.ch9PadLast = false;
      simState.ch9CustomMask = [
        [0, -Infinity, -Infinity],
        [0, 0, -Infinity],
        [0, 0, 0],
      ];
      renderCh9MaskEditor();
      return;
    }

    // Ch 12
    const ch12Arch = t.closest("[data-ch12-arch]");
    if (ch12Arch) {
      simState.ch12Arch = ch12Arch.dataset.ch12Arch;
      if (simState.ch12Arch === "encoder" && simState.ch12SelectedPart === "cross") {
        simState.ch12SelectedPart = "attn";
      }
      renderCh12BlockSim();
      return;
    }
    if (t.closest("#ch12-norm-toggle")) {
      simState.ch12Norm = simState.ch12Norm === "prenorm" ? "postnorm" : "prenorm";
      renderCh12BlockSim();
      return;
    }
    const ch12Part = t.closest("[data-ch12-part]");
    if (ch12Part) {
      simState.ch12SelectedPart = ch12Part.dataset.ch12Part;
      renderCh12BlockSim();
      return;
    }

    // Ch 14 KV
    if (t.closest("#ch14-next-tok")) {
      simState.ch14Step = Math.min(8, simState.ch14Step + 1);
      renderCh14KvSim();
      return;
    }
    if (t.closest("#ch14-reset-tok")) {
      simState.ch14Step = 1;
      renderCh14KvSim();
      return;
    }

    // Ch 16 FlashAttention
    if (t.closest("#ch16-next-tile")) {
      simState.ch16TileIdx = (simState.ch16TileIdx + 1) % 16;
      renderCh16FlashSim();
      return;
    }
    if (t.closest("#ch16-reset-tile")) {
      simState.ch16TileIdx = 0;
      renderCh16FlashSim();
      return;
    }

    // What-If runner
    const whatifBtn = t.closest("[data-run-whatif]");
    if (whatifBtn) {
      const ex = WHAT_IF_EXPERIMENTS.find((x) => x.id === Number(whatifBtn.dataset.runWhatif));
      if (ex) ex.apply();
      return;
    }

    // Architecture Explorer
    const archBtn = t.closest("[data-arch-part]");
    if (archBtn) {
      simState.archSelected = archBtn.dataset.archPart;
      renderArchitectureExplorer();
      return;
    }

    // Challenges
    const chalLvl = t.closest("[data-chal-level]");
    if (chalLvl) {
      simState.challengeLevel = chalLvl.dataset.chalLevel;
      renderChallenges();
      return;
    }
    const chalMcq = t.closest("[data-chal-mcq]");
    if (chalMcq) {
      const id = chalMcq.dataset.chalMcq;
      const opt = Number(chalMcq.dataset.opt);
      const item = CHALLENGES.find((c) => c.id === id);
      const st = simState.challengeState[id] || {};
      st.selectedIdx = opt;
      st.attempts = (st.attempts || 0) + 1;
      st.solved = opt === item.ans;
      st.feedback = st.solved ? `✓ Correct! ${item.explain}` : "✗ Not quite — try again or use a Hint.";
      simState.challengeState[id] = st;
      saveChallenges();
      renderChallenges();
      return;
    }
    const chalChk = t.closest("[data-chal-check]");
    if (chalChk) {
      const id = chalChk.dataset.chalCheck;
      const item = CHALLENGES.find((c) => c.id === id);
      const val = Number(document.getElementById(`chal-in-${id}`)?.value);
      const st = simState.challengeState[id] || {};
      st.input = val;
      st.attempts = (st.attempts || 0) + 1;
      st.solved = Number.isFinite(val) && Math.abs(val - item.ans) <= item.tol;
      st.feedback = st.solved ? `✓ Correct! ${item.explain}` : "✗ Check your calculation or request a Hint.";
      simState.challengeState[id] = st;
      saveChallenges();
      renderChallenges();
      return;
    }
    const chalHint = t.closest("[data-chal-hint]");
    if (chalHint) {
      const id = chalHint.dataset.chalHint;
      simState.challengeState[id] = { ...(simState.challengeState[id] || {}), hintShown: true };
      renderChallenges();
      return;
    }
    const chalSol = t.closest("[data-chal-sol]");
    if (chalSol) {
      const id = chalSol.dataset.chalSol;
      simState.challengeState[id] = { ...(simState.challengeState[id] || {}), solutionShown: true };
      renderChallenges();
    }
  });

  document.addEventListener("input", (e) => {
    const t = e.target;

    if (t.id === "ch1-custom-input") {
      simState.ch1CustomText = t.value;
      renderCh1Explorer();
      return;
    }

    if (t.dataset.ch3Mat) {
      const r = Number(t.dataset.r);
      const c = Number(t.dataset.c);
      const v = Number(t.value);
      if (Number.isFinite(v)) {
        if (t.dataset.ch3Mat === "X") simState.ch3X[r][c] = v;
        else simState.ch3W[r][c] = v;
        // Recompute outputs without wiping focus on input
        const liveOut = A().math.matrixMultiply(simState.ch3X, simState.ch3W);
        const flex = document.querySelector("#ch3-projection-lab .stage-matrices-flex");
        if (flex) {
          const baseOut = A().math.matrixMultiply([[1, 0, 2], [0, 1, 1]], [[1, 0], [0, 1], [1, -1]]);
          flex.innerHTML =
            A().helpers.renderMatrix(baseOut, { label: "Baseline Output (2×2)", decimals: 0 }) +
            A().helpers.renderMatrix(liveOut, { label: "Your Modified Output (2×2)", labelClass: "c-q", decimals: 0 });
        }
      }
      return;
    }

    if (t.dataset.ch4Vec) {
      const dim = Number(t.dataset.dim);
      const val = Number(t.value);
      if (t.dataset.ch4Vec === "q") simState.ch4Q[dim] = val;
      else simState.ch4K[dim] = val;
      // Preserve sliders cleanly by updating SVG and metrics in place
      const q = simState.ch4Q;
      const k = simState.ch4K;
      const dot = A().math.dotProduct(q, k);
      const cosSim = Math.max(-1, Math.min(1, dot / ((Math.hypot(q[0], q[1]) || 1e-6) * (Math.hypot(k[0], k[1]) || 1e-6))));
      const angleDeg = (Math.acos(cosSim) * 180) / Math.PI;
      const qLbl = document.getElementById("ch4-q-lbl");
      const kLbl = document.getElementById("ch4-k-lbl");
      const mEl = document.getElementById("ch4-align-metrics");
      if (qLbl) qLbl.textContent = q.join(", ");
      if (kLbl) kLbl.textContent = k.join(", ");
      if (mEl) {
        mEl.innerHTML = `Dot Product: <strong>${A().helpers.fmt(dot, 2)}</strong> | Scaled (÷√2): <strong>${A().helpers.fmt(dot / Math.sqrt(2), 2)}</strong><br>Cosine Similarity: <strong>${A().helpers.fmt(cosSim, 3)}</strong> | Angle θ: <strong>${A().helpers.fmt(angleDeg, 1)}°</strong>`;
      }
      const svg = document.querySelector("#ch4-2d-alignment svg");
      if (svg) {
        const cx = 130, cy = 130, scale = 28;
        const qx = cx + q[0] * scale, qy = cy - q[1] * scale;
        const kx = cx + k[0] * scale, ky = cy - k[1] * scale;
        svg.innerHTML = `
          <line x1="0" y1="${cy}" x2="260" y2="${cy}" stroke="rgba(148,163,184,0.25)" />
          <line x1="${cx}" y1="0" x2="${cx}" y2="260" stroke="rgba(148,163,184,0.25)" />
          <line x1="${cx}" y1="${cy}" x2="${qx}" y2="${qy}" stroke="#3B82F6" stroke-width="3.5" stroke-linecap="round" />
          <circle cx="${qx}" cy="${qy}" r="5" fill="#3B82F6" />
          <text x="${qx + 6}" y="${qy - 4}" fill="#3B82F6" font-size="12" font-weight="700">q</text>
          <line x1="${cx}" y1="${cy}" x2="${kx}" y2="${ky}" stroke="#A78BFA" stroke-width="3.5" stroke-linecap="round" />
          <circle cx="${kx}" cy="${ky}" r="5" fill="#A78BFA" />
          <text x="${kx + 6}" y="${ky + 12}" fill="#A78BFA" font-size="12" font-weight="700">k</text>`;
      }
      return;
    }

    if (t.id === "ch5-temp-slider") {
      simState.ch5Temp = Number(t.value);
      const scores = A().state.m6Scores;
      const probs = A().math.softmax(scores.map((s) => s / simState.ch5Temp));
      const maxVal = Math.max(...scores);
      const valEl = document.getElementById("ch5-temp-val");
      const barsEl = document.getElementById("ch5-temp-bars");
      if (valEl) valEl.textContent = A().helpers.fmt(simState.ch5Temp, 2);
      if (barsEl) {
        barsEl.innerHTML = probs
          .map(
            (p, i) => `
          <div class="prob-bar-row" style="grid-template-columns:130px 1fr 64px;">
            <span>Score ${scores[i]} ${scores[i] === maxVal ? "★max" : ""}</span>
            <div class="bar-track"><div class="bar-fill" style="width:${(p * 100).toFixed(1)}%;background:var(--purple-k);"></div></div>
            <span>${(p * 100).toFixed(1)}%</span>
          </div>`
          )
          .join("");
      }
      return;
    }

    if (t.id === "ch11-pos-slider") {
      simState.ch11Pos = Number(t.value);
      renderCh11PeSim();
      return;
    }

    if (t.id === "ch13-n-slider") {
      simState.ch13N = Number(t.value);
      const n = simState.ch13N;
      const h = simState.ch13Heads;
      const bytes = simState.ch13Bytes;
      const valEl = document.getElementById("ch13-n-val");
      const statsEl = document.getElementById("ch13-stats");
      if (valEl) valEl.textContent = `${n} tokens`;
      if (statsEl) {
        const perHead = n * n;
        const total = h * perHead;
        const mb = (total * bytes) / (1024 * 1024);
        statsEl.innerHTML = `Per-head entries (n²): <strong>${perHead.toLocaleString()}</strong> | Total across ${h} heads: <strong>${total.toLocaleString()}</strong><br>Growth vs. 128 tokens: <strong>${Math.pow(n / 128, 2).toFixed(1)}×</strong> | Illustrative materialized score memory (1 layer): <strong>${mb.toFixed(2)} MB</strong>`;
      }
      return;
    }

    if (t.dataset.e2eMat) {
      renderFlowAndComparison();
      renderCh9MaskEditor();
    }
  });

  document.addEventListener("change", (e) => {
    const t = e.target;
    if (t.id === "ch2-dim-select") {
      simState.ch2Dim = Number(t.value);
      renderCh2Explorer();
    } else if (t.id === "ch9-pad-toggle") {
      simState.ch9PadLast = t.checked;
      renderCh9MaskEditor();
    } else if (t.id === "ch10-dmodel") {
      simState.ch10Dmodel = Number(t.value);
      renderCh10HeadCountSim();
    } else if (t.id === "ch10-h") {
      simState.ch10Heads = Number(t.value);
      renderCh10HeadCountSim();
    } else if (t.id === "ch11-dim-sel") {
      simState.ch11Dmodel = Number(t.value);
      renderCh11PeSim();
    } else if (t.id === "ch13-h-sel") {
      simState.ch13Heads = Number(t.value);
      renderCh13ComplexitySim();
    } else if (t.id === "ch13-b-sel") {
      simState.ch13Bytes = Number(t.value);
      renderCh13ComplexitySim();
    } else if (t.id === "ch15-hq-sel") {
      simState.ch15Hq = Number(t.value);
      if (simState.ch15Hkv > simState.ch15Hq) simState.ch15Hkv = simState.ch15Hq;
      renderCh15GqaSim();
    } else if (t.id === "ch15-hkv-sel") {
      simState.ch15Hkv = Number(t.value);
      renderCh15GqaSim();
    }
  });

  window.ATTENTIO_CHALLENGES = CHALLENGES;
  window.setAttentioMode = setLearningMode;

  document.addEventListener("DOMContentLoaded", () => {
    loadChallenges();
    try {
      const savedMode = localStorage.getItem("attentio-mode");
      if (savedMode === "learn" || savedMode === "playground" || savedMode === "full") {
        setLearningMode(savedMode);
      }
    } catch (e) {
      // ignore
    }
    renderCh1Explorer();
    renderCh2Explorer();
    renderCh3Lab();
    renderCh4Alignment();
    renderCh5TempLab();
    renderFlowAndComparison();
    renderCh9MaskEditor();
    renderCh10HeadCountSim();
    renderCh11PeSim();
    renderCh12BlockSim();
    renderCh13ComplexitySim();
    renderCh14KvSim();
    renderCh15GqaSim();
    renderCh16FlashSim();
    renderWhatIfLab();
    renderArchitectureExplorer();
    renderChallenges();
  });
})();
