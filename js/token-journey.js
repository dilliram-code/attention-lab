/**
 * Attentio — Feature 4: Follow a Token (9-Stage Token Journey Simulator)
 * Uses window.Attentio.math in Toy mode; supports real tokenizer & final hidden state
 * when Real Transformer mode is loaded (without fabricating intermediate real tensors).
 */
(function () {
  "use strict";

  const A = () => window.Attentio;

  const tjState = {
    sentence: "The cat sat on the mat.",
    selectedIdx: 1, // "cat"
    stage: 0, // 0..8
    playing: false,
    speedMs: 1200,
    mode: "toy", // 'toy' | 'real'
    timer: null,
  };

  const STAGE_NAMES = [
    "1. Text Input",
    "2. Tokenization",
    "3. Embedding",
    "4. Positional Info",
    "5. Q, K, V",
    "6. Attention",
    "7. Contextual Out",
    "8. Block (LN+FFN)",
    "9. Final Vector",
  ];

  function hashVec4(word, pos) {
    let h = 37 + pos * 19;
    for (let i = 0; i < word.length; i += 1) h = (h * 31 + word.charCodeAt(i)) % 997;
    return [0, 1, 2, 3].map((d) => Number((((h * (d + 5)) % 85) / 100 + 0.1).toFixed(2)));
  }

  function buildToyJourney(sentence, selIdx) {
    const math = A().math;
    const tokens = sentence.trim().split(/\s+/).filter(Boolean).slice(0, 10);
    if (tokens.length === 0) tokens.push("cat");
    const idx = Math.min(selIdx, tokens.length - 1);

    const tokenIds = tokens.map((w, i) => 100 + ((w.charCodeAt(0) * 13 + i * 29) % 800));
    const E = tokens.map((w, i) => hashVec4(w, i));
    const PE = tokens.map((_, p) =>
      [0, 1, 2, 3].map((d) => {
        const pair = Math.floor(d / 2);
        const angle = p / Math.pow(10000, (2 * pair) / 4);
        return Number((d % 2 === 0 ? Math.sin(angle) : Math.cos(angle)).toFixed(2));
      })
    );
    const X = E.map((row, i) => row.map((v, d) => Number((v + 0.25 * PE[i][d]).toFixed(3))));
    const { W_Q, W_K, W_V } = A().defaults;
    const attn = math.calculateFullSelfAttention(X, W_Q, W_K, W_V, { dk: 3 });

    // Stage 8: Residual + LayerNorm + simple 2-layer FFN illustration (in 3D)
    const ctxVec = attn.output[idx];
    const xSlice = X[idx].slice(0, 3);
    const residual = xSlice.map((v, d) => v + ctxVec[d]);
    const mean = residual.reduce((a, b) => a + b, 0) / residual.length;
    const std = Math.sqrt(residual.reduce((a, b) => a + (b - mean) ** 2, 0) / residual.length) || 1;
    const normVec = residual.map((v) => (v - mean) / std);
    // Tiny toy FFN (ReLU expansion + projection) + second residual
    const ffnHidden = normVec.map((v) => Math.max(0, v * 0.8 + 0.2));
    const blockOut = normVec.map((v, d) => v + ffnHidden[d] * 0.5);

    return { tokens, idx, tokenIds, E, PE, X, attn, xSlice, residual, normVec, blockOut };
  }

  function renderTokenJourney() {
    const root = document.getElementById("follow-a-token-root");
    if (!root || !A()) return;
    const { fmt, escapeHtml, renderMatrix } = A().helpers;
    const realState = window.AttentioRealModel?.getState?.();
    const realAvailable = Boolean(realState?.lastResult);

    if (tjState.mode === "real" && !realAvailable) {
      tjState.mode = "toy";
    }

    const toy = buildToyJourney(tjState.sentence, tjState.selectedIdx);
    tjState.selectedIdx = toy.idx;
    const curTok = toy.tokens[toy.idx];

    let stageContent = "";
    if (tjState.mode === "real" && realAvailable) {
      const r = realState.lastResult;
      const rIdx = Math.min(tjState.selectedIdx, r.tokens.length - 1);
      const rTok = r.tokens[rIdx];
      const rId = r.inputIds[rIdx];
      if (tjState.stage === 0) {
        stageContent = `<h4>Stage 1: Real Text Input</h4><p>Original text passed to pretrained model <code>${escapeHtml(r.modelId)}</code>: <code>“${escapeHtml(r.text)}”</code></p>`;
      } else if (tjState.stage === 1) {
        stageContent = `<h4>Stage 2: Actual Model Tokenizer</h4><p>Selected real subword token: <strong>${escapeHtml(rTok)}</strong> | Real Token ID: <code>${rId}</code> | Position: <code>${rIdx}</code></p>`;
      } else if (tjState.stage === 8 && r.hiddenStates?.[rIdx]) {
        const preview = r.hiddenStates[rIdx].slice(0, 12).map((v) => fmt(v, 4)).join(", ");
        stageContent = `<h4>Stage 9: Actual Final Hidden State</h4><p>Real <code>last_hidden_state[${rIdx}]</code> (first 12 of ${r.hiddenSize} dims): <code>[${preview}, …]</code></p>`;
      } else {
        stageContent = `<h4>Stage ${tjState.stage + 1}: Intermediate Real Tensors</h4><div class="disclaimer-banner" style="margin-top:0;"><i data-lucide="info" aria-hidden="true"></i><div>The loaded standard ONNX model (<code>${escapeHtml(r.modelId)}</code>) exposes final <code>last_hidden_state</code> and real tokenizer IDs, but does not expose per-layer Q/K/V or intermediate attention tensors. Switch to <strong>Toy Mode</strong> to inspect every live intermediate vector without fabrication.</div></div>`;
      }
    } else {
      const s = tjState.stage;
      if (s === 0) {
        stageContent = `<h4>Stage 1: Text Input</h4><p>Raw input sequence: <code>“${escapeHtml(tjState.sentence)}”</code>. Selected focus token: <strong class="c-q">${escapeHtml(curTok)}</strong>.</p>`;
      } else if (s === 1) {
        stageContent = `<h4>Stage 2: Tokenization (Illustrative)</h4><p>Token string: <code>"${escapeHtml(curTok)}"</code> | Illustrative Token ID: <code>${toy.tokenIds[toy.idx]}</code> | Sequence position: <code>${toy.idx}</code></p>`;
      } else if (s === 2) {
        stageContent = `<h4>Stage 3: Token Embedding Lookup</h4><p>Token ID <code>${toy.tokenIds[toy.idx]}</code> maps to initial 4D embedding: <code>E[${toy.idx}] = [${toy.E[toy.idx].join(", ")}]</code></p>`;
      } else if (s === 3) {
        stageContent = `<h4>Stage 4: Positional Information Added</h4><p>Positional vector <code>PE(${toy.idx}) = [${toy.PE[toy.idx].join(", ")}]</code> combines with embedding to yield Transformer input <code>X[${toy.idx}] = [${toy.X[toy.idx].join(", ")}]</code></p>`;
      } else if (s === 4) {
        stageContent = `<h4>Stage 5: Q, K, and V Projections (Live Math Engine)</h4>
          <p><strong class="c-q">Q[${toy.idx}]:</strong> <code>[${toy.attn.Q[toy.idx].map((v) => fmt(v, 2)).join(", ")}]</code><br>
          <strong class="c-k">K[${toy.idx}]:</strong> <code>[${toy.attn.K[toy.idx].map((v) => fmt(v, 2)).join(", ")}]</code><br>
          <strong class="c-v">V[${toy.idx}]:</strong> <code>[${toy.attn.V[toy.idx].map((v) => fmt(v, 2)).join(", ")}]</code></p>`;
      } else if (s === 5) {
        const scoresRow = toy.attn.scaledScores[toy.idx].map((v) => fmt(v, 2));
        const weightsRow = toy.attn.weights[toy.idx];
        stageContent = `<h4>Stage 6: Attention Scoring, Scaling &amp; Softmax</h4>
          <p>Scaled scores against all Keys: <code>[${scoresRow.join(", ")}]</code></p>
          <div class="bars-container">
            ${toy.tokens
              .map(
                (t, j) => `
              <div class="prob-bar-row">
                <span>${escapeHtml(t)}</span>
                <div class="bar-track"><div class="bar-fill" style="width:${(weightsRow[j] * 100).toFixed(1)}%;background:var(--cyan);"></div></div>
                <span>${fmt(weightsRow[j], 3)}</span>
              </div>`
              )
              .join("")}
          </div>`;
      } else if (s === 6) {
        stageContent = `<h4>Stage 7: Contextual Representation ($\\alpha V$)</h4>
          <p>Weighted sum of all Value vectors produces contextual output for <strong>${escapeHtml(curTok)}</strong>: <code>O[${toy.idx}] = [${toy.attn.output[toy.idx].map((v) => fmt(v, 3)).join(", ")}]</code></p>`;
      } else if (s === 7) {
        stageContent = `<h4>Stage 8: Transformer Block (Residual + LayerNorm + FFN)</h4>
          <p><strong>1. Residual (x + O):</strong> <code>[${toy.residual.map((v) => fmt(v, 3)).join(", ")}]</code><br>
          <strong>2. LayerNorm:</strong> <code>[${toy.normVec.map((v) => fmt(v, 3)).join(", ")}]</code><br>
          <strong>3. FFN + Residual:</strong> <code>[${toy.blockOut.map((v) => fmt(v, 3)).join(", ")}]</code></p>`;
      } else {
        stageContent = `<h4>Stage 9: Final Toy Block Representation</h4>
          <p>After passing through attention, residual skip, normalization, and FFN, token <strong>${escapeHtml(curTok)}</strong> exits this toy block with vector: <code>[${toy.blockOut.map((v) => fmt(v, 3)).join(", ")}]</code></p>`;
      }
    }

    root.innerHTML = `
      <div class="interactive-panel">
        <div class="panel-toolbar">
          <span class="toolbar-title"><i data-lucide="footprints" aria-hidden="true"></i> Token Journey Simulator (${tjState.mode === "real" ? "Real Model" : "Toy Engine"})</span>
          <div class="toolbar-actions">
            <div class="segmented">
              <button type="button" class="seg-btn ${tjState.mode === "toy" ? "active" : ""}" data-tj-mode="toy">Toy Engine</button>
              <button type="button" class="seg-btn ${tjState.mode === "real" ? "active" : ""}" data-tj-mode="real" ${!realAvailable ? "disabled title='Load a real model in Real vs Toy first'" : ""}>Real Model</button>
            </div>
            <label class="field-label-inline">Speed:
              <select id="tj-speed" class="select-input select-sm">
                <option value="2000" ${tjState.speedMs === 2000 ? "selected" : ""}>0.5×</option>
                <option value="1200" ${tjState.speedMs === 1200 ? "selected" : ""}>1×</option>
                <option value="600" ${tjState.speedMs === 600 ? "selected" : ""}>2×</option>
              </select>
            </label>
          </div>
        </div>

        <div class="input-row">
          <label for="tj-sentence-input" class="field-label">Sentence:</label>
          <input id="tj-sentence-input" type="text" value="${escapeHtml(tjState.sentence)}" maxlength="90">
        </div>

        <div style="display:flex;flex-wrap:wrap;gap:6px;margin-bottom:12px;">
          ${(tjState.mode === "real" && realAvailable ? realState.lastResult.tokens : toy.tokens)
            .map(
              (tok, i) => `
            <button type="button" class="token-pill-btn ${i === tjState.selectedIdx ? "is-query" : ""}" data-tj-tok="${i}" style="padding:6px 12px;">
              <span>${escapeHtml(tok)}</span>
              <span class="token-score-tag">pos ${i}</span>
            </button>`
            )
            .join("")}
        </div>

        <div class="toolbar-actions" style="margin-bottom:10px;">
          <button type="button" id="tj-play-btn" class="btn btn-primary btn-sm">${tjState.playing ? "Pause" : "Play"}</button>
          <button type="button" id="tj-prev-btn" class="btn btn-ghost btn-sm">Previous Stage</button>
          <button type="button" id="tj-next-btn" class="btn btn-secondary btn-sm">Next Stage</button>
          <button type="button" id="tj-replay-btn" class="btn btn-ghost btn-sm">Replay</button>
          <button type="button" id="tj-reset-btn" class="btn btn-outline btn-sm">Reset</button>
        </div>

        <div class="journey-stepper">
          ${STAGE_NAMES.map(
            (name, i) => `
            <button type="button" class="journey-stage-btn ${i === tjState.stage ? "active" : i < tjState.stage ? "visited" : ""}" data-tj-stage="${i}">
              ${name}
            </button>`
          ).join("")}
        </div>

        <div class="cell-math-breakdown">${stageContent}</div>
      </div>`;

    A().helpers.typesetMath(root);
    if (window.lucide) window.lucide.createIcons();
  }

  function stopTimer() {
    if (tjState.timer) {
      clearInterval(tjState.timer);
      tjState.timer = null;
    }
    tjState.playing = false;
  }

  function startTimer() {
    stopTimer();
    tjState.playing = true;
    tjState.timer = setInterval(() => {
      if (tjState.stage >= 8) {
        stopTimer();
        renderTokenJourney();
        return;
      }
      tjState.stage += 1;
      renderTokenJourney();
    }, tjState.speedMs);
  }

  document.addEventListener("click", (e) => {
    const t = e.target;
    const tokBtn = t.closest("[data-tj-tok]");
    if (tokBtn) {
      tjState.selectedIdx = Number(tokBtn.dataset.tjTok);
      renderTokenJourney();
      return;
    }
    const stgBtn = t.closest("[data-tj-stage]");
    if (stgBtn) {
      stopTimer();
      tjState.stage = Number(stgBtn.dataset.tjStage);
      renderTokenJourney();
      return;
    }
    const modeBtn = t.closest("[data-tj-mode]");
    if (modeBtn && !modeBtn.disabled) {
      tjState.mode = modeBtn.dataset.tjMode;
      renderTokenJourney();
      return;
    }
    if (t.closest("#tj-play-btn")) {
      if (tjState.playing) stopTimer();
      else {
        if (tjState.stage >= 8) tjState.stage = 0;
        startTimer();
      }
      renderTokenJourney();
      return;
    }
    if (t.closest("#tj-prev-btn")) {
      stopTimer();
      tjState.stage = Math.max(0, tjState.stage - 1);
      renderTokenJourney();
      return;
    }
    if (t.closest("#tj-next-btn")) {
      stopTimer();
      tjState.stage = Math.min(8, tjState.stage + 1);
      renderTokenJourney();
      return;
    }
    if (t.closest("#tj-replay-btn")) {
      tjState.stage = 0;
      startTimer();
      renderTokenJourney();
      return;
    }
    if (t.closest("#tj-reset-btn")) {
      stopTimer();
      tjState.sentence = "The cat sat on the mat.";
      tjState.selectedIdx = 1;
      tjState.stage = 0;
      renderTokenJourney();
    }
  });

  document.addEventListener("input", (e) => {
    if (e.target.id === "tj-sentence-input") {
      tjState.sentence = e.target.value;
      renderTokenJourney();
    }
  });

  document.addEventListener("change", (e) => {
    if (e.target.id === "tj-speed") {
      tjState.speedMs = Number(e.target.value);
      if (tjState.playing) startTimer();
    }
  });

  window.renderTokenJourney = renderTokenJourney;
  document.addEventListener("DOMContentLoaded", renderTokenJourney);
})();
