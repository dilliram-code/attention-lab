/**
 * Attentio — Feature 1: Real Transformer vs. Toy Transformer
 * Mode A (Toy): Uses Attentio's pure JS math engine with adjustable dimensions.
 * Mode B (Real): Lazily imports @huggingface/transformers@3 ONLY on user request,
 * executes real tokenization and real AutoModel inference, reads config metadata,
 * inspects real last_hidden_state tensors, and honestly reports whether internal
 * attention tensors are exposed by the ONNX export (never fabricating attention).
 */
(function () {
  "use strict";

  const A = () => window.Attentio;

  const MODEL_OPTIONS = {
    "Xenova/all-MiniLM-L6-v2": {
      label: "Xenova/all-MiniLM-L6-v2 (BERT Encoder · ~23 MB quantized ONNX · Apache-2.0)",
      license: "Apache-2.0",
      approxSize: "~23 MB (quantized ONNX)",
      type: "Encoder (BERT)",
    },
    "Xenova/distilbert-base-uncased": {
      label: "Xenova/distilbert-base-uncased (DistilBERT Encoder · ~67 MB quantized ONNX · Apache-2.0)",
      license: "Apache-2.0",
      approxSize: "~67 MB (quantized ONNX)",
      type: "Encoder (DistilBERT)",
    },
  };

  const rtState = {
    activeTab: "compare", // 'toy' | 'real' | 'compare'
    // Toy Mode state
    toyText: "The cat sat",
    toyDk: 3,
    toyEditQ0: 1,
    toyStage: "all",
    // Real Mode state
    selectedModelId: "Xenova/all-MiniLM-L6-v2",
    realText: "The cat sat on the mat because it was tired.",
    status: "idle", // 'idle' | 'loading' | 'ready' | 'error'
    progressMsg: "",
    errorMsg: "",
    loadedModelId: null,
    tokenizer: null,
    model: null,
    lastResult: null,
    selectedRealTokenIdx: 1,
    showWhyPanel: false,
  };

  function buildToyResult() {
    const math = A().math;
    const words = rtState.toyText.trim().split(/\s+/).filter(Boolean).slice(0, 6);
    if (words.length === 0) words.push("cat");
    const dk = rtState.toyDk;

    // Deterministic 4D toy embeddings
    const X = words.map((w, pos) => {
      let h = 23 + pos * 17;
      for (let i = 0; i < w.length; i += 1) h = (h * 31 + w.charCodeAt(i)) % 97;
      return [0, 1, 2, 3].map((d) => Number((((h * (d + 2)) % 5) - 1 + (d === 0 ? 1 : 0))));
    });

    // Projection matrices of shape (4 x dk)
    const W_Q = Array.from({ length: 4 }, (_, r) =>
      Array.from({ length: dk }, (_, c) => (r === c ? (r === 0 ? rtState.toyEditQ0 : 1) : 0))
    );
    const W_K = Array.from({ length: 4 }, (_, r) =>
      Array.from({ length: dk }, (_, c) => (r === c ? 1 : 0))
    );
    const W_V = Array.from({ length: 4 }, (_, r) =>
      Array.from({ length: dk }, (_, c) => (r === c ? 1 : 0))
    );

    const res = math.calculateFullSelfAttention(X, W_Q, W_K, W_V, { dk });
    return { words, dk, X, W_Q, W_K, W_V, ...res };
  }

  async function loadRealModel() {
    if (rtState.status === "loading") return;
    const modelId = rtState.selectedModelId;
    rtState.status = "loading";
    rtState.errorMsg = "";
    rtState.progressMsg = "Importing Transformers.js v3 browser runtime…";
    renderRealVsToy();

    try {
      const tf = await import("https://cdn.jsdelivr.net/npm/@huggingface/transformers@3");
      rtState.progressMsg = `Downloading tokenizer for ${modelId}…`;
      renderRealVsToy();

      const tokenizer = await tf.AutoTokenizer.from_pretrained(modelId, {
        progress_callback: (p) => {
          if (p?.file && typeof p.progress === "number") {
            rtState.progressMsg = `Loading ${p.file}: ${p.progress.toFixed(0)}%`;
            const stEl = document.getElementById("rt-progress-msg");
            if (stEl) stEl.textContent = rtState.progressMsg;
          }
        },
      });

      rtState.progressMsg = `Downloading quantized ONNX model ${modelId}…`;
      renderRealVsToy();

      const model = await tf.AutoModel.from_pretrained(modelId, {
        progress_callback: (p) => {
          if (p?.file && typeof p.progress === "number") {
            rtState.progressMsg = `Loading ${p.file}: ${p.progress.toFixed(0)}%`;
            const stEl = document.getElementById("rt-progress-msg");
            if (stEl) stEl.textContent = rtState.progressMsg;
          }
        },
      });

      rtState.tokenizer = tokenizer;
      rtState.model = model;
      rtState.loadedModelId = modelId;
      rtState.status = "ready";
      rtState.progressMsg = `Model ${modelId} loaded in browser.`;
      await runRealInference();
    } catch (err) {
      rtState.status = "error";
      rtState.errorMsg =
        `Could not load real model in this browser environment (${err?.message || "Network, CORS, or WebAssembly unavailable"}). ` +
        `Toy Transformer mode remains 100% functional offline and without downloads.`;
      renderRealVsToy();
    }
  }

  async function runRealInference() {
    if (!rtState.tokenizer || !rtState.model) return;
    try {
      const inputs = await rtState.tokenizer(rtState.realText, {
        padding: false,
        truncation: true,
      });

      // Extract actual token IDs and subword strings
      const rawIds = Array.from(inputs.input_ids.data, (v) => Number(v));
      const tokens = rawIds.map((id) => {
        if (typeof rtState.tokenizer.decode === "function") {
          return rtState.tokenizer.decode([id], { skip_special_tokens: false }) || `[${id}]`;
        }
        return `[ID:${id}]`;
      });

      const outputs = await rtState.model(inputs);
      const cfg = rtState.model.config || {};
      const tensorKeys = Object.keys(outputs || {});

      // Inspect last_hidden_state if present
      let hiddenStates = null;
      let hiddenShape = null;
      let cosineSim = null;

      if (outputs?.last_hidden_state?.data && outputs?.last_hidden_state?.dims) {
        const dims = outputs.last_hidden_state.dims; // [1, seqLen, hiddenSize]
        hiddenShape = dims;
        const seqLen = dims[1];
        const hidDim = dims[2];
        const flat = outputs.last_hidden_state.data;
        hiddenStates = Array.from({ length: seqLen }, (_, r) =>
          Array.from(flat.slice(r * hidDim, (r + 1) * hidDim))
        );
        // Compute pairwise cosine similarity of real contextual hidden states (clearly labeled!)
        cosineSim = hiddenStates.map((va) =>
          hiddenStates.map((vb) => {
            const dot = A().math.dotProduct(va, vb);
            const na = Math.sqrt(A().math.dotProduct(va, va)) || 1e-8;
            const nb = Math.sqrt(A().math.dotProduct(vb, vb)) || 1e-8;
            return Math.max(-1, Math.min(1, dot / (na * nb)));
          })
        );
      }

      const hasAttentions = Boolean(outputs?.attentions);

      rtState.lastResult = {
        modelId: rtState.loadedModelId,
        text: rtState.realText,
        architecture: (cfg.architectures && cfg.architectures[0]) || cfg.model_type || "Transformer Encoder",
        numLayers: cfg.num_hidden_layers ?? cfg.n_layers ?? "Unknown",
        numHeads: cfg.num_attention_heads ?? cfg.n_heads ?? "Unknown",
        hiddenSize: cfg.hidden_size ?? cfg.dim ?? (hiddenShape ? hiddenShape[2] : "Unknown"),
        vocabSize: cfg.vocab_size ?? "Unknown",
        tensorKeys: tensorKeys.map((k) => `${k}: [${(outputs[k]?.dims || []).join(" × ")}]`),
        tokens,
        inputIds: rawIds,
        hiddenStates,
        cosineSim,
        hasAttentions,
      };
      rtState.selectedRealTokenIdx = Math.min(rtState.selectedRealTokenIdx, tokens.length - 1);
      renderRealVsToy();
      if (window.renderTokenJourney) window.renderTokenJourney();
      if (window.renderAttentionXRay) window.renderAttentionXRay();
    } catch (err) {
      rtState.status = "error";
      rtState.errorMsg = `Inference error: ${err?.message || err}`;
      renderRealVsToy();
    }
  }

  function renderRealVsToy() {
    const root = document.getElementById("real-vs-toy-root");
    if (!root || !A()) return;
    const { fmt, escapeHtml, renderMatrix, renderHeatmap } = A().helpers;
    const toy = buildToyResult();

    const toyPanelHtml = `
      <div class="interactive-panel" style="margin:0;">
        <div class="panel-toolbar">
          <span class="toolbar-title"><i data-lucide="calculator" aria-hidden="true"></i> Mode A: Toy Transformer (Pure JS Engine · Offline)</span>
          <span class="pill pill-cyan">Editable · d_k = ${toy.dk}</span>
        </div>
        <div class="m4-controls-grid" style="margin-bottom:10px;">
          <div class="control-box">
            <label for="rt-toy-text"><strong>Input Sequence (max 6 tokens):</strong></label>
            <input id="rt-toy-text" type="text" value="${escapeHtml(rtState.toyText)}" maxlength="50">
          </div>
          <div class="control-box">
            <label for="rt-toy-dk"><strong>Projection Dimension d_k:</strong></label>
            <select id="rt-toy-dk" class="select-input select-sm">
              ${[2, 3, 4].map((d) => `<option value="${d}" ${d === rtState.toyDk ? "selected" : ""}>d_k = ${d}</option>`).join("")}
            </select>
          </div>
          <div class="control-box">
            <label for="rt-toy-q0"><strong>W_Q[0][0] Weight:</strong> <strong id="rt-toy-q0-lbl">${rtState.toyEditQ0}</strong></label>
            <input id="rt-toy-q0" type="range" min="0" max="4" step="1" value="${rtState.toyEditQ0}">
          </div>
        </div>
        <div class="stage-matrices-flex">
          ${renderMatrix(toy.Q, { label: `Q (${toy.words.length}×${toy.dk})`, labelClass: "c-q", decimals: 0, rowLabels: toy.words })}
          ${renderHeatmap(toy.weights, toy.words, { interactive: false })}
          ${renderMatrix(toy.output, { label: `Output (${toy.words.length}×${toy.dk})`, decimals: 2, rowLabels: toy.words })}
        </div>
      </div>`;

    const realMeta = MODEL_OPTIONS[rtState.selectedModelId];
    let realBody = "";
    if (rtState.status === "idle") {
      realBody = `
        <p><strong>Selected Model:</strong> <code>${rtState.selectedModelId}</code> (${realMeta.type}, ${realMeta.approxSize}, License: ${realMeta.license}).</p>
        <p class="field-hint">No model is downloaded until you click <strong>Load Real Model in Browser</strong> below. If you are offline or opening from a restricted origin, Toy Transformer mode stays completely unaffected.</p>
        <button type="button" id="rt-load-model-btn" class="btn btn-primary btn-sm">Load Real Model in Browser (~23–67 MB)</button>`;
    } else if (rtState.status === "loading") {
      realBody = `
        <div class="model-status-box">
          <strong>Loading Real Pretrained Model…</strong>
          <div id="rt-progress-msg" style="font-family:var(--font-mono);margin-top:6px;">${escapeHtml(rtState.progressMsg)}</div>
        </div>`;
    } else if (rtState.status === "error") {
      realBody = `
        <div class="validation-panel invalid">
          <strong>Real Model Unavailable:</strong> ${escapeHtml(rtState.errorMsg)}
        </div>
        <button type="button" id="rt-load-model-btn" class="btn btn-secondary btn-sm" style="margin-top:8px;">Retry Loading Real Model</button>`;
    } else if (rtState.status === "ready" && rtState.lastResult) {
      const r = rtState.lastResult;
      const selVec = r.hiddenStates?.[rtState.selectedRealTokenIdx];
      realBody = `
        <div class="input-row">
          <label for="rt-real-text" class="field-label">Natural-Language Input:</label>
          <div class="input-with-btn">
            <input id="rt-real-text" type="text" value="${escapeHtml(rtState.realText)}" maxlength="160">
            <button type="button" id="rt-run-real-btn" class="btn btn-primary btn-sm">Run Inference</button>
          </div>
        </div>
        <div class="model-status-box" style="margin-bottom:10px;">
          <strong>Actual Model Metadata (from <code>model.config</code>):</strong><br>
          Model: <code>${escapeHtml(r.modelId)}</code> | Arch: <code>${escapeHtml(r.architecture)}</code> | Layers: <code>${r.numLayers}</code> | Heads: <code>${r.numHeads}</code> | Hidden Dim: <code>${r.hiddenSize}</code> | Vocab: <code>${r.vocabSize}</code><br>
          Returned Tensors: <code>${escapeHtml(r.tensorKeys.join(", "))}</code>
        </div>
        <div><strong>Actual Tokenizer Output (${r.tokens.length} subword tokens):</strong></div>
        <div class="real-tokens-strip">
          ${r.tokens
            .map(
              (tok, i) => `
            <button type="button" class="real-token-chip ${i === rtState.selectedRealTokenIdx ? "active" : ""}" data-rt-tok="${i}">
              ${escapeHtml(tok)} <small>(ID ${r.inputIds[i]})</small>
            </button>`
            )
            .join("")}
        </div>
        ${
          selVec
            ? `<div class="dim-calc-line">
                <strong>Actual <code>last_hidden_state</code> for "${escapeHtml(r.tokens[rtState.selectedRealTokenIdx])}"</strong> (first 10 of ${selVec.length} dims):
                <code>[${selVec.slice(0, 10).map((v) => fmt(v, 4)).join(", ")}, …]</code>
               </div>`
            : ""
        }
        ${
          r.hasAttentions
            ? `<div class="validation-panel valid" style="margin-top:8px;">Internal attention tensors exposed!</div>`
            : `<div class="disclaimer-banner" style="margin-top:10px;">
                <i data-lucide="alert-circle" aria-hidden="true"></i>
                <div>
                  <strong>Honest ONNX Tensor Disclosure:</strong> Standard pre-converted ONNX weights for <code>${escapeHtml(r.modelId)}</code> expose <code>last_hidden_state</code> and real tokenizer IDs, but omit intermediate per-layer/per-head <code>attentions</code> tensors to reduce graph size. We therefore do <strong>not</strong> fabricate internal attention heatmaps for the real model. Below is the real cosine similarity between the model's actual final token hidden states:
                </div>
               </div>`
        }
        ${
          r.cosineSim && r.tokens.length <= 14
            ? `<div style="margin-top:10px;overflow-x:auto;">
                <strong>Real Contextual Hidden-State Cosine Similarity (Not Raw Attention Weights)</strong>
                ${renderMatrix(r.cosineSim, { decimals: 2, rowLabels: r.tokens, colLabels: r.tokens })}
               </div>`
            : ""
        }
      `;
    }

    const realPanelHtml = `
      <div class="interactive-panel" style="margin:0;">
        <div class="panel-toolbar">
          <span class="toolbar-title"><i data-lucide="cpu" aria-hidden="true"></i> Mode B: Real Pretrained Transformer (Transformers.js ONNX)</span>
          <select id="rt-model-select" class="select-input select-sm" aria-label="Choose pretrained model">
            ${Object.entries(MODEL_OPTIONS)
              .map(
                ([id, info]) =>
                  `<option value="${id}" ${id === rtState.selectedModelId ? "selected" : ""}>${info.label}</option>`
              )
              .join("")}
          </select>
        </div>
        ${realBody}
      </div>`;

    root.innerHTML = `
      <div class="toolbar-actions" style="margin-bottom:12px;">
        <div class="segmented">
          <button type="button" class="seg-btn ${rtState.activeTab === "compare" ? "active" : ""}" data-rt-tab="compare">Compare Toy vs. Real</button>
          <button type="button" class="seg-btn ${rtState.activeTab === "toy" ? "active" : ""}" data-rt-tab="toy">Toy Transformer Only</button>
          <button type="button" class="seg-btn ${rtState.activeTab === "real" ? "active" : ""}" data-rt-tab="real">Real Transformer Only</button>
        </div>
        <button type="button" id="rt-why-toggle" class="btn btn-ghost btn-sm" aria-expanded="${rtState.showWhyPanel}">Why do the results differ?</button>
      </div>

      ${
        rtState.showWhyPanel
          ? `<div class="cell-math-breakdown" style="margin-bottom:14px;">
              <strong>Why Do Toy and Real Transformer Results Differ?</strong><br>
              The <strong>Toy Transformer</strong> uses small 3–4 dimensional educational vectors and manually chosen projection matrices to make every multiplication visible by hand. By contrast, a <strong>Real Pretrained Transformer</strong> (like MiniLM or DistilBERT) runs 6+ stacked multi-head attention and FFN layers with millions of learned weights trained via gradient descent on billions of words, plus subword WordPiece/BPE tokenization and LayerNorm.<br>
              <a href="#chapter-17" class="btn btn-ghost btn-sm" style="margin-top:6px;">Read Chapter 17: Limitations &amp; Interpretability →</a>
             </div>`
          : ""
      }

      ${
        rtState.activeTab === "toy"
          ? toyPanelHtml
          : rtState.activeTab === "real"
          ? realPanelHtml
          : `<div class="two-col-cards" style="margin-top:0;">${toyPanelHtml}${realPanelHtml}</div>`
      }

      <div class="interactive-panel" style="margin-top:14px;">
        <table class="data-table">
          <caption>Toy Transformer vs. Real Transformer — Side-by-Side Comparison</caption>
          <thead><tr><th>Feature</th><th>Toy Transformer</th><th>Real Transformer</th></tr></thead>
          <tbody>
            <tr><td><strong>Input</strong></td><td>Manual or illustrative vectors</td><td>Actual natural-language text</td></tr>
            <tr><td><strong>Weights</strong></td><td>Editable in-browser matrices</td><td>Learned pretrained ONNX parameters</td></tr>
            <tr><td><strong>Tokenization</strong></td><td>Educational word-split &amp; sample IDs</td><td>Actual subword tokenizer &amp; vocabulary IDs</td></tr>
            <tr><td><strong>Attention</strong></td><td>Calculated live by Attentio's JS engine</td><td>Actual model forward pass (attentions exposed only if exported)</td></tr>
            <tr><td><strong>Embeddings</strong></td><td>Sample or manual 3–4D vectors</td><td>Actual 384D / 768D model representations</td></tr>
            <tr><td><strong>Attention Heads</strong></td><td>Simulated or calculated Toy heads</td><td>Actual learned heads (when exported by model graph)</td></tr>
          </tbody>
        </table>
      </div>`;

    if (window.lucide) window.lucide.createIcons();
  }

  document.addEventListener("click", (e) => {
    const t = e.target;
    const tab = t.closest("[data-rt-tab]");
    if (tab) { rtState.activeTab = tab.dataset.rtTab; renderRealVsToy(); return; }
    if (t.closest("#rt-why-toggle")) { rtState.showWhyPanel = !rtState.showWhyPanel; renderRealVsToy(); return; }
    if (t.closest("#rt-load-model-btn")) { loadRealModel(); return; }
    if (t.closest("#rt-run-real-btn")) {
      const inp = document.getElementById("rt-real-text");
      if (inp) rtState.realText = inp.value;
      runRealInference();
      return;
    }
    const rTok = t.closest("[data-rt-tok]");
    if (rTok) {
      rtState.selectedRealTokenIdx = Number(rTok.dataset.rtTok);
      renderRealVsToy();
    }
  });

  document.addEventListener("input", (e) => {
    const t = e.target;
    if (t.id === "rt-toy-text") { rtState.toyText = t.value; renderRealVsToy(); }
    else if (t.id === "rt-toy-q0") { rtState.toyEditQ0 = Number(t.value); renderRealVsToy(); }
  });

  document.addEventListener("change", (e) => {
    const t = e.target;
    if (t.id === "rt-toy-dk") { rtState.toyDk = Number(t.value); renderRealVsToy(); }
    else if (t.id === "rt-model-select") {
      rtState.selectedModelId = t.value;
      rtState.status = "idle";
      rtState.lastResult = null;
      renderRealVsToy();
    }
  });

  window.AttentioRealModel = {
    getState: () => rtState,
    render: renderRealVsToy,
  };

  document.addEventListener("DOMContentLoaded", renderRealVsToy);
})();
