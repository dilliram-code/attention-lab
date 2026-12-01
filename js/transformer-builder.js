/**
 * Attentio — Feature 3: Transformer Builder Studio
 * Drag-and-drop + keyboard-accessible architecture canvas, SVG wire connectors,
 * Progressive Complexity (Beginner / Intermediate / Advanced),
 * Dimension & structural validator, 4 Guided Tasks, and Live Math Execution.
 */
(function () {
  "use strict";

  const A = () => window.Attentio;

  const COMPONENTS = [
    // Input
    { id: "text_input", name: "Text Input", cat: "input", level: "beginner", inShape: "raw string", outShape: "string", dimOut: null },
    { id: "tokenization", name: "Tokenization", cat: "input", level: "beginner", inShape: "string", outShape: "Token IDs (n)", dimOut: null },
    { id: "token_emb", name: "Token Embedding", cat: "input", level: "beginner", inShape: "(n)", outShape: "(n × d_model)", dimOut: 4 },
    { id: "pos_enc", name: "Positional Encoding", cat: "input", level: "beginner", inShape: "(n × d_model)", outShape: "(n × d_model)", dimOut: 4 },
    { id: "pos_emb", name: "Position Embedding", cat: "input", level: "intermediate", inShape: "(n)", outShape: "(n × d_model)", dimOut: 4 },
    // Attention
    { id: "proj_q", name: "Query Projection (Q)", cat: "attention", level: "beginner", inShape: "(n × d_model)", outShape: "(n × d_k)", dimOut: 3, editableDim: true },
    { id: "proj_k", name: "Key Projection (K)", cat: "attention", level: "beginner", inShape: "(n × d_model)", outShape: "(n × d_k)", dimOut: 3, editableDim: true },
    { id: "proj_v", name: "Value Projection (V)", cat: "attention", level: "beginner", inShape: "(n × d_model)", outShape: "(n × d_v)", dimOut: 3, editableDim: true },
    { id: "dot_product", name: "Dot-Product Attention (QKᵀ)", cat: "attention", level: "beginner", inShape: "Q, K", outShape: "(n × n)", dimOut: 3 },
    { id: "scaled_attn", name: "Scaled Attention (÷ √d_k)", cat: "attention", level: "beginner", inShape: "(n × n)", outShape: "(n × n)", dimOut: 3 },
    { id: "causal_mask", name: "Causal Mask (+ M)", cat: "attention", level: "intermediate", inShape: "(n × n)", outShape: "(n × n)", dimOut: 3 },
    { id: "softmax", name: "Softmax", cat: "attention", level: "beginner", inShape: "(n × n)", outShape: "A (n × n)", dimOut: 3 },
    { id: "value_agg", name: "Value Aggregation (AV)", cat: "attention", level: "beginner", inShape: "A, V", outShape: "(n × d_v)", dimOut: 3 },
    { id: "mha", name: "Multi-Head Attention", cat: "attention", level: "intermediate", inShape: "(n × d_model)", outShape: "(n × d_model)", dimOut: 4 },
    { id: "cross_attn", name: "Cross-Attention", cat: "attention", level: "advanced", inShape: "Dec Q, Enc K/V", outShape: "(m × d_model)", dimOut: 4 },
    // Transformer
    { id: "concat", name: "Concatenation", cat: "transformer", level: "intermediate", inShape: "h × (n × d_head)", outShape: "(n × d_model)", dimOut: 4 },
    { id: "out_proj", name: "Output Projection (W_O)", cat: "transformer", level: "intermediate", inShape: "(n × d_model)", outShape: "(n × d_model)", dimOut: 4 },
    { id: "residual", name: "Residual Connection (+)", cat: "transformer", level: "intermediate", inShape: "x, SubLayer(x)", outShape: "(n × d_model)", dimOut: 4 },
    { id: "layernorm", name: "Layer Normalization", cat: "transformer", level: "intermediate", inShape: "(n × d_model)", outShape: "(n × d_model)", dimOut: 4 },
    { id: "ffn", name: "Feed-Forward Network", cat: "transformer", level: "intermediate", inShape: "(n × d_model)", outShape: "(n × d_model)", dimOut: 4 },
    { id: "activation", name: "Activation Function (GELU)", cat: "transformer", level: "advanced", inShape: "(n × d_ff)", outShape: "(n × d_ff)", dimOut: 4 },
    { id: "final_rep", name: "Final Representation", cat: "transformer", level: "beginner", inShape: "(n × d_model)", outShape: "(n × d_model)", dimOut: 4 },
    // Output
    { id: "linear_proj", name: "Linear Vocabulary Projection", cat: "output", level: "advanced", inShape: "(n × d_model)", outShape: "(n × |V|)", dimOut: null },
    { id: "vocab_logits", name: "Vocabulary Logits", cat: "output", level: "advanced", inShape: "(n × |V|)", outShape: "(n × |V|)", dimOut: null },
    { id: "next_token_dist", name: "Next-Token Probability / Sample", cat: "output", level: "advanced", inShape: "(|V|)", outShape: "token_next", dimOut: null },
  ];

  const GUIDED_TASKS = [
    {
      id: "task1",
      title: "Task 1: Scaled Dot-Product Attention",
      mode: "attention",
      desc: "Connect Q, K, V projections → Dot Product → Scaling → Softmax → Value Aggregation.",
      required: ["proj_q", "proj_k", "proj_v", "dot_product", "scaled_attn", "softmax", "value_agg"],
      starter: ["proj_q", "proj_k", "proj_v", "dot_product", "scaled_attn", "softmax", "value_agg"],
    },
    {
      id: "task2",
      title: "Task 2: Transformer Encoder Block",
      mode: "encoder",
      desc: "Build Input → Multi-Head Attention → Residual + LayerNorm → FFN → Residual + LayerNorm (supports Pre-Norm or Post-Norm).",
      required: ["token_emb", "mha", "residual", "layernorm", "ffn"],
      starter: ["token_emb", "pos_enc", "mha", "residual", "layernorm", "ffn", "residual", "layernorm", "final_rep"],
    },
    {
      id: "task3",
      title: "Task 3: Transformer Decoder Block",
      mode: "decoder",
      desc: "Include Causal Mask + Multi-Head Attention + Cross-Attention + FFN + Residual + LayerNorm.",
      required: ["causal_mask", "mha", "cross_attn", "ffn", "residual", "layernorm"],
      starter: ["token_emb", "pos_enc", "causal_mask", "mha", "residual", "layernorm", "cross_attn", "ffn", "residual", "layernorm"],
    },
    {
      id: "task4",
      title: "Task 4: Autoregressive LM Pipeline",
      mode: "lm",
      desc: "Connect Tokenization → Embeddings → Positional Info → Causal Decoder → Vocabulary Logits → Next-Token Distribution.",
      required: ["tokenization", "token_emb", "pos_enc", "causal_mask", "mha", "linear_proj", "next_token_dist"],
      starter: ["text_input", "tokenization", "token_emb", "pos_enc", "causal_mask", "mha", "residual", "layernorm", "ffn", "linear_proj", "vocab_logits", "next_token_dist"],
    },
  ];

  const bState = {
    complexity: "intermediate", // 'beginner' | 'intermediate' | 'advanced'
    targetArch: "attention", // 'attention' | 'encoder' | 'decoder' | 'lm'
    nodes: [], // [{ uid, compId, dimOut }]
    selectedUid: null,
    validation: null,
    execOutput: null,
  };

  function makeNode(compId) {
    const def = COMPONENTS.find((c) => c.id === compId);
    return {
      uid: "n-" + Date.now() + "-" + Math.floor(Math.random() * 10000),
      compId,
      dimOut: def?.dimOut ?? null,
    };
  }

  function loadTaskStarter(taskId) {
    const task = GUIDED_TASKS.find((t) => t.id === taskId);
    if (!task) return;
    bState.targetArch = task.mode;
    if (taskId === "task3" || taskId === "task4") bState.complexity = "advanced";
    bState.nodes = task.starter.map(makeNode);
    bState.selectedUid = bState.nodes[0]?.uid || null;
    bState.validation = null;
    bState.execOutput = null;
    renderBuilder();
  }

  function validateArchitecture() {
    const nodes = bState.nodes;
    const ids = nodes.map((n) => n.compId);
    const errors = [];
    const notes = [];

    if (nodes.length < 2) {
      errors.push("Add at least 2 connected blocks to form a valid computational pipeline.");
    }

    // 1. Check Q vs K dimension compatibility (Mandatory mathematical constraint)
    const qNode = nodes.find((n) => n.compId === "proj_q");
    const kNode = nodes.find((n) => n.compId === "proj_k");
    if (qNode && kNode && qNode.dimOut !== kNode.dimOut) {
      errors.push(
        `Mandatory Math Error: Query projection produces a 3 × ${qNode.dimOut} matrix, while Key projection produces a 3 × ${kNode.dimOut} matrix. They cannot be multiplied in QKᵀ because their vector dimensions (${qNode.dimOut} vs ${kNode.dimOut}) differ.`
      );
    }

    // 2. Softmax ordering vs Dot Product / Value Aggregation
    const idxDot = ids.indexOf("dot_product");
    const idxSoft = ids.indexOf("softmax");
    const idxValAgg = ids.indexOf("value_agg");
    if (idxDot !== -1 && idxSoft !== -1 && idxSoft < idxDot) {
      errors.push("Ordering Error: Softmax must appear AFTER Dot-Product scores are computed, not before.");
    }
    if (idxSoft !== -1 && idxValAgg !== -1 && idxValAgg < idxSoft) {
      errors.push("Ordering Error: Value Aggregation (AV) requires normalized weights from Softmax first.");
    }
    if (ids.includes("dot_product") && !ids.includes("scaled_attn")) {
      notes.push("Design Note: Standard scaled dot-product attention inserts Scaling (÷ √d_k) between Dot Product and Softmax to prevent gradient saturation.");
    }

    // 3. Causal mask check for decoder or LM
    const idxMask = ids.indexOf("causal_mask");
    if ((bState.targetArch === "decoder" || bState.targetArch === "lm") && idxMask === -1) {
      errors.push(
        "Decoder / LM Warning: Your decoder self-attention stage is missing Causal Masking, which could leak future-token information during autoregressive generation."
      );
    }
    if (idxMask !== -1 && idxSoft !== -1 && idxMask > idxSoft) {
      errors.push(
        "Invalid Causal Mask Placement: Causal Mask (+ M with −∞) MUST be applied BEFORE Softmax, never after."
      );
    }

    // 4. Residual & Normalization check for Encoder / Decoder blocks
    if (bState.targetArch === "encoder" || bState.targetArch === "decoder") {
      if (!ids.includes("residual")) {
        errors.push("Missing Residual Connection: Deep Transformer encoder/decoder blocks rely on residual pathways (x + SubLayer(x)).");
      }
      if (!ids.includes("layernorm")) {
        errors.push("Missing Layer Normalization: Encoder/decoder blocks require LayerNorm (Pre-Norm or Post-Norm; ordering is an architectural choice).");
      }
      if (!ids.includes("ffn")) {
        errors.push("Incomplete Block: Missing Feed-Forward Network (FFN).");
      }
    }

    if (bState.targetArch === "lm") {
      if (!ids.includes("linear_proj") && !ids.includes("vocab_logits")) {
        errors.push("Incomplete LM Pipeline: Missing Vocabulary Projection / Logits layer at the output.");
      }
      if (!ids.includes("pos_enc") && !ids.includes("pos_emb")) {
        notes.push("Architectural Note: Without Positional Encoding/Embedding (or RoPE), token order is not represented.");
      }
    }

    bState.validation = {
      ok: errors.length === 0,
      errors,
      notes,
    };
    renderBuilder();
  }

  function executeConnectedGraph() {
    if (!A()) return;
    validateArchitecture();
    if (!bState.validation.ok) return;

    const ids = bState.nodes.map((n) => n.compId);
    const hasAttentionMath =
      (ids.includes("proj_q") && ids.includes("proj_k") && ids.includes("proj_v")) ||
      ids.includes("mha");

    if (!hasAttentionMath) {
      bState.execOutput = {
        executable: false,
        msg: "Structural validation passed, though this graph contains no Q/K/V or Multi-Head Attention block to execute numerically.",
      };
      renderBuilder();
      return;
    }

    const qNode = bState.nodes.find((n) => n.compId === "proj_q");
    const dk = qNode?.dimOut || 3;
    const causal = ids.includes("causal_mask");
    const { X, W_Q, W_K, W_V, tokens } = A().state.e2e;
    const res = A().math.calculateFullSelfAttention(X, W_Q, W_K, W_V, { dk: W_K[0].length, causalMask: causal });

    bState.execOutput = {
      executable: true,
      tokens,
      causal,
      weights: res.weights,
      output: res.output,
      note: "Executed live scaled dot-product attention via Attentio's JS engine (this validates and executes the attention block; it does not train a full language model).",
    };
    renderBuilder();
  }

  function renderBuilder() {
    const root = document.getElementById("transformer-builder-root");
    if (!root || !A()) return;
    const { fmt, renderMatrix, renderHeatmap } = A().helpers;

    const levelRank = { beginner: 1, intermediate: 2, advanced: 3 };
    const curRank = levelRank[bState.complexity];
    const visibleComps = COMPONENTS.filter((c) => levelRank[c.level] <= curRank);
    const categories = [
      ["input", "Input Components"],
      ["attention", "Attention Components"],
      ["transformer", "Transformer Components"],
      ["output", "Output Components"],
    ];

    const selectedNode = bState.nodes.find((n) => n.uid === bState.selectedUid);
    const selectedDef = selectedNode ? COMPONENTS.find((c) => c.id === selectedNode.compId) : null;

    root.innerHTML = `
      <div class="interactive-panel">
        <div class="panel-toolbar">
          <span class="toolbar-title"><i data-lucide="blocks" aria-hidden="true"></i> Interactive Architecture Workspace</span>
          <div class="toolbar-actions">
            <div class="segmented" role="group" aria-label="Builder complexity mode">
              ${["beginner", "intermediate", "advanced"]
                .map(
                  (lvl) =>
                    `<button type="button" class="seg-btn ${bState.complexity === lvl ? "active" : ""}" data-tb-level="${lvl}">${lvl[0].toUpperCase() + lvl.slice(1)}</button>`
                )
                .join("")}
            </div>
            <label class="field-label-inline">Target:
              <select id="tb-target-arch" class="select-input select-sm">
                <option value="attention" ${bState.targetArch === "attention" ? "selected" : ""}>Scaled Attention</option>
                <option value="encoder" ${bState.targetArch === "encoder" ? "selected" : ""}>Encoder Block</option>
                <option value="decoder" ${bState.targetArch === "decoder" ? "selected" : ""}>Decoder Block</option>
                <option value="lm" ${bState.targetArch === "lm" ? "selected" : ""}>Autoregressive LM</option>
              </select>
            </label>
          </div>
        </div>

        <!-- Guided Architecture Tasks -->
        <div class="toolbar-actions" style="margin-bottom:12px;">
          <strong style="font-size:0.84rem;">Guided Tasks:</strong>
          ${GUIDED_TASKS.map(
            (t) =>
              `<button type="button" class="btn btn-ghost btn-sm" data-tb-task="${t.id}" title="${t.desc}">${t.title}</button>`
          ).join("")}
        </div>

        <div class="builder-layout">
          <aside class="builder-palette" aria-label="Component library">
            <strong style="font-size:0.86rem;">Component Library (Drag or Click +)</strong>
            ${categories
              .map(([catId, catLabel]) => {
                const items = visibleComps.filter((c) => c.cat === catId);
                if (items.length === 0) return "";
                return `
                  <div class="palette-group-title">${catLabel}</div>
                  <div class="palette-items">
                    ${items
                      .map(
                        (c) => `
                      <button type="button" class="palette-chip" draggable="true" data-tb-add="${c.id}" data-cat="${c.cat}" title="Drag onto canvas or click to append">
                        <span>${c.name}</span>
                        <span>+</span>
                      </button>`
                      )
                      .join("")}
                  </div>`;
              })
              .join("")}
          </aside>

          <div>
            <div class="toolbar-actions" style="margin-bottom:10px;">
              <button type="button" id="tb-validate-btn" class="btn btn-primary btn-sm">Validate My Architecture</button>
              <button type="button" id="tb-execute-btn" class="btn btn-secondary btn-sm">Execute Connected Graph</button>
              <button type="button" id="tb-save-btn" class="btn btn-ghost btn-sm">Save Architecture</button>
              <button type="button" id="tb-reset-btn" class="btn btn-outline btn-sm">Reset Canvas</button>
            </div>

            <div class="builder-canvas-wrap" id="tb-canvas">
              ${
                bState.nodes.length === 0
                  ? `<p style="color:var(--text-muted);text-align:center;margin-top:90px;">Drag components here or click any block in the library (or choose a Guided Task above) to build your Transformer pipeline.</p>`
                  : `<div class="builder-nodes-list">
                      ${bState.nodes
                        .map((node, i) => {
                          const def = COMPONENTS.find((c) => c.id === node.compId);
                          const shapeTxt = def.editableDim ? `(3 × ${node.dimOut})` : def.outShape;
                          const wire =
                            i < bState.nodes.length - 1
                              ? `<svg class="node-wire-svg" viewBox="0 0 60 22" aria-hidden="true"><line x1="30" y1="0" x2="30" y2="16" stroke="#22D3EE" stroke-width="2.5"/><polygon points="24,14 36,14 30,22" fill="#22D3EE"/></svg>`
                              : "";
                          return `
                            <div class="canvas-node-card ${node.uid === bState.selectedUid ? "is-selected" : ""}" data-tb-select="${node.uid}">
                              <div>
                                <strong>${i + 1}. ${def.name}</strong>
                                <div style="font-size:0.76rem;color:var(--text-muted);font-family:var(--font-mono);">${def.inShape} → ${shapeTxt}</div>
                              </div>
                              <div class="toolbar-actions">
                                <button type="button" class="btn btn-ghost btn-sm" data-tb-move="up" data-uid="${node.uid}" ${i === 0 ? "disabled" : ""} aria-label="Move up">↑</button>
                                <button type="button" class="btn btn-ghost btn-sm" data-tb-move="down" data-uid="${node.uid}" ${i === bState.nodes.length - 1 ? "disabled" : ""} aria-label="Move down">↓</button>
                                <button type="button" class="btn btn-outline btn-sm" data-tb-del="${node.uid}" aria-label="Remove block">✕</button>
                              </div>
                            </div>${wire}`;
                        })
                        .join("")}
                    </div>`
              }
            </div>

            ${
              selectedNode && selectedDef
                ? `<div class="cell-math-breakdown" style="margin-top:12px;">
                    <strong>Block Inspector: ${selectedDef.name}</strong> (${selectedDef.cat}) — Input: <code>${selectedDef.inShape}</code> | Output: <code>${selectedDef.editableDim ? `(3 × ${selectedNode.dimOut})` : selectedDef.outShape}</code>
                    ${
                      selectedDef.editableDim
                        ? `<div style="margin-top:6px;">
                            <label class="field-label-inline">Test Vector Dimension (d):
                              <input type="number" min="2" max="8" value="${selectedNode.dimOut}" id="tb-node-dim" style="width:64px;">
                            </label>
                            <small style="color:var(--text-muted);"> (Tip: Change Q to 4 and K to 5, then click Validate My Architecture!)</small>
                           </div>`
                        : ""
                    }
                   </div>`
                : ""
            }

            ${
              bState.validation
                ? `<div class="validation-panel ${bState.validation.ok ? "valid" : "invalid"}">
                    ${
                      bState.validation.ok
                        ? `<strong>✓ Architecture Valid!</strong> All mandatory shape and ordering checks passed for target mode <code>${bState.targetArch}</code>.`
                        : `<strong>✗ Validation Issues Found:</strong><ul class="takeaways-list" style="margin-top:4px;">${bState.validation.errors.map((err) => `<li>${err}</li>`).join("")}</ul>`
                    }
                    ${
                      bState.validation.notes.length
                        ? `<ul class="takeaways-list" style="margin-top:6px;color:var(--text-secondary);">${bState.validation.notes.map((n) => `<li>${n}</li>`).join("")}</ul>`
                        : ""
                    }
                   </div>`
                : ""
            }

            ${
              bState.execOutput
                ? `<div class="interactive-panel" style="margin-top:12px;">
                    ${
                      bState.execOutput.executable
                        ? `<strong>Live Graph Execution (${bState.execOutput.causal ? "Causal Masked" : "Unmasked"})</strong>
                           <p class="field-hint">${bState.execOutput.note}</p>
                           <div class="stage-matrices-flex">
                             ${renderHeatmap(bState.execOutput.weights, bState.execOutput.tokens, { interactive: false })}
                             ${renderMatrix(bState.execOutput.output, { label: "Output (3×3)", decimals: 3, rowLabels: bState.execOutput.tokens })}
                           </div>
                           <div class="toolbar-actions" style="margin-top:8px;">
                             <a href="#attention-xray" class="btn btn-ghost btn-sm">Inspect in Attention X-Ray →</a>
                             <a href="#follow-a-token" class="btn btn-ghost btn-sm">Trace in Follow a Token →</a>
                           </div>`
                        : `<p style="margin:0;">${bState.execOutput.msg}</p>`
                    }
                   </div>`
                : ""
            }
          </div>
        </div>
      </div>`;
    if (window.lucide) window.lucide.createIcons();
  }

  function restoreBuilderArchitecture(nodes) {
    bState.nodes = JSON.parse(JSON.stringify(nodes));
    bState.selectedUid = bState.nodes[0]?.uid || null;
    bState.validation = null;
    renderBuilder();
  }

  document.addEventListener("click", (e) => {
    const t = e.target;
    const lvl = t.closest("[data-tb-level]");
    if (lvl) { bState.complexity = lvl.dataset.tbLevel; renderBuilder(); return; }

    const task = t.closest("[data-tb-task]");
    if (task) { loadTaskStarter(task.dataset.tbTask); return; }

    const add = t.closest("[data-tb-add]");
    if (add) {
      const node = makeNode(add.dataset.tbAdd);
      bState.nodes.push(node);
      bState.selectedUid = node.uid;
      bState.validation = null;
      renderBuilder();
      return;
    }

    const del = t.closest("[data-tb-del]");
    if (del) {
      bState.nodes = bState.nodes.filter((n) => n.uid !== del.dataset.tbDel);
      if (bState.selectedUid === del.dataset.tbDel) bState.selectedUid = bState.nodes[0]?.uid || null;
      bState.validation = null;
      renderBuilder();
      return;
    }

    const move = t.closest("[data-tb-move]");
    if (move) {
      const idx = bState.nodes.findIndex((n) => n.uid === move.dataset.uid);
      const swapIdx = move.dataset.tbMove === "up" ? idx - 1 : idx + 1;
      if (idx >= 0 && swapIdx >= 0 && swapIdx < bState.nodes.length) {
        const tmp = bState.nodes[idx];
        bState.nodes[idx] = bState.nodes[swapIdx];
        bState.nodes[swapIdx] = tmp;
        bState.validation = null;
        renderBuilder();
      }
      return;
    }

    const sel = t.closest("[data-tb-select]");
    if (sel && !t.closest("button")) {
      bState.selectedUid = sel.dataset.tbSelect;
      renderBuilder();
      return;
    }

    if (t.closest("#tb-validate-btn")) { validateArchitecture(); return; }
    if (t.closest("#tb-execute-btn")) { executeConnectedGraph(); return; }
    if (t.closest("#tb-reset-btn")) {
      bState.nodes = [];
      bState.selectedUid = null;
      bState.validation = null;
      bState.execOutput = null;
      renderBuilder();
      return;
    }
    if (t.closest("#tb-save-btn") && window.AttentioStorage) {
      window.AttentioStorage.saveExperimentRecord({
        name: `Architecture (${bState.targetArch}, ${bState.nodes.length} blocks)`,
        type: "transformer-builder",
        sentence: "Architecture Blueprint",
        builderNodes: bState.nodes,
        description: bState.nodes.map((n) => COMPONENTS.find((c) => c.id === n.compId)?.name).join(" → "),
        outcome: bState.validation?.ok ? "Validated OK" : "Saved custom draft",
      });
      document.getElementById("my-experiments")?.scrollIntoView({ behavior: "smooth" });
    }
  });

  document.addEventListener("change", (e) => {
    if (e.target.id === "tb-target-arch") {
      bState.targetArch = e.target.value;
      bState.validation = null;
      renderBuilder();
    } else if (e.target.id === "tb-node-dim") {
      const node = bState.nodes.find((n) => n.uid === bState.selectedUid);
      if (node) {
        node.dimOut = Math.max(2, Math.min(8, Number(e.target.value) || 3));
        bState.validation = null;
        renderBuilder();
      }
    }
  });

  // HTML5 Drag & Drop on Canvas
  document.addEventListener("dragstart", (e) => {
    const chip = e.target.closest("[data-tb-add]");
    if (chip && e.dataTransfer) {
      e.dataTransfer.setData("text/plain", chip.dataset.tbAdd);
    }
  });
  document.addEventListener("dragover", (e) => {
    const canvas = e.target.closest("#tb-canvas");
    if (canvas) {
      e.preventDefault();
      canvas.classList.add("drag-over");
    }
  });
  document.addEventListener("dragleave", (e) => {
    const canvas = e.target.closest("#tb-canvas");
    if (canvas) canvas.classList.remove("drag-over");
  });
  document.addEventListener("drop", (e) => {
    const canvas = e.target.closest("#tb-canvas");
    if (canvas) {
      e.preventDefault();
      canvas.classList.remove("drag-over");
      const compId = e.dataTransfer?.getData("text/plain");
      if (compId && COMPONENTS.some((c) => c.id === compId)) {
        const node = makeNode(compId);
        bState.nodes.push(node);
        bState.selectedUid = node.uid;
        renderBuilder();
      }
    }
  });

  window.restoreBuilderArchitecture = restoreBuilderArchitecture;
  document.addEventListener("DOMContentLoaded", () => {
    loadTaskStarter("task1");
  });
})();
