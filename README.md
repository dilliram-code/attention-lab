# Attentio

> **Understand Attention. Explore Transformers. Learn by Experimenting.**

Attentio is an interactive learning environment for understanding Transformer attention mechanisms—from the first idea of a token looking at other tokens to the mathematics and architecture behind modern Transformer models.

The project combines a beginner-friendly learning guide with a hands-on mathematical playground. Learners can study explanations, inspect vectors and matrices, change inputs, calculate attention step by step, and explore how attention fits into a complete Transformer.

Attentio is designed to grow from a focused **self-attention explainer** into a broader **Transformer learning and experimentation laboratory**.

---

## Contents

- [Why Attentio?](#why-attentio)
- [Project status](#project-status)
- [Learning experience](#learning-experience)
- [Core attention concepts](#core-attention-concepts)
- [Learning chapters](#learning-chapters)
- [Interactive laboratories](#interactive-laboratories)
- [Advanced Transformer topics](#advanced-transformer-topics)
- [Technology](#technology)
- [Getting started](#getting-started)
- [Suggested project structure](#suggested-project-structure)
- [Attention mathematics](#attention-mathematics)
- [JavaScript calculation reference](#javascript-calculation-reference)
- [Design and learning principles](#design-and-learning-principles)
- [Accuracy and interpretation](#accuracy-and-interpretation)
- [Testing checklist](#testing-checklist)
- [Roadmap](#roadmap)
- [Contributing](#contributing)
- [License](#license)

---

## Why Attentio?

Transformer attention is often introduced with a compact equation:

\[
\operatorname{Attention}(Q,K,V)=
\operatorname{softmax}\left(\frac{QK^T}{\sqrt{d_k}}\right)V
\]

The equation is short, but understanding it requires several ideas: tokens, embeddings, vectors, matrices, dot products, scaling, softmax, and weighted sums.

Attentio aims to make those ideas easier to understand by connecting three learning activities:

1. **Understand** — read clear explanations, definitions, worked examples, and mathematical derivations.
2. **Visualize** — inspect token relationships, attention matrices, vector operations, and Transformer components.
3. **Experiment** — modify inputs and parameters, run calculations, and observe how the results change.

The goal is not to make learners memorize an equation. The goal is to help them explain the process, reproduce the calculations, recognize the limitations, and connect the mechanism to real Transformer architectures.

## Project status

Attentio is being developed incrementally. The current project foundation, as described by the project owner, includes an initial user interface and an implemented mathematical attention workflow. The broader learning platform described in this README is the target direction; not every feature listed below should be assumed to exist in the current codebase.

| Area | Status described in the project discussion |
|---|---|
| Initial educational UI | Existing foundation |
| Core attention mathematics | Implemented foundation |
| Q, K, and V learning material | Initial learning content planned/started |
| Full textbook-style chapters | Planned expansion |
| Learn Mode and Playground Mode integration | Planned |
| Break the Transformer laboratory | Planned |
| Token Journey simulator | Planned |
| Tensor Inspector | Planned |
| Attention X-Ray | Planned |
| Transformer Builder Studio | Planned |
| Performance Laboratory | Planned |
| Experiment history and export | Planned |
| Research Corner | Planned |
| Real pretrained-model integration | Optional future capability; model and tensor support must be verified |
| Ask Attentio tutor | Optional future capability |

Keep this table up to date as features are implemented. Mark a feature as complete only when it works, has been tested, and is documented.

---

## Learning experience

Attentio is organized around two connected modes.

### Learn Mode

Learn Mode is the reading and study environment. Each chapter should act like a concise but substantial textbook chapter rather than a collection of short tooltips.

A typical chapter should contain:

- A plain-language introduction.
- The problem or motivation behind the concept.
- An intuitive explanation and analogy.
- A technical explanation.
- Mathematical notation with every symbol explained.
- A worked numerical example.
- A connected interactive demonstration.
- Practical applications.
- Common misconceptions and limitations.
- Key takeaways and a knowledge check.

### Playground Mode

Playground Mode is the hands-on environment. Learners should be able to change vectors, matrices, scores, masks, dimensions, and other supported parameters, then inspect the recalculated results.

### Connected learning

The two modes should not feel like separate products. A reading section should link to the relevant experiment, and an experiment should link back to the explanation that teaches the concept.

For example, the Softmax chapter should open the Softmax Laboratory with a meaningful starting example. The laboratory should offer a link back to the explanation of exponentials, normalization, and numerical stability.

---

## Core attention concepts

The central learning path introduces the following ideas in sequence:

1. **Tokens** — how text is divided into units that a model can process.
2. **Token IDs** — how tokens are represented by vocabulary indices.
3. **Embeddings** — how token IDs are mapped to numerical vectors.
4. **Positional information** — how information about sequence position is incorporated.
5. **Query (Q)** — the representation used to seek relevant information.
6. **Key (K)** — the representation compared with a Query to calculate compatibility scores.
7. **Value (V)** — the information combined using the attention weights.
8. **Dot-product scores** — pairwise Query–Key comparisons.
9. **Scaling** — division by the square root of the Key dimension.
10. **Softmax** — conversion of each Query row's scores into normalized weights over the allowed Key positions.
11. **Weighted aggregation** — combining Value vectors using those weights.
12. **Contextual output** — the resulting representation for each Query position.

An important distinction runs throughout the application: **attention scores, attention weights, Value contributions, and model predictions are different things**. They should not be presented as interchangeable concepts.

---

## Learning chapters

The intended learning library progresses from introductory ideas to advanced architecture and efficiency topics.

### Foundations

| Chapter | Topics |
|---|---|
| 1. Foundations of Attention | Sequences, tokens, context, contextual dependencies, attention, and self-attention |
| 2. From Words to Embeddings | Tokenization, token IDs, embedding lookup, dimensions, and positional information |
| 3. Query, Key, and Value | Learned projections, Q/K/V roles, matrix shapes, and projection weights |

### Mathematical attention

| Chapter | Topics |
|---|---|
| 4. Dot-Product Attention | Dot products, vector alignment, transpose, score matrices, and scaling |
| 5. Softmax | Exponentials, normalization, numerical stability, temperature, and distributions |
| 6. Weighted Value Aggregation | Weighted sums, contextual outputs, and output dimensions |
| 7. Complete Self-Attention | The full scaled dot-product attention pipeline and a reproducible numerical walkthrough |

### Beyond basic attention

| Chapter | Topics |
|---|---|
| 8. Self-Attention and Cross-Attention | Encoder–decoder information exchange and sequence-to-sequence use cases |
| 9. Causal Attention and Masking | Autoregressive generation, causal masks, padding masks, and permitted positions |
| 10. Multi-Head Attention | Parallel heads, head dimensions, concatenation, and output projection |
| 11. Positional Information | Sinusoidal encodings, learned position embeddings, relative position methods, and RoPE |
| 12. Transformer Blocks | Residual connections, layer normalization, feed-forward networks, and encoder/decoder blocks |
| 13. Attention Complexity | Sequence-length scaling, score matrix size, computation, and memory considerations |
| 14. KV Cache | Incremental generation, cached Keys and Values, and memory/computation trade-offs |
| 15. MQA and GQA | Multi-Query Attention, Grouped-Query Attention, and shared Key/Value heads |
| 16. FlashAttention | Tiling, online softmax, memory traffic, and IO-aware exact attention |
| 17. Limitations of Attention | Interpretability, quadratic scaling, context constraints, and other trade-offs |
| 18. Applications | Language, vision, speech, multimodal systems, and scientific machine learning |

Advanced topics should be clearly marked so that new learners can follow the foundational path without being overwhelmed.

---

## Interactive laboratories

The following laboratories extend the core calculator into a practical learning environment.

### 1. Attention Calculator

The central calculator demonstrates the complete scaled dot-product attention pipeline:

```text
Input representations
        │
        ▼
   Q, K, V projections
        │
        ▼
   Query-Key scores
        │
        ▼
       Scaling
        │
        ▼
      Softmax
        │
        ▼
 Weighted Value aggregation
        │
        ▼
 Contextual output
```

Learners should be able to step through the pipeline, inspect every intermediate matrix, view its dimensions, calculate the next operation, run all steps, and reset the example.

### 2. Softmax Laboratory

Explore how raw scores become normalized attention weights.

Suggested controls and displays:

- Editable score values.
- A temperature control for a separate softmax experiment.
- Exponential values and their sum.
- Normalized probabilities.
- Probability bars and distribution comparisons.
- Optional entropy display.
- A numerically stable softmax explanation.

The displayed weights should be calculated from the current values—not copied from a prewritten example.

### 3. Break the Transformer

This laboratory encourages experimental reasoning by letting learners deliberately change or remove parts of an attention calculation.

Suggested experiments:

- Change a Query vector.
- Change a Key vector.
- Change a Value vector.
- Set all scores to the same value and inspect uniform attention.
- Make one score much larger than the others.
- Set one Value vector to zero.
- Enable or disable causal masking.
- Remove a head from a multi-head demonstration.
- Remove positional information from a controlled toy example.
- Increase or decrease sequence length.

Each experiment should include an initial condition, a prediction question, a modification, a live result, a before-and-after comparison, and an explanation. Label results as toy calculations unless they genuinely come from a trained model.

### 4. Follow a Token — Token Journey Simulator

Allow a learner to enter a sentence, select a token, and follow that token through the stages of a Transformer demonstration:

1. Text input.
2. Tokenization.
3. Embedding lookup.
4. Positional information.
5. Q/K/V projection.
6. Attention score calculation.
7. Softmax weighting.
8. Value aggregation.
9. Residual and feed-forward processing, when implemented by the selected model.
10. Final representation available from the demonstration.

Provide play, pause, next stage, previous stage, replay, reset, and animation-speed controls.

### 5. Attention X-Ray

Inspect attention matrices and compare patterns across query positions, heads, and layers when the data is available.

Visualization options may include:

- Attention heatmaps.
- Token-to-token connection diagrams.
- A selected Query token's attention distribution.
- Side-by-side head comparisons.
- Layer comparisons.
- Numerical matrix inspection.

A Toy Transformer may generate configurable educational patterns. A Real Transformer view must use tensors actually returned by the selected model. Do not invent model attention values.

### 6. Tensor Inspector

Provide a developer-style inspection panel for values such as `X`, `W_Q`, `Q`, `K`, `V`, `Kᵀ`, `S`, `A`, and `O`.

For each tensor or matrix, show:

- Variable name.
- Shape.
- Data type or numerical representation.
- Source inputs.
- Operation that produced it.
- Current values.
- Plain-language description.

Include a matrix-dimension debugger that explains why a multiplication is valid or invalid.

### 7. Transformer Builder Studio

Provide a visual canvas where learners can assemble a simplified Transformer using blocks such as:

- Token embedding.
- Positional information.
- Query, Key, and Value projections.
- Scaled dot-product attention.
- Causal mask.
- Multi-head attention.
- Cross-attention.
- Concatenation and output projection.
- Residual connection.
- Layer normalization.
- Feed-forward network.
- Vocabulary projection.

The builder should support connecting compatible inputs and outputs, inspecting dimensions, validating connections, saving an architecture, and completing guided construction tasks.

Validation should distinguish mathematical incompatibilities from architectural choices. A visual architecture graph should not be described as an executable Transformer unless the relevant operations are actually implemented and connected to an execution engine.

### 8. Attention Performance Laboratory

Explore the cost of attention as sequence length and model configuration change.

Potential comparisons:

- Standard dense attention.
- Causal dense attention.
- Sliding-window attention.
- Block-sparse attention.
- FlashAttention-style tiled computation.

Show the assumptions used for estimates, including batch size, head count, head dimension, and bytes per element. Distinguish theoretical tensor size and operation estimates from actual hardware benchmarks.

### 9. My Experiments

Allow learners to save and replay experiment configurations locally.

A saved experiment may contain:

- Name and description.
- Experiment type.
- Input text.
- Matrices and vectors.
- Attention parameters.
- Mask configuration.
- Prediction and observed result.
- Timestamp.

Support rename, duplicate, delete, replay, JSON export, and validated JSON import. Imported configuration files must be treated as data; do not execute arbitrary code from them.

---

## Advanced Transformer topics

Attentio aims to connect the attention formula to the wider Transformer architecture.

### Self-attention and cross-attention

In self-attention, Query, Key, and Value representations are derived from the same sequence. In cross-attention, Queries come from one sequence while Keys and Values come from another sequence.

### Causal masking

Causal masking prevents a position in an autoregressive decoder from using information from future positions. The mask is applied to scores before softmax. Disallowed positions are commonly represented by negative infinity conceptually, so their softmax weight becomes zero.

### Multi-head attention

Multiple attention heads use separate learned projections. Their outputs are concatenated and passed through an output projection. The platform should explain head count, head dimension, tensor shapes, and the role of the output projection.

### Positional information and RoPE

Self-attention without positional information does not independently encode absolute token order. Attentio should explain additive positional embeddings, sinusoidal positional encoding, relative position methods, and rotary positional embeddings (RoPE), while distinguishing these approaches.

### Transformer blocks

Attention is one component of a Transformer block. The learning material should also cover residual connections, layer normalization, feed-forward networks, and variations such as pre-normalization and post-normalization.

### Complexity and efficient attention

For dense attention, the Query–Key score computation has approximately \(O(n^2 d_k)\) arithmetic complexity, and the Value aggregation has approximately \(O(n^2 d_v)\) complexity, where \(n\) is sequence length. Attentio should explain why the pairwise attention matrix contains \(n^2\) entries.

FlashAttention should be presented as an IO-aware approach to exact dense attention that reduces memory traffic through tiled computation and online softmax. A browser animation is a conceptual explanation, not a GPU benchmark.

### KV cache, MQA, and GQA

Explain how cached Keys and Values can be reused during autoregressive generation, why cache size grows with sequence length, and how Multi-Query Attention and Grouped-Query Attention reduce the number of Key/Value heads relative to Query heads.

### Limitations and interpretation

Attention weights describe how values are weighted in a computation. They are not, by themselves, complete causal explanations of a model's predictions. Attentio should distinguish attention visualization, output sensitivity, ablation experiments, and causal claims.

---

## Technology

The core educational application is intended to use:

- **HTML5** for semantic page structure.
- **CSS3** for layout, styling, responsive design, and transitions.
- **Vanilla JavaScript (ES6+)** for interactions, state, and numerical calculations.
- **SVG and/or Canvas** for diagrams, token connections, and plots.
- **localStorage** for local progress, bookmarks, notes, and experiment configurations.

Optional capabilities may use additional libraries where they provide a clear benefit:

- MathJax or KaTeX for mathematical typesetting.
- Lucide icons for interface icons.
- Transformers.js or ONNX Runtime Web for compatible browser-based model inference.

Optional libraries must not become a dependency of the core Toy Transformer calculator. The application should continue to teach and calculate attention when no pretrained model is downloaded.

The project should remain framework-free unless the project owner explicitly changes that constraint.

---

## Getting started

### Requirements

For the core application, you need:

- A modern web browser.
- A local web server for reliable loading of JavaScript modules and local assets.
- A code editor such as Visual Studio Code (optional).

A package manager is not required unless the project later adds tooling or dependencies that need one.

### 1. Clone the repository

Replace the placeholder below with the actual repository URL after the project is published:

```bash
git clone <YOUR_REPOSITORY_URL>
cd attentio
```

### 2. Start a local server

For a simple static project, Python can serve the project directory:

```bash
python3 -m http.server 8000
```

Open the application at:

```text
http://localhost:8000
```

If the main HTML file is inside a subdirectory, open the corresponding path.

Using a local server is recommended, especially when the project uses ES modules or fetches local assets. Opening `index.html` directly with a `file://` URL may be restricted by browser security rules.

### 3. Optional real-model mode

Real-model mode may require an internet connection to retrieve model assets, sufficient browser memory, and a supported runtime. Follow the model-specific setup documented in the application. The Toy Transformer and core mathematical lessons should remain usable without this mode.

---

## Suggested project structure

Adapt this structure to the actual repository. It is a maintainable target organization, not a claim that every file already exists.

```text
attentio/
│
├── index.html
│
├── css/
│   ├── style.css
│   ├── learning.css
│   ├── playground.css
│   ├── laboratory.css
│   ├── visualizations.css
│   └── responsive.css
│
├── js/
│   ├── app.js
│   ├── navigation.js
│   ├── attention-engine.js
│   ├── learning-content.js
│   ├── visualizations.js
│   ├── break-transformer.js
│   ├── token-journey.js
│   ├── attention-xray.js
│   ├── tensor-inspector.js
│   ├── transformer-builder.js
│   ├── performance-lab.js
│   ├── experiment-storage.js
│   ├── progress.js
│   └── model-inference.js       # optional
│
├── assets/
│   ├── icons/
│   └── images/
│
├── tests/                       # recommended
│   └── attention-engine.test.js
│
└── README.md
```

### Code organization principles

- Keep mathematical functions independent of DOM rendering.
- Reuse the existing attention engine; avoid duplicate matrix and softmax implementations.
- Keep model inference optional and separate from toy calculations.
- Keep educational content separate from interaction logic where practical.
- Validate dimensions and user input before calculations.
- Keep persistence code separate from UI rendering.
- Use clear names and comments for educational calculations.

---

## Attention mathematics

This section summarizes the main mathematical pipeline used throughout Attentio.

### 1. Input representations

For a sequence of \(n\) tokens and model dimension \(d_{model}\):

\[
X \in \mathbb{R}^{n \times d_{model}}
\]

Each row represents one token's input representation.

### 2. Query, Key, and Value projections

\[
Q = XW_Q, \qquad K = XW_K, \qquad V = XW_V
\]

A common shape arrangement is:

\[
X \in \mathbb{R}^{n \times d_{model}}
\]

\[
W_Q \in \mathbb{R}^{d_{model} \times d_k},\quad
W_K \in \mathbb{R}^{d_{model} \times d_k},\quad
W_V \in \mathbb{R}^{d_{model} \times d_v}
\]

Therefore:

\[
Q,K \in \mathbb{R}^{n \times d_k},\qquad
V \in \mathbb{R}^{n \times d_v}
\]

The Key dimension \(d_k\) and Value dimension \(d_v\) serve different roles and do not have to be identical.

### 3. Query–Key score matrix

\[
S = QK^T
\]

The result has shape \(n \times n\), because it compares each Query position with each Key position.

### 4. Scaling

\[
S_{scaled} = \frac{QK^T}{\sqrt{d_k}}
\]

Scaling helps control the magnitude of dot-product scores as the Key dimension changes. Under common assumptions about the components of Query and Key vectors, the variance of their dot product grows with the dimension.

### 5. Softmax

For each Query row, softmax is applied across the allowed Key positions:

\[
A_{ij} = \frac{\exp(S_{scaled,ij})}
{\sum_{r \in allowed(i)} \exp(S_{scaled,ir})}
\]

A numerically stable implementation subtracts the row maximum before exponentiation. This gives the same mathematical distribution while reducing the risk of exponential overflow.

### 6. Weighted Value aggregation

\[
O = AV
\]

The attention matrix has shape \(n \times n\), and the Value matrix has shape \(n \times d_v\). Therefore:

\[
O \in \mathbb{R}^{n \times d_v}
\]

Each output row is a weighted combination of Value vectors for the corresponding Query position.

### 7. Complete scaled dot-product attention

\[
\boxed{
\operatorname{Attention}(Q,K,V)=
\operatorname{softmax}\left(\frac{QK^T}{\sqrt{d_k}}\right)V
}
\]

With an additive mask \(M\), the masked form is commonly written:

\[
\operatorname{Attention}(Q,K,V)=
\operatorname{softmax}\left(\frac{QK^T+M}{\sqrt{d_k}}\right)V
\]

Here, allowed positions receive no score change, while disallowed positions are assigned a value equivalent to negative infinity before softmax. In practical code, a numerically safe masking strategy should be used.

---

## JavaScript calculation reference

The following small reference implementation illustrates the kind of reusable functions used by the Toy Transformer. Integrate it with the existing code rather than creating duplicate functions if equivalent functions already exist.

```javascript
function validateMatrix(matrix, name = "matrix") {
  if (!Array.isArray(matrix) || matrix.length === 0) {
    throw new TypeError(`${name} must be a non-empty 2D array.`);
  }

  if (!matrix.every(row => Array.isArray(row))) {
    throw new TypeError(`${name} must contain rows.`);
  }

  const columnCount = matrix[0].length;

  if (columnCount === 0 || !matrix.every(row => row.length === columnCount)) {
    throw new Error(`${name} must be rectangular and have at least one column.`);
  }

  if (!matrix.flat().every(Number.isFinite)) {
    throw new TypeError(`${name} must contain only finite numbers.`);
  }

  return { rows: matrix.length, columns: columnCount };
}

function transposeMatrix(matrix) {
  const { rows, columns } = validateMatrix(matrix);

  return Array.from({ length: columns }, (_, column) =>
    Array.from({ length: rows }, (_, row) => matrix[row][column])
  );
}

function matrixMultiply(A, B) {
  const shapeA = validateMatrix(A, "A");
  const shapeB = validateMatrix(B, "B");

  if (shapeA.columns !== shapeB.rows) {
    throw new Error(
      `Incompatible dimensions: ${shapeA.rows}x${shapeA.columns} cannot be multiplied by ` +
      `${shapeB.rows}x${shapeB.columns}.`
    );
  }

  return A.map(row =>
    Array.from({ length: shapeB.columns }, (_, column) =>
      row.reduce((sum, value, index) => sum + value * B[index][column], 0)
    )
  );
}

function softmax(scores) {
  if (!Array.isArray(scores) || scores.length === 0) {
    throw new TypeError("scores must be a non-empty array.");
  }

  if (!scores.every(Number.isFinite)) {
    throw new TypeError("scores must contain finite numbers.");
  }

  const maxScore = Math.max(...scores);
  const exponentials = scores.map(score => Math.exp(score - maxScore));
  const denominator = exponentials.reduce((sum, value) => sum + value, 0);

  return exponentials.map(value => value / denominator);
}

function rowWiseSoftmax(matrix) {
  validateMatrix(matrix, "score matrix");
  return matrix.map(row => softmax(row));
}

function scaledDotProductAttention(Q, K, V) {
  const qShape = validateMatrix(Q, "Q");
  const kShape = validateMatrix(K, "K");
  const vShape = validateMatrix(V, "V");

  if (qShape.columns !== kShape.columns) {
    throw new Error("Q and K must have the same feature dimension.");
  }

  if (kShape.rows !== vShape.rows) {
    throw new Error("K and V must contain the same number of token positions.");
  }

  const scores = matrixMultiply(Q, transposeMatrix(K));
  const scale = Math.sqrt(kShape.columns);
  const scaledScores = scores.map(row => row.map(value => value / scale));
  const attentionWeights = rowWiseSoftmax(scaledScores);
  const output = matrixMultiply(attentionWeights, V);

  return {
    scores,
    scaledScores,
    attentionWeights,
    output
  };
}
```

This reference function demonstrates unmasked attention. A causal or padding mask must be incorporated into the scores before row-wise softmax. The implementation should also handle rows with no allowed positions safely rather than allowing an invalid softmax result.

### Example usage

```javascript
const Q = [
  [1, 0, 2],
  [0, 1, 1],
  [1, 1, 0]
];

const K = [
  [1, 0, 2],
  [0, 1, 1],
  [1, 1, 0]
];

const V = [
  [1, 2],
  [3, 1],
  [2, 4]
];

const result = scaledDotProductAttention(Q, K, V);

console.log("Raw scores:", result.scores);
console.log("Scaled scores:", result.scaledScores);
console.log("Attention weights:", result.attentionWeights);
console.log("Output:", result.output);
```

All values produced by the calculator should be generated by the calculation engine. Numerical examples in educational text should be labelled as illustrative unless they are computed from the displayed inputs.

---

## Design and learning principles

Attentio should be visually engaging without sacrificing clarity.

### Visual language

The existing project uses distinct identities for the attention components. Preserve them consistently:

- **Query (Q):** blue.
- **Key (K):** purple.
- **Value (V):** orange.

Use color as a consistent visual aid, not as the only way to communicate meaning. Include labels, symbols, and accessible contrast.

### Reading experience

- Use a comfortable reading width.
- Keep paragraphs focused and avoid walls of text.
- Use a consistent heading hierarchy.
- Render equations clearly.
- Include definitions near the first use of technical terms.
- Provide chapter navigation and reading progress.

### Playground experience

- Keep controls close to the visualization they affect.
- Show current values and dimensions.
- Explain what changed after an experiment.
- Provide reset and replay controls.
- Avoid decorative controls that do not work.

### Accessibility and responsiveness

- Use semantic HTML.
- Provide labels for controls.
- Support keyboard navigation where practical.
- Show visible focus states.
- Respect reduced-motion preferences.
- Test desktop, tablet, and mobile layouts.
- Do not rely on color alone to convey data.

---

## Accuracy and interpretation

Scientific accuracy is a core requirement of Attentio.

1. **Toy outputs are not pretrained-model outputs.** Label manually supplied or generated values as illustrative or toy calculations.
2. **Attention weights are not complete explanations.** A high attention weight does not, by itself, prove semantic importance or causal influence.
3. **Q, K, and V have different roles.** Query–Key comparisons produce scores; Value vectors are aggregated using the resulting weights.
4. **Apply softmax row-wise.** Each Query position receives its own distribution over allowed Key positions.
5. **Mask before softmax.** Disallowed positions must not receive probability mass.
6. **Check dimensions.** The inner dimensions of a matrix multiplication must agree.
7. **Separate `d_k` and `d_v`.** The Key dimension and Value dimension need not be equal.
8. **Explain architecture variations.** Pre-norm and post-norm Transformer blocks are both used; avoid implying that one diagram covers every implementation.
9. **Do not fabricate model internals.** Real-model attention maps and hidden states must come from supported model outputs.
10. **Do not confuse estimates with benchmarks.** Browser-based complexity and memory demonstrations are theoretical estimates unless actual hardware measurements are performed.
11. **Qualify causal conclusions.** Toy sensitivity experiments illustrate how calculations respond to interventions; they do not establish general causal explanations for a trained model.

---

## Testing checklist

Before releasing a feature, verify its behavior rather than checking only that the interface renders.

### Mathematical engine

- [ ] Matrix multiplication returns correct values for valid dimensions.
- [ ] Invalid matrix dimensions produce clear errors.
- [ ] Transpose preserves the expected shape and values.
- [ ] Softmax outputs finite non-negative weights for supported finite inputs.
- [ ] Each softmax row sums to approximately one.
- [ ] Scaling uses the square root of the Key dimension.
- [ ] Attention output dimensions are correct.
- [ ] Masking is applied before softmax.
- [ ] Fully masked rows are handled safely.

### Interactive features

- [ ] Changing Q updates the expected score rows.
- [ ] Changing K updates the expected score columns.
- [ ] Changing V updates aggregated outputs without changing scores.
- [ ] Reset restores the starting configuration.
- [ ] Heatmap values match the calculation engine.
- [ ] Token Journey stages use consistent intermediate values.
- [ ] Tensor Inspector reports accurate shapes.
- [ ] Builder validation detects incompatible connections.
- [ ] Saved experiments can be restored.
- [ ] Invalid imported configurations are rejected.

### Application quality

- [ ] No unexpected browser-console errors.
- [ ] All visible buttons and controls work.
- [ ] Navigation links lead to the correct sections.
- [ ] Loading, empty, and error states are handled.
- [ ] Keyboard focus is visible.
- [ ] Mobile layouts remain usable.
- [ ] Core Toy Transformer mode works without model downloads.
- [ ] Real-model errors do not break the rest of the application.

---

## Roadmap

The roadmap below reflects the direction discussed for Attentio. Update it as development progresses.

### Phase 1 — Strengthen the existing foundation

- [ ] Audit the existing UI and mathematical implementation.
- [ ] Add regression tests for the attention engine.
- [ ] Expand the reading material into complete chapters.
- [ ] Connect Learn Mode and Playground Mode.
- [ ] Improve matrix and tensor inspection.

### Phase 2 — Experimental learning

- [ ] Break the Transformer laboratory.
- [ ] Prediction-before-experiment interactions.
- [ ] Before-and-after comparisons.
- [ ] Experiment save, replay, import, and export.
- [ ] Token Journey simulator.

### Phase 3 — Visual analysis and architecture

- [ ] Attention X-Ray.
- [ ] Multi-head and layer comparisons.
- [ ] Transformer Builder Studio.
- [ ] Architecture validation.
- [ ] Guided architecture challenges.

### Phase 4 — Advanced systems concepts

- [ ] Attention Performance Laboratory.
- [ ] FlashAttention conceptual visualization.
- [ ] KV cache simulator.
- [ ] MQA and GQA comparisons.
- [ ] Research Corner and paper timeline.

### Phase 5 — Optional real-model integration

- [ ] Select and verify a suitable pretrained model.
- [ ] Integrate its actual tokenizer.
- [ ] Add supported inference operations.
- [ ] Inspect hidden states and attention tensors where exposed.
- [ ] Compare Toy and Real Transformer modes.

### Phase 6 — Product polish

- [ ] Searchable glossary and formula library.
- [ ] Notes, bookmarks, and learning progress.
- [ ] Challenges and spaced review.
- [ ] Accessibility and responsive-design audit.
- [ ] Offline support where practical.
- [ ] Public documentation and release preparation.

---

## Contributing

Contributions, corrections, and educational improvements are welcome once the repository's contribution workflow is established.

Useful contributions include:

- Improving explanations while preserving technical accuracy.
- Adding verified worked examples.
- Testing and improving mathematical functions.
- Building accessible visualizations.
- Reporting incorrect dimensions or calculations.
- Adding well-sourced research-paper summaries.
- Improving mobile usability and performance.

When contributing a new interactive feature:

1. Explain the learning objective.
2. Keep calculation logic separate from DOM manipulation.
3. Reuse existing mathematical functions.
4. Add input validation.
5. Include a reproducible example.
6. Test the feature and document its limitations.

Please do not submit visualizations that imply real pretrained-model outputs when they are generated from toy values.

---

## License

A license has not been specified in the project discussion. Before publishing or accepting contributions, choose a license and add the appropriate `LICENSE` file. Do not describe the project as open-source under a particular license until that decision has been made.

---

## Project vision

Attentio is built around one simple idea:

> The best way to understand attention is to read it, visualize it, calculate it, modify it, and build with it.

A complete beginner should be able to understand the fundamentals. An intermediate learner should be able to reproduce the mathematics and implement attention. An advanced learner should be able to explore Transformer architecture, examine supported pretrained-model internals, and reason about efficiency and limitations.

**Attentio — Understand Attention. Explore Transformers. Learn by Experimenting.**
