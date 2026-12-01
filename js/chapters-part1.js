/**
 * Attentio — Textbook Chapters Part 1 (Chapters 1–7)
 * Every chapter follows the structured A–L pedagogical framework with
 * inline clickable glossary tags [[termId|Display Text]], equations,
 * worked examples, misconceptions, trade-offs, and Playground bridges.
 */
(function () {
  "use strict";

  const CHAPTERS_PART1 = [
    {
      id: "ch1",
      sectionId: "module-1",
      num: 1,
      group: "Foundations",
      title: "Foundations of Attention Mechanisms",
      readTime: "7 min read",
      difficulty: "Beginner",
      prevId: null,
      nextId: "module-2",
      playgroundTarget: "module-1",
      playgroundLabel: "Try this concept in the Sentence Playground",
      blocks: [
        {
          letter: "A",
          title: "Introduction",
          html: `<p>Welcome to the starting point of modern Transformer architectures. Before multiplying matrices or computing probabilities, we must answer a foundational question: <em>how does a machine figure out what a word means inside a changing context?</em> In this chapter, you will explore what a [[token|token]] and a sequence are, why fixed word definitions fail, and how [[self-attention|self-attention]] lets every position gather relevant context from its neighbors.</p>`
        },
        {
          letter: "B",
          title: "Why Does This Concept Exist?",
          html: `<p>Earlier neural language models processed text strictly one step at a time from left to right (recurrent networks), squeezing the entire history of a sentence into a single shrinking memory state. Over long sentences, early details faded or collided. Worse yet, looking up a single static definition for a word ignores grammar and context: the word <em>“bank”</em> means something completely different in <em>“river bank”</em> versus <em>“bank account”</em>. Transformers solve this bottleneck by letting every token communicate directly with every other token in parallel.</p>`
        },
        {
          letter: "C",
          title: "Intuitive Explanation & Sentence Contrast",
          html: `<p>Think of reading a mystery novel. Whenever you encounter a pronoun like <strong>“it”</strong>, your eyes glance back across the sentence to verify which noun makes sense. Now compare two nearly identical sentences:</p>
          <div class="chapter-callout">
            <p><strong>Sentence A:</strong> “The animal didn’t cross the street because <strong>it</strong> was too <em>tired</em>.”</p>
            <p style="margin-bottom:0;"><strong>Sentence B:</strong> “The animal didn’t cross the street because <strong>it</strong> was too <em>narrow</em>.”</p>
          </div>
          <p>Only the final word changed, yet in Sentence A <em>“it”</em> points toward <strong>the animal</strong>, while in Sentence B <em>“it”</em> points toward <strong>the street</strong>. Just like listeners in a classroom discussion pay closer attention to the speaker whose point connects to the question at hand, a Transformer computes numerical weights deciding how much information each token collects from every other token.</p>`
        },
        {
          letter: "D",
          title: "Technical Explanation",
          html: `<p>Inside a Transformer, a <strong>sequence</strong> is an ordered list of discrete units called [[token|tokens]] (words, subwords, or punctuation). Unlike an ordinary database or dictionary search—where one exact keyword returns a single stored record—<strong>attention</strong> computes soft, continuous compatibility scores between a token’s [[query|Query]] and every token’s [[key|Key]]. Those scores become normalized weights summing to 1, which then blend every token’s [[value|Value]] vector into a brand-new, context-aware representation.</p>
          <p>When all tokens belong to the <em>same</em> sequence, this mechanism is called [[self-attention|self-attention]].</p>`
        },
        {
          letter: "E",
          title: "Mathematical Foundation",
          html: `<p>For a selected token $i$ attending across positions $j = 1, \dots, n$, attention produces weights $\\alpha_{ij}$ satisfying $\\alpha_{ij} \\ge 0$ and $\\sum_{j=1}^{n} \\alpha_{ij} = 1$, and forms an updated vector:</p>
          <div class="math-block">$$\\text{output}_i = \\sum_{j=1}^{n} \\alpha_{ij} v_j$$</div>
          <p>Here $v_j$ is the Value vector of token $j$, and $\\alpha_{ij}$ measures how strongly token $i$ draws from token $j$.</p>`
        },
        {
          letter: "F",
          title: "Worked Numerical Example",
          html: `<div class="chapter-worked-box">
            <h4>Illustrative Blending for Token “it”</h4>
            <p>Suppose token <em>“it”</em> assigns illustrative attention weights <code>0.54</code> to <em>“cat”</em>, <code>0.13</code> to <em>“tired”</em>, and <code>0.33</code> split across the remaining tokens. If <em>“cat”</em> carries Value <code>[0.9, 0.8]</code> and <em>“tired”</em> carries <code>[0.6, 0.9]</code>, the output for <em>“it”</em> shifts strongly toward the numerical features representing a tired animal—not because the model “understands” cats, but because <code>0.54 × [0.9, 0.8]</code> dominates the weighted average.</p>
          </div>`
        },
        {
          letter: "G",
          title: "Interactive Experiment",
          html: `<p>Test both the pronoun <em>“it”</em> sentence and our interactive Animal/Street contrast explorer in Playground Mode, or type your own sentence to inspect token positions and illustrative weights.</p>`
        },
        {
          letter: "H",
          title: "Practical Application",
          html: `<p>Every layer of GPT, Claude, Gemini, BERT, and modern multimodal Transformers runs self-attention so tokens early and late in a prompt—such as a variable defined at line 3 of code and referenced at line 200—can exchange numerical signals directly.</p>`
        },
        {
          letter: "I",
          title: "Common Misconceptions",
          html: `<div class="chapter-callout callout-warn">
            <ul class="takeaways-list">
              <li><strong>Misconception:</strong> “Attention weights prove grammatical coreference or human reasoning.” <strong>Reality:</strong> An attention map shows numerical weighting during one layer’s computation; it is a conceptual clue, not a guaranteed linguistic parse or causal proof.</li>
              <li><strong>Misconception:</strong> “Tokens are always whole English words.” <strong>Reality:</strong> Modern tokenizers frequently split rare or long words into subword pieces.</li>
            </ul>
          </div>`
        },
        {
          letter: "J",
          title: "Limitations & Trade-Offs",
          html: `<p>Comparing every token against every other token requires $n^2$ pairwise interactions. That gives Transformers short-path context over long text, at the cost of quadratic compute and memory growth as sequences lengthen (explored in Chapter 13).</p>`
        },
        {
          letter: "K",
          title: "Key Takeaways",
          html: `<ul class="takeaways-list">
            <li>Isolated word lookup fails because meaning depends on surrounding context.</li>
            <li>Self-attention connects every token in a sequence directly to every other token in parallel.</li>
            <li>Attention computes a weighted combination of vectors—not human comprehension.</li>
          </ul>`
        },
        {
          letter: "L",
          title: "Knowledge Check",
          html: `<p>Answer the Chapter 1 Knowledge Check questions directly below to verify your intuition.</p>`
        }
      ]
    },

    {
      id: "ch2",
      sectionId: "module-2",
      num: 2,
      group: "Foundations",
      title: "From Words to Embeddings",
      readTime: "8 min read",
      difficulty: "Beginner",
      prevId: "module-1",
      nextId: "module-3",
      playgroundTarget: "module-2",
      playgroundLabel: "Open the Embedding Explorer",
      blocks: [
        {
          letter: "A",
          title: "Introduction",
          html: `<p>Neural networks perform multiplication and addition on floating-point numbers—they cannot multiply strings like <code>"cat"</code> directly. This chapter traces the complete front-end pipeline that turns raw text into a mathematical matrix ready for self-attention.</p>`
        },
        {
          letter: "B",
          title: "Why Does This Concept Exist?",
          html: `<p>Assigning arbitrary numbers like <code>cat = 205</code> and <code>dog = 812</code> is not enough for geometry: ID <code>205</code> is not “closer” to <code>812</code> than to <code>206</code> (“umbrella”). Models need continuous [[vector|vectors]] in space where similar concepts can sit near one another and participate smoothly in calculus-based learning.</p>`
        },
        {
          letter: "C",
          title: "Intuitive Explanation",
          html: `<p>Imagine turning every word into a multi-slider soundboard profile. Instead of one arbitrary serial number, a token gets a list of slider settings (an [[embedding|embedding]]). Stacking the sliders for every token in a sentence creates a rectangular table of numbers—a [[matrix|matrix]]—where each row is one token.</p>`
        },
        {
          letter: "D",
          title: "Technical Explanation",
          html: `<p>The Transformer input pipeline follows five stages: <strong>Raw Text → Tokenizer → Token IDs → Embedding Lookup → Positional Information → Transformer Input</strong>. First, [[tokenization|tokenization]] splits text into subword units from a fixed vocabulary (often 32k–128k entries) and maps each unit to an integer ID. Next, an embedding lookup table fetches a learned vector of length $d_{\\text{model}}$. Finally, [[positional-encoding|positional information]] is added or later applied via rotation so order is preserved.</p>
          <p>Crucially, distinguish three embedding types: <strong>Token embeddings</strong> (static lookup for an ID), <strong>Positional embeddings</strong> (encoding slot index), and <strong>Contextual embeddings</strong> (the updated vectors produced <em>after</em> attention layers mix context—so <code>"bank"</code> ends up with different vectors in different sentences).</p>`
        },
        {
          letter: "E",
          title: "Mathematical Foundation",
          html: `<p>For a sequence of $n$ tokens and model width $d_{\\text{model}}$, stacking the token vectors forms the input matrix:</p>
          <div class="math-block">$$X \\in \\mathbb{R}^{n \\times d_{\\text{model}}}$$</div>
          <p>Here $n$ is the number of rows (tokens), and $d_{\\text{model}}$ is the number of columns (learned numerical features per token). Individual dimensions do <em>not</em> correspond to neat human labels like “noun-ness”; they are learned distributed coordinates optimized during training.</p>`
        },
        {
          letter: "F",
          title: "Worked Numerical Example",
          html: `<div class="chapter-worked-box">
            <h4>Building Matrix X for “The cat sat” ($n=3, d_{\\text{model}}=4$)</h4>
            <p>Illustrative IDs: <code>The → 101</code>, <code>cat → 205</code>, <code>sat → 310</code>.<br>
            Illustrative vectors: <code>The = [0.2, 0.5, 0.1, 0.8]</code>, <code>cat = [0.7, 0.3, 0.9, 0.2]</code>, <code>sat = [0.4, 0.8, 0.2, 0.6]</code>.<br>
            Stacking them creates $X \\in \\mathbb{R}^{3 \\times 4}$ with 3 rows and 4 columns.</p>
          </div>`
        },
        {
          letter: "G",
          title: "Interactive Experiment",
          html: `<p>Use the Embedding Explorer in Playground Mode to type custom sentences, add/remove tokens, change the displayed dimensionality, and inspect the resulting matrix shape $n \\times d_{\\text{model}}$.</p>`
        },
        {
          letter: "H",
          title: "Practical Application",
          html: `<p>Production LLMs use byte-pair encoding (BPE) or SentencePiece tokenizers with $d_{\\text{model}}$ ranging from <code>768</code> (BERT-base) up to <code>4096</code>–<code>12288</code>+ in frontier models.</p>`
        },
        {
          letter: "I",
          title: "Common Misconceptions",
          html: `<div class="chapter-callout callout-warn">
            <ul class="takeaways-list">
              <li><strong>Misconception:</strong> “Dimension 3 of an embedding means ‘animal’.” <strong>Reality:</strong> Meaning is spread across combinations of dimensions, not single human-named columns.</li>
              <li><strong>Misconception:</strong> “A token keeps the same embedding throughout the model.” <strong>Reality:</strong> Only the initial lookup is static; every Transformer layer transforms it into a contextual embedding.</li>
            </ul>
          </div>`
        },
        {
          letter: "J",
          title: "Limitations & Trade-Offs",
          html: `<p>Larger $d_{\\text{model}}$ increases representational capacity but raises parameter counts quadratically in projection and feed-forward layers. Fixed tokenizers can also struggle with character-level tasks like counting letters inside a single token.</p>`
        },
        {
          letter: "K",
          title: "Key Takeaways",
          html: `<ul class="takeaways-list">
            <li>Text becomes Token IDs, which index into learned embedding vectors of width $d_{\\text{model}}$.</li>
            <li>Stacking $n$ token vectors creates $X \\in \\mathbb{R}^{n \\times d_{\\text{model}}}$.</li>
            <li>Contextual embeddings evolve across layers based on surrounding tokens.</li>
          </ul>`
        },
        { letter: "L", title: "Knowledge Check", html: `<p>Test your understanding of tokenization and matrix shapes below.</p>` }
      ]
    },

    {
      id: "ch3",
      sectionId: "module-3",
      num: 3,
      group: "Mathematical Foundations",
      title: "Query, Key, and Value in Depth",
      readTime: "9 min read",
      difficulty: "Beginner–Intermediate",
      prevId: "module-2",
      nextId: "module-4",
      playgroundTarget: "module-3",
      playgroundLabel: "Open the Projection Laboratory",
      blocks: [
        {
          letter: "A",
          title: "Introduction",
          html: `<p>Instead of comparing raw input embeddings $X$ directly, self-attention multiplies $X$ by three separate learned weight matrices to produce [[query|Query ($Q$)]], [[key|Key ($K$)]], and [[value|Value ($V$)]]. Understanding why those three roles exist unlocks the entire architecture.</p>`
        },
        {
          letter: "B",
          title: "Why Does This Concept Exist?",
          html: `<p>If a token compared $X$ directly with $X$, every token would always match itself most strongly ($x_i \\cdot x_i$ tends to dominate), and the match signal would be tied rigidly to the payload content. Separating <strong>who I am looking for</strong> ($Q$), <strong>how others match me</strong> ($K$), and <strong>what I actually pass forward</strong> ($V$) lets a pronoun like <em>“it”</em> seek a noun without having to look like a noun itself!</p>`
        },
        {
          letter: "C",
          title: "Intuitive Explanation",
          html: `<p>Picture a vast library: your <strong>Query</strong> is the search request you type (<em>“What information am I looking for?”</em>), each book’s <strong>Key</strong> is its spine label (<em>“What topic do I advertise?”</em>), and the <strong>Value</strong> is the actual chapter text inside the book (<em>“What content do I contribute once selected?”</em>). Notice that you score relevance by comparing your Query against spine Keys—you don’t score relevance using the Value payload.</p>`
        },
        {
          letter: "D",
          title: "Technical Explanation",
          html: `<p>Each projection is a [[linear-projection|learned linear projection]]: multiplying the input embedding matrix $X$ by trainable parameter matrices $W_Q$, $W_K$, and $W_V$. During training, backpropagation updates the numbers inside $W_Q$, $W_K$, and $W_V$ via gradient descent so the model learns useful search, indexing, and content subspaces. Importantly, $Q$ and $K$ must share the same inner comparison dimension $d_k$ so dot products are valid, whereas $V$ may have a different output dimension $d_v$ (though often $d_k = d_v$).</p>`
        },
        {
          letter: "E",
          title: "Mathematical Foundation",
          html: `<div class="math-block">$$Q = XW_Q, \\qquad K = XW_K, \\qquad V = XW_V$$</div>
          <p>General shapes for $n$ tokens, model width $d_{\\text{model}}$, key/query width $d_k$, and value width $d_v$:</p>
          <ul class="takeaways-list">
            <li>$X \\in \\mathbb{R}^{n \\times d_{\\text{model}}}$</li>
            <li>$W_Q \\in \\mathbb{R}^{d_{\\text{model}} \\times d_k},\\quad W_K \\in \\mathbb{R}^{d_{\\text{model}} \\times d_k},\\quad W_V \\in \\mathbb{R}^{d_{\\text{model}} \\times d_v}$</li>
            <li>$Q \\in \\mathbb{R}^{n \\times d_k},\\quad K \\in \\mathbb{R}^{n \\times d_k},\\quad V \\in \\mathbb{R}^{n \\times d_v}$</li>
          </ul>`
        },
        {
          letter: "F",
          title: "Worked Numerical Example",
          html: `<div class="chapter-worked-box">
            <h4>Projecting $X$ ($3 \\times 4$) into $Q$ ($3 \\times 3$)</h4>
            <p>With $X_1 = [1, 0, 2, 1]$ and column 1 of $W_Q$ equal to $[1, 0, 0, 0]^T$:<br>
            $Q_{1,1} = (1\\times 1) + (0\\times 0) + (2\\times 0) + (1\\times 0) = 1$.<br>
            Repeating across all 3 columns yields $Q_1 = [1, 0, 2]$.</p>
          </div>`
        },
        {
          letter: "G",
          title: "Interactive Experiment",
          html: `<p>Use the Interactive Projection Explorer and the new <strong>Projection Laboratory</strong> in Playground Mode to edit entries in $X$ and $W_Q/W_K/W_V$ and compare matrices before and after edits. (Remember: manual edits here are for exploration; real weights are learned via training.)</p>`
        },
        {
          letter: "H",
          title: "Practical Application",
          html: `<p>In multi-head attention, projection matrices split $d_{\\text{model}}$ into smaller per-head subspaces (such as $d_k = 64$ or $128$), allowing different heads to focus on different learned projections simultaneously.</p>`
        },
        {
          letter: "I",
          title: "Common Misconceptions",
          html: `<div class="chapter-callout callout-warn">
            <ul class="takeaways-list">
              <li><strong>Misconception:</strong> “$Q$, $K$, and $V$ must always have the same dimension as $X$.” <strong>Reality:</strong> $d_k$ and $d_v$ are independent of $d_{\\text{model}}$, and $d_v$ does not even need to equal $d_k$.</li>
              <li><strong>Misconception:</strong> “Values $V$ help compute the attention scores.” <strong>Reality:</strong> Standard scaled dot-product scores depend solely on $Q$ and $K$.</li>
            </ul>
          </div>`
        },
        {
          letter: "J",
          title: "Limitations & Trade-Offs",
          html: `<p>Each projection matrix adds $d_{\\text{model}} \\times d_k$ parameters per layer. In large models, storing the resulting $K$ and $V$ tensors during generation dominates memory bandwidth—motivating MQA and GQA (Chapter 15).</p>`
        },
        {
          letter: "K",
          title: "Key Takeaways",
          html: `<ul class="takeaways-list">
            <li>Three learned linear projections map $X$ into specialized Query, Key, and Value spaces.</li>
            <li>$Q$ and $K$ must share dimension $d_k$; $V$ has dimension $d_v$.</li>
            <li>$W_Q, W_K, W_V$ are learned parameters updated by gradients during training.</li>
          </ul>`
        },
        { letter: "L", title: "Knowledge Check", html: `<p>Complete the Q/K/V knowledge check questions below.</p>` }
      ]
    },

    {
      id: "ch4",
      sectionId: "module-4",
      num: 4,
      group: "Mathematical Foundations",
      title: "Dot-Product Attention and Score Calculation",
      readTime: "10 min read",
      difficulty: "Intermediate",
      prevId: "module-3",
      nextId: "module-6",
      playgroundTarget: "module-4",
      playgroundLabel: "Open Dot Product & Scaling Labs",
      blocks: [
        {
          letter: "A",
          title: "Introduction",
          html: `<p>Once every token has a Query vector and a Key vector, the Transformer scores every possible pair $(i, j)$ to measure how strongly Query $i$ aligns with Key $j$. This chapter covers the [[dot-product|dot product]], [[transpose|matrix transpose]], the $n \\times n$ score matrix, and why dividing by $\\sqrt{d_k}$ stabilizes training.</p>`
        },
        {
          letter: "B",
          title: "Why Does This Concept Exist?",
          html: `<p>We need a fast, differentiable operation that compares all $n$ Queries against all $n$ Keys at once. Matrix multiplication $QK^T$ computes all $n^2$ dot products in one GPU-friendly step. However, raw dot products grow in magnitude as vector dimension $d_k$ increases, which can break softmax gradients—so scaled dot-product attention divides by $\\sqrt{d_k}$.</p>`
        },
        {
          letter: "C",
          title: "Intuitive Explanation",
          html: `<p>A dot product checks whether two vectors agree in direction and strength. Imagine rating two movies across three genres <code>[Action, Comedy, Drama]</code>. If both vectors put high positive numbers on the same coordinates, multiplying matching slots and adding them produces a big positive score. Transposing $K$ into $K^T$ simply rotates the Key table sideways so every Query row can sweep across every Key column cleanly.</p>`
        },
        {
          letter: "D",
          title: "Technical Explanation",
          html: `<p><strong>Dot product vs. Cosine similarity:</strong> Cosine similarity divides by both vector lengths ($\\|q\\|\\|k\\|$), measuring purely angle (direction). Dot product $q \\cdot k = \\|q\\|\\|k\\|\\cos\\theta$ depends on <em>both</em> direction and magnitude, allowing the model to express stronger or weaker confidence via vector norm.</p>
          <p><strong>Why $\\sqrt{d_k}$ instead of $d_k$?</strong> Under common initialization assumptions where each element of $q$ and $k$ has mean $0$ and variance $1$ independently, the sum of $d_k$ products has variance $d_k$ and standard deviation $\\sqrt{d_k}$. Dividing by $d_k$ would shrink standard deviation toward $0$ for large $d_k$; dividing by $\\sqrt{d_k}$ keeps variance equal to $1$ regardless of dimension.</p>`
        },
        {
          letter: "E",
          title: "Mathematical Foundation",
          html: `<div class="math-block">$$S = \\frac{QK^T}{\\sqrt{d_k}}, \\qquad q \\cdot k = q_1k_1 + q_2k_2 + q_3k_3$$</div>
          <p>Because $Q \\in \\mathbb{R}^{n \\times d_k}$ and $K^T \\in \\mathbb{R}^{d_k \\times n}$, their product $QK^T$ has shape <strong>$n \\times n$</strong>. Entry $S_{ij}$ can be positive (aligned), zero (orthogonal), or negative (pointing in opposing directions).</p>`
        },
        {
          letter: "F",
          title: "Worked Numerical Example",
          html: `<div class="chapter-worked-box">
            <h4>Visual Derivation for $q = [1, 0, 2]$ and $k = [1, 2, 0]$ ($d_k = 3$)</h4>
            <p>1. Multiply pairwise: $(1 \\times 1) + (0 \\times 2) + (2 \\times 0) = 1 + 0 + 0 = 1$.<br>
            2. Scale by $\\sqrt{3} \\approx 1.732$: $S_{ij} = 1 / 1.732 \\approx 0.577$.</p>
          </div>`
        },
        {
          letter: "G",
          title: "Interactive Experiment",
          html: `<p>Edit Query and Key components in the Dot Product Calculator, inspect the new <strong>2D Vector Alignment Visualizer</strong> below it, and sweep $d_k$ from <code>1</code> to <code>64</code> in the Scaling Stability Lab right underneath.</p>`
        },
        {
          letter: "H",
          title: "Practical Application",
          html: `<p>Scaled dot-product attention is the default scoring rule in nearly every modern Transformer (BERT, GPT, Llama, ViT), replacing older additive (Bahdanau) attention because matrix multiplication maps directly onto GPU tensor cores.</p>`
        },
        {
          letter: "I",
          title: "Common Misconceptions",
          html: `<div class="chapter-callout callout-warn">
            <ul class="takeaways-list">
              <li><strong>Misconception:</strong> “A higher raw score guarantees the two words are semantically related.” <strong>Reality:</strong> A higher score only indicates stronger vector alignment in that learned subspace.</li>
              <li><strong>Misconception:</strong> “Matrix $QK^T$ is always symmetric.” <strong>Reality:</strong> Because $Q$ and $K$ come from different projections ($W_Q \\neq W_K$), $QK^T$ is generally asymmetric!</li>
            </ul>
          </div>`
        },
        {
          letter: "J",
          title: "Limitations & Trade-Offs",
          html: `<p>Computing the full $n \\times n$ score matrix requires $O(n^2 d_k)$ arithmetic operations and $O(n^2)$ memory entries per head if materialized explicitly.</p>`
        },
        {
          letter: "K",
          title: "Key Takeaways",
          html: `<ul class="takeaways-list">
            <li>$QK^T$ computes all $n \\times n$ Query-Key dot products in one matrix multiply.</li>
            <li>Vector dimensions of $Q$ and $K$ must match ($d_k$).</li>
            <li>Dividing by $\\sqrt{d_k}$ preserves unit variance so softmax does not saturate.</li>
          </ul>`
        },
        { letter: "L", title: "Knowledge Check", html: `<p>Check your understanding using the Module 4 and Module 5 quizzes below.</p>` }
      ]
    },

    {
      id: "ch5",
      sectionId: "module-6",
      num: 5,
      group: "Mathematical Foundations",
      title: "Softmax and Probability Distributions",
      readTime: "9 min read",
      difficulty: "Beginner–Intermediate",
      prevId: "module-4",
      nextId: "module-7",
      playgroundTarget: "module-6",
      playgroundLabel: "Try this concept in the Softmax Playground",
      blocks: [
        {
          letter: "A",
          title: "Introduction",
          html: `<p>When a Transformer calculates attention scores, it produces a row of unconstrained raw numbers—some positive, some negative, summing to arbitrary totals. This chapter explains how [[softmax|softmax]] transforms each row of raw scores into a clean, non-negative probability distribution summing to <code>1.00</code>.</p>`
        },
        {
          letter: "B",
          title: "Why Does This Concept Exist?",
          html: `<p>Raw attention scores indicate how strongly a Query aligns with different Keys, but they are not yet suitable for directly mixing Value vectors. If scores summed to <code>50</code> instead of <code>1</code>, output vector magnitudes would explode across layers; if some scores were negative, subtracting Value vectors could invert features unpredictably. Softmax turns relative scores into bounded, positive [[normalization|normalized weights]].</p>`
        },
        {
          letter: "C",
          title: "Intuitive Explanation",
          html: `<p>Notice that softmax does not simply pick the single largest score and throw away everything else. Instead, it acts like a smooth volume mixer whose knobs are locked to total <code>100%</code>: raising one score smoothly boosts its share while shrinking the others, letting a Query blend context from several relevant tokens simultaneously.</p>`
        },
        {
          letter: "D",
          title: "Technical Explanation",
          html: `<p>Softmax applies the exponential function $e^x$ to each score in a row (turning every number, even negatives, strictly positive and amplifying larger differences) and divides each by the row’s sum of exponentials. To prevent floating-point overflow when scores are huge (e.g., $e^{1000} = \\infty$ in hardware), implementations use the <strong>log-sum-exp / max-subtraction trick</strong>: subtracting $\\max(x)$ from every entry leaves the exact mathematical ratios unchanged because $e^{x_i - m} / \\sum_j e^{x_j - m} = e^{-m}e^{x_i} / (e^{-m}\\sum_j e^{x_j})$.</p>
          <p>In experiments, dividing logits by a <strong>temperature</strong> $T$ ($x_i / T$) controls sharpness ($T < 1$ sharpens peaks; $T > 1$ flattens toward uniform). Note that temperature scaling is a general softmax/sampling tool and is distinct from the fixed $1/\\sqrt{d_k}$ variance scaling inside standard self-attention.</p>`
        },
        {
          letter: "E",
          title: "Mathematical Foundation",
          html: `<div class="math-block">$$\\text{softmax}(x_i) = \\frac{e^{x_i}}{\\sum_{j=1}^{n} e^{x_j}} = \\frac{e^{x_i - \\max(x)}}{\\sum_{j=1}^{n} e^{x_j - \\max(x)}}$$</div>
          <p>Softmax is applied <strong>independently across each Query row</strong> over all allowed Key positions, guaranteeing $\\alpha_{ij} \\in (0, 1)$ (or $0$ if masked with $-\\infty$) and $\\sum_j \\alpha_{ij} = 1$.</p>`
        },
        {
          letter: "F",
          title: "Worked Numerical Example",
          html: `<div class="chapter-worked-box">
            <h4>Step-by-Step Derivation for Scores <code>[2, 4, 4]</code></h4>
            <p>1. Exponentials: $e^2 \\approx 7.389$, $e^4 \\approx 54.598$, $e^4 \\approx 54.598$.<br>
            2. Sum: $7.389 + 54.598 + 54.598 = 116.585$.<br>
            3. Normalize: $7.389 / 116.585 \\approx 0.063$, $54.598 / 116.585 \\approx 0.468$, $54.598 / 116.585 \\approx 0.468$.<br>
            4. Check sum: $0.063 + 0.468 + 0.468 \\approx 1.000$ (100%).</p>
          </div>`
        },
        {
          letter: "G",
          title: "Interactive Experiment",
          html: `<p>Adjust the raw score sliders and the Temperature &amp; Entropy Laboratory in Playground Mode to compare sharp, intermediate, and uniform distributions in real time.</p>`
        },
        {
          letter: "H",
          title: "Practical Application",
          html: `<p>Every standard Transformer attention layer runs row-wise softmax before multiplying by $V$, and the same formula also converts final language-model logits into next-token sampling probabilities.</p>`
        },
        {
          letter: "I",
          title: "Common Misconceptions",
          html: `<div class="chapter-callout callout-warn">
            <ul class="takeaways-list">
              <li><strong>Misconception:</strong> “Softmax is applied once over the whole matrix.” <strong>Reality:</strong> Each row sums to 1 independently—columns do <em>not</em> have to sum to 1.</li>
              <li><strong>Misconception:</strong> “Subtracting $\\max(x)$ changes the probabilities.” <strong>Reality:</strong> It is an exact algebraic identity that only prevents numerical overflow.</li>
            </ul>
          </div>`
        },
        {
          letter: "J",
          title: "Limitations & Trade-Offs",
          html: `<p>Standard softmax always assigns non-zero weight to every unmasked token (because $e^x > 0$), which can spread small amounts of noise across thousands of irrelevant tokens in very long contexts. Computing row sums also requires careful multi-pass or online rescaling on GPUs (solved by FlashAttention, Chapter 16).</p>`
        },
        {
          letter: "K",
          title: "Key Takeaways",
          html: `<ul class="takeaways-list">
            <li>Softmax turns any row of raw scores into positive weights summing to 1.</li>
            <li>Subtracting $\\max(x)$ ensures numerical stability without changing results.</li>
            <li>Small score differences can shift weights noticeably thanks to $e^x$.</li>
          </ul>`
        },
        { letter: "L", title: "Knowledge Check", html: `<p>Verify your understanding of softmax below.</p>` }
      ]
    },

    {
      id: "ch6",
      sectionId: "module-7",
      num: 6,
      group: "Mathematical Foundations",
      title: "Weighted Value Aggregation",
      readTime: "8 min read",
      difficulty: "Beginner–Intermediate",
      prevId: "module-6",
      nextId: "e2e-calculator",
      playgroundTarget: "module-7",
      playgroundLabel: "Open the Value Mixer Playground",
      blocks: [
        {
          letter: "A",
          title: "Introduction",
          html: `<p>Now that each Query row holds normalized attention weights $\\alpha$, the final step of attention uses those weights to combine the [[value|Value]] vectors ($V$) into the output representation $O = AV$.</p>`
        },
        {
          letter: "B",
          title: "Why Does This Concept Exist?",
          html: `<p>Choosing only the single highest-scoring token (hard argmax) is non-differentiable—gradients cannot flow smoothly during training—and cannot blend information from two relevant tokens at once (such as both <em>“cat”</em> and <em>“tired”</em>). A weighted sum solves both problems cleanly.</p>`
        },
        {
          letter: "C",
          title: "Intuitive Explanation",
          html: `<p>Imagine mixing three paint colors using an exact recipe: 20% from Bucket 1, 50% from Bucket 2, and 30% from Bucket 3. Every dimension of the output vector is simply that same proportional blend across the Value vectors.</p>`
        },
        {
          letter: "D",
          title: "Technical Explanation",
          html: `<p>Multiplying attention matrix $A \\in \\mathbb{R}^{n \\times n}$ by Value matrix $V \\in \\mathbb{R}^{n \\times d_v}$ produces output matrix $O \\in \\mathbb{R}^{n \\times d_v}$. Because each row of $A$ is unique to its Query token, each token receives its own tailored contextual output vector even though all tokens draw from the same pool of Value vectors $V$.</p>`
        },
        {
          letter: "E",
          title: "Mathematical Foundation",
          html: `<div class="math-block">$$O = AV, \\qquad O_{i,d} = \\sum_{j=1}^{n} A_{i,j} V_{j,d}$$</div>
          <p>The output width equals $d_v$, the column dimension of $V$. When one attention weight approaches $1.0$, $O_i$ nearly copies that single Value vector; when weights are uniform ($1/n$), $O_i$ becomes the plain average of all Value vectors.</p>`
        },
        {
          letter: "F",
          title: "Worked Numerical Example",
          html: `<div class="chapter-worked-box">
            <h4>Computing $O = 0.2 V_1 + 0.5 V_2 + 0.3 V_3$</h4>
            <p>Given weights <code>[0.2, 0.5, 0.3]</code> and <code>V1 = [1, 2, 3]</code>, <code>V2 = [4, 1, 2]</code>, <code>V3 = [2, 5, 1]</code>:<br>
            • <strong>Dim 1:</strong> $(0.2\\times 1) + (0.5\\times 4) + (0.3\\times 2) = 0.2 + 2.0 + 0.6 = \\mathbf{2.8}$<br>
            • <strong>Dim 2:</strong> $(0.2\\times 2) + (0.5\\times 1) + (0.3\\times 5) = 0.4 + 0.5 + 1.5 = \\mathbf{2.4}$<br>
            • <strong>Dim 3:</strong> $(0.2\\times 3) + (0.5\\times 2) + (0.3\\times 1) = 0.6 + 1.0 + 0.3 = \\mathbf{1.9}$<br>
            Result: <code>O = [2.8, 2.4, 1.9]</code>.</p>
          </div>`
        },
        {
          letter: "G",
          title: "Interactive Experiment",
          html: `<p>Click <strong>Load Ch.6 Example [0.2, 0.5, 0.3]</strong> or adjust weights and Value vectors directly in the Value Mixer below to see how dominating one weight pulls the output toward that token.</p>`
        },
        {
          letter: "H",
          title: "Practical Application",
          html: `<p>In Transformer blocks, the aggregated output $O$ is added back to the token’s residual stream (Chapter 12), enriching the representation before the next layer.</p>`
        },
        {
          letter: "I",
          title: "Common Misconceptions",
          html: `<div class="chapter-callout callout-warn">
            <ul class="takeaways-list">
              <li><strong>Misconception:</strong> “Every token gets the same output because all tokens share $V$.” <strong>Reality:</strong> Each Query row in $A$ has different weights, producing distinct contextual outputs.</li>
            </ul>
          </div>`
        },
        {
          letter: "J",
          title: "Limitations & Trade-Offs",
          html: `<p>Because $O$ is a linear convex combination of Values in a single head, one head can easily blur competing signals together—which is why Transformers combine multiple heads and nonlinear feed-forward networks.</p>`
        },
        {
          letter: "K",
          title: "Key Takeaways",
          html: `<ul class="takeaways-list">
            <li>$O = AV$ computes a smooth weighted blend of Value vectors for each Query.</li>
            <li>Output dimensionality matches $d_v$.</li>
            <li>Different Query weights produce different contextual representations from the same $V$.</li>
          </ul>`
        },
        { letter: "L", title: "Knowledge Check", html: `<p>Complete the Module 7 quiz below.</p>` }
      ]
    },

    {
      id: "ch7",
      sectionId: "e2e-calculator",
      num: 7,
      group: "Core Attention",
      title: "Complete Scaled Dot-Product Self-Attention",
      readTime: "10 min read",
      difficulty: "Intermediate",
      prevId: "module-7",
      nextId: "self-vs-cross",
      playgroundTarget: "e2e-calculator",
      playgroundLabel: "Open the 7-Stage Pipeline Debugger",
      blocks: [
        {
          letter: "A",
          title: "Introduction",
          html: `<p>This centerpiece chapter unites every piece from Chapters 1–6 into one complete, end-to-end equation: $\\text{Attention}(Q,K,V) = \\text{softmax}(QK^T/\\sqrt{d_k})V$. You will trace exact dimensions and live values across all seven stages from raw embeddings $X$ to final contextual output $O$.</p>`
        },
        {
          letter: "B",
          title: "Why Does This Concept Exist?",
          html: `<p>Putting all four operations—projection, dot-product scoring, $\\sqrt{d_k}$ scaling, row-wise softmax, and Value mixing—into one vectorized sequence allows an entire sequence of tokens to update simultaneously on parallel GPU hardware.</p>`
        },
        {
          letter: "C",
          title: "Intuitive Explanation",
          html: `<p>Every token runs a four-beat cycle in unison: (1) write your search request ($Q$), index tag ($K$), and message ($V$); (2) match your request against every tag; (3) convert match scores into percentages summing to 100%; (4) blend everyone’s messages using those percentages.</p>`
        },
        {
          letter: "D",
          title: "Technical Explanation",
          html: `<p>Tracing shapes step by step for $n=3$ tokens, $d_{\\text{model}}=4$, $d_k=3$, $d_v=3$:
          <code>X (3×4)</code> → <code>Q, K, V (3×3)</code> → <code>Kᵀ (3×3)</code> → <code>QKᵀ (3×3)</code> → <code>S (3×3)</code> → <code>A = softmax(S) (3×3)</code> → <code>O = AV (3×3)</code>.</p>`
        },
        {
          letter: "E",
          title: "Mathematical Foundation",
          html: `<div class="math-block">$$\\text{Attention}(Q,K,V) = \\text{softmax}\\!\\left(\\frac{QK^T}{\\sqrt{d_k}}\\right)V$$</div>
          <div id="ch7-inline-derivation"></div>`
        },
        {
          letter: "F",
          title: "Worked Numerical Example",
          html: `<div class="chapter-worked-box">
            <h4>Live 3-Token Pipeline Summary</h4>
            <p>With <code>X = [[1,0,2,1], [0,1,1,2], [1,1,0,1]]</code> and projection matrices selecting the first 3 dimensions:<br>
            • <code>Q = K = V = [[1,0,2], [0,1,1], [1,1,0]]</code><br>
            • <code>QKᵀ = [[5,2,1], [2,2,1], [1,1,2]]</code><br>
            • Scaled by $\\sqrt{3}$ → Softmax row 1 gives <code>[0.784, 0.139, 0.078]</code> → Output row 1 is <code>[0.861, 0.216, 1.706]</code>.</p>
          </div>`
        },
        {
          letter: "G",
          title: "Interactive Experiment",
          html: `<p>Use the Attention Pipeline Debugger in Playground Mode to step backward/forward (` + "`Previous Step`" + ` / ` + "`Next Step`" + ` / ` + "`Replay`" + `), toggle detailed trace derivations, or edit any matrix entry live.</p>`
        },
        {
          letter: "H",
          title: "Practical Application",
          html: `<p>This exact pipeline executes inside every attention head of every Transformer block—whether processing 3 tokens in our sandbox or 128,000 tokens in a production model.</p>`
        },
        {
          letter: "I",
          title: "Common Misconceptions",
          html: `<div class="chapter-callout callout-warn">
            <ul class="takeaways-list">
              <li><strong>Misconception:</strong> “The pipeline modifies $X$ in-place permanently.” <strong>Reality:</strong> Attention computes new output vectors $O$, which are then combined with $X$ via residual connections (Chapter 12).</li>
            </ul>
          </div>`
        },
        {
          letter: "J",
          title: "Limitations & Trade-Offs",
          html: `<p>Single-head scaled dot-product attention uses one attention matrix per sequence, limiting it to one weighting pattern per layer unless extended to Multi-Head Attention (Chapter 10).</p>`
        },
        {
          letter: "K",
          title: "Key Takeaways",
          html: `<ul class="takeaways-list">
            <li>Seven clean matrix steps take embeddings $X$ to contextual output $O$.</li>
            <li>Every intermediate matrix has an exact, predictable shape.</li>
            <li>All calculations in Attentio’s debugger run live from pure JS math functions.</li>
          </ul>`
        },
        { letter: "L", title: "Knowledge Check", html: `<p>Test yourself in the Formula Explorer and Beginner/Intermediate Challenges sections.</p>` }
      ]
    }
  ];

  window.ATTENTIO_CHAPTERS_PART1 = CHAPTERS_PART1;
})();
