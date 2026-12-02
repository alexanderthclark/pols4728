const clamp = x => Math.max(0, Math.min(1, x));

const scenes = {
  summary: {
    html: String.raw`
      <ol class="randomness-list">
        <li data-step="0"><span class="mechanism-number" aria-hidden="true">1</span><h3>Learn partitions honestly</h3><p>Separate observations choose the partitions and estimate effects.</p></li>
        <li data-step="1"><span class="mechanism-number" aria-hidden="true">2</span><h3>Average observation weights</h3><p>Average each tree’s within-leaf observation weights.</p></li>
        <li data-step="2"><span class="mechanism-number" aria-hidden="true">3</span><h3>Estimate the local effect</h3><p>Use weighted treated–control means, or residual regression after adjustment.</p></li>
      </ol>`,
    caption: ''
  },
  randomness: {
    html: String.raw`
      <ol class="randomness-list">
        <li data-step="0"><span class="mechanism-number" aria-hidden="true">1</span><h3>Random subsamples</h3><p>1,200 of 2,400 rows, without replacement; 200 subsamples, two trees each.</p></li>
        <li data-step="1"><span class="mechanism-number" aria-hidden="true">2</span><h3>New honesty splits</h3><p>Per tree: 600 splitting rows, 600 estimation rows. Randomly redraw roles within each pair.</p></li>
        <li data-step="2"><span class="mechanism-number" aria-hidden="true">3</span><h3>Random covariate candidates</h3><p>At each node: draw Poisson(2), clamp to 1–2, then sample that many covariates.</p></li>
      </ol>
      <p class="mechanics-conclusion">Choose the best valid cut among those covariates.</p>`,
    caption: ''
  },
  weights: {
    html: String.raw`
      <div class="neighbor-definition">
        <p><span data-math="\mathcal E_b"></span>: estimation sample. <span data-math="L_b(x)"></span>: tree <span data-math="b"></span>’s leaf at <span data-math="x"></span>.</p>
        <div class="mechanics-math neighbor-set" data-display data-math="\mathcal N_b(x)=\{i\in\mathcal E_b:X_i\in L_b(x)\}"></div>
      </div>
      <div class="weight-equations">
        <section class="weight-step" data-step="0">
          <h3>One tree</h3>
          <div class="mechanics-math" data-display data-math="w_{bi}(x)=\frac{\mathbf 1\{i\in\mathcal N_b(x)\}}{|\mathcal N_b(x)|}"></div>
          <p class="weight-explanation" data-reveal="0.68">Only estimation observations in <span data-math="x"></span>’s leaf contribute; fewer observations in that leaf mean more weight for each.</p>
        </section>
        <section class="weight-step" data-step="1">
          <h3>Forest</h3>
          <div class="mechanics-math" data-display data-math="\alpha_i(x)=\frac{1}{B}\sum_{b=1}^{B}w_{bi}(x)"></div>
          <p class="weight-explanation" data-reveal="0.80">Observation <span data-math="i"></span>’s overall weight at <span data-math="x"></span> averages its contributions across all <span data-math="B=400"></span> trees, including zeros.</p>
        </section>
      </div>`,
    caption: ''
  },
  estimate: {
    html: String.raw`
      <div class="arm-equations">
        <section data-step="0">
          <h3>Treated</h3>
          <div class="mechanics-math" data-display data-math="\hat\mu_1(x)=\frac{\sum_i\alpha_i(x)W_iY_i}{\sum_i\alpha_i(x)W_i}"></div>
        </section>
        <section data-step="1">
          <h3>Control</h3>
          <div class="mechanics-math" data-display data-math="\hat\mu_0(x)=\frac{\sum_i\alpha_i(x)(1-W_i)Y_i}{\sum_i\alpha_i(x)(1-W_i)}"></div>
        </section>
      </div>
      <div class="effect-equation" data-step="2">
        <div class="mechanics-math" data-display data-math="\hat\tau(x)=\hat\mu_1(x)-\hat\mu_0(x)"></div>
        <p>Normalize weights separately within each treatment group.</p>
      </div>`,
    caption: 'Average observation weights, not tree effects.'
  }
};

/** General forest construction and weighting, with no fixed prediction point. */
export function drawForestMechanics(container, p, mode) {
  const scene = scenes[mode];
  if (!scene) throw new Error(`Unknown forest mechanics scene: ${mode}`);
  if (container.dataset.mode !== mode) {
    container.dataset.mode = mode;
    container.innerHTML = scene.html;
    for (const node of container.querySelectorAll('[data-math]')) {
      if (window.katex) {
        window.katex.render(node.dataset.math, node, {
          displayMode: node.hasAttribute('data-display'),
          throwOnError: true
        });
      } else {
        node.textContent = node.dataset.math;
      }
    }
  }
  // All terms retain their place as the reader follows the operation. At the
  // end (and under reduced motion) the complete argument is fully emphasized.
  const steps = [...container.querySelectorAll('[data-step]')];
  const progress = clamp(p);
  steps.forEach((node, i) => {
    const start = i / (steps.length + 1);
    const amount = clamp((progress - start) * (steps.length + 1));
    node.style.setProperty('--step-progress', amount.toFixed(3));
    node.dataset.active = progress >= .9 || (progress >= start && progress < (i + 1) / (steps.length + 1)) ? 'true' : 'false';
  });
  // Explain the weights only after both equations are fully shown. Keep the
  // text's space reserved so the equations stay pinned when scrolling back.
  for (const node of container.querySelectorAll('[data-reveal]')) {
    const amount = clamp((progress - Number(node.dataset.reveal)) / .12);
    const eased = amount * amount * (3 - 2 * amount);
    node.style.setProperty('--explanation-progress', eased.toFixed(3));
    node.style.visibility = amount > 0 ? 'visible' : 'hidden';
    node.setAttribute('aria-hidden', String(amount === 0));
  }
  return scene.caption;
}
