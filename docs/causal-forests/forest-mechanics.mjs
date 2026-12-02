const clamp = x => Math.max(0, Math.min(1, x));

const scenes = {
  summary: {
    html: String.raw`
      <ol class="randomness-list">
        <li data-step="0"><span class="mechanism-number" aria-hidden="true">1</span><h3>Learn partitions honestly</h3><p>Randomize rows and candidate covariates. One sample chooses the splits; a separate sample supplies estimation observations.</p></li>
        <li data-step="1"><span class="mechanism-number" aria-hidden="true">2</span><h3>Average observation weights</h3><p>For each prediction point, give equal weight to estimation neighbors within each tree’s leaf, then average across trees.</p></li>
        <li data-step="2"><span class="mechanism-number" aria-hidden="true">3</span><h3>Estimate the local effect</h3><p>Compare forest-weighted treated and control means. With adjustment, residualize before growing trees and estimate a weighted regression slope.</p></li>
      </ol>`,
    caption: 'A simple interaction can hide from the first split. Sample size and tree-growth settings matter.'
  },
  randomness: {
    html: String.raw`
      <ol class="randomness-list">
        <li data-step="0"><span class="mechanism-number" aria-hidden="true">1</span><h3>Random subsamples</h3><p>Draw 1,200 of 2,400 rows without replacement. This fit draws 200 half-samples, each shared by a pair of trees.</p></li>
        <li data-step="1"><span class="mechanism-number" aria-hidden="true">2</span><h3>New honesty splits</h3><p>For each tree, randomly assign 600 rows to choose splits and 600 to estimate effects. Redraw these roles even within a pair.</p></li>
        <li data-step="2"><span class="mechanism-number" aria-hidden="true">3</span><h3>Random covariate candidates</h3><p>At every node, draw a Poisson(2) count, cap it at one or two, and randomly select that many covariates.</p></li>
      </ol>
      <p class="mechanics-conclusion">Among the candidates, choose the best valid cutpoint using the splitting sample.</p>`,
    caption: 'GRF uses subsampling without replacement; ordinary bootstrap bagging samples with replacement.'
  },
  weights: {
    html: String.raw`
      <div class="neighbor-definition">
        <p><span data-math="\mathcal E_b"></span>: tree <span data-math="b"></span>’s estimation sample. <span data-math="L_b(x)"></span>: its leaf containing <span data-math="x"></span>.</p>
        <div class="mechanics-math neighbor-set" data-display data-math="\mathcal N_b(x)=\{i\in\mathcal E_b:X_i\in L_b(x)\}"></div>
      </div>
      <div class="weight-equations">
        <section class="weight-step" data-step="0">
          <h3>One tree</h3>
          <div class="mechanics-math" data-display data-math="w_{bi}(x)=\frac{\mathbf 1\{i\in\mathcal N_b(x)\}}{|\mathcal N_b(x)|}"></div>
          <p>Equal weight for every estimation neighbor in the same leaf; zero for all other rows.</p>
        </section>
        <section class="weight-step" data-step="1">
          <h3>The forest</h3>
          <div class="mechanics-math" data-display data-math="\alpha_i(x)=\frac{1}{B}\sum_{b=1}^{B}w_{bi}(x)"></div>
          <p>Average each observation’s weight over all <span data-math="B=400"></span> trees.</p>
        </section>
      </div>`,
    caption: 'Each tree gives one unit of weight. Smaller leaves give each neighbor more weight; forest weights sum to one.'
  },
  estimate: {
    html: String.raw`
      <div class="arm-equations">
        <section data-step="0">
          <h3>Treated observations</h3>
          <div class="mechanics-math" data-display data-math="\hat\mu_1(x)=\frac{\sum_i\alpha_i(x)W_iY_i}{\sum_i\alpha_i(x)W_i}"></div>
        </section>
        <section data-step="1">
          <h3>Control observations</h3>
          <div class="mechanics-math" data-display data-math="\hat\mu_0(x)=\frac{\sum_i\alpha_i(x)(1-W_i)Y_i}{\sum_i\alpha_i(x)(1-W_i)}"></div>
        </section>
      </div>
      <div class="effect-equation" data-step="2">
        <div class="mechanics-math" data-display data-math="\hat\tau(x)=\hat\mu_1(x)-\hat\mu_0(x)"></div>
        <p>Normalize the same forest weights separately within treatment and control.</p>
      </div>`,
    caption: 'Combine observation weights first, then estimate the effect; this generally differs from averaging tree effects.'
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
  return scene.caption;
}
