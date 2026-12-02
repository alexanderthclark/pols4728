export function loadExperiment(fit) {
  const rows = fit.Y.map((y, i) => ({
    i, y, w: fit.W[i], prior: fit.prior[i], movers: fit.movers[i],
    m: fit.mhat[i], u: y - fit.mhat[i], v: fit.W[i] - 0.5
  }));
  return { rows, trees: fit.trees, predictions: fit.prediction };
}
export const truth = movers => 1.2 + 7.6 / (1 + Math.exp(-(movers - 43) / 6));
export const mean = values => values.reduce((a,b) => a+b, 0) / values.length;
export function lossSummary(rows) {
  const vv = mean(rows.map(d => d.v ** 2));
  const vu = mean(rows.map(d => d.u * d.v));
  const uu = mean(rows.map(d => d.u ** 2));
  return { optimum: vu / vv, loss: slope => uu - 2 * slope * vu + slope ** 2 * vv };
}
export function weightedFit(rows, weights) {
  let vbar=0, ubar=0, total=0;
  rows.forEach((d,i) => {
    const a = weights ? weights[i] : 1;
    vbar += a*d.v; ubar += a*d.u; total += a;
  });
  vbar /= total; ubar /= total;
  let cov=0, variance=0;
  rows.forEach((d,i) => {
    const a = weights ? weights[i] : 1;
    cov += a*(d.u-ubar)*(d.v-vbar);
    variance += a*(d.v-vbar)**2;
  });
  return {slope:cov/variance, cov:cov/total, variance:variance/total, vbar, ubar};
}
export function leafAt(tree, target) {
  const bounds = [[30,80],[5,75]];
  let n=tree.nodes[tree.root];
  while(Array.isArray(n)) {
    const [feature,cut,left,right]=n;
    const goLeft=target[feature]<=cut;
    const axis=bounds[feature];
    if(goLeft) axis[1]=Math.min(axis[1],cut);
    else axis[0]=Math.max(axis[0],cut);
    n=tree.nodes[goLeft?left:right];
  }
  return {ids:n.ids, bounds};
}
export function neighborhood(exp, movers, count) {
  const weights = new Float64Array(exp.rows.length);
  let first;
  for(let b=0;b<count;b++) {
    const leaf=leafAt(exp.trees[b],[55,movers]);
    if(!first) first=leaf;
    for(const id of leaf.ids) weights[id] += 1/(count*leaf.ids.length);
  }
  return {weights, first, support:weights.filter(w=>w>0).length};
}
export function splitsAtRoot(exp) {
  const tree=exp.trees[0], root=tree.nodes[tree.root];
  const estimation=new Set(tree.nodes.flatMap(node=>node.ids??[]));
  const rows=tree.sample.filter(i=>!estimation.has(i)).map(i=>exp.rows[i]);
  const parent=weightedFit(rows);
  const rho=d=>(d.v-parent.vbar)*(d.u-parent.ubar-parent.slope*(d.v-parent.vbar));
  const compare=(feature,cut)=>{
    const left=rows.filter(d=>d[feature]<=cut), right=rows.filter(d=>d[feature]>cut);
    const gain=left.length*right.length/rows.length**2*(mean(left.map(rho))-mean(right.map(rho)))**2;
    return {feature,cut,gain,parent:parent.slope,left:weightedFit(left).slope,right:weightedFit(right).slope,
      nLeft:left.length,nRight:right.length};
  };
  return [compare(["prior","movers"][root[0]],root[1]),compare("prior",55)];
}
