const NS = "http://www.w3.org/2000/svg";
const C = { blue: "#234e70", rust: "#a54f32", ink: "#242424", muted: "#606060", rule: "#767676", pale: "#c7d8e5", zero: "#f7f7f7" };
const clamp = (v, a = 0, b = 1) => Math.max(a, Math.min(b, v));
const smooth = v => { const t = clamp(v); return t * t * (3 - 2 * t); };

function add(parent, tag, attrs = {}, content) {
  const el = document.createElementNS(NS, tag);
  for (const [key, value] of Object.entries(attrs)) el.setAttribute(key, value);
  if (content !== undefined) el.textContent = content;
  parent.append(el);
  return el;
}

function text(parent, x, y, value, options = {}) {
  const { size = 15, anchor = "start", color = C.muted, serif = false, ...attrs } = options;
  return add(parent, "text", {
    x, y, "text-anchor": anchor,
    style: `font:${size}px ${serif ? "LM,Georgia,serif" : "Arial,Helvetica,sans-serif"};fill:${color}`,
    ...attrs
  }, value);
}

function line(parent, x1, y1, x2, y2, options = {}) {
  return add(parent, "line", { x1, y1, x2, y2, stroke: C.rule, "stroke-width": 1, ...options });
}

function edge(parent, from, to, progress, imposed = false) {
  const p = smooth(progress);
  if (p <= 0) return;
  line(parent, from[0], from[1], from[0] + (to[0] - from[0]) * p,
    from[1] + (to[1] - from[1]) * p,
    { stroke: imposed ? C.rust : C.blue, "stroke-width": 2, ...(imposed ? { "stroke-dasharray": "5 4" } : {}) });
}

function circle(parent, x, y, color = C.blue) {
  return add(parent, "circle", { cx: x, cy: y, r: 4, fill: "white", stroke: color, "stroke-width": 1.5 });
}

function surface(parent, x, y, side, progress, mode, font, axisGap = 40) {
  const cell = side / 2;
  const reveal = mode === "truth" ? smooth(progress * 1.8) : 1;
  // The fill is a known population effect, not an estimate or an automatically learned cut.
  for (let ix = 0; ix < 2; ix++) {
    for (let iy = 0; iy < 2; iy++) {
      const value = Number(ix === iy), px = x + ix * cell, py = y + (1 - iy) * cell;
      const visibleWidth = clamp(side * reveal - ix * cell, 0, cell);
      add(parent, "rect", { x: px, y: py, width: cell, height: cell, fill: "white" });
      add(parent, "rect", { x: px, y: py, width: visibleWidth, height: cell, fill: value ? C.pale : C.zero });
      if (visibleWidth > cell * .6) text(parent, px + cell / 2, py + cell / 2 + font * .55, value ? "+1" : "0", {
        size: font * 1.85, anchor: "middle", color: C.blue, serif: true,
        opacity: clamp((visibleWidth / cell - .6) / .4)
      });
    }
  }
  // The frame marks the exact unit-square domain.
  add(parent, "rect", { x, y, width: side, height: side, fill: "none", stroke: C.rule, "stroke-width": 1 });
  for (const tick of [0, .5, 1]) {
    line(parent, x + tick * side, y + side, x + tick * side, y + side + 5);
    text(parent, x + tick * side, y + side + 23, String(tick), { size: font, anchor: "middle" });
    line(parent, x - 5, y + (1 - tick) * side, x, y + (1 - tick) * side);
    text(parent, x - 10, y + (1 - tick) * side + 5, String(tick), { size: font, anchor: "end" });
  }
  text(parent, x + side / 2, y + side + 47, "Voter ideology", { size: font, anchor: "middle" });
  text(parent, x - axisGap, y + side / 2, "Canvasser ideology", {
    size: font, anchor: "middle", transform: `rotate(-90 ${x - axisGap} ${y + side / 2})`
  });
  return { x, y, side };
}

function meanReadouts(parent, box, mode, threshold, font, compact) {
  const { x, y, width, height } = box;
  const names = mode === "scan-x" ? ["Left mean effect", "Right mean effect"] : ["Lower mean effect", "Upper mean effect"];
  const cut = `${mode === "scan-x" ? "Voter" : "Canvasser"} cutoff: ${threshold.toFixed(2)}`;
  text(parent, x + width / 2, y + font, cut, { size: font, anchor: "middle", color: C.rust });
  if (compact) {
    const columns = [x + width * .25, x + width * .75];
    const tight = height < 100;
    names.forEach((name, index) => {
      text(parent, columns[index], y + (tight ? 31 : 44), name, { size: font - 1, anchor: "middle" });
      text(parent, columns[index], y + (tight ? 55 : 76), "+0.5", { size: font * 1.7, anchor: "middle", serif: true, color: C.blue });
    });
    text(parent, x + width / 2, y + Math.min(height - (tight ? 4 : 8), 109), "Population split gain: 0", { size: font, anchor: "middle", color: C.ink });
  } else {
    names.forEach((name, index) => {
      const row = y + 70 + index * 104;
      text(parent, x, row, name, { size: font });
      text(parent, x + width, row + 8, "+0.5", { size: font * 2.4, anchor: "end", serif: true, color: C.blue });
      line(parent, x, row + 29, x + width, row + 29, { stroke: "#dedede" });
    });
    text(parent, x, y + 281, "Population split gain", { size: font });
    text(parent, x + width, y + 289, "0", { size: font * 2.4, anchor: "end", serif: true, color: C.blue });
  }
}

function tree(parent, box, progress, font, compact, narrow = false) {
  const { x, y, width, height } = box;
  const first = clamp(progress / .3), left = clamp((progress - .3) / .3), right = clamp((progress - .6) / .3);
  const root = [x + width / 2, y + (narrow ? 61 : 45)];
  const midY = y + (narrow ? height * .49 : compact ? 96 : height * .49);
  const bottomY = y + (narrow ? height - 40 : compact ? Math.min(height - 40, 181) : height - 55);
  const mids = [[x + width * .25, midY], [x + width * .75, midY]];
  const leaves = [width * .08, width * .40, width * .60, width * .92].map(v => [x + v, bottomY]);
  const splitName = "Canvasser ≤ 0.5";
  text(parent, root[0], y + 12, "Imposed first cut", { size: font, color: C.rust, anchor: "middle" });
  if (narrow) {
    text(parent, root[0], root[1] - 25, "Voter ideology", { size: font, color: C.blue, anchor: "middle" });
    text(parent, root[0], root[1] - 9, "≤ 0.5", { size: font, color: C.blue, anchor: "middle" });
  } else text(parent, root[0], root[1] - 9, "Voter ideology ≤ 0.5", { size: font, color: C.blue, anchor: "middle" });
  circle(parent, ...root, C.rust);
  mids.forEach((mid, index) => {
    edge(parent, root, mid, first, true);
    if (first >= 1) {
      circle(parent, ...mid);
      text(parent, mid[0], mid[1] - 15, "+0.5", { size: font, anchor: "middle", color: C.blue });
      if (narrow) {
        text(parent, mid[0], mid[1] + 23, "Canvasser", { size: font - 1, anchor: "middle" });
        text(parent, mid[0], mid[1] + 39, "≤ 0.5", { size: font - 1, anchor: "middle" });
      } else text(parent, mid[0], mid[1] + 23, splitName, { size: compact ? font - 1 : font, anchor: "middle" });
    }
    const p = index ? right : left;
    for (let branch = 0; branch < 2; branch++) {
      const leafIndex = 2 * index + branch, leaf = leaves[leafIndex];
      edge(parent, [mid[0], mid[1] + (narrow ? 47 : 31)], leaf, p);
      if (p >= 1) {
        circle(parent, ...leaf);
        text(parent, leaf[0], leaf[1] + 28, ["+1", "0", "0", "+1"][leafIndex], {
          size: font * 1.45, anchor: "middle", serif: true, color: C.blue
        });
      }
    }
  });
}

/**
 * Draw an analytic population example; no depicted cut is claimed to be fitted.
 * The caller owns clearing the SVG, its viewBox, scroll timing, and reduced-motion state.
 * Returns the caption for the current completed or intermediate state.
 */
export function drawCheckerboard(svg, width, height, progress, mode = "truth") {
  if (!["truth", "scan-x", "scan-y", "recurse"].includes(mode)) throw new Error(`Unknown checkerboard mode: ${mode}`);
  const p = clamp(progress), compact = width < 680, font = compact ? 14 : 17;
  const narrowTree = compact && height < 420 && mode === "recurse";
  const root = add(svg, "g", { "data-checkerboard-mode": mode });
  const reserve = mode === "truth" ? 70 : mode === "recurse" ? 295 : 185;
  const side = narrowTree ? width * .5 - 56 : compact ? Math.max(110, Math.min(width - 90, height - reserve)) : Math.min(width * .46 - 70, height - 100, 380);
  const plotX = narrowTree ? 46 : compact ? (width - side) / 2 + 10 : 64;
  const plotY = narrowTree ? (height - side - 47) / 2 : compact ? 18 : (height - side - 60) / 2;
  const square = surface(root, plotX, plotY, side, p, mode, font, narrowTree ? 32 : 40);
  const panel = narrowTree
    ? { x: width * .5 + 1, y: 12, width: width * .5 - 5, height: height - 24 }
    : compact
    ? { x: 8, y: plotY + side + 69, width: width - 16, height: height - plotY - side - 69 }
    : { x: width * .55, y: Math.max(18, (height - 340) / 2), width: width * .40, height: height - Math.max(18, (height - 340) / 2) };

  if (mode === "truth") {
    if (!compact) {
      text(root, panel.x, panel.y + 82, "Same broad ideological camp", { size: font });
      text(root, panel.x, panel.y + 126, "+1 point", { size: font * 2.2, serif: true, color: C.blue });
      text(root, panel.x, panel.y + 207, "Opposite camps", { size: font });
      text(root, panel.x, panel.y + 251, "0 points", { size: font * 2.2, serif: true, color: C.blue });
    }
    return "Simulated CATE in intention-to-vote score points. Both ideologies are independent and uniform on 0–1.";
  }

  if (mode === "scan-x" || mode === "scan-y") {
    const threshold = .10 + .80 * smooth(p);
    if (mode === "scan-x") {
      const cutX = square.x + threshold * side;
      line(root, cutX, square.y - 8, cutX, square.y + side, { stroke: C.rust, "stroke-width": 2.5, "stroke-dasharray": "6 4" });
      add(root, "path", { d: `M ${cutX - 5} ${square.y - 13} L ${cutX + 5} ${square.y - 13} L ${cutX} ${square.y - 7} Z`, fill: C.rust });
    } else {
      const cutY = square.y + (1 - threshold) * side;
      line(root, square.x, cutY, square.x + side + 8, cutY, { stroke: C.rust, "stroke-width": 2.5, "stroke-dasharray": "6 4" });
      add(root, "path", { d: `M ${square.x + side + 13} ${cutY - 5} L ${square.x + side + 13} ${cutY + 5} L ${square.x + side + 7} ${cutY} Z`, fill: C.rust });
    }
    meanReadouts(root, panel, mode, threshold, font, compact);
    return "Every candidate cut has mean effect +0.5 on both sides. These are population values under independent uniform covariates.";
  }

  const first = smooth(p / .3), left = smooth((p - .3) / .3), right = smooth((p - .6) / .3);
  line(root, square.x + side / 2, square.y + side, square.x + side / 2, square.y + side * (1 - first), {
    stroke: C.rust, "stroke-width": 3, "stroke-dasharray": "6 4"
  });
  if (left > 0) line(root, square.x, square.y + side / 2, square.x + side * .5 * left, square.y + side / 2, { stroke: C.blue, "stroke-width": 3 });
  if (right > 0) line(root, square.x + side / 2, square.y + side / 2, square.x + side * (.5 + .5 * right), square.y + side / 2, { stroke: C.blue, "stroke-width": 3 });
  tree(root, panel, p, font, compact, narrowTree);
  return "The first cut is imposed for this demonstration. A depth-two tree represents the truth exactly; greedy split selection has no population signal at the root.";
}
