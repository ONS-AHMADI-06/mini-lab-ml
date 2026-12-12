/* =====================================================================
   Module COMBINAISON : tous les classifieurs sur les mêmes données
===================================================================== */
(() => {
const { C, CL, f2, clamp, rng, classif, regionImg, drawRegion, bg, frame, dot, line, pill, text, solve, rgba } = LAB;

// ----- les modèles (versions compactes des modules) -----
function logistic(tr) {
  let w = [0, 0, 0]; const sg = z => 1 / (1 + Math.exp(-z));
  for (let t = 0; t < 600; t++) { const g = [0, 0, 0]; tr.forEach(p => { const e = sg(w[0] + w[1] * p.x[0] + w[2] * p.x[1]) - p.y; g[0] += e; g[1] += e * p.x[0]; g[2] += e * p.x[1]; }); w = w.map((v, i) => v - 1.5 * g[i] / tr.length); }
  return x => { const p = sg(w[0] + w[1] * x[0] + w[2] * x[1]); return { k: p > .5 ? 1 : 0, s: Math.abs(p - .5) * 2 }; };
}
function knn(tr, k = 7) {
  return x => { const d = tr.map(p => [(p.x[0] - x[0]) ** 2 + (p.x[1] - x[1]) ** 2, p.y]).sort((a, b) => a[0] - b[0]).slice(0, k); const v = [0, 0]; d.forEach(([, y]) => v[y]++); return { k: v[1] > v[0] ? 1 : 0, s: Math.abs(v[1] - v[0]) / k }; };
}
function tree(tr, depth = 5) {
  const gini = s => { const p = s.filter(i => tr[i].y).length / (s.length || 1); return 1 - p * p - (1 - p) ** 2; };
  const grow = (s, d) => { const p = s.filter(i => tr[i].y).length / s.length; if (d === 0 || p === 0 || p === 1 || s.length < 6) return { leaf: p };
    let best = null; for (const f of [0, 1]) { const o = [...s].sort((a, b) => tr[a].x[f] - tr[b].x[f]);
      for (let j = 2; j < o.length - 2; j++) { const L = o.slice(0, j), R = o.slice(j), g = (L.length * gini(L) + R.length * gini(R)) / o.length; if (!best || g < best.g) best = { f, t: (tr[o[j - 1]].x[f] + tr[o[j]].x[f]) / 2, g, L, R }; } }
    return best ? { f: best.f, t: best.t, l: grow(best.L, d - 1), r: grow(best.R, d - 1) } : { leaf: p }; };
  const root = grow(tr.map((_, i) => i), depth);
  return x => { let n = root; while (n.leaf === undefined) n = x[n.f] <= n.t ? n.l : n.r; return { k: n.leaf > .5 ? 1 : 0, s: Math.abs(n.leaf - .5) * 2 }; };
}
function svmRbf(tr, g = 5) {
  const K = (a, b) => Math.exp(-g * ((a[0] - b[0]) ** 2 + (a[1] - b[1]) ** 2)), Y = tr.map(p => p.y ? 1 : -1);
  const M = tr.map(a => tr.map(b => K(a.x, b.x))); M.forEach((r, i) => r[i] += .3);
  const al = solve(M, Y);
  return x => { const v = tr.reduce((s, p, i) => s + al[i] * K(p.x, x), 0); return { k: v > 0 ? 1 : 0, s: Math.min(1, Math.abs(v)) }; };
}
function mlp(tr, H = 10, seed = 2) {
  const r = rng(seed), W1 = Array.from({ length: H }, () => [r() * 2 - 1, r() * 2 - 1]), b1 = Array(H).fill(0).map(() => r() - .5), W2 = Array.from({ length: H }, () => r() * 2 - 1); let b2 = 0;
  const sg = z => 1 / (1 + Math.exp(-z)), lr = .6;
  const fwd = x => { const a = W1.map((w, j) => Math.tanh(w[0] * x[0] + w[1] * x[1] + b1[j])); return { a, y: sg(a.reduce((s, v, j) => s + v * W2[j], b2)) }; };
  for (let ep = 0; ep < 1500; ep++) {
    const gW1 = W1.map(() => [0, 0]), gb1 = Array(H).fill(0), gW2 = Array(H).fill(0); let gb2 = 0;
    tr.forEach(p => { const { a, y } = fwd(p.x), d = y - p.y; gb2 += d; a.forEach((v, j) => { gW2[j] += d * v; const dh = d * W2[j] * (1 - v * v); gb1[j] += dh; gW1[j][0] += dh * p.x[0]; gW1[j][1] += dh * p.x[1]; }); });
    const n = tr.length; b2 -= lr * gb2 / n; for (let j = 0; j < H; j++) { W2[j] -= lr * gW2[j] / n; b1[j] -= lr * gb1[j] / n; W1[j][0] -= lr * gW1[j][0] / n; W1[j][1] -= lr * gW1[j][1] / n; }
  }
  return x => { const y = fwd(x).y; return { k: y > .5 ? 1 : 0, s: Math.abs(y - .5) * 2 }; };
}
const MODELS = [
  ['Régression logistique', logistic, C.amber, 'Frontière toujours <b>droite</b> : rapide et simple, mais incapable de suivre des formes courbes.'],
  ['KNN (k = 7)', knn, C.cyan, 'Frontière <b>irrégulière</b> qui suit localement les points : vote des 7 voisins.'],
  ['Arbre de décision', tree, C.lime, 'Frontière en <b>escalier</b> (rectangles) : des questions « x ≤ seuil ? » successives.'],
  ['SVM noyau RBF', svmRbf, C.pink, 'Frontière <b>lisse et courbe</b> grâce au noyau : des bosses d\'influence autour des points.'],
  ['Réseau de neurones', mlp, C.violet, 'Frontière <b>souple</b> : chaque neurone caché apprend une droite, la sortie les combine.'],
];

LAB.register({
  id: 'compare', title: 'Comparaison des algorithmes de classification', short: 'Comparaison classification', pill: '⚖ Comparaison', family: 'Supervisé · Classification · Bilan',
  phases: [['Données', C.cyan], ['Entraînement', C.amber], ['Classement', C.lime]],
  legend: [[C.cyan, 'classe A'], [C.pink, 'classe B'], ['#17183b', 'points de test (contour foncé)']],
  params: [
    { id: 'ds', label: 'Données', type: 'select', value: 'moons', options: [['moons', 'Lunes'], ['circles', 'Cercles'], ['xor', 'XOR (4 coins)'], ['blobs', 'Deux groupes'], ['lin', 'Linéaire']] },
    { id: 'noise', label: 'Bruit', type: 'range', min: 0, max: .6, step: .05, value: .2 },
    { id: 'n', label: 'Nombre de points', type: 'range', min: 60, max: 200, step: 20, value: 140 },
  ],
  build(P) {
    const all = classif(P.ds, P.n, 8, P.noise), tr = all.filter((_, i) => i % 10 < 7), te = all.filter((_, i) => i % 10 >= 7);
    const res = MODELS.map(([name, fn, col, desc]) => {
      const t0 = performance.now(), pr = fn(tr), ms = performance.now() - t0;
      const acc = s => s.filter(p => pr(p.x).k === p.y).length / s.length;
      return { name, col, desc, img: regionImg((x, y) => pr([x, y]), [-1, 1], [-1, 1], 48, .6), tr: acc(tr), te: acc(te), ms };
    });
    const rank = [...res].sort((a, b) => b.te - a.te);
    const steps = [{ ph: 0, t: 'Les mêmes données pour tous', m: -1, h: `Pour comparer équitablement, chaque algorithme reçoit <b>exactement les mêmes données</b>. On garde 30 % des points de côté (contour foncé) pour le <b>test</b>.`, f: `${tr.length} points d'entraînement &nbsp; ${te.length} points de test` },
      ...res.map((r, j) => ({ ph: 1, t: r.name, m: j, dur: 1400, h: r.desc, f: `Précision entraînement = <b>${Math.round(r.tr * 100)} %</b> &nbsp; Précision test = <b>${Math.round(r.te * 100)} %</b>` })),
      { ph: 2, t: `Le gagnant : ${rank[0].name}`, m: 99, h: `Sur ces données, le meilleur score de <b>test</b> revient à <b>${rank[0].name}</b>. Il n'y a pas d'algorithme meilleur partout : changez les données pour voir le classement changer (sur « Linéaire », la régression logistique suffit !).`, f: rank.map((r, i) => `${i + 1}. ${r.name} : <b>${Math.round(r.te * 100)} %</b>`).join('<br>') }];
    return { steps, tr, te, res, rank };
  },
  draw(c, W, H, k) {
    const { M, st, e } = k; bg(c, W, H);
    const cols = W / H > 1.05 ? 3 : 2, rows = Math.ceil(6 / cols), gw = (W - 20) / cols, gh = (H - 20) / rows;
    for (let i = 0; i < 6; i++) {
      const gx = 10 + (i % cols) * gw, gy = 10 + Math.floor(i / cols) * gh, s = Math.min(gw, gh - 26) - 16;
      const F = frame(s, s, [-1, 1], [-1, 1], 0); const ox = gx + (gw - s) / 2, oy = gy + 26;
      const G = { ...F, X: v => ox + F.X(v), Y: v => oy + F.Y(v), x0: ox, x1: ox + s, y0: oy, y1: oy + s };
      const j = i - 1, r = j >= 0 ? M.res[j] : null, on = st.m === j || (st.m === 99 && r === M.rank[0]), shown = j < 0 || st.m === 99 || j < st.m || (j === st.m);
      if (r && shown) drawRegion(c, G, r.img, j === st.m ? e : 1);
      c.save(); c.strokeStyle = on ? (r ? r.col : C.cyan) : '#d9d3f3'; c.lineWidth = on ? 3 : 1.2;
      c.beginPath(); c.roundRect(G.x0, G.y0, s, s, 14); c.stroke(); c.restore();
      text(c, r ? r.name : 'Données', ox, gy + 12, r ? r.col : C.cyan, '800 13px Outfit,Inter,sans-serif', 'left');
      if (r && shown && (j < st.m || st.m === 99 || (j === st.m && e > .8))) pill(c, ox + s - 4, oy + 16, `${Math.round(r.te * 100)} %`, r.col, { align: 'right' });
      const rr = Math.max(2.5, s / 70);
      M.tr.forEach(p => dot(c, G.X(p.x[0]), G.Y(p.x[1]), rr, CL[p.y], { glow: 4, ringW: 1 }));
      M.te.forEach(p => dot(c, G.X(p.x[0]), G.Y(p.x[1]), rr + .5, CL[p.y], { glow: 4, ring: '#17183b', ringW: 1.6 }));
      if (r && !shown) text(c, '?', ox + s / 2, oy + s / 2, '#c4b5fd', '800 42px Outfit,Inter,sans-serif');
    }
  },
  mini(c, W, H, k) {
    const { M, st, e } = k; c.clearRect(0, 0, W, H);
    text(c, 'Précision sur les données de test', 4, 8, C.mut, '600 12px Inter,sans-serif', 'left');
    const list = st.m === 99 ? M.rank : M.res; const rowH = Math.min(24, (H - 24) / list.length);
    list.forEach((r, i) => { const j = M.res.indexOf(r), show = st.m === 99 || j < st.m || (j === st.m), y = 28 + i * rowH, w = (W - 150) * r.te * (j === st.m ? e : 1);
      text(c, r.name, 4, y, show ? C.ink : C.mut, '600 11px Inter,sans-serif', 'left'); if (!show) return;
      c.save(); c.fillStyle = r.col; c.fillRect(126, y - 7, w, 14); c.restore(); text(c, `${Math.round(r.te * 100)} %`, 140 + w, y, r.col, '700 11px Inter,sans-serif', 'left'); });
  },
  stats(k) { const { M, st } = k, r = st.m >= 0 && st.m < 99 ? M.res[st.m] : st.m === 99 ? M.rank[0] : null;
    return [['Modèles', st.m === 99 ? 5 : Math.max(0, st.m + 1)], ['Test', r ? Math.round(r.te * 100) + ' %' : '–'], ['Entraînement', r ? Math.round(r.tr * 100) + ' %' : '–', C.lime]]; },
});
})();
