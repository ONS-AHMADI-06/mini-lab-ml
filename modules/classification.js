/* =====================================================================
   Modules de CLASSIFICATION : KNN, arbre de décision, SVM
===================================================================== */
(() => {
const { C, CL, sub, f2, clamp, lerp, ease, rng, classif, regionImg, drawRegion, box, star, bg, frame, dot, line, pill, text, curve, rgba, solve } = LAB;
const DS = [['blobs', 'Deux groupes'], ['moons', 'Lunes'], ['circles', 'Cercles'], ['xor', 'XOR (4 coins)'], ['three', 'Trois classes']];
const NAMES = ['A', 'B', 'C'];
const sq = (W, H) => frame(W, H, [-1, 1], [-1, 1], 30, true);

/* ---------------------------------------------------------------
   KNN — K plus proches voisins
--------------------------------------------------------------- */
LAB.register({
  id: 'knn', title: 'KNN — k plus proches voisins', short: 'KNN', family: 'Supervisé · Classification',
  phases: [['Données', C.cyan], ['Distances', C.violet], ['k voisins', C.amber], ['Vote', C.pink], ['Frontière', C.lime]],
  legend: [[C.cyan, 'classe A'], [C.pink, 'classe B'], [C.lime, 'classe C'], [C.amber, 'point à classer ★']],
  hint: 'Cliquez dans la scène pour placer un nouveau point à classer.',
  q: [.12, .08],
  params: [
    { id: 'k', label: 'Nombre de voisins k', type: 'range', min: 1, max: 25, step: 1, value: 5 },
    { id: 'metric', label: 'Distance', type: 'select', value: 'euc', options: [['euc', 'Euclidienne'], ['man', 'Manhattan']] },
    { id: 'ds', label: 'Données', type: 'select', value: 'three', options: DS },
    { id: 'n', label: 'Nombre de points', type: 'range', min: 30, max: 160, step: 10, value: 90 },
    { id: 'seed', label: 'Tirage', type: 'select', value: 1, options: [[1, 'A'], [2, 'B'], [3, 'C']] },
  ],
  click(x, y, W, H) { const F = sq(W, H); this.q = [clamp(F.ix(x), -.98, .98), clamp(F.iy(y), -.98, .98)]; return 1; },
  build(P) {
    const pts = classif(P.ds, P.n, P.seed, .2), q = this.q, K = Math.max(...pts.map(p => p.y)) + 1;
    const dist = P.metric === 'euc' ? (a, b) => Math.hypot(a[0] - b[0], a[1] - b[1]) : (a, b) => Math.abs(a[0] - b[0]) + Math.abs(a[1] - b[1]);
    const predict = (x, k, skip = -1) => {
      const d = []; pts.forEach((p, i) => { if (i !== skip) d.push([dist(p.x, x), p.y]); }); d.sort((a, b) => a[0] - b[0]);
      const v = Array(K).fill(0); d.slice(0, k).forEach(([, y]) => v[y]++);
      const m = Math.max(...v), win = v.indexOf(m), ties = v.filter(c => c === m).length;
      return { k: ties > 1 ? d[0][1] : win, s: m / k, v };
    };
    const sorted = pts.map((p, i) => ({ i, d: dist(p.x, q), y: p.y })).sort((a, b) => a.d - b.d);
    const nb = sorted.slice(0, P.k), res = predict(q, P.k), r = sorted[P.k - 1].d;
    const loo = Array.from({ length: 25 }, (_, j) => pts.filter((p, i) => predict(p.x, j + 1, i).k === p.y).length / pts.length);
    const img = regionImg((x, y) => predict([x, y], P.k), [-1, 1], [-1, 1], 56, .55);
    const fmt = P.metric === 'euc' ? 'd = √((x₁−q₁)² + (x₂−q₂)²)' : 'd = |x₁−q₁| + |x₂−q₂|';
    const n0 = pts[sorted[0].i];
    const steps = [
      { ph: 0, t: "Les données d'entraînement", show: 0, h: `Des points dont on connaît déjà la classe. <b>KNN n'apprend rien à l'avance</b> : il garde simplement toutes les données en mémoire (on dit que c'est un algorithme « paresseux »).`, f: `${pts.length} points, ${K} classes` },
      { ph: 0, t: 'Un nouveau point arrive', show: 1, h: `On veut connaître la classe du point ★. Idée de KNN : <b>« dis-moi qui sont tes voisins, je te dirai qui tu es »</b>.`, f: `q = (${f2(q[0])}, ${f2(q[1])}) &nbsp;→ classe ?` },
      { ph: 1, t: 'Calcul de toutes les distances', show: 2, dur: 1800, h: `On mesure la distance entre ★ et <b>chacun</b> des ${pts.length} points d'entraînement.`, f: `${fmt}<br>exemple, le plus proche : (${f2(n0.x[0])}, ${f2(n0.x[1])}) → d = <b>${f2(sorted[0].d, 3)}</b>` },
      { ph: 1, t: 'Tri par distance', show: 3, h: `On classe les points du plus proche au plus éloigné (barres dans le panneau).`, f: sorted.slice(0, 4).map((s, j) => `${j + 1}. d = <b>${f2(s.d, 3)}</b> (classe ${NAMES[s.y]})`).join('<br>') },
      { ph: 2, t: `On garde les k = ${P.k} plus proches`, show: 4, h: `Le cercle s'agrandit jusqu'au ${P.k}${P.k === 1 ? 'er' : 'e'} voisin. Seuls ces voisins vont voter.`, f: `rayon = distance du ${P.k}${P.k === 1 ? 'er' : 'e'} voisin = <b>${f2(r, 3)}</b>` },
      { ph: 3, t: 'Le vote', show: 5, h: `Chaque voisin vote pour sa classe. La classe <b>majoritaire</b> gagne : ★ est classé <b style="color:${CL[res.k]}">${NAMES[res.k]}</b>.`, f: res.v.map((c, j) => `classe ${NAMES[j]} : <b>${c}</b> vote${c > 1 ? 's' : ''}`).join(' &nbsp; ') + `<br>→ prédiction : <b>${NAMES[res.k]}</b> (confiance ${Math.round(res.s * 100)} %)` },
      { ph: 4, t: 'Frontière de décision', show: 6, h: `En répétant ce vote pour <b>chaque position</b> du plan, on obtient les zones de chaque classe. Petit k → frontière irrégulière (sur-apprentissage) ; grand k → frontière lisse. <b>Cliquez</b> pour tester un autre point.`, f: `Précision (validation « un contre tous ») pour k = ${P.k} : <b>${Math.round(loo[P.k - 1] * 100)} %</b>` },
    ];
    return { steps, pts, q, sorted, nb, res, r, img, loo, K, metric: P.metric, k: P.k };
  },
  draw(c, W, H, k) {
    const { M, st, e, now } = k, F = sq(W, H), s = st.show; bg(c, W, H);
    if (s >= 6) drawRegion(c, F, M.img, e);
    box(c, F);
    const Q = [F.X(M.q[0]), F.Y(M.q[1])], nbSet = new Set(M.nb.map(n => n.i));
    if (s === 2 || s === 3) M.sorted.forEach((o, j) => {
      const t = s === 2 ? clamp(e * M.sorted.length - j * .6, 0, 1) : 1, p = M.pts[o.i];
      if (t > 0) line(c, Q[0], Q[1], lerp(Q[0], F.X(p.x[0]), t), lerp(Q[1], F.Y(p.x[1]), t), C.violet, 1, { alpha: s === 3 ? (j < M.k ? .9 : .15) : .35 });
    });
    if (s >= 4) {
      const rr = M.r * (F.x1 - F.x0) / 2 * (s === 4 ? e : 1);
      c.save(); c.strokeStyle = C.amber; c.lineWidth = 2; c.setLineDash([6, 5]); c.fillStyle = rgba(C.amber, .07);
      c.beginPath(); if (M.metric === 'euc') c.arc(Q[0], Q[1], rr, 0, 7); else { c.moveTo(Q[0], Q[1] - rr); c.lineTo(Q[0] + rr, Q[1]); c.lineTo(Q[0], Q[1] + rr); c.lineTo(Q[0] - rr, Q[1]); c.closePath(); }
      c.fill(); c.stroke(); c.restore();
      M.nb.forEach(o => { const p = M.pts[o.i]; line(c, Q[0], Q[1], F.X(p.x[0]), F.Y(p.x[1]), CL[p.y], 2.2, { glow: 10, alpha: s === 4 ? e : 1 }); });
    }
    M.pts.forEach((p, i) => {
      const hot = s >= 4 && nbSet.has(i), dim = s >= 4 && !hot && s < 6;
      dot(c, F.X(p.x[0]), F.Y(p.x[1]), hot ? 7.5 : 5, CL[p.y], { glow: hot ? 20 : 8, alpha: dim ? .3 : 1, ring: hot ? C.ink : '#fff', ringW: hot ? 2.2 : 1.6 });
    });
    if (s >= 4 && M.nb.length <= 9 && !LAB.pres) M.nb.forEach((o, j) => { const p = M.pts[o.i]; text(c, String(j + 1), F.X(p.x[0]) + 11, F.Y(p.x[1]) - 11, C.ink, '800 11px Inter,sans-serif'); });
    if (s >= 1) {
      const drop = s === 1 ? 1 - ease(Math.min(1, e * 1.3)) : 0, col = s >= 5 ? CL[M.res.k] : C.amber;
      const pr = 14 + 3 * Math.sin(now / 200);
      star(c, Q[0], Q[1] - drop * 120, pr, col);
      if (s === 5) pill(c, Q[0], Q[1] - 32, `classe ${NAMES[M.res.k]}`, col);
    }
  },
  mini(c, W, H, k) {
    const { M, st, e } = k, s = st.show; c.clearRect(0, 0, W, H);
    if (s <= 1) { text(c, 'Rien à entraîner : les données sont mémorisées', 4, 8, C.mut, '600 12px Inter,sans-serif', 'left'); return; }
    if (s <= 4) {
      text(c, 'Distances triées (12 plus proches)', 4, 8, C.mut, '600 12px Inter,sans-serif', 'left');
      const L = M.sorted.slice(0, 12), mx = L[L.length - 1].d, bw = (W - 8) / 12;
      L.forEach((o, j) => { const h = o.d / mx * (H - 40) * (s === 2 ? e : 1), x = 4 + j * bw;
        c.save(); c.globalAlpha = s >= 4 && j >= M.k ? .25 : 1; c.fillStyle = CL[o.y]; c.fillRect(x + 3, H - 14 - h, bw - 6, h); c.restore(); });
      if (s >= 4) { const x = 4 + Math.min(M.k, 12) * bw; line(c, x, 22, x, H - 8, C.amber, 2, { dash: [4, 4], glow: 8 }); text(c, `k = ${M.k}`, x + (M.k >= 11 ? -24 : 24), 28, C.amber, '700 11px Inter,sans-serif'); }
      return;
    }
    if (s === 5) {
      text(c, 'Résultat du vote', 4, 8, C.mut, '600 12px Inter,sans-serif', 'left');
      const mx = Math.max(...M.res.v); M.res.v.forEach((v, j) => { const y = 36 + j * 34, w = v / mx * (W - 110) * e;
        text(c, `classe ${NAMES[j]}`, 4, y, C.ink, '600 12px Inter,sans-serif', 'left');
        c.save(); c.fillStyle = CL[j]; c.fillRect(70, y - 9, w, 18); c.restore(); text(c, String(v), 82 + w, y, CL[j], '800 13px Inter,sans-serif'); });
      return;
    }
    text(c, 'Précision selon k', 4, 8, C.mut, '600 12px Inter,sans-serif', 'left');
    const X = j => 10 + j / 24 * (W - 20), mn = Math.min(...M.loo) - .02, Y = v => H - 10 - (v - mn) / (1 - mn) * (H - 34);
    curve(c, M.loo.map((v, j) => [X(j), Y(v)]), C.lime, 2.4, 10); dot(c, X(M.k - 1), Y(M.loo[M.k - 1]), 6, C.amber, { glow: 14 });
  },
  stats(k) { const { M } = k; return [['k', M.k], ['Prédiction', k.st.show >= 5 ? NAMES[M.res.k] : '?', k.st.show >= 5 ? CL[M.res.k] : C.mut], ['Précision', Math.round(M.loo[M.k - 1] * 100) + ' %', C.lime]]; },
});

/* ---------------------------------------------------------------
   ARBRE DE DÉCISION — construction nœud par nœud (CART, Gini)
--------------------------------------------------------------- */
LAB.register({
  id: 'tree', title: 'Arbre de décision', short: 'Arbre de décision', family: 'Supervisé · Classification',
  phases: [['Données', C.cyan], ['Chercher la question', C.amber], ['Couper', C.violet], ['Feuilles', C.lime], ['Prédire', C.pink]],
  legend: [[C.amber, 'seuil testé'], [C.lime, 'meilleur seuil'], [C.violet, 'coupes de l\'arbre']],
  hint: 'À la dernière étape, cliquez dans le plan pour suivre le chemin d\'un point dans l\'arbre.',
  q: [.35, -.3],
  params: [
    { id: 'depth', label: 'Profondeur maximale', type: 'range', min: 1, max: 5, step: 1, value: 3 },
    { id: 'crit', label: 'Critère', type: 'select', value: 'gini', options: [['gini', 'Gini'], ['ent', 'Entropie']] },
    { id: 'minS', label: 'Points minimum par feuille', type: 'range', min: 1, max: 15, step: 1, value: 3 },
    { id: 'ds', label: 'Données', type: 'select', value: 'three', options: DS },
    { id: 'n', label: 'Nombre de points', type: 'range', min: 40, max: 160, step: 10, value: 80 },
  ],
  click(x, y, W, H) { const F = frame(W * .56, H, [-1, 1], [-1, 1], 30, true); this.q = [clamp(F.ix(x), -.98, .98), clamp(F.iy(y), -.98, .98)]; return 1e9; },
  build(P) {
    const pts = classif(P.ds, P.n, 4, .2), K = Math.max(...pts.map(p => p.y)) + 1;
    const imp = idx => { const cnt = Array(K).fill(0); idx.forEach(i => cnt[pts[i].y]++); const n = idx.length || 1;
      return P.crit === 'gini' ? 1 - cnt.reduce((s, c) => s + (c / n) ** 2, 0) : -cnt.reduce((s, c) => s + (c ? c / n * Math.log2(c / n) : 0), 0); };
    const counts = idx => { const cnt = Array(K).fill(0); idx.forEach(i => cnt[pts[i].y]++); return cnt; };
    const nodes = [];
    function grow(idx, b, depth, path) {
      const cnt = counts(idx), node = { id: nodes.length, idx, b, depth, imp: imp(idx), cnt, cls: cnt.indexOf(Math.max(...cnt)), path };
      nodes.push(node);
      if (depth < P.depth && node.imp > 1e-9 && idx.length >= 2 * P.minS) {
        let best = null; const curves = [[], []];
        for (const f of [0, 1]) {
          const s = [...idx].sort((a, c) => pts[a].x[f] - pts[c].x[f]);
          for (let j = P.minS; j <= s.length - P.minS; j++) {
            const lo = pts[s[j - 1]].x[f], hi = pts[s[j]] ? pts[s[j]].x[f] : lo; if (hi - lo < 1e-9 && j < s.length) continue;
            const t = (lo + hi) / 2, L = s.slice(0, j), R = s.slice(j), g = (L.length * imp(L) + R.length * imp(R)) / s.length;
            curves[f].push([t, g]);
            if (!best || g < best.g - 1e-12) best = { f, t, g, L, R };
          }
        }
        node.curves = curves;
        if (best && best.g < node.imp - 1e-9) {
          node.split = best;
          const bl = { ...b }, br = { ...b };
          if (best.f === 0) { bl.x1 = best.t; br.x0 = best.t; } else { bl.y1 = best.t; br.y0 = best.t; }
          node.kids = [grow(best.L, bl, depth + 1, [...path, node.id]), grow(best.R, br, depth + 1, [...path, node.id])];
        }
      }
      return node;
    }
    grow(pts.map((_, i) => i), { x0: -1, x1: 1, y0: -1, y1: 1 }, 0, []);
    // position des nœuds dans le dessin de l'arbre
    let leafX = 0; const place = n => { if (n.kids) { n.kids.forEach(place); n.px = (n.kids[0].px + n.kids[1].px) / 2; } else n.px = leafX++; };
    place(nodes[0]); const nLeaves = leafX, maxD = Math.max(...nodes.map(n => n.depth));
    const qs = n => `x${sub(n.split.f + 1)} ≤ ${f2(n.split.t)}`;
    const nm = n => n.id === 0 ? 'Racine' : `Nœud ${n.id}`;
    const I = P.crit === 'gini' ? 'Gini' : 'Entropie', If = P.crit === 'gini' ? 'Gini = 1 − Σ pₖ²' : 'H = − Σ pₖ·log₂(pₖ)';
    const steps = [{ ph: 0, t: 'Les données', rev: -1, h: `L'arbre va découper le plan en rectangles en posant des <b>questions simples</b> du type « x${sub(1)} ≤ seuil ? ». Au départ, tous les points sont dans un seul nœud : la <b>racine</b>.`, f: `${pts.length} points &nbsp; ${If} = <b>${f2(nodes[0].imp, 3)}</b>` }];
    const order = [...nodes].sort((a, b) => a.depth - b.depth || a.px - b.px).filter(n => n.split);
    order.forEach(n => {
      steps.push({ ph: 1, t: `${nm(n)} : chercher la meilleure question`, rev: steps.length, node: n.id, scan: true, dur: 2400,
        h: `On teste <b>tous les seuils possibles</b>, d'abord sur x${sub(1)} puis sur x${sub(2)}. Pour chacun, on mesure l'impureté (${I}) des deux groupes obtenus. On garde le seuil qui donne les groupes <b>les plus purs</b>.`,
        f: `${I} du nœud = <b>${f2(n.imp, 3)}</b> &nbsp; (${n.idx.length} points : ${n.cnt.map((c, j) => `${c} ${NAMES[j]}`).join(', ')})` });
      const [L, R] = n.kids;
      steps.push({ ph: 2, t: `${nm(n)} : ${qs(n)} ?`, rev: steps.length, node: n.id, cut: true,
        h: `Meilleure question trouvée. Les points qui répondent <b>oui</b> vont à gauche, les autres à droite. L'impureté baisse : c'est le <b>gain d'information</b>.`,
        f: `${I} pondéré = (${L.idx.length}/${n.idx.length})·${f2(L.imp, 2)} + (${R.idx.length}/${n.idx.length})·${f2(R.imp, 2)} = <b>${f2(n.split.g, 3)}</b><br>Gain = ${f2(n.imp, 3)} − ${f2(n.split.g, 3)} = <b>${f2(n.imp - n.split.g, 3)}</b>` });
    });
    order.forEach(n => n.at = steps.findIndex(s => s.node === n.id && s.cut));
    const leaves = nodes.filter(n => !n.kids);
    const acc = pts.filter(p => { let n = nodes[0]; while (n.kids) n = n.kids[p.x[n.split.f] <= n.split.t ? 0 : 1]; return n.cls === p.y; }).length / pts.length;
    steps.push({ ph: 3, t: 'Les feuilles décident', rev: steps.length, leaves: true, h: `On arrête de couper (profondeur maximale atteinte, ou nœud pur). Chaque <b>feuille</b> prédit la classe <b>majoritaire</b> de ses points.`, f: `${leaves.length} feuilles &nbsp; Précision sur l'entraînement = <b>${Math.round(acc * 100)} %</b>` });
    const q = this.q; let n = nodes[0]; const path = [0];
    while (n.kids) { n = n.kids[q[n.split.f] <= n.split.t ? 0 : 1]; path.push(n.id); }
    const desc = path.slice(0, -1).map(id => { const m = nodes[id]; return `${qs(m)} → <b>${q[m.split.f] <= m.split.t ? 'oui' : 'non'}</b>`; }).join('<br>');
    steps.push({ ph: 4, t: 'Prédire un nouveau point', rev: steps.length, leaves: true, predict: true, dur: 2000, h: `Pour classer un point, on descend l'arbre en répondant aux questions, de la racine jusqu'à une feuille. <b>Cliquez</b> dans le plan pour essayer un autre point.`, f: `${desc || 'aucune question'}<br>→ classe <b>${NAMES[n.cls]}</b>` });
    return { steps, pts, nodes, nLeaves, maxD, q, path, leafCls: n.cls, acc, K, I };
  },
  draw(c, W, H, k) {
    const { M, st, e, now } = k; bg(c, W, H);
    const F = frame(W * .56, H, [-1, 1], [-1, 1], 30, true), cur = st.node !== undefined ? M.nodes[st.node] : null;
    const shown = n => n.split && n.at !== undefined && (n.at < k.i || (n.at === k.i && e > .15));
    const rect = (b, col, a) => { c.save(); c.fillStyle = rgba(col, a); c.fillRect(F.X(b.x0), F.Y(b.y1), F.X(b.x1) - F.X(b.x0), F.Y(b.y0) - F.Y(b.y1)); c.restore(); };
    if (st.leaves) M.nodes.filter(n => !n.kids).forEach(n => rect(n.b, CL[n.cls], .3 * (st.predict ? 1 : e)));
    if (cur) rect(cur.b, C.amber, .08);
    box(c, F);
    // coupes déjà faites
    M.nodes.forEach(n => { if (!shown(n)) return; const { f, t } = n.split, b = n.b, a = n.at === k.i ? e : 1;
      if (f === 0) line(c, F.X(t), F.Y(lerp(b.y0, b.y1, .5 - a / 2)), F.X(t), F.Y(lerp(b.y0, b.y1, .5 + a / 2)), C.violet, 3, { glow: 14 });
      else line(c, F.X(lerp(b.x0, b.x1, .5 - a / 2)), F.Y(t), F.X(lerp(b.x0, b.x1, .5 + a / 2)), F.Y(t), C.violet, 3, { glow: 14 }); });
    // balayage du seuil
    if (st.scan && cur) {
      const f = e < .5 ? 0 : 1, tt = (e < .5 ? e : e - .5) * 2, b = cur.b, cv = cur.curves[f];
      if (cv.length) { const j = Math.min(cv.length - 1, Math.floor(tt * cv.length)), [t, g] = cv[j];
        if (f === 0) line(c, F.X(t), F.Y(b.y0), F.X(t), F.Y(b.y1), C.amber, 2.5, { glow: 12 }); else line(c, F.X(b.x0), F.Y(t), F.X(b.x1), F.Y(t), C.amber, 2.5, { glow: 12 });
        pill(c, f === 0 ? F.X(t) : F.X(b.x1) - 40, f === 0 ? F.Y(b.y1) + 16 : F.Y(t) - 16, `${M.I} = ${f2(g, 3)}`, C.amber); }
      const s = cur.split; if (e > .5 || s.f === 0) { const showB = s.f === 0 ? e > .25 : e > .75;
        if (showB) { if (s.f === 0) line(c, F.X(s.t), F.Y(b.y0), F.X(s.t), F.Y(b.y1), C.lime, 2, { dash: [6, 5], glow: 10 }); else line(c, F.X(b.x0), F.Y(s.t), F.X(b.x1), F.Y(s.t), C.lime, 2, { dash: [6, 5], glow: 10 }); } }
    }
    const inCur = cur ? new Set(cur.idx) : null;
    M.pts.forEach((p, i) => dot(c, F.X(p.x[0]), F.Y(p.x[1]), 5, CL[p.y], { glow: 8, alpha: inCur && !inCur.has(i) ? .25 : 1 }));
    if (st.predict) star(c, F.X(M.q[0]), F.Y(M.q[1]), 13 + 2 * Math.sin(now / 200), CL[M.leafCls]);
    // ---------- dessin de l'arbre ----------
    const x0 = W * .58, x1 = W - 14, rows = M.maxD + 1, y0 = 50, rowH = Math.min(120, (H - 90) / Math.max(1, rows - 1 || 1));
    const bw = Math.min(150, (x1 - x0) / Math.max(1, M.nLeaves) - 8), bh = 54;
    const pos = n => [x0 + (n.px + .5) / M.nLeaves * (x1 - x0), y0 + n.depth * rowH];
    text(c, "L'arbre", x0, 16, C.violet, '800 13px Outfit,Inter,sans-serif', 'left');
    const vis = n => n.id === 0 || shown(M.nodes[n.path[n.path.length - 1]]);
    const pathSet = new Set(st.predict ? M.path : []);
    M.nodes.forEach(n => { if (!n.kids || !shown(n)) return; const [px, py] = pos(n);
      n.kids.forEach((ch, j) => { const [cx, cy] = pos(ch), a = n.at === k.i ? e : 1, on = pathSet.has(ch.id);
        line(c, px, py + bh / 2, lerp(px, cx, a), lerp(py + bh / 2, cy - bh / 2, a), on ? C.pink : C.violet, on ? 3.5 : 1.8, { glow: on ? 14 : 6 });
        if (a > .6) text(c, j ? 'non' : 'oui', (px + cx) / 2 + (j ? 14 : -14), (py + cy) / 2, j ? C.pink : C.lime, '700 10.5px Inter,sans-serif'); }); });
    M.nodes.forEach(n => { if (!vis(n)) return; const [px, py] = pos(n), hot = cur && cur.id === n.id, on = pathSet.has(n.id);
      const leaf = !n.kids || !shown(n), col = leaf && st.leaves ? CL[n.cls] : hot ? C.amber : on ? C.pink : C.violet;
      c.save(); c.fillStyle = leaf && st.leaves ? rgba(col, .12) : '#fff'; c.strokeStyle = col; c.lineWidth = hot || on ? 3 : 2; c.shadowColor = 'rgba(70,60,160,.18)'; c.shadowBlur = 10; c.shadowOffsetY = 3;
      c.beginPath(); c.roundRect(px - bw / 2, py - bh / 2, bw, bh, 10); c.fill(); c.shadowColor = 'transparent'; c.stroke(); c.restore();
      const small = bw < 84;
      text(c, leaf ? (st.leaves ? `→ ${NAMES[n.cls]}` : `${n.idx.length} pts`) : `x${sub(n.split.f + 1)} ≤ ${f2(n.split.t)}`, px, py - 8, leaf && st.leaves ? CL[n.cls] : C.ink, `800 ${small ? 11 : 14}px Inter,sans-serif`);
      // barre de composition des classes
      const tot = n.idx.length; let bx = px - bw / 2 + 8; n.cnt.forEach((cn, j) => { const w = (bw - 16) * cn / tot; c.fillStyle = CL[j]; c.fillRect(bx, py + 7, w, 7); bx += w; });
      if (!small && !LAB.pres) text(c, `${M.I.slice(0, 4)} ${f2(n.imp, 2)} · n=${tot}`, px, py + 22, C.mut, '600 11px Inter,sans-serif');
    });
  },
  mini(c, W, H, k) {
    const { M, st, e, i } = k; c.clearRect(0, 0, W, H);
    let n = st.node !== undefined ? M.nodes[st.node] : null;
    if (!n) { text(c, st.leaves ? `Précision sur l'entraînement : ${Math.round(M.acc * 100)} %` : `${M.I} pondéré selon le seuil`, 4, 8, C.mut, '600 12px Inter,sans-serif', 'left');
      if (st.leaves) { const w = (W - 8) * M.acc; c.save(); c.fillStyle = C.lime; c.fillRect(4, 40, w, 22); c.restore(); }
      return; }
    text(c, `${M.I} pondéré selon le seuil testé`, 4, 8, C.mut, '600 12px Inter,sans-serif', 'left');
    const all = [...n.curves[0], ...n.curves[1]].map(p => p[1]), mx = Math.max(...all, n.imp), mn = Math.min(...all);
    const X = t => 8 + (t + 1) / 2 * (W - 16), Y = g => H - 12 - (g - mn) / (mx - mn || 1) * (H - 40);
    const lim = st.scan ? e : 1;
    [0, 1].forEach(f => { const cv = n.curves[f], upto = f === 0 ? Math.min(1, lim * 2) : Math.max(0, lim * 2 - 1);
      curve(c, cv.slice(0, Math.ceil(cv.length * upto)).map(([t, g]) => [X(t), Y(g)]), f ? C.pink : C.cyan, 2.2, 8); });
    text(c, 'seuil sur x₁', W - 6, 26, C.cyan, '600 11px Inter,sans-serif', 'right'); text(c, 'seuil sur x₂', W - 6, 40, C.pink, '600 11px Inter,sans-serif', 'right');
    if (!st.scan || e > .97) dot(c, X(n.split.t), Y(n.split.g), 6, C.lime, { glow: 16 });
  },
  stats(k) { const { M, i } = k, cuts = M.nodes.filter(n => n.split && n.at !== undefined && n.at <= i).length;
    return [['Coupes', cuts], ['Feuilles', cuts + 1], ['Précision', k.st.leaves ? Math.round(M.acc * 100) + ' %' : '–', C.lime]]; },
});

/* ---------------------------------------------------------------
   SVM — marge maximale et astuce du noyau
--------------------------------------------------------------- */
LAB.register({
  id: 'svm', title: 'SVM — machine à vecteurs de support', short: 'SVM', family: 'Supervisé · Classification',
  phases: [['Données', C.cyan], ['Idée de la marge', C.violet], ['Entraînement', C.amber], ['Vecteurs de support', C.lime], ['Noyau', C.pink]],
  legend: [[C.cyan, 'classe +1'], [C.pink, 'classe −1'], [C.lime, 'frontière'], [C.amber, 'marges']],
  params: [
    { id: 'mode', label: 'Démonstration', type: 'select', value: 'lin', options: [['lin', 'SVM linéaire (marge)'], ['kern', 'Astuce du noyau (cercles)']] },
    { id: 'C', label: 'C (tolérance aux erreurs)', type: 'range', min: -2, max: 2, step: .25, value: 0, fmt: v => f2(10 ** v, v < 0 ? 2 : 1) },
    { id: 'noise', label: 'Chevauchement des classes', type: 'range', min: 0, max: 1, step: .1, value: .1 },
    { id: 'gamma', label: 'γ du noyau RBF', type: 'range', min: .5, max: 20, step: .5, value: 4 },
  ],
  build(P) { return P.mode === 'lin' ? this.lin(P) : this.kern(P); },
  lin(P) {
    const raw = classif('blobs', 70, 3, P.noise), pts = raw.map(p => ({ x: p.x, y: p.y ? 1 : -1 })), n = pts.length, Cc = 10 ** P.C, lam = 1 / (Cc * n);
    let w = [0, 0], b = 0; const hist = [];
    const snap = new Set([1, 2, 3, 5, 8, 13, 21, 34, 55, 90, 150, 250, 400, 600]);
    const evalS = () => { let hinge = 0, viol = 0; pts.forEach(p => { const m = p.y * (w[0] * p.x[0] + w[1] * p.x[1] + b); if (m < 1) { hinge += 1 - m; viol++; } }); return { w: [...w], b, hinge: hinge / n, viol, J: .5 * (w[0] ** 2 + w[1] ** 2) + Cc * hinge }; };
    hist.push({ t: 0, ...evalS() });
    for (let t = 1; t <= 600; t++) {
      const eta = 1 / (lam * (t + 10)); let g0 = 0, g1 = 0, gb = 0;
      pts.forEach(p => { if (p.y * (w[0] * p.x[0] + w[1] * p.x[1] + b) < 1) { g0 += p.y * p.x[0]; g1 += p.y * p.x[1]; gb += p.y; } });
      w = [(1 - eta * lam) * w[0] + eta * g0 / n, (1 - eta * lam) * w[1] + eta * g1 / n]; b += eta * gb / n * .5;
      const nw = Math.hypot(...w), lim = 1 / Math.sqrt(lam); if (nw > lim) { w = w.map(v => v * lim / nw); }
      if (snap.has(t)) hist.push({ t, ...evalS() });
    }
    const L = hist[hist.length - 1], nw = Math.hypot(...L.w), sv = pts.map((p, i) => ({ i, m: p.y * (L.w[0] * p.x[0] + L.w[1] * p.x[1] + L.b) })).filter(o => o.m <= 1.02).map(o => o.i);
    const steps = [
      { ph: 0, t: 'Deux classes à séparer', h: `On veut tracer une frontière qui sépare les points bleus (+1) des points roses (−1).`, f: `${n} points, classes y ∈ {−1, +1}` },
      { ph: 1, t: 'Beaucoup de frontières possibles…', many: true, h: `Plusieurs droites séparent les deux groupes. <b>Laquelle choisir ?</b> Une droite qui frôle les points risque de se tromper sur de nouveaux exemples.`, f: `frontière : w·x + b = 0` },
      { ph: 1, t: 'Idée : la rue la plus large', street: true, h: `Le SVM choisit la frontière qui laisse la <b>marge la plus large</b> possible : une « rue » vide entre les deux classes. Plus la rue est large, plus le modèle généralise bien.`, f: `largeur de la marge = 2 / ‖w‖ &nbsp;→&nbsp; maximiser la marge = minimiser ‖w‖` },
      ...hist.map((h, j) => ({ ph: 2, t: j === 0 ? 'Entraînement : départ' : `Entraînement : itération ${h.t}`, h_: j, dur: j ? 700 : 1000, hold: 250,
        h: j === 0 ? `On part d'une frontière nulle. À chaque itération, les points <b>mal placés ou dans la rue</b> (cerclés de rose) tirent la frontière vers eux, tandis que le terme ½‖w‖² élargit la rue.` : `La frontière se stabilise. Points en violation : <b>${h.viol}</b>.`,
        f: `J = ½‖w‖² + C·Σ max(0, 1 − yᵢ(w·xᵢ + b))<br>= <b>${f2(h.J, 3)}</b> &nbsp; violations : <b>${h.viol}</b>` })),
      { ph: 3, t: 'Les vecteurs de support', h_: hist.length - 1, sv: true, h: `Seuls les points <b>sur le bord de la rue</b> (ou dedans) définissent la frontière : ce sont les <b>vecteurs de support</b>. On pourrait supprimer tous les autres points sans rien changer !`, f: `${sv.length} vecteurs de support sur ${n} points<br>largeur de la marge = 2/‖w‖ = <b>${f2(2 / nw, 3)}</b>` },
      { ph: 3, t: 'Le rôle de C', h_: hist.length - 1, sv: true, h: `<b>C grand</b> : on refuse les erreurs → rue étroite, risque de sur-apprentissage. <b>C petit</b> : on tolère des points dans la rue → rue large, modèle plus robuste. Changez C pour comparer.`, f: `C = <b>${f2(Cc, Cc < 1 ? 2 : 1)}</b> → marge = <b>${f2(2 / nw, 3)}</b>, ${L.viol} points dans la rue` },
    ];
    return { mode: 'lin', steps, pts, hist, sv: new Set(sv) };
  },
  kern(P) {
    const raw = classif('circles', 90, 5, P.noise * .6), pts = raw.map(p => ({ x: p.x, y: p.y ? 1 : -1, z: p.x[0] ** 2 + p.x[1] ** 2 }));
    const zin = Math.max(...pts.filter(p => p.y > 0).map(p => p.z)), zout = Math.min(...pts.filter(p => p.y < 0).map(p => p.z)), z0 = (Math.min(zin, zout) + Math.max(zin, zout)) / 2;
    // SVM linéaire naïf en 2D : échoue
    const npos = pts.filter(p => p.y > 0).length, lacc = Math.max(npos, pts.length - npos) / pts.length;
    // classifieur à noyau RBF (régression ridge à noyau)
    const g = P.gamma, Kf = (a, b) => Math.exp(-g * ((a[0] - b[0]) ** 2 + (a[1] - b[1]) ** 2));
    const Km = pts.map(a => pts.map(b => Kf(a.x, b.x))); Km.forEach((r, i) => r[i] += .05);
    const al = solve(Km, pts.map(p => p.y)), fx = x => pts.reduce((s, p, i) => s + al[i] * Kf(p.x, x), 0);
    const acc = pts.filter(p => Math.sign(fx(p.x)) === p.y).length / pts.length;
    const img = regionImg((x, y) => { const v = fx([x, y]); return { k: v > 0 ? 0 : 1, s: Math.min(1, .35 + Math.abs(v) * .6) }; }, [-1, 1], [-1, 1], 56, .55);
    const circ = regionImg((x, y) => ({ k: x * x + y * y < z0 ? 0 : 1, s: .9 }), [-1, 1], [-1, 1], 64, .5);
    const top = pts.map((p, i) => [Math.abs(al[i]), i]).sort((a, b) => b[0] - a[0]).slice(0, 12).map(o => o[1]);
    const steps = [
      { ph: 0, t: 'Des données non séparables', v: 'flat', h: `Ici, une classe est au <b>centre</b> et l'autre l'<b>entoure</b>. Aucune droite ne peut les séparer.`, f: `${pts.length} points` },
      { ph: 1, t: 'Une droite échoue', v: 'flat', fail: true, h: `Quelle que soit la droite, elle coupe les deux classes en morceaux. Le meilleur SVM linéaire ne fait guère mieux que le hasard.`, f: `précision d'une droite ≈ <b>${Math.round(lacc * 100)} %</b>` },
      { ph: 4, t: 'Astuce : ajouter une dimension', v: 'lift', dur: 2200, h: `On calcule une nouvelle variable <b>z = x₁² + x₂²</b> (distance au centre au carré). Les points du centre restent en bas, ceux de l'extérieur <b>montent</b>.`, f: `φ(x₁, x₂) = (x₁, x₂, x₁² + x₂²)` },
      { ph: 4, t: 'En 3D, un plan suffit !', v: 'plane', dur: 1600, h: `Dans ce nouvel espace, un simple <b>plan horizontal</b> sépare parfaitement les deux classes : le problème est devenu <b>linéaire</b>.`, f: `plan : z = <b>${f2(z0, 3)}</b>` },
      { ph: 4, t: 'Retour en 2D : un cercle', v: 'back', dur: 1600, h: `Projeté dans le plan d'origine, ce plan devient un <b>cercle</b>. Le SVM a tracé une frontière courbe en restant linéaire dans l'espace transformé.`, f: `x₁² + x₂² = ${f2(z0, 3)} &nbsp;→ rayon = <b>${f2(Math.sqrt(z0), 3)}</b>` },
      { ph: 4, t: 'Le noyau RBF', v: 'rbf', dur: 1500, h: `En pratique, on n'écrit pas φ : on utilise une <b>fonction noyau</b> qui mesure la ressemblance entre deux points. Avec le noyau RBF, chaque point crée une « bosse » d'influence (points entourés = les plus influents). <b>γ</b> règle la largeur des bosses.`, f: `K(x, x′) = exp(−γ·‖x − x′‖²) &nbsp; γ = <b>${f2(g, 1)}</b><br>précision = <b>${Math.round(acc * 100)} %</b>` },
    ];
    return { mode: 'kern', steps, pts, z0, img, circ, top: new Set(top), acc };
  },
  draw(c, W, H, k) {
    const { M, st, e, now } = k; bg(c, W, H);
    if (M.mode === 'kern') return this.drawK(c, W, H, k);
    const F = sq(W, H); box(c, F);
    const clip = () => { c.beginPath(); c.roundRect(F.x0, F.y0, F.x1 - F.x0, F.y1 - F.y0, 14); c.clip(); };
    const L = M.hist[M.hist.length - 1];
    const drawLine = (w, b, off, col, wd, o) => { // w·x + b = off
      if (Math.abs(w[1]) > Math.abs(w[0])) { const y = x => (off - b - w[0] * x) / w[1]; line(c, F.X(-1.2), F.Y(y(-1.2)), F.X(1.2), F.Y(y(1.2)), col, wd, o); }
      else { const x = y => (off - b - w[1] * y) / (w[0] || 1e-9); line(c, F.X(x(-1.2)), F.Y(-1.2), F.X(x(1.2)), F.Y(1.2), col, wd, o); } };
    c.save(); clip();
    if (st.many) { const r = rng(9); for (let j = 0; j < 7; j++) { const a = .3 + r() * 1.1, ww = [Math.cos(a + 1.2), Math.sin(a + 1.2)], bb = (r() - .5) * .25;
      drawLine(ww, bb, 0, [C.violet, C.amber, C.lime, '#60a5fa'][j % 4], 2, { glow: 8, alpha: clamp(e * 7 - j, 0, 1) * .85 }); } }
    let h = null;
    if (st.street) h = L;
    if (st.h_ !== undefined) { const a = M.hist[Math.max(0, st.h_ - 1)], bh = M.hist[st.h_], t = st.h_ === 0 || st.sv ? 1 : e;
      h = { w: [lerp(a.w[0], bh.w[0], t), lerp(a.w[1], bh.w[1], t)], b: lerp(a.b, bh.b, t) }; }
    if (h && Math.hypot(...h.w) > 1e-6) {
      const sc = st.street ? e : 1;
      // rue (zone entre les marges)
      c.save(); c.globalAlpha = .12 * sc; c.fillStyle = C.amber;
      const pts = []; for (const off of [-1, 1]) for (const s of off < 0 ? [-1.3, 1.3] : [1.3, -1.3]) {
        if (Math.abs(h.w[1]) > Math.abs(h.w[0])) pts.push([F.X(s), F.Y((off - h.b - h.w[0] * s) / h.w[1])]); else pts.push([F.X((off - h.b - h.w[1] * s) / h.w[0]), F.Y(s)]); }
      c.beginPath(); pts.forEach(([x, y], i) => i ? c.lineTo(x, y) : c.moveTo(x, y)); c.closePath(); c.fill(); c.restore();
      drawLine(h.w, h.b, 1, C.amber, 1.8, { dash: [7, 6], glow: 8, alpha: sc }); drawLine(h.w, h.b, -1, C.amber, 1.8, { dash: [7, 6], glow: 8, alpha: sc });
      drawLine(h.w, h.b, 0, C.lime, 3.5, { glow: 16, alpha: sc });
    }
    c.restore();
    M.pts.forEach((p, i) => {
      const m = h ? p.y * (h.w[0] * p.x[0] + h.w[1] * p.x[1] + h.b) : 2, viol = st.h_ !== undefined && !st.sv && m < 1, isSv = st.sv && M.sv.has(i);
      dot(c, F.X(p.x[0]), F.Y(p.x[1]), isSv ? 7 : 5.2, p.y > 0 ? C.cyan : C.pink, { glow: isSv ? 20 : 8, ring: isSv ? C.ink : '#fff', ringW: isSv ? 2.2 : 1.6, alpha: st.sv && !isSv ? .35 : 1 });
      if (viol) { c.save(); c.strokeStyle = C.pink; c.lineWidth = 1.6; c.globalAlpha = .8; c.beginPath(); c.arc(F.X(p.x[0]), F.Y(p.x[1]), 9, 0, 7); c.stroke(); c.restore(); }
      if (isSv) { c.save(); c.strokeStyle = C.lime; c.lineWidth = 2; c.beginPath(); c.arc(F.X(p.x[0]), F.Y(p.x[1]), 12 + 2 * Math.sin(now / 220), 0, 7); c.stroke(); c.restore(); }
    });
    if (h && (st.street || st.sv)) { const nw = Math.hypot(...h.w); pill(c, F.x0 + 10, F.y0 + 16, `marge = 2/‖w‖ = ${f2(2 / nw, 3)}`, C.amber, { align: 'left' }); }
  },
  drawK(c, W, H, k) {
    const { M, st, e, now } = k, v = st.v;
    if (v === 'flat' || v === 'back' || v === 'rbf') {
      const F = sq(W, H);
      if (v === 'back') drawRegion(c, F, M.circ, e); if (v === 'rbf') drawRegion(c, F, M.img, e);
      box(c, F);
      if (st.fail) { const r = rng(4); for (let j = 0; j < 5; j++) { const a = r() * 3.14, d = (r() - .5) * .6, ux = Math.cos(a), uy = Math.sin(a);
        line(c, F.X(d * uy - ux * 1.4), F.Y(-d * ux - uy * 1.4), F.X(d * uy + ux * 1.4), F.Y(-d * ux + uy * 1.4), C.amber, 2, { glow: 8, alpha: clamp(e * 5 - j, 0, 1) * .8 }); } }
      if (v === 'back') { c.save(); c.strokeStyle = C.lime; c.lineWidth = 3.5; c.beginPath(); c.arc(F.X(0), F.Y(0), Math.sqrt(M.z0) * (F.x1 - F.x0) / 2 * e, 0, 7); c.stroke(); c.restore(); }
      M.pts.forEach((p, i) => { const hot = v === 'rbf' && M.top.has(i);
        dot(c, F.X(p.x[0]), F.Y(p.x[1]), 5.2, p.y > 0 ? C.cyan : C.pink, { glow: 8 });
        if (hot) { c.save(); c.strokeStyle = C.ink; c.lineWidth = 1.5; c.globalAlpha = .8; c.beginPath(); c.arc(F.X(p.x[0]), F.Y(p.x[1]), 10 + 2 * Math.sin(now / 250), 0, 7); c.stroke(); c.restore(); } });
      return;
    }
    // vue 3D
    const th = -.6 + now / 6000, el = .5, s = Math.min(W, H) * .3, cx = W / 2, cy = H * .62, lift = v === 'lift' ? e : 1;
    const P3 = (x, y, z) => [cx + s * (x * Math.cos(th) - y * Math.sin(th)), cy - s * (z * 1.3 * Math.cos(el) + (x * Math.sin(th) + y * Math.cos(th)) * Math.sin(el) * .8)];
    for (let i = -4; i <= 4; i++) { const t = i / 4, a = P3(t, -1, 0), b = P3(t, 1, 0), a2 = P3(-1, t, 0), b2 = P3(1, t, 0);
      line(c, a[0], a[1], b[0], b[1], C.mut, 1, { alpha: .25 }); line(c, a2[0], a2[1], b2[0], b2[1], C.mut, 1, { alpha: .25 }); }
    const zt = P3(-1, -1, 0), zt2 = P3(-1, -1, 1.1); line(c, zt[0], zt[1], zt2[0], zt2[1], C.mut, 1.3, { alpha: .6 }); text(c, 'z = x₁² + x₂²', zt2[0], zt2[1] - 12, C.mut, '700 12px Inter,sans-serif');
    if (v === 'plane') { const z = M.z0, cs = [[-1, -1], [1, -1], [1, 1], [-1, 1]].map(([x, y]) => P3(x, y, z));
      c.save(); c.globalAlpha = .28 * e; c.fillStyle = C.lime; c.beginPath(); cs.forEach(([x, y], i) => i ? c.lineTo(x, y) : c.moveTo(x, y)); c.closePath(); c.fill();
      c.globalAlpha = e; c.strokeStyle = C.lime; c.lineWidth = 2; c.stroke(); c.restore(); }
    const order = M.pts.map(p => ({ p, d: p.x[0] * Math.sin(th) + p.x[1] * Math.cos(th) })).sort((a, b) => b.d - a.d);
    for (const { p } of order) { const [x, y] = P3(p.x[0], p.x[1], p.z * lift), [x0, y0] = P3(p.x[0], p.x[1], 0);
      if (lift > .05) line(c, x0, y0, x, y, p.y > 0 ? C.cyan : C.pink, 1, { alpha: .25 });
      dot(c, x, y, 5, p.y > 0 ? C.cyan : C.pink, { glow: 10 }); }
  },
  mini(c, W, H, k) {
    const { M, st } = k; c.clearRect(0, 0, W, H);
    if (M.mode === 'kern') { text(c, st.v === 'rbf' ? `Précision avec le noyau RBF : ${Math.round(M.acc * 100)} %` : 'Transformer l\'espace pour le rendre séparable', 4, 8, C.mut, '600 12px Inter,sans-serif', 'left');
      if (st.v === 'rbf') { c.save(); c.fillStyle = C.lime; c.fillRect(4, 40, (W - 8) * M.acc * k.e, 22); c.restore(); } return; }
    text(c, 'Coût J et violations au fil de l\'entraînement', 4, 8, C.mut, '600 12px Inter,sans-serif', 'left');
    const hs = M.hist, upto = st.h_ ?? (st.sv ? hs.length - 1 : -1), mx = Math.max(...hs.map(h => h.J)), mv = Math.max(...hs.map(h => h.viol), 1);
    const X = j => 10 + j / (hs.length - 1) * (W - 20);
    if (upto >= 0) { curve(c, hs.slice(0, upto + 1).map((h, j) => [X(j), H - 10 - h.J / mx * (H - 36)]), C.amber, 2.4, 10);
      curve(c, hs.slice(0, upto + 1).map((h, j) => [X(j), H - 10 - h.viol / mv * (H - 36)]), C.pink, 2, 8); }
    text(c, 'coût J', W - 6, 26, C.amber, '600 11px Inter,sans-serif', 'right'); text(c, 'violations', W - 6, 40, C.pink, '600 11px Inter,sans-serif', 'right');
  },
  stats(k) { const { M, st } = k;
    if (M.mode === 'kern') return [['Dimension', ['flat', 'back', 'rbf'].includes(st.v) ? '2D' : '3D'], ['Frontière', st.v === 'back' ? 'cercle' : st.v === 'rbf' ? 'RBF' : '–'], ['Précision', st.v === 'rbf' || st.v === 'back' ? Math.round((st.v === 'rbf' ? M.acc : 1) * 100) + ' %' : '–', C.lime]];
    const h = M.hist[st.h_ ?? M.hist.length - 1]; const nw = Math.hypot(...h.w);
    return [['Marge', nw > 1e-6 && (st.h_ !== undefined || st.sv) ? f2(2 / nw, 2) : '–'], ['Violations', st.h_ !== undefined || st.sv ? h.viol : '–'], ['Vect. support', st.sv ? M.sv.size : '–', C.lime]]; },
});
})();
