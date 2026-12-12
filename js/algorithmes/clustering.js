/* =====================================================================
   Modules NON SUPERVISÉS : K-means, clustering hiérarchique / DBSCAN
===================================================================== */
(() => {
const { C, CL, sub, f2, clamp, lerp, ease, rng, clusters, regions, box, bg, frame, dot, line, pill, text, curve, rgba } = LAB;
const sq = (W, H) => frame(W, H, [-1, 1], [-1, 1], 30, true);
const d2 = (a, b) => (a[0] - b[0]) ** 2 + (a[1] - b[1]) ** 2;
const GREY = '#7c86b3';
function cross(c, x, y, r, col, a = 1) {
  c.save(); c.globalAlpha = a; c.strokeStyle = col; c.lineWidth = 4; c.lineCap = 'round';   c.beginPath(); c.moveTo(x - r, y - r); c.lineTo(x + r, y + r); c.moveTo(x + r, y - r); c.lineTo(x - r, y + r); c.stroke();
  c.strokeStyle = '#fff'; c.lineWidth = 1.5; c.shadowBlur = 0; c.stroke(); c.restore();
}
function silhouette(X, lab) {
  const ids = [...new Set(lab)].filter(l => l >= 0); if (ids.length < 2) return NaN;
  let s = 0, n = 0;
  X.forEach((x, i) => { if (lab[i] < 0) return; const m = {}; X.forEach((y, j) => { if (i === j || lab[j] < 0) return; (m[lab[j]] = m[lab[j]] || [0, 0]); m[lab[j]][0] += Math.sqrt(d2(x, y)); m[lab[j]][1]++; });
    const a = m[lab[i]] ? m[lab[i]][0] / m[lab[i]][1] : 0, b = Math.min(...Object.entries(m).filter(([k]) => +k !== lab[i]).map(([, v]) => v[0] / v[1]));
    if (isFinite(b)) { s += (b - a) / Math.max(a, b); n++; } });
  return s / n;
}

/* ---------------------------------------------------------------
   K-MEANS
--------------------------------------------------------------- */
function kmeans(X, k, seed, init, maxIt = 25) {
  const r = rng(seed); let cen;
  if (init === 'pp') { cen = [X[Math.floor(r() * X.length)]];
    while (cen.length < k) { const d = X.map(x => Math.min(...cen.map(c => d2(x, c)))), s = d.reduce((a, b) => a + b, 0); let t = r() * s, i = 0; while ((t -= d[i]) > 0 && i < X.length - 1) i++; cen.push(X[i]); } }
  else { const idx = new Set(); while (idx.size < k) idx.add(Math.floor(r() * X.length)); cen = [...idx].map(i => X[i]); }
  cen = cen.map(c => [...c]);
  const it = [];
  for (let t = 0; t < maxIt; t++) {
    const lab = X.map(x => { let b = 0; cen.forEach((c, j) => { if (d2(x, c) < d2(x, cen[b])) b = j; }); return b; });
    const inertia = X.reduce((s, x, i) => s + d2(x, cen[lab[i]]), 0);
    const nc = cen.map((c, j) => { const m = X.filter((_, i) => lab[i] === j); return m.length ? [m.reduce((s, x) => s + x[0], 0) / m.length, m.reduce((s, x) => s + x[1], 0) / m.length] : c; });
    const moved = Math.max(...nc.map((c, j) => Math.sqrt(d2(c, cen[j]))));
    it.push({ cen: cen.map(c => [...c]), lab, inertia, next: nc, moved });
    cen = nc; if (moved < 1e-4) break;
  }
  return it;
}
LAB.register({
  id: 'kmeans', title: 'K-means', short: 'K-means', family: 'Non supervisé · Clustering',
  phases: [['Données', C.cyan], ['Affectation', C.pink], ['Recentrage', C.amber], ['Convergence', C.lime], ['Choisir k', C.violet]],
  legend: [['#ffffff', 'centroïde ✕'], [C.cyan, 'groupes (couleurs)'], [GREY, 'point pas encore affecté']],
  params: [
    { id: 'k', label: 'Nombre de groupes k', type: 'range', min: 2, max: 8, step: 1, value: 4 },
    { id: 'ds', label: 'Données', type: 'select', value: 'blobs', options: [['blobs', 'Groupes ronds'], ['moons', 'Lunes'], ['circles', 'Cercles']] },
    { id: 'kt', label: 'Vrais groupes (données rondes)', type: 'range', min: 2, max: 6, step: 1, value: 4 },
    { id: 'init', label: 'Initialisation', type: 'select', value: 'rand', options: [['rand', 'Aléatoire'], ['pp', 'K-means++']] },
    { id: 'seed', label: 'Graine aléatoire', type: 'range', min: 1, max: 20, step: 1, value: 3 },
  ],
  build(P) {
    const X = clusters(P.ds, 150, 2, P.kt).map(p => p.x), its = kmeans(X, P.k, P.seed, P.init), L = its[its.length - 1];
    const elbow = Array.from({ length: 8 }, (_, j) => { const r = kmeans(X, j + 1, 7, 'pp'); return r[r.length - 1].inertia; });
    const sil = silhouette(X, L.lab);
    const steps = [
      { ph: 0, t: 'Des données sans étiquettes', it: -1, h: `Cette fois, <b>personne ne nous dit la classe</b> des points : c'est de l'apprentissage <b>non supervisé</b>. K-means cherche à les regrouper en <b>k groupes</b> de points proches.`, f: `${X.length} points, on cherche k = <b>${P.k}</b> groupes` },
      { ph: 0, t: `Placer ${P.k} centroïdes`, it: 0, init: true, h: `On place ${P.k} <b>centroïdes</b> (✕), ${P.init === 'pp' ? 'avec K-means++ : chaque nouveau centroïde est choisi loin des précédents.' : 'au hasard parmi les points.'} Ce sont les « centres » provisoires des groupes.`, f: its[0].cen.map((c, j) => `μ${sub(j + 1)} = (${f2(c[0])}, ${f2(c[1])})`).join('<br>') },
    ];
    its.forEach((s, t) => {
      const T = t + 1, many = t >= 3;
      steps.push({ ph: 1, t: `Itération ${T} : affectation`, it: t, asg: true, dur: many ? 700 : 1500, hold: many ? 200 : 650,
        h: `Chaque point rejoint le <b>centroïde le plus proche</b>. Les zones colorées montrent le territoire de chaque centroïde.`, f: `groupe(x) = argmin ‖x − μⱼ‖² &nbsp; Inertie = <b>${f2(s.inertia, 2)}</b>` });
      steps.push({ ph: 2, t: `Itération ${T} : recentrage`, it: t, upd: true, dur: many ? 700 : 1500, hold: many ? 200 : 650,
        h: `Chaque centroïde se déplace au <b>centre (moyenne)</b> de ses points. ${s.moved < 1e-4 ? 'Aucun ne bouge : l\'algorithme a <b>convergé</b>.' : `Déplacement max : ${f2(s.moved, 3)}.`}`, f: `μⱼ = moyenne des points du groupe j<br>${s.next.slice(0, 3).map((c, j) => `μ${sub(j + 1)} → (${f2(c[0])}, ${f2(c[1])})`).join('<br>')}${P.k > 3 ? '<br>…' : ''}` });
    });
    steps.push({ ph: 3, t: 'Convergence', it: its.length - 1, done: true, h: `Plus aucun point ne change de groupe : c'est terminé. ${P.ds !== 'blobs' ? '<b>Attention</b> : sur ces formes non rondes, K-means coupe mal, car il cherche toujours des groupes <b>ronds</b> autour d\'un centre. Essayez DBSCAN !' : 'Le <b>score de silhouette</b> (−1 à 1) mesure si chaque point est bien plus proche de son groupe que des autres.'}`, f: `${its.length} itérations &nbsp; Inertie = <b>${f2(L.inertia, 2)}</b> &nbsp; Silhouette = <b>${f2(sil, 2)}</b>` });
    steps.push({ ph: 4, t: 'Comment choisir k ? La méthode du coude', it: its.length - 1, done: true, elbow: true, h: `On lance K-means pour k = 1, 2, … et on trace l'<b>inertie</b> (somme des distances au carré). Elle baisse toujours, mais à partir d'un certain k elle ne baisse presque plus : ce « <b>coude</b> » indique un bon k.`, f: elbow.slice(0, 6).map((v, j) => `k=${j + 1} : ${f2(v, 1)}`).join(' &nbsp; ') });
    return { steps, X, its, elbow, k: P.k, sil };
  },
  draw(c, W, H, k) {
    const { M, st, e } = k, F = sq(W, H); bg(c, W, H);
    const s = st.it >= 0 ? M.its[st.it] : null;
    let cen = s ? s.cen : null;
    if (st.upd) cen = s.cen.map((c0, j) => [lerp(c0[0], s.next[j][0], e), lerp(c0[1], s.next[j][1], e)]);
    if (st.done) cen = s.next;
    if (cen && !st.init) regions(c, F, (x, y) => { let b = 0; cen.forEach((m, j) => { if (d2([x, y], m) < d2([x, y], cen[b])) b = j; }); return { k: b, s: .45 }; }, 50, st.asg ? .55 * e : .55);
    box(c, F);
    const n = M.X.length;
    M.X.forEach((x, i) => {
      let col = GREY;
      if (s && !st.init) { const prev = st.it > 0 ? M.its[st.it - 1].lab[i] : -1, lab = s.lab[i];
        col = st.asg ? (e * n > i ? CL[lab] : prev >= 0 ? CL[prev] : GREY) : CL[lab]; }
      if (st.asg && e * n > i && e * n < i + 18) { const m = s.cen[s.lab[i]]; line(c, F.X(x[0]), F.Y(x[1]), F.X(m[0]), F.Y(m[1]), CL[s.lab[i]], 1.2, { alpha: .7, glow: 6 }); }
      dot(c, F.X(x[0]), F.Y(x[1]), 4.8, col, { glow: col === GREY ? 0 : 8 });
    });
    if (cen) cen.forEach((m, j) => {
      if (st.upd) { const a = s.cen[j]; line(c, F.X(a[0]), F.Y(a[1]), F.X(m[0]), F.Y(m[1]), C.ink, 2, { dash: [4, 4], alpha: .8 }); }
      const drop = st.init ? (1 - ease(clamp(e * M.k - j, 0, 1))) * 80 : 0;
      cross(c, F.X(m[0]), F.Y(m[1]) - drop, 11, CL[j], st.init ? clamp(e * M.k - j, 0, 1) : 1);
    });
  },
  mini(c, W, H, k) {
    const { M, st } = k; c.clearRect(0, 0, W, H);
    if (st.elbow) { text(c, 'Méthode du coude : inertie selon k', 4, 8, C.mut, '600 12px Inter,sans-serif', 'left');
      const mx = M.elbow[0], X = j => 16 + j / 7 * (W - 32), Y = v => H - 14 - v / mx * (H - 40);
      curve(c, M.elbow.map((v, j) => [X(j), Y(v)]), C.violet, 2.5, 10); M.elbow.forEach((v, j) => { dot(c, X(j), Y(v), j + 1 === M.k ? 7 : 3.5, j + 1 === M.k ? C.amber : C.violet, { glow: 10 }); text(c, String(j + 1), X(j), H - 4, C.mut, '600 10px Inter,sans-serif'); });
      return; }
    text(c, 'Inertie au fil des itérations', 4, 8, C.mut, '600 12px Inter,sans-serif', 'left');
    if (st.it < 0 || st.init) return;
    const vals = M.its.slice(0, st.it + 1).map(s => s.inertia), mx = M.its[0].inertia, n = Math.max(2, M.its.length);
    const X = j => 12 + j / (n - 1) * (W - 24), Y = v => H - 12 - v / mx * (H - 38);
    curve(c, vals.map((v, j) => [X(j), Y(v)]), C.pink, 2.5, 10); dot(c, X(vals.length - 1), Y(vals[vals.length - 1]), 5, C.amber, { glow: 12 });
  },
  stats(k) { const { M, st } = k, s = st.it >= 0 ? M.its[st.it] : null; return [['Itération', s ? st.it + 1 : 0], ['Inertie', s && !st.init ? f2(s.inertia, 1) : '–'], ['Silhouette', st.done ? f2(M.sil, 2) : '–', C.lime]]; },
});

/* ---------------------------------------------------------------
   CLUSTERING HIÉRARCHIQUE et DBSCAN
--------------------------------------------------------------- */
const CLU = {
  id: 'dbscan', title: 'DBSCAN — clustering par densité', short: 'DBSCAN', family: 'Non supervisé · Clustering',
  phases: [['Données', C.cyan], ['Voisinage', C.violet], ['Construction', C.amber], ['Groupes', C.lime], ['Bruit / coupe', C.pink]],
  legend: [[C.violet, 'rayon ε / fusion'], [C.cyan, 'groupes (couleurs)'], [GREY, 'bruit / non affecté']],
  hint: 'Conseil DBSCAN : ε ≈ 0,12 pour les lunes, ε ≈ 0,15 pour les cercles.',
  params: [
    { id: 'm', label: 'Méthode', type: 'select', value: 'db', options: [['db', 'DBSCAN (densité)'], ['h', 'Hiérarchique (fusions)']] },
    { id: 'ds', label: 'Données', type: 'select', value: 'moons', options: [['moons', 'Lunes'], ['circles', 'Cercles'], ['blobs', 'Groupes ronds']] },
    { id: 'eps', label: 'Rayon ε (DBSCAN)', type: 'range', min: .05, max: .4, step: .01, value: .12, fmt: v => v.toFixed(2) },
    { id: 'mp', label: 'Voisins minimum (DBSCAN)', type: 'range', min: 2, max: 12, step: 1, value: 4 },
    { id: 'link', label: 'Liaison (hiérarchique)', type: 'select', value: 'single', options: [['single', 'Simple (plus proches)'], ['complete', 'Complète (plus éloignés)'], ['average', 'Moyenne']] },
    { id: 'k', label: 'Nombre de groupes (hiérarchique)', type: 'range', min: 2, max: 6, step: 1, value: 2 },
  ],
  build(P) { return P.m === 'db' ? this.db(P) : this.hier(P); },
  db(P) {
    const X = clusters(P.ds, 160, 3, 3).map(p => p.x), e2 = P.eps ** 2;
    const nb = X.map(x => X.map((y, j) => d2(x, y) <= e2 ? j : -1).filter(j => j >= 0)), core = nb.map(l => l.length >= P.mp);
    const lab = Array(X.length).fill(-1), order = [], cl = []; let cid = 0;
    X.forEach((_, i) => { if (lab[i] !== -1 || !core[i]) return;
      const q = [i]; lab[i] = cid; const seq = [];
      while (q.length) { const p = q.shift(); seq.push(p); if (!core[p]) continue; nb[p].forEach(j => { if (lab[j] === -1) { lab[j] = cid; q.push(j); } }); }
      cl.push(seq); cid++; });
    const noise = lab.filter(l => l < 0).length, ex = core.indexOf(true) >= 0 ? core.indexOf(true) : 0, sil = silhouette(X, lab);
    const steps = [
      { ph: 0, t: 'Des données de forme quelconque', v: 'data', h: `DBSCAN regroupe les points situés dans des <b>zones denses</b>, quelle que soit leur forme. Il n'a pas besoin qu'on lui donne le nombre de groupes.`, f: `${X.length} points` },
      { ph: 1, t: 'Le voisinage ε', v: 'eps', ex, dur: 1600, h: `Autour de chaque point, on trace un cercle de rayon <b>ε</b> et on compte les voisins. Ce point en a <b>${nb[ex].length}</b>.`, f: `ε = <b>${P.eps.toFixed(2)}</b> &nbsp; voisins minimum = <b>${P.mp}</b>` },
      { ph: 1, t: 'Les points cœur', v: 'core', dur: 1500, h: `Un point qui a au moins ${P.mp} voisins (lui compris) est un <b>point cœur</b> : il est au milieu d'une zone dense. Les autres sont des points de <b>bord</b> ou du <b>bruit</b>.`, f: `${core.filter(Boolean).length} points cœur sur ${X.length}` },
      ...cl.map((seq, j) => ({ ph: 2, t: `Groupe ${j + 1} : propagation`, v: 'grow', c: j, dur: Math.min(3000, 600 + seq.length * 18), h: `On part d'un point cœur et on <b>propage</b> : tous ses voisins rejoignent le groupe, puis les voisins des voisins cœur, et ainsi de suite, comme une onde.`, f: `groupe ${j + 1} : <b>${seq.length}</b> points` })),
      { ph: 4, t: 'Le bruit', v: 'noise', h: `Les points qui ne sont atteints par aucun groupe sont du <b>bruit</b> (valeurs aberrantes). DBSCAN les détecte automatiquement.`, f: `<b>${cid}</b> groupes trouvés &nbsp; <b>${noise}</b> points de bruit` },
      { ph: 3, t: 'Résultat', v: 'noise', h: `DBSCAN a retrouvé les formes ${P.ds === 'blobs' ? '' : 'non rondes '}sans connaître le nombre de groupes. Si ε est trop petit, tout devient du bruit ; trop grand, tout fusionne.`, f: `Groupes = <b>${cid}</b> &nbsp; Silhouette = <b>${isNaN(sil) ? '–' : f2(sil, 2)}</b>` },
    ];
    return { m: 'db', steps, X, nb, core, lab, cl, eps: P.eps, noise, cid };
  },
  hier(P) {
    const pts = clusters(P.ds, 44, 4, 3).filter(p => p.t >= 0).slice(0, 36), X = pts.map(p => p.x), n = X.length;
    let cls = X.map((_, i) => ({ id: i, m: [i], h: 0 }));
    const D = (a, b) => { const ds = []; a.m.forEach(i => b.m.forEach(j => ds.push(Math.sqrt(d2(X[i], X[j]))))); return P.link === 'single' ? Math.min(...ds) : P.link === 'complete' ? Math.max(...ds) : ds.reduce((s, v) => s + v, 0) / ds.length; };
    const merges = []; let nid = n;
    while (cls.length > 1) {
      let best = null;
      for (let i = 0; i < cls.length; i++) for (let j = i + 1; j < cls.length; j++) { const d = D(cls[i], cls[j]); if (!best || d < best.d) best = { i, j, d }; }
      const a = cls[best.i], b = cls[best.j];
      let pa = [a.m[0], b.m[0]], bd = 1e9; a.m.forEach(i => b.m.forEach(j => { const d = d2(X[i], X[j]); if (d < bd) { bd = d; pa = [i, j]; } }));
      const nc = { id: nid++, m: [...a.m, ...b.m], h: best.d, kids: [a, b] };
      merges.push({ a, b, nc, d: best.d, pair: pa });
      cls = cls.filter((_, k) => k !== best.i && k !== best.j); cls.push(nc);
    }
    const root = cls[0]; let lx = 0; const pos = {};
    const place = nd => { if (nd.kids) { nd.kids.forEach(place); pos[nd.id] = (pos[nd.kids[0].id] + pos[nd.kids[1].id]) / 2; } else pos[nd.id] = lx++; };
    place(root);
    // coupe à k groupes
    const cut = merges[merges.length - P.k], cutH = (cut.d + (merges[merges.length - P.k + 1] || { d: cut.d * 1.2 }).d) / 2;
    const lab = Array(n).fill(0); let g = 0;
    const assign = nd => { if (nd.h <= cutH || !nd.kids) { nd.m.forEach(i => lab[i] = g); g++; } else nd.kids.forEach(assign); }; assign(root);
    const steps = [{ ph: 0, t: 'Chaque point est son propre groupe', mi: -1, h: `Le clustering <b>hiérarchique ascendant</b> commence avec ${n} groupes d'un seul point. À chaque étape, il <b>fusionne les deux groupes les plus proches</b>.`, f: `liaison <b>${P.link === 'single' ? 'simple' : P.link === 'complete' ? 'complète' : 'moyenne'}</b> : distance entre groupes = ${P.link === 'single' ? 'distance des deux points les plus proches' : P.link === 'complete' ? 'distance des deux points les plus éloignés' : 'moyenne des distances'}` }];
    const chunk = merges.length > 24 ? 2 : 1;
    for (let i = 0; i < merges.length; i += chunk) { const j = Math.min(merges.length - 1, i + chunk - 1);
      steps.push({ ph: 1, t: `Fusion ${j + 1} / ${merges.length}`, mi: j, m0: i, dur: 650, hold: 150, h: `Les deux groupes les plus proches fusionnent. Dans le <b>dendrogramme</b> (à droite), la hauteur de la fusion = la distance entre les groupes.`, f: `distance de fusion = <b>${f2(merges[j].d, 3)}</b> &nbsp; groupes restants : <b>${n - j - 1}</b>` }); }
    steps.push({ ph: 2, t: `Couper le dendrogramme en ${P.k} groupes`, mi: merges.length - 1, cut: true, dur: 1500, h: `On choisit le nombre de groupes <b>après coup</b> en coupant le dendrogramme à une hauteur donnée. Les grandes sauts de hauteur indiquent des groupes bien séparés.`, f: `coupe à la hauteur <b>${f2(cutH, 3)}</b> → <b>${P.k}</b> groupes` });
    return { m: 'h', steps, X, merges, pos, lx, root, cutH, lab, n, maxH: root.h };
  },
  draw(c, W, H, k) { const { M } = k; bg(c, W, H); return M.m === 'db' ? this.drawDb(c, W, H, k) : this.drawH(c, W, H, k); },
  drawDb(c, W, H, k) {
    const { M, st, e, now } = k, F = sq(W, H), R = M.eps * (F.x1 - F.x0) / 2; box(c, F);
    const lab = Array(M.X.length).fill(-1);
    if (st.v === 'grow' || st.v === 'noise') M.cl.forEach((seq, j) => { const upto = st.v === 'grow' && j === st.c ? Math.floor(e * seq.length) : st.v === 'grow' && j > st.c ? 0 : seq.length; seq.slice(0, upto).forEach(i => lab[i] = j); });
    if (st.v === 'grow') { const seq = M.cl[st.c], j = Math.floor(e * seq.length), front = seq.slice(Math.max(0, j - 4), j).filter(i => M.core[i]);
      front.forEach(i => { c.save(); c.strokeStyle = CL[st.c]; c.globalAlpha = .55; c.lineWidth = 1.5; c.beginPath(); c.arc(F.X(M.X[i][0]), F.Y(M.X[i][1]), R, 0, 7); c.stroke(); c.restore(); }); }
    if (st.v === 'eps') { const x = M.X[st.ex], rr = R * Math.min(1, e * 1.5);
      c.save(); c.fillStyle = rgba(C.violet, .12); c.strokeStyle = C.violet; c.lineWidth = 2; c.beginPath(); c.arc(F.X(x[0]), F.Y(x[1]), rr, 0, 7); c.fill(); c.stroke(); c.restore();
      if (e > .6) M.nb[st.ex].forEach(j => line(c, F.X(x[0]), F.Y(x[1]), F.X(M.X[j][0]), F.Y(M.X[j][1]), C.violet, 1.2, { alpha: .8 }));
      pill(c, F.X(x[0]), F.Y(x[1]) - R - 16, `${M.nb[st.ex].length} voisins`, C.violet); }
    M.X.forEach((x, i) => {
      const l = lab[i], noiseV = st.v === 'noise' && M.lab[i] < 0, isCore = st.v === 'core' && M.core[i] && e * M.X.length > i;
      const col = l >= 0 ? CL[l % CL.length] : noiseV ? GREY : isCore ? C.amber : GREY;
      dot(c, F.X(x[0]), F.Y(x[1]), isCore ? 6 : 4.8, col, { glow: col === GREY ? 0 : 10, alpha: noiseV ? .6 : 1 });
      if (noiseV) cross(c, F.X(x[0]), F.Y(x[1]), 5, C.pink, .9);
      if (st.v === 'core' && !M.core[i] && e > .9) { c.save(); c.strokeStyle = GREY; c.globalAlpha = .6; c.beginPath(); c.arc(F.X(x[0]), F.Y(x[1]), 8, 0, 7); c.stroke(); c.restore(); }
    });
  },
  drawH(c, W, H, k) {
    const { M, st, e } = k, F = frame(W * .55, H, [-1, 1], [-1, 1], 30, true); box(c, F);
    const upto = st.mi, lab = Array(M.n).fill(-1);
    // groupes formés jusqu'ici (couleur par groupe de taille > 1)
    let gid = 0; const done = new Set();
    for (let j = upto; j >= 0; j--) { const nc = M.merges[j].nc; if (nc.m.some(i => done.has(i))) continue; nc.m.forEach(i => { lab[i] = gid; done.add(i); }); gid++; }
    if (st.cut) M.lab.forEach((l, i) => lab[i] = l);
    for (let j = 0; j <= upto; j++) { const m = M.merges[j], [a, b] = m.pair, fresh = j >= (st.m0 ?? 1e9);
      line(c, F.X(M.X[a][0]), F.Y(M.X[a][1]), lerp(F.X(M.X[a][0]), F.X(M.X[b][0]), fresh ? e : 1), lerp(F.Y(M.X[a][1]), F.Y(M.X[b][1]), fresh ? e : 1), fresh ? C.amber : C.violet, fresh ? 3 : 1.6, { glow: fresh ? 14 : 4, alpha: st.cut ? .3 : .85 }); }
    M.X.forEach((x, i) => dot(c, F.X(x[0]), F.Y(x[1]), 5.5, lab[i] >= 0 ? CL[lab[i] % CL.length] : GREY, { glow: 8 }));
    // dendrogramme
    const x0 = W * .58, x1 = W - 16, y0 = 40, y1 = H - 30, X = p => x0 + (p + .5) / M.lx * (x1 - x0), Y = h => y1 - h / M.maxH * (y1 - y0);
    text(c, 'Dendrogramme', x0, 18, C.amber, '800 13px Outfit,Inter,sans-serif', 'left');
    line(c, x0, y1, x1, y1, C.mut, 1, { alpha: .5 });
    const hOf = nd => nd.kids ? nd.h : 0;
    for (let j = 0; j <= upto; j++) { const { a, b, nc } = M.merges[j], fresh = j >= (st.m0 ?? 1e9), t = fresh ? e : 1, col = fresh ? C.amber : C.violet;
      const xa = X(M.pos[a.id]), xb = X(M.pos[b.id]), yh = Y(nc.h), ya = Y(hOf(a)), yb = Y(hOf(b));
      line(c, xa, ya, xa, lerp(ya, yh, t), col, 2, { glow: fresh ? 12 : 4 }); line(c, xb, yb, xb, lerp(yb, yh, t), col, 2, { glow: fresh ? 12 : 4 });
      if (t > .9) line(c, xa, yh, xb, yh, col, 2, { glow: fresh ? 12 : 4 }); }
    if (st.cut) { const y = Y(M.cutH); line(c, x0, y, lerp(x0, x1, e), y, C.pink, 2.5, { dash: [8, 6], glow: 14 }); pill(c, x1, y - 16, `coupe → ${new Set(M.lab).size} groupes`, C.pink, { align: 'right' }); }
  },
  mini(c, W, H, k) {
    const { M, st } = k; c.clearRect(0, 0, W, H);
    if (M.m === 'db') { text(c, 'Taille des groupes', 4, 8, C.mut, '600 12px Inter,sans-serif', 'left');
      const rows = [...M.cl.map((s, j) => [`groupe ${j + 1}`, s.length, CL[j % CL.length]]), ['bruit', M.noise, GREY]].slice(0, 5), mx = Math.max(...rows.map(r => r[1]), 1);
      rows.forEach(([l, v, col], j) => { const y = 32 + j * 24, show = st.v === 'noise' || (st.v === 'grow' && j <= st.c && l !== 'bruit');
        text(c, l, 4, y, C.ink, '600 11.5px Inter,sans-serif', 'left'); if (!show) return; const w = v / mx * (W - 110);
        c.save(); c.fillStyle = col; c.fillRect(70, y - 7, w, 14); c.restore(); text(c, String(v), 82 + w, y, col, '700 11px Inter,sans-serif'); });
      return; }
    text(c, 'Distance de fusion à chaque étape', 4, 8, C.mut, '600 12px Inter,sans-serif', 'left');
    const ds = M.merges.slice(0, st.mi + 1).map(m => m.d), n = M.merges.length, X = j => 8 + j / (n - 1) * (W - 16), Y = v => H - 10 - v / M.maxH * (H - 34);
    curve(c, ds.map((v, j) => [X(j), Y(v)]), C.amber, 2.4, 10);
    if (st.cut) line(c, 8, Y(M.cutH), W - 8, Y(M.cutH), C.pink, 1.5, { dash: [5, 4] });
  },
  stats(k) { const { M, st } = k;
    if (M.m === 'db') return [['Groupes', st.v === 'noise' ? M.cid : st.v === 'grow' ? st.c + 1 : '–'], ['Points cœur', M.core.filter(Boolean).length], ['Bruit', st.v === 'noise' ? M.noise : '–', C.pink]];
    return [['Fusions', st.mi + 1], ['Groupes', st.cut ? new Set(M.lab).size : M.n - st.mi - 1], ['Hauteur', st.mi >= 0 ? f2(M.merges[st.mi].d, 2) : '0', C.amber]]; },};
const P_DB = CLU.params.filter(p => ['ds', 'eps', 'mp'].includes(p.id)), P_H = CLU.params.filter(p => ['ds', 'link', 'k'].includes(p.id));
LAB.register({ ...CLU, params: P_DB, build(P) { return this.db(P); },
  phases: [['Données', C.cyan], ['Voisinage ε', C.violet], ['Propagation', C.amber], ['Résultat', C.lime], ['Bruit', C.pink]] });
LAB.register({ ...CLU, id: 'hier', title: 'Clustering hiérarchique ascendant', short: 'Hiérarchique', family: 'Non supervisé · Clustering',
  hint: 'Liaison simple : suit les formes allongées (lunes). Liaison complète : groupes compacts.',
  params: P_H.map(p => p.id === 'ds' ? { ...p, value: 'blobs' } : p.id === 'k' ? { ...p, value: 3 } : p), build(P) { return this.hier(P); },
  phases: [['Données', C.cyan], ['Fusions successives', C.amber], ['Couper en groupes', C.pink]] });

/* ---------------------------------------------------------------
   COMPARAISON DES ALGORITHMES NON SUPERVISÉS
--------------------------------------------------------------- */
function dbscanLabels(X, eps, mp) {
  const e2 = eps * eps, nb = X.map(x => X.map((y, j) => d2(x, y) <= e2 ? j : -1).filter(j => j >= 0)), core = nb.map(l => l.length >= mp);
  const lab = Array(X.length).fill(-1); let cid = 0;
  X.forEach((_, i) => { if (lab[i] !== -1 || !core[i]) return; const q = [i]; lab[i] = cid;
    while (q.length) { const p = q.shift(); if (!core[p]) continue; nb[p].forEach(j => { if (lab[j] === -1) { lab[j] = cid; q.push(j); } }); } cid++; });
  return lab;
}
// Liaison simple = arbre couvrant minimal ; on coupe les k−1 plus longues arêtes
function singleLink(X, k) {
  const n = X.length, inT = Array(n).fill(false), best = Array(n).fill(Infinity), par = Array(n).fill(-1), edges = [];
  best[0] = 0;
  for (let it = 0; it < n; it++) { let u = -1; for (let i = 0; i < n; i++) if (!inT[i] && (u < 0 || best[i] < best[u])) u = i;
    inT[u] = true; if (par[u] >= 0) edges.push([best[u], u, par[u]]);
    for (let v = 0; v < n; v++) if (!inT[v]) { const d = d2(X[u], X[v]); if (d < best[v]) { best[v] = d; par[v] = u; } } }
  edges.sort((a, b) => a[0] - b[0]); const keep = edges.slice(0, n - k), root = X.map((_, i) => i), f = i => root[i] === i ? i : (root[i] = f(root[i]));
  keep.forEach(([, a, b]) => { root[f(a)] = f(b); });
  const ids = {}; return X.map((_, i) => { const r = f(i); if (!(r in ids)) ids[r] = Object.keys(ids).length; return ids[r]; });
}
// Indice de Rand ajusté : 1 = groupes identiques aux vrais, 0 = hasard
function ari(a, b) {
  const n = a.length, T = {}, A = {}, B = {}, c2 = x => x * (x - 1) / 2;
  a.forEach((x, i) => { const y = b[i], key = x + '|' + y; T[key] = (T[key] || 0) + 1; A[x] = (A[x] || 0) + 1; B[y] = (B[y] || 0) + 1; });
  const s = Object.values(T).reduce((t, v) => t + c2(v), 0), sa = Object.values(A).reduce((t, v) => t + c2(v), 0), sb = Object.values(B).reduce((t, v) => t + c2(v), 0);
  const exp = sa * sb / c2(n), mx = (sa + sb) / 2; return mx === exp ? 1 : (s - exp) / (mx - exp);
}
LAB.register({
  id: 'cmpUns', title: 'Comparaison des algorithmes non supervisés', short: 'Comparaison non supervisé', pill: '⚖ Comparaison', family: 'Non supervisé · Bilan',
  phases: [['Trois formes', C.cyan], ['Chaque algorithme', C.amber], ['Bilan', C.lime]],
  legend: [[C.cyan, 'groupe 1'], [C.pink, 'groupe 2'], [C.lime, 'groupe 3'], [GREY, 'bruit']],
  params: [
    { id: 'n', label: 'Points par jeu de données', type: 'range', min: 90, max: 240, step: 30, value: 150 },
    { id: 'seed', label: 'Tirage', type: 'select', value: 3, options: [[1, 'A'], [2, 'B'], [3, 'C']] },
  ],
  build(P) {
    const sets = [['blobs', 'Groupes ronds', 3, .16], ['moons', 'Lunes', 2, .12], ['circles', 'Cercles', 2, .15]].map(([ds, name, k, eps]) => {
      const pts = clusters(ds, P.n, P.seed, k).filter(p => p.t >= 0), X = pts.map(p => p.x), truth = pts.map(p => p.t);
      const algos = [kmeans(X, k, 5, 'pp'), singleLink(X, k), dbscanLabels(X, eps, 4)].map((l, j) => j === 0 ? l[l.length - 1].lab : l);
      return { ds, name, k, eps, X, truth, labs: algos, score: algos.map(l => Math.max(0, ari(l, truth))) };
    });
    const ALG = [['K-means', C.cyan, 'cherche des groupes <b>ronds</b> autour de k centres : parfait sur les groupes ronds, mais il coupe les lunes et les cercles en deux.'],
      ['Hiérarchique (liaison simple)', C.amber, 'relie les points <b>de proche en proche</b> : il suit les formes allongées, mais un seul point « pont » peut fusionner deux groupes.'],
      ['DBSCAN', C.lime, 'suit les <b>zones denses</b> : il retrouve les formes quelconques sans connaître k, mais dépend du choix de ε.']];
    const avg = ALG.map((_, j) => sets.reduce((s, d) => s + d.score[j], 0) / sets.length);
    const best = avg.indexOf(Math.max(...avg));
    const steps = [{ ph: 0, t: 'Trois formes de données', a: -1, h: `On applique chaque algorithme aux <b>mêmes trois jeux de données</b>. On connaît ici les vrais groupes, ce qui permet de noter chaque résultat (l'algorithme, lui, ne les voit pas).`, f: `note = indice de Rand ajusté (ARI) : 100 % = groupes identiques aux vrais, 0 % = hasard` },
      ...ALG.map(([n, col, d], j) => ({ ph: 1, t: n, a: j, dur: 1500, h: `${n} ${d}`, f: sets.map(s => `${s.name} : <b>${Math.round(s.score[j] * 100)} %</b>`).join(' &nbsp; ') })),
      { ph: 2, t: 'Bilan : aucun algorithme ne gagne partout', a: 99, h: `Le bon choix dépend de la <b>forme des groupes</b> : K-means pour des groupes ronds et un k connu, DBSCAN pour des formes quelconques et du bruit, le hiérarchique quand on veut explorer plusieurs niveaux de regroupement.`, f: ALG.map(([n], j) => `${n} : moyenne <b>${Math.round(avg[j] * 100)} %</b>`).join('<br>') + `<br>→ meilleur en moyenne : <b>${ALG[best][0]}</b>` }];
    return { steps, sets, ALG, avg, best };
  },
  draw(c, W, H, k) {
    const { M, st, e } = k; bg(c, W, H);
    const lx = 96, top = 30, gw = (W - lx - 10) / 3, gh = (H - top - 10) / 3;
    M.ALG.forEach(([n, col], j) => { const on = st.a === j || (st.a === 99 && j === M.best);
      text(c, n.replace(' (liaison simple)', ''), lx + j * gw + gw / 2, 14, on ? col : C.mut, `800 ${on ? 15 : 13}px Outfit,Inter,sans-serif`); });
    M.sets.forEach((s, r) => {
      text(c, s.name, 6, top + r * gh + gh / 2, C.ink, '700 12.5px Inter,sans-serif', 'left');
      for (let j = 0; j < 3; j++) {
        const ox = lx + j * gw + 6, oy = top + r * gh + 4, w = gw - 12, h = gh - 12, sz = Math.min(w, h), F0 = frame(sz, sz, [-1.05, 1.05], [-1.05, 1.05], 2);
        const x0 = ox + (w - sz) / 2, F = { ...F0, X: v => x0 + F0.X(v), Y: v => oy + F0.Y(v) };
        const shown = st.a === 99 || j <= st.a, on = st.a === j || (st.a === 99 && j === M.best);
        c.save(); c.fillStyle = '#fff'; c.strokeStyle = on ? M.ALG[j][1] : '#d9d3f3'; c.lineWidth = on ? 2 : 1;
         c.beginPath(); c.roundRect(x0, oy, sz, sz, 12); c.fill(); c.stroke(); c.restore();
        const t = st.a === j ? e : 1, n = s.X.length;
        s.X.forEach((x, i) => { const l = shown && i < t * n ? s.labs[j][i] : -2;
          dot(c, F.X(x[0]), F.Y(x[1]), Math.max(2, sz / 85), l === -2 ? '#56608f' : l < 0 ? GREY : CL[l % CL.length], { glow: l >= 0 ? 5 : 0, ringW: .8 }); });
        if (shown && (st.a !== j || e > .85)) { const v = Math.round(s.score[j] * 100), col = v >= 90 ? C.lime : v >= 50 ? C.amber : C.pink;
          pill(c, x0 + sz - 6, oy + 14, `${v} %`, col, { align: 'right', font: '800 11px Inter,sans-serif' }); }
      }
    });
  },
  mini(c, W, H, k) {
    const { M, st, e } = k; c.clearRect(0, 0, W, H);
    text(c, 'Note moyenne sur les trois formes', 4, 8, C.mut, '600 12px Inter,sans-serif', 'left');
    M.ALG.forEach(([n, col], j) => { const show = st.a === 99 || j <= st.a, y = 36 + j * 34, w = (W - 150) * M.avg[j] * (st.a === j ? e : 1);
      text(c, n.replace(' (liaison simple)', ''), 4, y, show ? C.ink : C.mut, '600 11.5px Inter,sans-serif', 'left'); if (!show) return;
      c.save(); c.fillStyle = col; c.fillRect(100, y - 8, w, 16); c.restore(); text(c, `${Math.round(M.avg[j] * 100)} %`, 112 + w, y, col, '700 11px Inter,sans-serif', 'left'); });
  },
  stats(k) { const { M, st } = k, j = st.a === 99 ? M.best : st.a;
    return [['Algorithmes', st.a === 99 ? 3 : Math.max(0, st.a + 1)], ['Moyenne', j >= 0 ? Math.round(M.avg[j] * 100) + ' %' : '–', C.lime], ['Formes', 3]]; },
});
})();
