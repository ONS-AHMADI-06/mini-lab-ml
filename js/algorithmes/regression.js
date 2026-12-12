/* =====================================================================
   Modules de RÉGRESSION : univariée, multivariée, polynomiale, Ridge/Lasso
===================================================================== */
(() => {
const { C, sub, f2, clamp, lerp, rng, gauss, lstsq, bg, frame, axes, dot, line, pill, text, curve, spark, rgba, hex, mix } = LAB;
const PH5 = [['Données', C.cyan], ['Prédiction & erreur', C.pink], ['Gradient', C.amber], ['Mise à jour', C.lime], ['Résultat', C.violet]];

/* ---------------------------------------------------------------
   1. RÉGRESSION LINÉAIRE UNIVARIÉE — descente de gradient
--------------------------------------------------------------- */
LAB.register({
  id: 'uni', title: 'Régression linéaire univariée', short: 'Linéaire univariée', family: 'Supervisé · Régression',
  phases: [['Afficher les données', C.cyan], ['Droite de départ', C.violet], ["Mesurer l'erreur", C.pink], ['Ajuster la droite', C.amber], ['Prédire une valeur', C.orange], ['Résultat', C.lime]],
  legend: [[C.cyan, 'étudiants (données)'], [C.violet, 'droite du modèle'], [C.pink, 'erreurs (résidus)'], [C.amber, 'prochaine position / prédiction']],
  params: [
    { id: 'n', label: 'Nombre de points', type: 'range', min: 8, max: 60, step: 1, value: 24 },
    { id: 'noise', label: 'Bruit', type: 'range', min: 0, max: 4, step: .25, value: 1.5 },
    { id: 'lr', label: "Taux d'apprentissage α", type: 'range', min: .002, max: .034, step: .002, value: .02, fmt: v => v.toFixed(3) },
    { id: 'it', label: "Nombre d'itérations", type: 'range', min: 10, max: 400, step: 10, value: 300 },
    { id: 'seed', label: 'Jeu de données', type: 'select', value: 1, options: [[1, 'Tirage A'], [2, 'Tirage B'], [3, 'Tirage C']] },
  ],
  build(P) {
    const r = rng(P.seed * 17), pts = Array.from({ length: P.n }, () => { const x = .5 + r() * 9; return { x, y: 1.1 * x + 6 + gauss(r) * P.noise * .7 }; });
    const n = pts.length, cost = (w, b) => pts.reduce((s, q) => s + (w * q.x + b - q.y) ** 2, 0) / n;
    const hist = [{ w: 0, b: 0, J: cost(0, 0) }];
    for (let k = 0; k < P.it; k++) {
      const { w, b } = hist[k];
      let dw = 0, db = 0; for (const q of pts) { const e = w * q.x + b - q.y; dw += 2 * e * q.x / n; db += 2 * e / n; }
      const nw = w - P.lr * dw, nb = b - P.lr * db;
      hist[k].dw = dw; hist[k].db = db;
      hist.push({ w: clamp(nw, -1e4, 1e4), b: clamp(nb, -1e4, 1e4), J: cost(clamp(nw, -1e4, 1e4), clamp(nb, -1e4, 1e4)) });
    }
    const steps = [
      { ph: 0, t: 'Les données', k: 0, show: 'pts', h: `Chaque point est un étudiant : en x ses <b>heures d'étude</b> par semaine, en y sa <b>note</b>. On cherche la droite <b>ŷ = w·x + b</b> qui prédit le mieux la note.`, f: `${n} exemples (xᵢ, yᵢ) &nbsp;→&nbsp; trouver w et b` },
      { ph: 1, t: 'Droite de départ', k: 0, show: 'line', h: `On part d'une droite au hasard : ici <b>w = 0</b> et <b>b = 0</b>. Elle est très mauvaise, et c'est normal : l'algorithme va la corriger pas à pas.`, f: `ŷ = 0·x + 0` },
    ];
    const detail = Math.min(1, P.it);
    for (let k = 0; k < detail; k++) {
      const s = hist[k], nx = hist[k + 1], K = k + 1;
      steps.push(
        { ph: 2, t: `Itération ${K} : prédictions`, k, show: 'pred', h: `Pour chaque étudiant, la droite actuelle donne une note prédite ŷᵢ (points creux sur la droite).`, f: `ŷᵢ = ${f2(s.w)}·xᵢ + ${f2(s.b)}` },
        { ph: 2, t: `Itération ${K} : erreurs`, k, show: 'res', h: `L'écart entre la vraie note et la prédiction est l'<b>erreur</b> (segments roses). On résume toutes les erreurs par le <b>coût J</b> : la moyenne des erreurs au carré (MSE).`, f: `J(w,b) = (1/n) Σ (ŷᵢ − yᵢ)² = <b>${f2(s.J)}</b>` },
        { ph: 3, t: `Itération ${K} : gradient`, k, show: 'grad', h: `Le <b>gradient</b> indique comment le coût varie si on modifie w ou b. On va dans le sens <b>opposé</b> : la droite en pointillés montre où elle va aller.`, f: `∂J/∂w = (2/n) Σ (ŷᵢ − yᵢ)·xᵢ = <b>${f2(s.dw)}</b><br>∂J/∂b = (2/n) Σ (ŷᵢ − yᵢ) = <b>${f2(s.db)}</b>` },
        { ph: 3, t: `Itération ${K} : mise à jour`, k, show: 'upd', h: `On fait un pas de taille α dans la direction opposée au gradient. Le coût baisse : la droite se rapproche des points.`, f: `w ← ${f2(s.w)} − ${P.lr.toFixed(3)}×(${f2(s.dw)}) = <b>${f2(nx.w)}</b><br>b ← ${f2(s.b)} − ${P.lr.toFixed(3)}×(${f2(s.db)}) = <b>${f2(nx.b)}</b><br>J : ${f2(s.J)} → <b>${f2(nx.J)}</b>` },
      );
    }
    const rest = P.it - detail, chunk = Math.max(1, Math.ceil(rest / 24));
    for (let k = detail; k < P.it; k += chunk) {
      const k2 = Math.min(P.it, k + chunk);
      steps.push({ ph: 3, t: `Itérations ${k + 1} à ${k2}`, k, k2, show: 'fast', dur: 380, hold: 40,
        h: `On répète automatiquement : prédire, mesurer l'erreur, calculer le gradient, corriger. Regardez le point jaune descendre la « vallée » du coût dans le panneau.`, f: `w = <b>${f2(hist[k2].w)}</b> &nbsp; b = <b>${f2(hist[k2].b)}</b> &nbsp; J = <b>${f2(hist[k2].J)}</b>` });
    }
    const L = hist[P.it], my = pts.reduce((s, q) => s + q.y, 0) / n, ss = pts.reduce((s, q) => s + (q.y - my) ** 2, 0) / n, r2 = 1 - L.J / ss;
    const div = !isFinite(L.J) || L.J > hist[0].J;
    const XP = 8, YP = L.w * XP + L.b;
    steps.push({ ph: 4, t: 'Prédire une nouvelle valeur', k: P.it, show: 'predict', dur: 1800, h: `Un nouvel étudiant étudie <b>${XP} h</b> par semaine. On lit sa note prédite sur la droite : <b>ŷ = ${f2(L.w)}×${XP} + ${f2(L.b)} ≈ ${f2(YP, 1)} / 20</b>.`, f: `ŷ = ${f2(L.w)}·${XP} + ${f2(L.b)} = <b>${f2(YP)}</b>` });
    steps.push({ ph: 5, t: div ? 'Divergence !' : 'Résultat final', k: P.it, show: 'final',
      h: div ? `Le taux d'apprentissage α est <b>trop grand</b> : chaque pas dépasse le minimum et le coût explose. Diminuez α.`
             : `La droite a convergé. Interprétation : chaque heure d'étude en plus ajoute environ <b>${f2(L.w)} point</b> à la note. Le <b>R²</b> mesure la part de la variation des notes expliquée par le modèle.`,
      f: `ŷ = <b>${f2(L.w)}</b>·x + <b>${f2(L.b)}</b> &nbsp;&nbsp; J = ${f2(L.J)} &nbsp;&nbsp; R² = <b>${f2(r2)}</b>` });
    // bornes pour la vallée du coût
    const ols = lstsq(pts.map(q => [1, q.x]), pts.map(q => q.y));
    return { steps, pts, hist, cost, ols: { b: ols[0], w: ols[1] }, ymax: Math.max(...pts.map(q => q.y)) + 3, L, r2, XP, YP, div };
  },
  draw(c, W, H, k) {
    const { M, st, e } = k, F = frame(W, H, [0, 10], [0, Math.max(20, M.ymax)], 44);
    bg(c, W, H); axes(c, F, "Heures d'étude (x)", 'Note sur 20 (y)');
    const S = M.hist[Math.min(st.k, M.hist.length - 1)];
    let w = S.w, b = S.b;
    if (st.show === 'upd') { const N = M.hist[st.k + 1]; w = lerp(S.w, N.w, e); b = lerp(S.b, N.b, e); }
    if (st.show === 'fast') { const i = Math.round(lerp(st.k, st.k2, e)), N = M.hist[i]; w = N.w; b = N.b; }
    const appear = st.show === 'pts' ? e : 1;
    const lineOn = st.show !== 'pts';
    if (lineOn) {
      const yl = x => w * x + b;
      c.save(); c.beginPath(); c.rect(F.x0, F.y0 - 10, F.x1 - F.x0, F.y1 - F.y0 + 10); c.clip();
      if (st.show === 'grad') {
        const N = M.hist[st.k + 1];
        line(c, F.X(0), F.Y(N.w * 0 + N.b), F.X(10), F.Y(N.w * 10 + N.b), C.amber, 2, { dash: [7, 6], glow: 8, alpha: k.e });
      }
      line(c, F.X(0), F.Y(yl(0)), F.X(10), F.Y(yl(10)), C.violet, 4, { alpha: st.show === 'line' ? e : 1 });
      c.restore();
      // résidus (limités au cadre)
      c.save(); c.beginPath(); c.rect(F.x0, F.y0 - 10, F.x1 - F.x0, F.y1 - F.y0 + 10); c.clip();
      if (['res', 'grad', 'upd', 'fast', 'final'].includes(st.show)) {
        for (const q of M.pts) {
          const yp = yl(q.x), t = st.show === 'res' ? e : 1;
          line(c, F.X(q.x), F.Y(q.y), F.X(q.x), F.Y(lerp(q.y, yp, t)), C.pink, 1.8, { glow: 6, alpha: st.show === 'final' ? .5 : .9 });
        }
      }
      if (st.show === 'pred') for (const q of M.pts) dot(c, F.X(q.x), F.Y(clamp(yl(q.x), -50, 80)), 4.5 * e, C.violet, { fill: '#fff', ring: C.violet, ringW: 2.2 });
      c.restore();
    }
    M.pts.forEach((q, i) => {
      const d = clamp(appear * M.pts.length - i, 0, 1);
      if (d > 0) dot(c, F.X(q.x), F.Y(q.y) - (1 - d) * 40, 6.5, C.cyan, { alpha: d, ringW: 2.5 });
    });
    if (st.show === 'predict') {
      // nouvel étudiant : lecture de la prédiction sur la droite
      const xp = M.XP, yp = M.YP, t1 = clamp(e * 2, 0, 1), t2 = clamp(e * 2 - 1, 0, 1), A = '#f59e0b';
      line(c, F.X(xp), F.Y(F.yr[0]), F.X(xp), lerp(F.Y(F.yr[0]), F.Y(yp), t1), A, 2.5, { dash: [6, 5] });
      if (t2 > 0) line(c, F.X(xp), F.Y(yp), lerp(F.X(xp), F.x0, t2), F.Y(yp), A, 2.5, { dash: [6, 5] });
      if (t1 >= 1) {
        c.save(); c.fillStyle = rgba(A, .25); c.beginPath(); c.arc(F.X(xp), F.Y(yp), 15, 0, 7); c.fill(); c.restore();
        dot(c, F.X(xp), F.Y(yp), 9, A, { ringW: 3 });
        const bx = Math.min(F.X(xp) + 18, F.x1 - 136), by = F.Y(yp) + 16;
        c.save(); c.globalAlpha = t2; c.fillStyle = '#fff7e6'; c.strokeStyle = A; c.lineWidth = 2; c.beginPath(); c.roundRect(bx, by, 130, 52, 12); c.fill(); c.stroke(); c.restore();
        c.save(); c.globalAlpha = t2; text(c, `x = ${xp} h`, bx + 65, by + 17, '#92400e', '800 14px Inter,sans-serif'); text(c, `ŷ = ${f2(yp, 1).replace('.', ',')} / 20`, bx + 65, by + 37, '#92400e', '800 14px Inter,sans-serif'); c.restore();
      }
      text(c, String(xp), F.X(xp), F.y1 + 12, '#d97706', '800 12px Inter,sans-serif');
    }
    if (lineOn) {
      const bw = 196, bx = F.x0 + 14, by = F.y0 + 4;
      c.save(); c.fillStyle = '#fff'; c.strokeStyle = '#c4b5fd'; c.lineWidth = 2; c.beginPath(); c.roundRect(bx, by, bw, 50, 12); c.fill(); c.stroke(); c.restore();
      text(c, 'ŷ = w·x + b', bx + bw / 2, by + 16, '#5b21b6', '800 13.5px Inter,sans-serif');
      text(c, `ŷ = ${f2(w).replace('.', ',')}·x + ${f2(b).replace('.', ',')}`, bx + bw / 2, by + 35, '#5b21b6', '800 13.5px Inter,sans-serif');
    }
    if (st.show === 'grad') {
      const N = M.hist[st.k + 1];
      pill(c, F.x1 - 4, F.y0 + 4, `w ${N.w > S.w ? '↑' : '↓'}  b ${N.b > S.b ? '↑' : '↓'}`, C.amber, { align: 'right' });
    }
  },
  // Vallée du coût J(w,b) avec le chemin de la descente
  mini(c, W, H, k) {
    const { M, st, e } = k, o = M.ols, wr = [o.w - 1.6, o.w + 1.6], br = [o.b - 9, o.b + 9];
    if (!this._img || this._key !== M) {
      const res = 48, cv = document.createElement('canvas'); cv.width = cv.height = res;
      const x = cv.getContext('2d'), img = x.createImageData(res, res), J0 = M.cost(o.w, o.b);
      const vals = [];
      for (let j = 0; j < res; j++) for (let i = 0; i < res; i++) vals.push(Math.log(M.cost(lerp(wr[0], wr[1], i / (res - 1)), lerp(br[1], br[0], j / (res - 1))) - J0 + 1));
      const mx = Math.max(...vals);
      vals.forEach((v, n) => { const t = v / mx, col = mix(hex('#7c3aed'), hex(C.node), Math.sqrt(t)); img.data.set([...col, 255], n * 4); });
      x.putImageData(img, 0, 0); this._img = cv; this._key = M;
    }
    c.clearRect(0, 0, W, H);
    c.save(); c.imageSmoothingEnabled = true; c.beginPath(); c.roundRect(0, 18, W, H - 18, 10); c.clip(); c.drawImage(this._img, 0, 18, W, H - 18); c.restore();
    text(c, 'Vallée du coût J(w, b) et chemin parcouru', 4, 8, C.mut, '600 12px Inter,sans-serif', 'left');
    const X = w => (w - wr[0]) / (wr[1] - wr[0]) * W, Y = b => 18 + (1 - (b - br[0]) / (br[1] - br[0])) * (H - 18);
    let upto = st.show === 'fast' ? Math.round(lerp(st.k, st.k2, e)) : st.show === 'upd' ? st.k + (e > .5 ? 1 : 0) : st.k;
    const path = M.hist.slice(0, upto + 1).map(h => [clamp(X(h.w), -5, W + 5), clamp(Y(h.b), 13, H + 5)]);
    curve(c, path, C.amber, 2, 8);
    dot(c, X(o.w), Y(o.b), 4, C.lime, { glow: 10 });
    const p = path[path.length - 1]; dot(c, p[0], p[1], 6, C.amber, { glow: 16 });
    text(c, 'w →', W - 16, H - 8, C.mut, '600 11px Inter,sans-serif');
  },
  stats(k) {
    const { M, st, e } = k, i = st.show === 'fast' ? st.k2 : st.show === 'upd' && k.p >= 1 ? st.k + 1 : st.k, h = M.hist[Math.min(i, M.hist.length - 1)];
    return [['Itération', i], ['Coût J', isFinite(h.J) && h.J < 1e6 ? f2(h.J) : '∞'], ['w ; b', `${f2(h.w, 1)} ; ${f2(h.b, 1)}`]];
  },
});

/* ---------------------------------------------------------------
   2. RÉGRESSION LINÉAIRE MULTIVARIÉE — plan dans l'espace 3D
--------------------------------------------------------------- */
LAB.register({
  id: 'multi', title: 'Régression linéaire multivariée', short: 'Linéaire multivariée', family: 'Supervisé · Régression',
  phases: [['Données', C.cyan], ['Normalisation', C.violet], ['Prédiction & erreur', C.pink], ['Gradient', C.amber], ['Mise à jour', C.lime]],
  legend: [[C.cyan, 'appartements'], [C.violet, 'plan du modèle'], [C.pink, 'erreurs'], [C.amber, 'gradient']],
  hint: 'La scène tourne toute seule pour voir le plan en 3D.',
  params: [
    { id: 'n', label: "Nombre d'appartements", type: 'range', min: 15, max: 80, step: 5, value: 40 },
    { id: 'noise', label: 'Bruit sur le prix', type: 'range', min: 0, max: 1, step: .05, value: .3 },
    { id: 'lr', label: "Taux d'apprentissage α", type: 'range', min: .02, max: .5, step: .02, value: .1, fmt: v => v.toFixed(2) },
    { id: 'it', label: "Nombre d'itérations", type: 'range', min: 10, max: 150, step: 10, value: 60 },
  ],
  build(P) {
    const r = rng(5), raw = Array.from({ length: P.n }, () => {
      const s = 40 + r() * 140, d = .5 + r() * 19; return { s, d, y: 1.3 * s - 4.5 * d + 40 + gauss(r) * 40 * P.noise };
    });
    const st = a => { const m = a.reduce((x, y) => x + y, 0) / a.length, sd = Math.sqrt(a.reduce((x, y) => x + (y - m) ** 2, 0) / a.length); return { m, sd }; };
    const Ss = st(raw.map(q => q.s)), Sd = st(raw.map(q => q.d)), Sy = st(raw.map(q => q.y));
    const pts = raw.map(q => ({ ...q, u: (q.s - Ss.m) / Ss.sd, v: (q.d - Sd.m) / Sd.sd, w: (q.y - Sy.m) / Sy.sd }));
    const n = pts.length, cost = h => pts.reduce((a, q) => a + (h.w1 * q.u + h.w2 * q.v + h.b - q.w) ** 2, 0) / n;
    const hist = [{ w1: 0, w2: 0, b: 0 }]; hist[0].J = cost(hist[0]);
    for (let k = 0; k < P.it; k++) {
      const h = hist[k]; let g1 = 0, g2 = 0, gb = 0;
      for (const q of pts) { const e = h.w1 * q.u + h.w2 * q.v + h.b - q.w; g1 += 2 * e * q.u / n; g2 += 2 * e * q.v / n; gb += 2 * e / n; }
      Object.assign(h, { g1, g2, gb });
      const N = { w1: h.w1 - P.lr * g1, w2: h.w2 - P.lr * g2, b: h.b - P.lr * gb }; N.J = cost(N); hist.push(N);
    }
    const steps = [
      { ph: 0, t: 'Les données en 3D', k: 0, show: 'raw', h: `Chaque point est un appartement décrit par <b>deux variables</b> : sa surface x${sub(1)} et sa distance au centre x${sub(2)}. La hauteur est son <b>prix</b> y. Avec deux variables, le modèle n'est plus une droite mais un <b>plan</b>.`, f: `ŷ = w${sub(1)}·x${sub(1)} + w${sub(2)}·x${sub(2)} + b` },
      { ph: 1, t: 'Normalisation des variables', k: 0, show: 'norm', h: `La surface (40 à 180 m²) et la distance (0,5 à 20 km) n'ont pas la même échelle. On les <b>centre et réduit</b> pour que la descente de gradient avance au même rythme sur chaque poids.`, f: `x' = (x − moyenne) / écart-type<br>surface : moyenne ${f2(Ss.m, 0)} m², écart-type ${f2(Ss.sd, 0)}<br>distance : moyenne ${f2(Sd.m, 1)} km, écart-type ${f2(Sd.sd, 1)}` },
      { ph: 2, t: 'Plan initial', k: 0, show: 'plane', h: `On part d'un plan plat (tous les poids à 0). Les segments roses montrent l'erreur de chaque appartement.`, f: `w${sub(1)} = 0, w${sub(2)} = 0, b = 0 &nbsp;→&nbsp; J = <b>${f2(hist[0].J)}</b>` },
    ];
    for (let k = 0; k < 2; k++) {
      const h = hist[k], N = hist[k + 1];
      steps.push(
        { ph: 3, t: `Itération ${k + 1} : un gradient par poids`, k, show: 'grad', h: `Il y a maintenant <b>un gradient par variable</b>. Chacun dit comment incliner le plan dans sa direction (barres dans le panneau).`, f: `∂J/∂w${sub(1)} = <b>${f2(h.g1)}</b><br>∂J/∂w${sub(2)} = <b>${f2(h.g2)}</b><br>∂J/∂b = <b>${f2(h.gb)}</b>` },
        { ph: 4, t: `Itération ${k + 1} : le plan s'incline`, k, show: 'upd', h: `Tous les poids sont mis à jour <b>en même temps</b>. Le plan s'incline vers les points.`, f: `w${sub(1)} = <b>${f2(N.w1)}</b>, w${sub(2)} = <b>${f2(N.w2)}</b>, b = <b>${f2(N.b)}</b><br>J : ${f2(h.J)} → <b>${f2(N.J)}</b>` });
    }
    const chunk = Math.max(1, Math.ceil((P.it - 2) / 30));
    for (let k = 2; k < P.it; k += chunk) { const k2 = Math.min(P.it, k + chunk);
      steps.push({ ph: 4, t: `Itérations ${k + 1} à ${k2}`, k, k2, show: 'fast', dur: 380, hold: 40, h: `Le plan continue de s'ajuster jusqu'à épouser le nuage de points.`, f: `J = <b>${f2(hist[k2].J)}</b>` }); }
    const L = hist[P.it];
    steps.push({ ph: 4, t: 'Interprétation des poids', k: P.it, show: 'final',
      h: `Les poids (variables normalisées) se comparent directement : la <b>surface</b> fait ${L.w1 > 0 ? 'monter' : 'baisser'} le prix (w${sub(1)} = ${f2(L.w1)}), la <b>distance</b> le fait ${L.w2 > 0 ? 'monter' : 'baisser'} (w${sub(2)} = ${f2(L.w2)}). La surface compte ${f2(Math.abs(L.w1 / (L.w2 || 1e-9)), 1)} fois plus.`,
      f: `ŷ' = <b>${f2(L.w1)}</b>·surface' + (<b>${f2(L.w2)}</b>)·distance' + ${f2(L.b)} &nbsp; R² = <b>${f2(1 - L.J)}</b>` });
    return { steps, pts, hist };
  },
  draw(c, W, H, k) {
    const { M, st, e, now } = k; bg(c, W, H);
    const th = -0.7 + Math.sin(now / 4200) * .45, el = .42, s = Math.min(W * .15, H * .145), cx = W / 2 - 10, cy = H / 2 + 28;
    const norm = st.show === 'raw' ? 0 : st.show === 'norm' ? e : 1;
    const pos = q => [lerp((q.s - 110) / 50, q.u, norm), lerp((q.d - 10) / 6, q.v, norm), lerp((q.y - 160) / 70, q.w, norm)];
    const P3 = (u, v, w) => [cx + s * (u * Math.cos(th) - v * Math.sin(th)), cy - s * (w * Math.cos(el) * 1.1 + (u * Math.sin(th) + v * Math.cos(th)) * Math.sin(el)), u * Math.sin(th) + v * Math.cos(th)];
    // axes
    // sol quadrillé (repère de profondeur)
    for (let i = 0; i <= 8; i++) { const t = -2 + i * .5, a = P3(t, -2, -2), b = P3(t, 2, -2), a2 = P3(-2, t, -2), b2 = P3(2, t, -2);
      line(c, a[0], a[1], b[0], b[1], '#e9e5fb', 1); line(c, a2[0], a2[1], b2[0], b2[1], '#e9e5fb', 1); }
    const ax = [[[-2, -2, -2], [2.3, -2, -2], 'x₁ surface (m²)'], [[-2, -2, -2], [-2, 2.3, -2], 'x₂ distance (km)'], [[-2, -2, -2], [-2, -2, 2.5], 'y prix (k€)']];
    for (const [a, b, l] of ax) { const A = P3(...a), B = P3(...b); line(c, A[0], A[1], B[0], B[1], '#4b4f7a', 2); text(c, l, B[0], B[1] - 12, '#3a3d66', '700 12.5px Inter,sans-serif'); }
    // plan
    let h = M.hist[Math.min(st.k, M.hist.length - 1)];
    if (st.show === 'upd') { const N = M.hist[st.k + 1]; h = { w1: lerp(h.w1, N.w1, e), w2: lerp(h.w2, N.w2, e), b: lerp(h.b, N.b, e) }; }
    if (st.show === 'fast') h = M.hist[Math.round(lerp(st.k, st.k2, e))];
    const plane = !['raw', 'norm'].includes(st.show), pa = st.show === 'plane' ? e : 1, zf = (u, v) => clamp(h.w1 * u + h.w2 * v + h.b, -2.6, 2.6);
    if (plane) {
      for (let i = 0; i <= 8; i++) {
        const t = -2 + i * .5;
        const a = P3(t, -2, zf(t, -2)), b = P3(t, 2, zf(t, 2)), a2 = P3(-2, t, zf(-2, t)), b2 = P3(2, t, zf(2, t));
        line(c, a[0], a[1], b[0], b[1], C.violet, 1.3, { alpha: .5 * pa }); line(c, a2[0], a2[1], b2[0], b2[1], C.violet, 1.3, { alpha: .5 * pa });
      }
      const q = [P3(-2, -2, zf(-2, -2)), P3(2, -2, zf(2, -2)), P3(2, 2, zf(2, 2)), P3(-2, 2, zf(-2, 2))];
      c.save(); c.globalAlpha = .12 * pa; c.fillStyle = C.violet; c.beginPath(); q.forEach(([x, y], i) => i ? c.lineTo(x, y) : c.moveTo(x, y)); c.closePath(); c.fill(); c.restore();
    }
    const pts = M.pts.map(q => { const [u, v, w] = pos(q); return { q, u, v, w, p: P3(u, v, w) }; }).sort((a, b) => b.p[2] - a.p[2]);
    for (const o of pts) {
      if (plane) { const z = zf(o.u, o.v), B = P3(o.u, o.v, z); line(c, o.p[0], o.p[1], B[0], B[1], C.pink, 1.4, { alpha: .75 * pa, glow: 5 }); }
      dot(c, o.p[0], o.p[1], 5 + (2 - o.p[2]) * .7, C.cyan, { ringW: 2 });
    }
    if (plane) { const bw = 250, bx = W - bw - 8, by = 6;
      c.save(); c.fillStyle = '#fff'; c.strokeStyle = '#c4b5fd'; c.lineWidth = 2; c.beginPath(); c.roundRect(bx, by, bw, 50, 12); c.fill(); c.stroke(); c.restore();
      text(c, 'ŷ = w₁·x₁ + w₂·x₂ + b', bx + bw / 2, by + 16, '#5b21b6', '800 13.5px Inter,sans-serif');
      text(c, `ŷ = ${f2(h.w1)}·x₁ ${h.w2 < 0 ? '−' : '+'} ${f2(Math.abs(h.w2))}·x₂ ${h.b < 0 ? '−' : '+'} ${f2(Math.abs(h.b))}`, bx + bw / 2, by + 35, '#5b21b6', '800 13.5px Inter,sans-serif'); }
  },
  mini(c, W, H, k) {
    const { M, st } = k, h = M.hist[Math.min(st.k, M.hist.length - 1)], N = st.show === 'fast' ? M.hist[st.k2] : st.show === 'final' ? M.hist[M.hist.length - 1] : h;
    c.clearRect(0, 0, W, H);
    const showG = st.show === 'grad', vals = showG ? [h.g1, h.g2, h.gb] : [N.w1, N.w2, N.b], col = showG ? C.amber : C.lime;
    text(c, showG ? 'Gradient de chaque poids' : 'Valeur des poids', 4, 8, C.mut, '600 12px Inter,sans-serif', 'left');
    const labels = ['w₁ surface', 'w₂ distance', 'b biais'], mx = Math.max(1, ...vals.map(Math.abs)), mid = W * .62;
    vals.forEach((v, i) => {
      const y = 38 + i * 38, len = v / mx * (W - mid - 50) * (v < 0 ? (mid - 100) / (W - mid - 50) : 1);
      text(c, labels[i], 4, y, C.ink, '600 12px Inter,sans-serif', 'left');
      line(c, mid, y - 12, mid, y + 12, C.mut, 1, { alpha: .5 });
      c.save(); c.fillStyle = col; c.fillRect(Math.min(mid, mid + len), y - 8, Math.abs(len), 16); c.restore();
      text(c, f2(v), mid + Math.max(0, len) + 24, y, col, '700 12px Inter,sans-serif');
    });
  },
  stats(k) { const { M, st } = k, i = st.show === 'fast' ? st.k2 : st.k, h = M.hist[Math.min(i, M.hist.length - 1)]; return [['Itération', i], ['Coût J', f2(h.J)], ['R²', f2(1 - h.J)]]; },
});

/* ---------------------------------------------------------------
   Outils polynomiaux (communs à Polynomiale et Ridge/Lasso)
--------------------------------------------------------------- */
function polyData(n, noise, seed) {
  const r = rng(seed * 31), f = x => Math.sin(2.6 * x) * 1.1 + .4 * x;
  const all = Array.from({ length: n }, () => { const x = r() * 2 - 1; return { x, y: f(x) + gauss(r) * noise * .25 }; });
  all.forEach((q, i) => q.test = i % 3 === 2);
  return { tr: all.filter(q => !q.test), te: all.filter(q => q.test), f };
}
const feats = (x, d) => Array.from({ length: d + 1 }, (_, k) => x ** k);
const predP = (w, x) => w.reduce((s, c, k) => s + c * x ** k, 0);
const mse = (w, pts) => pts.reduce((s, q) => s + (predP(w, q.x) - q.y) ** 2, 0) / pts.length;

/* ---------------------------------------------------------------
   3. RÉGRESSION POLYNOMIALE — du sous- au sur-apprentissage
--------------------------------------------------------------- */
LAB.register({
  id: 'poly', title: 'Régression polynomiale', short: 'Polynomiale', family: 'Supervisé · Régression',
  phases: [['Données', C.cyan], ['Nouvelles variables', C.violet], ['Sous-apprentissage', C.pink], ['Bon compromis', C.lime], ['Sur-apprentissage', C.amber]],
  legend: [[C.cyan, 'entraînement'], [C.amber, 'test (jamais vus)'], [C.lime, 'courbe du modèle']],
  params: [
    { id: 'dmax', label: 'Degré maximal exploré', type: 'range', min: 4, max: 15, step: 1, value: 12 },
    { id: 'n', label: 'Nombre de points', type: 'range', min: 12, max: 90, step: 3, value: 30 },
    { id: 'noise', label: 'Bruit', type: 'range', min: 0, max: 2, step: .1, value: 1 },
    { id: 'seed', label: 'Jeu de données', type: 'select', value: 1, options: [[1, 'Tirage A'], [2, 'Tirage B'], [3, 'Tirage C']] },
  ],
  build(P) {
    const D = polyData(P.n, P.noise, P.seed), fits = [null];
    for (let d = 1; d <= P.dmax; d++) {
      const w = lstsq(D.tr.map(q => feats(q.x, d)), D.tr.map(q => q.y), 1e-7);
      fits.push({ d, w, tr: mse(w, D.tr), te: mse(w, D.te) });
    }
    const best = fits.slice(1).reduce((a, b) => b.te < a.te ? b : a);
    // phases toujours dans l'ordre : trop simple → bon compromis → trop flexible
    let pmax = 2;
    const phase = f => { const raw = f.d < best.d ? (f.te > best.te * 1.15 ? 2 : 3) : f.d > best.d && (f.te > best.te * 1.15 || f.d >= best.d + 4) ? 4 : 3; pmax = Math.max(pmax, raw); return pmax; };
    const steps = [
      { ph: 0, t: 'Les données', d: 0, h: `Les points suivent une relation <b>courbe</b> : une droite ne suffira pas. Les points jaunes sont mis de côté pour le <b>test</b> : le modèle ne les voit jamais pendant l'apprentissage.`, f: `${D.tr.length} points d'entraînement, ${D.te.length} points de test` },
      { ph: 1, t: 'Créer de nouvelles variables', d: 0, basis: true, h: `L'astuce : à partir de x, on fabrique <b>x², x³, …</b> comme nouvelles variables. Le modèle reste une régression <b>linéaire</b> dans ces variables, mais il peut maintenant tracer des courbes.`, f: `ŷ = w₀ + w₁·x + w₂·x² + … + w<sub>d</sub>·x<sup>d</sup>` },
    ];
    for (let d = 1; d <= P.dmax; d++) {
      const f = fits[d], ph = phase(f);
      const msg = ph === 2 ? `Le modèle est <b>trop simple</b> : il rate la forme des données. Erreurs d'entraînement et de test élevées.`
        : ph === 4 ? `Le modèle devient <b>trop flexible</b> : il colle aux points d'entraînement (erreur très basse) mais oscille entre eux. L'erreur de <b>test remonte</b> : il apprend le bruit.`
        : `La courbe suit bien la tendance sans coller au bruit : l'erreur de <b>test</b> est faible.`;
      steps.push({ ph, t: `Degré ${d}${d === best.d ? ' — le meilleur' : ''}`, d, h: msg, f: `ŷ = ${f.w.slice(0, 4).map((c, k) => `${f2(c)}${k ? (k === 1 ? 'x' : `x<sup>${k}</sup>`) : ''}`).join(' + ')}${d > 3 ? ' + …' : ''}<br>Erreur entraînement = <b>${f2(f.tr, 3)}</b> &nbsp; Erreur test = <b>${f2(f.te, 3)}</b>`, dur: 1100 });
    }
    steps.push({ ph: 3, t: `Conclusion : degré ${best.d}`, d: best.d, final: true, h: `On choisit le degré qui minimise l'erreur sur les données de <b>test</b>, pas celle d'entraînement. C'est le compromis <b>biais / variance</b>.`, f: `Meilleur degré = <b>${best.d}</b> &nbsp; Erreur test = <b>${f2(best.te, 3)}</b>` });
    return { steps, D, fits, best };
  },
  draw(c, W, H, k) {
    const { M, st, e } = k, F = frame(W, H, [-1.05, 1.05], [-2.6, 2.6], 40); bg(c, W, H); axes(c, F, 'x', 'y');
    if (st.basis) {
      const cols = [C.violet, C.pink, C.amber, C.lime];
      [1, 2, 3, 4].forEach((d, i) => { const t = clamp(e * 4 - i, 0, 1); if (t <= 0) return;
        const pts = []; for (let j = 0; j <= 80; j++) { const x = -1 + 2 * j / 80; pts.push([F.X(x), F.Y(x ** d * 2)]); }
        c.save(); c.globalAlpha = t; curve(c, pts, cols[i], 2.5, 12); c.restore();
        pill(c, F.X(1) - 8, F.Y(2) + 18 + i * 26, d === 1 ? 'x' : `x${['', '', '²', '³', '⁴'][d]}`, cols[i], { align: 'right' }); });
    }
    if (st.d > 0) {
      const cur = M.fits[st.d], prev = M.fits[Math.max(1, st.d - 1)], t = st.final || st.d === 1 ? 1 : e;
      const pts = []; for (let j = 0; j <= 160; j++) { const x = -1 + 2 * j / 160; pts.push([F.X(x), F.Y(clamp(lerp(predP(prev.w, x), predP(cur.w, x), t), -3, 3))]); }
      c.save(); c.beginPath(); c.rect(F.x0, F.y0, F.x1 - F.x0, F.y1 - F.y0); c.clip(); curve(c, pts, C.lime, 3.5, 16); c.restore();
      pill(c, F.x0 + 8, F.y0 + 6, `degré ${st.d}`, C.lime, { align: 'left', font: '800 14px Outfit,Inter,sans-serif' });
    }
    for (const q of M.D.tr) dot(c, F.X(q.x), F.Y(q.y), 5.5, C.cyan, { glow: 12 });
    for (const q of M.D.te) dot(c, F.X(q.x), F.Y(q.y), 5.5, C.amber, { fill: C.bg, ring: C.amber, ringW: 2.2, glow: 10 });
  },
  mini(c, W, H, k) {
    const { M, st } = k; c.clearRect(0, 0, W, H);
    text(c, 'Erreur selon le degré (échelle log)', 4, 8, C.mut, '600 12px Inter,sans-serif', 'left');
    const f = M.fits.slice(1), lg = v => Math.log10(v + 1e-4), all = f.flatMap(x => [lg(x.tr), lg(x.te)]), mn = Math.min(...all), mx = Math.max(...all);
    const X = d => 14 + (d - 1) / (f.length - 1) * (W - 28), Y = v => H - 14 - (lg(v) - mn) / (mx - mn || 1) * (H - 40);
    const upto = st.d || 0;
    curve(c, f.filter(x => x.d <= upto).map(x => [X(x.d), Y(x.tr)]), C.cyan, 2.2, 8);
    curve(c, f.filter(x => x.d <= upto).map(x => [X(x.d), Y(x.te)]), C.amber, 2.2, 8);
    if (upto) { line(c, X(upto), 22, X(upto), H - 8, C.lime, 1.2, { dash: [4, 4] }); }
    if (st.final) dot(c, X(M.best.d), Y(M.best.te), 6, C.lime, { glow: 16 });
    text(c, 'entraînement', W - 6, H - 30, C.cyan, '600 11px Inter,sans-serif', 'right'); text(c, 'test', W - 6, 30, C.amber, '600 11px Inter,sans-serif', 'right');
  },
  stats(k) { const { M, st } = k, f = M.fits[st.d]; return [['Degré', st.d || '–'], ['Erreur entr.', f ? f2(f.tr, 3) : '–'], ['Erreur test', f ? f2(f.te, 3) : '–', C.amber]]; },
});

/* ---------------------------------------------------------------
   4. RIDGE / LASSO — la pénalité écrase les coefficients
--------------------------------------------------------------- */
LAB.register({
  id: 'ridge', title: 'Régression régularisée : Ridge / Lasso', short: 'Ridge / Lasso', family: 'Supervisé · Régression',
  phases: [['Sur-apprentissage', C.amber], ['Pénalité faible', C.pink], ['Meilleur α', C.lime], ['Pénalité trop forte', C.violet]],
  legend: [[C.cyan, 'entraînement'], [C.amber, 'test'], [C.lime, 'modèle régularisé'], ['#8b93c9', 'modèle sans pénalité']],
  params: [
    { id: 'm', label: 'Méthode', type: 'select', value: 'lasso', options: [['ridge', 'Ridge (L2)'], ['lasso', 'Lasso (L1)']] },
    { id: 'deg', label: 'Degré du polynôme', type: 'range', min: 6, max: 15, step: 1, value: 12 },
    { id: 'noise', label: 'Bruit', type: 'range', min: .2, max: 2, step: .1, value: 1 },
    { id: 'seed', label: 'Jeu de données', type: 'select', value: 2, options: [[1, 'Tirage A'], [2, 'Tirage B'], [3, 'Tirage C']] },
  ],
  build(P) {
    const D = polyData(26, P.noise, P.seed), d = P.deg;
    // variables standardisées (x, x², …) pour que la pénalité soit équitable
    const raw = D.tr.map(q => feats(q.x, d).slice(1)), n = raw.length;
    const mu = Array.from({ length: d }, (_, j) => raw.reduce((s, r) => s + r[j], 0) / n);
    const sd = Array.from({ length: d }, (_, j) => Math.sqrt(raw.reduce((s, r) => s + (r[j] - mu[j]) ** 2, 0) / n) || 1);
    const Z = raw.map(r => r.map((v, j) => (v - mu[j]) / sd[j])), ym = D.tr.reduce((s, q) => s + q.y, 0) / n, yc = D.tr.map(q => q.y - ym);
    const pred = (w, x) => ym + feats(x, d).slice(1).reduce((s, v, j) => s + w[j] * (v - mu[j]) / sd[j], 0);
    const err = (w, pts) => pts.reduce((s, q) => s + (pred(w, q.x) - q.y) ** 2, 0) / pts.length;
    const ridge = lam => { const A = Array.from({ length: d }, (_, i) => Array.from({ length: d }, (_, j) => Z.reduce((s, r) => s + r[i] * r[j], 0) / n + (i === j ? lam : 0)));
      return LAB.solve(A, Array.from({ length: d }, (_, i) => Z.reduce((s, r, k) => s + r[i] * yc[k], 0) / n)); };
    let wl = Array(d).fill(0);
    const lasso = lam => { const w = [...wl];
      for (let it = 0; it < 3000; it++) { let ch = 0;
        for (let j = 0; j < d; j++) { let rho = 0; for (let k = 0; k < n; k++) { let p = 0; for (let m = 0; m < d; m++) if (m !== j) p += Z[k][m] * w[m]; rho += Z[k][j] * (yc[k] - p); }
          rho /= n; const nw = Math.sign(rho) * Math.max(0, Math.abs(rho) - lam); ch = Math.max(ch, Math.abs(nw - w[j])); w[j] = nw; }
        if (ch < 1e-7) break; }
      wl = w; return w; };
    const lams = Array.from({ length: 15 }, (_, i) => 10 ** (-5 + i * (P.m === 'lasso' ? 5.3 : 7.3) / 14));
    const w0 = ridge(1e-10), path = lams.map(l => { const w = P.m === 'lasso' ? lasso(l) : ridge(l); return { l, w, tr: err(w, D.tr), te: err(w, D.te), z: w.filter(v => Math.abs(v) < 1e-6).length }; });
    const best = path.reduce((a, b) => b.te < a.te ? b : a), bi = path.indexOf(best);
    const name = P.m === 'lasso' ? 'Lasso' : 'Ridge', pen = P.m === 'lasso' ? 'α·Σ|wⱼ|' : 'α·Σwⱼ²';
    const steps = [{ ph: 0, t: 'Sans régularisation', i: -1, h: `Un polynôme de degré ${d} sur peu de points : la courbe oscille pour passer par tous les points, et ses <b>coefficients deviennent énormes</b> (barres du bas). C'est le sur-apprentissage.`, f: `Erreur entr. = <b>${f2(err(w0, D.tr), 3)}</b> &nbsp; Erreur test = <b>${f2(err(w0, D.te), 3)}</b>` },
      { ph: 1, t: `Ajouter une pénalité (${name})`, i: -1, h: `On modifie le coût : en plus de l'erreur, on <b>pénalise la taille des coefficients</b>. α règle la force de la pénalité. ${P.m === 'lasso' ? 'Lasso (valeur absolue) peut mettre des coefficients <b>exactement à zéro</b>.' : 'Ridge (carré) réduit tous les coefficients sans les annuler.'}`, f: `J = MSE + ${pen}` }];
    // zone du bon compromis : plage continue autour du meilleur α (pas de retour en arrière)
    let lo = bi, hi = bi; while (lo > 0 && path[lo - 1].te <= best.te * 1.12) lo--; while (hi < path.length - 1 && path[hi + 1].te <= best.te * 1.12) hi++;
    const zone = (p, i) => i < lo ? 1 : i <= hi ? 2 : 3;
    path.forEach((p, i) => steps.push({ ph: zone(p, i), t: `α = ${p.l < .01 ? p.l.toExponential(0) : f2(p.l, p.l < 1 ? 3 : 1)}`, i, dur: 1000,
      h: zone(p, i) === 1 ? `La pénalité commence à calmer les oscillations : les coefficients rétrécissent.` : zone(p, i) === 2 ? `${i === bi ? '<b>Meilleur compromis</b> : l\'erreur de test est la plus basse.' : 'Zone du <b>bon compromis</b> : erreur de test proche du minimum.'} La courbe est lisse et suit la tendance.` : `La pénalité est trop forte : le modèle devient trop simple (sous-apprentissage). ${p.z === d ? 'Tous les coefficients sont à zéro : il ne reste qu\'une droite horizontale.' : ''}`,
      f: `Erreur entr. = <b>${f2(p.tr, 3)}</b> &nbsp; Erreur test = <b>${f2(p.te, 3)}</b>${P.m === 'lasso' ? `<br>Coefficients à zéro : <b>${p.z} / ${d}</b>` : ''}` }));
    steps.push({ ph: 2, t: 'On retient le meilleur α', i: bi, final: true, h: `On choisit α par validation : celui qui minimise l'erreur de <b>test</b>. ${P.m === 'lasso' ? `Lasso a gardé seulement <b>${d - best.z}</b> variables sur ${d} : c'est aussi une sélection de variables.` : ''}`, f: `α = <b>${best.l.toExponential(1)}</b> &nbsp; Erreur test = <b>${f2(best.te, 3)}</b>` });
    return { steps, D, path, w0, pred, d, bi };
  },
  draw(c, W, H, k) {
    const { M, st, e } = k; bg(c, W, H);
    const top = Math.max(200, H * .6), F = frame(W, top, [-1.05, 1.05], [-2.6, 2.6], 32);
    const plot = (w, col, wd, glow, a = 1) => { const pts = []; for (let j = 0; j <= 160; j++) { const x = -1 + 2 * j / 160; pts.push([F.X(x), F.Y(clamp(M.pred(w, x), -3, 3))]); }
      c.save(); c.globalAlpha = a; c.beginPath(); c.rect(F.x0, F.y0, F.x1 - F.x0, F.y1 - F.y0); c.clip(); curve(c, pts, col, wd, glow); c.restore(); };
    const prevW = st.i <= 0 ? M.w0 : M.path[st.i - 1].w, curW = st.i < 0 ? M.w0 : M.path[st.i].w, t = st.i < 0 || st.final ? 1 : e;
    const w = curW.map((v, j) => lerp(prevW[j], v, t));
    if (st.i >= 0) plot(M.w0, '#8b93c9', 1.6, 0, .55);
    plot(w, st.i < 0 ? C.amber : C.lime, 3.5, 16);
    for (const q of M.D.tr) dot(c, F.X(q.x), F.Y(q.y), 5, C.cyan, { glow: 10 });
    for (const q of M.D.te) dot(c, F.X(q.x), F.Y(q.y), 5, C.amber, { fill: C.bg, ring: C.amber, ringW: 2, glow: 8 });
    // barres des coefficients
    const y0 = top + 26, h = H - y0 - 22, mid = y0 + h / 2, bw = (W - 80) / M.d, mx = Math.max(...M.w0.map(Math.abs), 1), lg = v => Math.log10(1 + Math.abs(v) * 100) / Math.log10(1 + mx * 100);
    text(c, 'Coefficients w₁ … w' + sub(M.d) + ' (échelle logarithmique)', 14, top + 8, C.mut, '600 12px Inter,sans-serif', 'left');
    line(c, 40, mid, W - 40, mid, C.mut, 1, { alpha: .5 });
    w.forEach((v, j) => {
      const s = Math.sign(v) * lg(v), len = s * (h / 2 - 4), x = 40 + j * bw + bw * .18, zero = Math.abs(v) < 1e-6;
      const col = v >= 0 ? C.cyan : C.pink;
      c.save(); c.fillStyle = col; c.fillRect(x, Math.min(mid, mid - len), bw * .64, Math.abs(len) || 1); c.restore();
      if (zero && st.i >= 0) text(c, '0', x + bw * .32, mid - 10, C.lime, '800 12px Inter,sans-serif');
      text(c, 'w' + sub(j + 1), x + bw * .32, y0 + h + 10, C.mut, '600 10.5px Inter,sans-serif');
    });
  },
  mini(c, W, H, k) {
    const { M, st } = k; c.clearRect(0, 0, W, H);
    text(c, "Erreur selon α (échelle log)", 4, 8, C.mut, '600 12px Inter,sans-serif', 'left');
    const p = M.path, lg = v => Math.log10(v + 1e-4), all = p.flatMap(x => [lg(x.tr), lg(x.te)]), mn = Math.min(...all), mx = Math.max(...all);
    const X = i => 14 + i / (p.length - 1) * (W - 28), Y = v => H - 14 - (lg(v) - mn) / (mx - mn || 1) * (H - 40);
    curve(c, p.map((x, i) => [X(i), Y(x.tr)]), C.cyan, 2, 6); curve(c, p.map((x, i) => [X(i), Y(x.te)]), C.amber, 2.4, 8);
    if (st.i >= 0) dot(c, X(st.i), Y(p[st.i].te), 6, C.lime, { glow: 16 });
    text(c, 'α →', W - 14, H - 6, C.mut, '600 11px Inter,sans-serif');
  },
  stats(k) { const { M, st } = k, p = st.i >= 0 ? M.path[st.i] : null;
    return [['α', p ? p.l.toExponential(0) : '0'], ['Erreur test', p ? f2(p.te, 3) : '–', C.amber], ['Coef. nuls', p ? `${p.z}/${M.d}` : `0/${M.d}`, C.lime]]; },
});

/* ---------------------------------------------------------------
   5. COMPARAISON DES RÉGRESSIONS — mêmes données pour tous
--------------------------------------------------------------- */
// Ajuste un polynôme de degré d (variables standardisées), sans pénalité, Ridge ou Lasso
function regFit(tr, d, kind = 'none', lam = 0) {
  const raw = tr.map(q => feats(q.x, d).slice(1)), n = raw.length;
  const mu = Array.from({ length: d }, (_, j) => raw.reduce((s, r) => s + r[j], 0) / n);
  const sd = Array.from({ length: d }, (_, j) => Math.sqrt(raw.reduce((s, r) => s + (r[j] - mu[j]) ** 2, 0) / n) || 1);
  const Z = raw.map(r => r.map((v, j) => (v - mu[j]) / sd[j])), ym = tr.reduce((s, q) => s + q.y, 0) / n, yc = tr.map(q => q.y - ym);
  let w;
  if (kind === 'lasso') {
    w = Array(d).fill(0);
    for (let it = 0; it < 4000; it++) { let ch = 0;
      for (let j = 0; j < d; j++) { let rho = 0;
        for (let k = 0; k < n; k++) { let p = 0; for (let m = 0; m < d; m++) if (m !== j) p += Z[k][m] * w[m]; rho += Z[k][j] * (yc[k] - p); }
        rho /= n; const nw = Math.sign(rho) * Math.max(0, Math.abs(rho) - lam); ch = Math.max(ch, Math.abs(nw - w[j])); w[j] = nw; }
      if (ch < 1e-7) break; }
  } else {
    const A = Array.from({ length: d }, (_, i) => Array.from({ length: d }, (_, j) => Z.reduce((s, r) => s + r[i] * r[j], 0) / n + (i === j ? (kind === 'ridge' ? lam : 1e-10) : 0)));
    w = LAB.solve(A, Array.from({ length: d }, (_, i) => Z.reduce((s, r, k) => s + r[i] * yc[k], 0) / n));
  }
  const f = x => ym + feats(x, d).slice(1).reduce((s, v, j) => s + w[j] * (v - mu[j]) / sd[j], 0);
  return { f, w, zeros: w.filter(v => Math.abs(v) < 1e-6).length };
}
LAB.register({
  id: 'cmpReg', title: 'Comparaison des algorithmes de régression', short: 'Comparaison régression', pill: '⚖ Comparaison', family: 'Supervisé · Régression · Bilan',
  phases: [['Mêmes données', C.cyan], ['Chaque modèle', C.amber], ['Classement', C.lime]],
  legend: [[C.cyan, 'entraînement'], [C.amber, 'test (jamais vus)']],
  params: [
    { id: 'noise', label: 'Bruit', type: 'range', min: .2, max: 2, step: .1, value: 1 },
    { id: 'n', label: 'Nombre de points', type: 'range', min: 18, max: 90, step: 3, value: 30 },
    { id: 'seed', label: 'Jeu de données', type: 'select', value: 2, options: [[1, 'Tirage A'], [2, 'Tirage B'], [3, 'Tirage C']] },
  ],
  build(P) {
    const D = polyData(P.n, P.noise, P.seed);
    const defs = [
      ['Linéaire', regFit(D.tr, 1), C.amber, 'Une <b>droite</b> : trop simple pour cette forme courbe, elle rate la tendance (sous-apprentissage).'],
      ['Polynomiale (degré 3)', regFit(D.tr, 3), C.lime, 'Un polynôme de <b>degré modéré</b> suit la courbe sans coller au bruit.'],
      ['Polynomiale (degré 12)', regFit(D.tr, 12), C.pink, 'Degré 12 <b>sans pénalité</b> : la courbe oscille pour passer par tous les points (sur-apprentissage).'],
      ['Ridge (degré 12, α = 0,01)', regFit(D.tr, 12, 'ridge', .01), C.cyan, 'Le même degré 12, mais <b>Ridge</b> réduit les coefficients : la courbe redevient lisse.'],
      ['Lasso (degré 12, α = 0,01)', regFit(D.tr, 12, 'lasso', .01), C.violet, '<b>Lasso</b> met des coefficients à zéro : il garde seulement les puissances utiles.'],
    ];
    const err = (f, pts) => pts.reduce((s, q) => s + (f(q.x) - q.y) ** 2, 0) / pts.length;
    const res = defs.map(([name, m, col, desc]) => ({ name, f: m.f, col, desc, zeros: m.zeros, tr: err(m.f, D.tr), te: err(m.f, D.te) }));
    const rank = [...res].sort((a, b) => a.te - b.te);
    const steps = [{ ph: 0, t: 'Les mêmes données pour tous', m: -1, h: `Cinq modèles de régression reçoivent <b>exactement les mêmes points</b>. Les points jaunes sont gardés pour le <b>test</b> : c'est sur eux qu'on juge chaque modèle.`, f: `${D.tr.length} points d'entraînement, ${D.te.length} points de test &nbsp; critère : erreur quadratique moyenne (MSE) de test` },
      ...res.map((r, j) => ({ ph: 1, t: r.name, m: j, dur: 1400, h: r.desc, f: `MSE entraînement = <b>${f2(r.tr, 3)}</b> &nbsp; MSE test = <b>${f2(r.te, 3)}</b>${r.name.startsWith('Lasso') ? `<br>coefficients à zéro : <b>${r.zeros} / 12</b>` : ''}` })),
      { ph: 2, t: `Le meilleur : ${rank[0].name}`, m: 99, h: `Le meilleur modèle n'est pas le plus complexe : c'est celui qui <b>généralise</b> le mieux, avec l'erreur de test la plus basse. Le degré 12 sans pénalité a la plus petite erreur d'entraînement mais se trompe sur les nouveaux points.`, f: rank.map((r, i) => `${i + 1}. ${r.name} : MSE test <b>${f2(r.te, 3)}</b>`).join('<br>') }];
    return { steps, D, res, rank };
  },
  draw(c, W, H, k) {
    const { M, st, e } = k; bg(c, W, H);
    const cols = W > 700 ? 3 : 2, rows = Math.ceil(6 / cols), gw = (W - 20) / cols, gh = (H - 20) / rows;
    for (let i = 0; i < 6; i++) {
      const gx = 10 + (i % cols) * gw, gy = 10 + Math.floor(i / cols) * gh, w = gw - 20, h = gh - 40, ox = gx + 10, oy = gy + 28;
      const F0 = frame(w, h, [-1.05, 1.05], [-2.6, 2.6], 4), F = { ...F0, X: v => ox + F0.X(v), Y: v => oy + F0.Y(v) };
      const j = i - 1, r = j >= 0 ? M.res[j] : null, best = st.m === 99 && r === M.rank[0], on = st.m === j || best, shown = j < 0 || st.m === 99 || j <= st.m;
      c.save(); c.fillStyle = '#fff'; c.strokeStyle = on ? (r ? r.col : C.cyan) : '#d9d3f3'; c.lineWidth = on ? 2.5 : 1;
       c.beginPath(); c.roundRect(ox, oy, w, h, 14); c.fill(); c.stroke(); c.restore();
      text(c, r ? r.name : 'Données', ox, gy + 13, r ? r.col : C.cyan, '800 13px Outfit,Inter,sans-serif', 'left');
      if (r && shown && (j < st.m || st.m === 99 || e > .8)) text(c, `test ${f2(r.te, 2)}`, ox + w, gy + 13, best ? C.lime : C.ink, '800 13px Inter,sans-serif', 'right');
      if (r && shown) { const t = j === st.m ? e : 1, pts = [];
        for (let q = 0; q <= 100 * t; q++) { const x = -1 + 2 * q / 100; pts.push([F.X(x), F.Y(clamp(r.f(x), -2.6, 2.6))]); }
        c.save(); c.beginPath(); c.roundRect(ox, oy, w, h, 14); c.clip(); curve(c, pts, r.col, 3, 12); c.restore(); }
      const rr = Math.max(2.5, Math.min(w, h) / 70);
      for (const q of M.D.tr) dot(c, F.X(q.x), F.Y(q.y), rr, C.cyan, { glow: 4, ringW: 1 });
      for (const q of M.D.te) dot(c, F.X(q.x), F.Y(q.y), rr + .5, C.amber, { fill: C.bg, ring: C.amber, ringW: 1.6, glow: 4 });
      if (r && !shown) text(c, '?', ox + w / 2, oy + h / 2, '#c4b5fd', '800 42px Outfit,Inter,sans-serif');
    }
  },
  mini(c, W, H, k) {
    const { M, st, e } = k; c.clearRect(0, 0, W, H);
    text(c, 'Erreur de test (MSE) : plus court = meilleur', 4, 8, C.mut, '600 12px Inter,sans-serif', 'left');
    const list = st.m === 99 ? M.rank : M.res, mx = Math.max(...M.res.map(r => r.te)), rowH = Math.min(24, (H - 24) / list.length);
    list.forEach((r, i) => { const j = M.res.indexOf(r), show = st.m === 99 || j <= st.m, y = 28 + i * rowH, w = (W - 160) * r.te / mx * (j === st.m ? e : 1);
      text(c, r.name.replace(/ \(.*\)/, ''), 4, y, show ? C.ink : C.mut, '600 11px Inter,sans-serif', 'left'); if (!show) return;
      c.save(); c.fillStyle = r.col; c.fillRect(110, y - 7, w, 14); c.restore(); text(c, f2(r.te, 2), 122 + w, y, r.col, '700 11px Inter,sans-serif', 'left'); });
  },
  stats(k) { const { M, st } = k, r = st.m >= 0 && st.m < 99 ? M.res[st.m] : st.m === 99 ? M.rank[0] : null;
    return [['Modèles', st.m === 99 ? 5 : Math.max(0, st.m + 1)], ['MSE test', r ? f2(r.te, 3) : '–', C.amber], ['MSE entr.', r ? f2(r.tr, 3) : '–', C.cyan]]; },
});
})();
