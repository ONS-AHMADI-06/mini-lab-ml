/* =====================================================================
   Module APPRENTISSAGE PAR RENFORCEMENT : Q-learning dans un labyrinthe
===================================================================== */
(() => {
const { C, f2, clamp, lerp, ease, rng, bg, dot, line, pill, text, curve, rgba, star } = LAB;
const GRID = [
  [0, 0, 0, 1, 0, 0],
  [0, 1, 0, 1, 0, 2],
  [0, 1, 0, 0, 0, 0],
  [0, 0, 2, 1, 1, 0],
  [1, 0, 0, 0, 1, 0],
  [0, 0, 1, 0, 0, 0],
];
const N = 6, START = [0, 0], GOAL = [5, 5], ACT = [[-1, 0], [1, 0], [0, -1], [0, 1]], ARW = ['↑', '↓', '←', '→'], ANAME = ['haut', 'bas', 'gauche', 'droite'];
const key = s => s[0] * N + s[1];
function stepEnv(s, a) {
  const r = s[0] + ACT[a][0], c = s[1] + ACT[a][1];
  if (r < 0 || r >= N || c < 0 || c >= N || GRID[r][c] === 1) return { s2: s, r: -5, done: false, ev: 'mur' };
  if (r === GOAL[0] && c === GOAL[1]) return { s2: [r, c], r: 100, done: true, ev: 'arrivée' };
  if (GRID[r][c] === 2) return { s2: [...START], r: -50, done: false, ev: 'piège', at: [r, c] };
  return { s2: [r, c], r: -1, done: false, ev: '' };
}

LAB.register({
  id: 'qlearn', title: 'Apprentissage par renforcement : Q-learning', short: 'Q-learning', family: 'Apprentissage par renforcement',
  phases: [['Environnement', C.cyan], ['Exploration', C.amber], ['Apprentissage', C.violet], ['Politique apprise', C.lime]],
  legend: [[C.cyan, 'agent'], [C.lime, 'arrivée +100'], [C.pink, 'piège −50'], ['#3b4677', 'mur −5']],
  params: [
    { id: 'ep', label: "Nombre d'épisodes", type: 'range', min: 20, max: 600, step: 20, value: 200 },
    { id: 'alpha', label: "Taux d'apprentissage α", type: 'range', min: .05, max: 1, step: .05, value: .5, fmt: v => v.toFixed(2) },
    { id: 'gamma', label: "Facteur d'actualisation γ", type: 'range', min: .5, max: .99, step: .01, value: .9, fmt: v => v.toFixed(2) },
    { id: 'eps', label: 'Exploration ε', type: 'range', min: 0, max: 1, step: .05, value: .3, fmt: v => v.toFixed(2) },
    { id: 'seed', label: 'Graine aléatoire', type: 'range', min: 1, max: 20, step: 1, value: 1 },
  ],
  build(P) {
    const r = rng(P.seed * 13), Q = Array.from({ length: N * N }, () => [0, 0, 0, 0]), moves = [], snaps = [], rewards = [];
    const DETAIL = 14;
    for (let ep = 0; ep < P.ep; ep++) {
      let s = [...START], tot = 0;
      for (let t = 0; t < 120; t++) {
        const q = Q[key(s)], explore = r() < P.eps || q.every(v => v === 0);
        const a = explore ? Math.floor(r() * 4) : q.indexOf(Math.max(...q));
        const { s2, r: rw, done, ev, at } = stepEnv(s, a), old = q[a];
        const target = rw + (done ? 0 : P.gamma * Math.max(...Q[key(s2)]));
        q[a] = old + P.alpha * (target - old);
        if (ep === 0 && moves.length < DETAIL) moves.push({ s: [...s], a, s2: [...s2], rw, ev, at, old, nw: q[a], target, explore, maxN: Math.max(...Q[key(s2)]) });
        tot += rw; s = s2; if (done) break;
      }
      rewards.push(tot);
      snaps.push(Q.map(v => [...v]));
    }
    const policy = () => { let s = [...START]; const path = [[...s]]; for (let t = 0; t < 40; t++) { const q = snaps[snaps.length - 1][key(s)]; const { s2, done } = stepEnv(s, q.indexOf(Math.max(...q))); s = s2; path.push([...s]); if (done) break; } return path; };
    const path = policy(), ok = path[path.length - 1][0] === GOAL[0] && path[path.length - 1][1] === GOAL[1];
    const steps = [
      { ph: 0, t: "L'agent et son environnement", Qi: -1, agent: START, h: `Un <b>agent</b> doit sortir du labyrinthe. Personne ne lui montre le chemin : il <b>essaie</b> des actions et reçoit des <b>récompenses</b> (+100 à l'arrivée, −50 dans un piège, −5 contre un mur, −1 par pas).`, f: `états = cases &nbsp; actions = ↑ ↓ ← → &nbsp; récompense = signal de réussite` },
      { ph: 0, t: 'La table Q', Qi: -1, agent: START, showQ: true, h: `L'agent tient une <b>table Q(état, action)</b> : pour chaque case et chaque direction, combien de récompense il espère gagner. Au début, tout vaut 0 : il ne sait rien.`, f: `Q(s, a) = récompense future espérée en jouant a dans l'état s` },
      ...moves.map((m, j) => ({ ph: 1, t: `Épisode 1, pas ${j + 1} : ${m.explore ? 'exploration' : 'exploitation'} (${ANAME[m.a]})`, mv: j, Qi: -2, dur: 900, hold: 250,
        h: `${m.explore ? 'L\'agent essaie une action <b>au hasard</b> (exploration, probabilité ε).' : 'L\'agent choisit la <b>meilleure action connue</b> (exploitation).'} ${m.ev === 'mur' ? 'Il se cogne contre un <b>mur</b> !' : m.ev === 'piège' ? 'Il tombe dans un <b>piège</b> et revient au départ !' : m.ev === 'arrivée' ? 'Il atteint l\'<b>arrivée</b> !' : ''} Il met à jour Q.`,
        f: `Q(s,a) ← Q(s,a) + α·[r + γ·max Q(s′,·) − Q(s,a)]<br>= ${f2(m.old)} + ${P.alpha.toFixed(2)}×[${m.rw} + ${P.gamma.toFixed(2)}×${f2(m.maxN)} − ${f2(m.old)}] = <b>${f2(m.nw)}</b>` })),
    ];
    const chunk = Math.max(1, Math.ceil(P.ep / 30));
    for (let e0 = 0; e0 < P.ep; e0 += chunk) { const e1 = Math.min(P.ep, e0 + chunk);
      steps.push({ ph: 2, t: `Épisodes ${e0 + 1} à ${e1}`, Qi: e1 - 1, e0, dur: 450, hold: 60, h: `L'agent recommence encore et encore. Les bonnes valeurs se <b>propagent à reculons</b> depuis l'arrivée : les cases proches du but s'allument d'abord. Les flèches montrent la meilleure action connue.`, f: `récompense totale de l'épisode ${e1} : <b>${rewards[e1 - 1]}</b>` }); }
    steps.push({ ph: 3, t: ok ? 'La politique apprise' : 'Pas encore appris', Qi: P.ep - 1, walk: true, dur: Math.max(1500, path.length * 260), h: ok ? `L'agent suit maintenant les flèches (il n'explore plus). Il a trouvé un chemin de <b>${path.length - 1} pas</b> qui évite les pièges, sans qu'on lui ait jamais montré la solution !` : `L'agent n'a pas encore trouvé l'arrivée : augmentez le nombre d'épisodes ou l'exploration ε.`, f: `politique : π(s) = argmax<sub>a</sub> Q(s, a)` });
    return { steps, moves, snaps, rewards, path, ok, P };
  },
  draw(c, W, H, k) {
    const { M, st, e, now } = k; bg(c, W, H);
    const sz = Math.min((W - 40) / N, (H - 40) / N), ox = (W - sz * N) / 2, oy = (H - sz * N) / 2;
    const Q = st.Qi === -1 ? null : st.Qi === -2 ? null : M.snaps[st.Qi];
    // table Q pendant l'épisode 1 (reconstruite jusqu'au mouvement courant)
    let Qd = Q;
    if (st.Qi === -2) { Qd = Array.from({ length: N * N }, () => [0, 0, 0, 0]); M.moves.slice(0, st.mv + 1).forEach((m, j) => { if (j < st.mv || e > .6) Qd[key(m.s)][m.a] = m.nw; }); }
    const mx = Qd ? Math.max(1, ...Qd.map(v => Math.max(...v))) : 1;
    for (let r = 0; r < N; r++) for (let cc = 0; cc < N; cc++) {
      const x = ox + cc * sz, y = oy + r * sz, g = GRID[r][cc], isGoal = r === GOAL[0] && cc === GOAL[1];
      c.save(); c.beginPath(); c.roundRect(x + 3, y + 3, sz - 6, sz - 6, 10);
      if (g === 1) { c.fillStyle = '#475569'; c.fill(); }
      else if (g === 2) { c.fillStyle = rgba(C.pink, .16); c.fill(); c.strokeStyle = C.pink; c.lineWidth = 1.5; c.stroke(); }
      else if (isGoal) { c.fillStyle = rgba(C.lime, .2); c.fill(); c.strokeStyle = C.lime; c.lineWidth = 2; c.stroke(); }
      else { const v = Qd ? Math.max(...Qd[key([r, cc])]) : 0, t = clamp(v / mx, 0, 1);
        c.fillStyle = v > 0 ? rgba(C.violet, .08 + t * .4) : '#f8f7fd'; c.fill(); c.strokeStyle = '#e3def7'; c.lineWidth = 1.2; c.stroke(); }
      c.restore();
      if (g === 2) text(c, '−50', x + sz / 2, y + sz / 2, C.pink, '800 14px Outfit,Inter,sans-serif');
      if (isGoal) star(c, x + sz / 2, y + sz / 2, sz * .22, C.lime);
      if (g === 0 && !isGoal && Qd) { const q = Qd[key([r, cc])]; if (q.some(v => v !== 0)) {
        const a = q.indexOf(Math.max(...q)); text(c, ARW[a], x + sz / 2, y + sz / 2 + 1, '#4c1d95', `800 ${Math.round(sz * .32)}px Inter,sans-serif`);
        if (st.showQ || st.Qi === -2) text(c, f2(Math.max(...q), 1), x + sz / 2, y + sz - 12, C.mut, '700 10px Inter,sans-serif'); } }
      if (st.showQ && g === 0 && !isGoal) text(c, 'Q = 0', x + sz / 2, y + sz / 2, C.mut, '600 11px Inter,sans-serif');
    }
    const cell = (s) => [ox + s[1] * sz + sz / 2, oy + s[0] * sz + sz / 2];
    let pos = cell(START);
    if (st.mv !== undefined) {
      const m = M.moves[st.mv], A = cell(m.s), t = ease(Math.min(1, e * 1.4));
      if (m.ev === 'mur') { const bump = Math.sin(t * Math.PI) * .3; pos = [A[0] + ACT[m.a][1] * sz * bump, A[1] + ACT[m.a][0] * sz * bump]; }
      else if (m.ev === 'piège') { const T = cell(m.at); pos = t < .7 ? [lerp(A[0], T[0], t / .7), lerp(A[1], T[1], t / .7)] : cell(START); }
      else { const B = cell(m.s2); pos = [lerp(A[0], B[0], t), lerp(A[1], B[1], t)]; }
      if (e > .5) pill(c, pos[0], pos[1] - sz * .42, `${m.rw > 0 ? '+' : ''}${m.rw}`, m.rw > 0 ? C.lime : m.rw <= -50 ? C.pink : m.rw === -5 ? C.amber : C.mut);
    }
    if (st.walk) { const p = M.path, f = e * (p.length - 1), i = Math.min(p.length - 2, Math.floor(f)), t = f - i;
      curve(c, p.slice(0, i + 2).map((s, j) => { const q = cell(s); if (j === i + 1) { const a = cell(p[i]); return [lerp(a[0], q[0], t), lerp(a[1], q[1], t)]; } return q; }), C.cyan, 4, 16);
      const a = cell(p[i]), b = cell(p[Math.min(p.length - 1, i + 1)]); pos = [lerp(a[0], b[0], t), lerp(a[1], b[1], t)]; }
    const pr = sz * .2 + Math.sin(now / 200) * 2;
    dot(c, pos[0], pos[1], pr, C.cyan, { glow: 26, ring: '#fff', ringW: 3 });
    text(c, 'DÉPART', cell(START)[0], oy + 12, C.mut, '700 10px Inter,sans-serif');
  },
  mini(c, W, H, k) {
    const { M, st } = k; c.clearRect(0, 0, W, H);
    if (st.Qi < 0) { text(c, st.mv !== undefined ? 'Valeurs Q de la case de départ' : 'Récompenses de l\'environnement', 4, 8, C.mut, '600 12px Inter,sans-serif', 'left');
      if (st.mv !== undefined) { const m = M.moves[st.mv], q = [0, 0, 0, 0]; M.moves.slice(0, st.mv + 1).forEach(x => { if (key(x.s) === key(m.s)) q[x.a] = x.nw; });
        q.forEach((v, j) => { const y = 34 + j * 26, w = Math.abs(v) / Math.max(1, ...q.map(Math.abs)) * (W - 120); text(c, `${ARW[j]} ${ANAME[j]}`, 4, y, j === m.a ? C.amber : C.ink, '700 12px Inter,sans-serif', 'left');
          c.save(); c.fillStyle = v >= 0 ? C.violet : C.pink; c.fillRect(80, y - 7, w, 14); c.restore(); text(c, f2(v), 96 + w, y, C.mut, '700 11px Inter,sans-serif'); }); }
      else [['arrivée', '+100', C.lime], ['piège', '−50', C.pink], ['mur', '−5', C.amber], ['chaque pas', '−1', C.mut]].forEach(([l, v, col], j) => { text(c, l, 4, 34 + j * 26, C.ink, '600 12px Inter,sans-serif', 'left'); text(c, v, 110, 34 + j * 26, col, '800 13px Inter,sans-serif', 'left'); });
      return; }
    text(c, 'Récompense totale par épisode', 4, 8, C.mut, '600 12px Inter,sans-serif', 'left');
    const R = M.rewards.slice(0, st.Qi + 1), n = M.rewards.length, mn = Math.min(...M.rewards), mx = Math.max(...M.rewards);
    const X = j => 8 + j / Math.max(1, n - 1) * (W - 16), Y = v => H - 10 - (v - mn) / (mx - mn || 1) * (H - 36);
    const sm = R.map((_, j) => { const a = R.slice(Math.max(0, j - 9), j + 1); return a.reduce((s, v) => s + v, 0) / a.length; });
    curve(c, R.map((v, j) => [X(j), Y(v)]), 'rgba(154,166,207,.5)', 1, 0); curve(c, sm.map((v, j) => [X(j), Y(v)]), C.lime, 2.5, 10);
  },
  stats(k) { const { M, st } = k;
    if (st.Qi < 0) return [['Épisode', st.mv !== undefined ? 1 : 0], ['Pas', st.mv !== undefined ? st.mv + 1 : 0], ['ε', M.P.eps.toFixed(2), C.amber]];
    return [['Épisode', st.Qi + 1], ['Récompense', M.rewards[st.Qi]], ['Chemin', st.walk && M.ok ? `${M.path.length - 1} pas` : '–', C.lime]]; },
});
})();
