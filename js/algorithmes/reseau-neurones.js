(() => {
/* ------------------------------------------------------------------
   Outils
------------------------------------------------------------------ */
const $ = id => document.getElementById(id);
const SUB = '₀₁₂₃₄₅₆₇₈₉';
const sub = n => String(n).split('').map(d => SUB[+d]).join('');
const f2 = v => (Math.abs(v) < 0.005 ? 0 : v).toFixed(2).replace('-', '−');
const clamp = (v, a, b) => Math.max(a, Math.min(b, v));
const ease = t => t < .5 ? 2 * t * t : 1 - (-2 * t + 2) ** 2 / 2;

function rng(seed) {
  return () => { seed = seed + 0x6D2B79F5 | 0; let t = Math.imul(seed ^ seed >>> 15, 1 | seed);
    t = t + Math.imul(t ^ t >>> 7, 61 | t) ^ t; return ((t ^ t >>> 14) >>> 0) / 4294967296; };
}
function pal() {
  return { bg:'#ffffff', ink:'#17183b', mut:'#6b6f99', line:'#e6e2fb', panel:'#faf8ff', node:'#ffffff',
           pos:'#2563eb', neg:'#db2777', grad:'#d97706', ok:'#16a34a', violet:'#7c3aed' };
}
const PHC = ['#2563eb', '#db2777', '#d97706', '#16a34a'];
let NOW = 0;
const hex = h => [1, 3, 5].map(i => parseInt(h.slice(i, i + 2), 16));
const mix = (a, b, t) => a.map((v, i) => Math.round(v + (b[i] - v) * t));
const rgb = c => `rgb(${c[0]},${c[1]},${c[2]})`;

function fit(c) {
  const r = c.getBoundingClientRect(), d = devicePixelRatio || 1;
  const w = Math.max(1, Math.round(r.width * d)), h = Math.max(1, Math.round(r.height * d));
  if (c.width !== w || c.height !== h) { c.width = w; c.height = h; }
  const x = c.getContext('2d'); x.setTransform(d, 0, 0, d, 0, 0);
  return { x, W: r.width, H: r.height };
}

/* ------------------------------------------------------------------
   Le réseau : 2 entrées → H neurones cachés → 1 sortie (sigmoïde)
------------------------------------------------------------------ */
const ACT = {
  tanh:    { f: Math.tanh, d: z => 1 - Math.tanh(z) ** 2, name: 'tanh', range: [-1.1, 1.1] },
  relu:    { f: z => Math.max(0, z), d: z => z > 0 ? 1 : 0, name: 'ReLU', range: [-0.3, 2.2] },
  sigmoid: { f: z => 1 / (1 + Math.exp(-z)), d: z => { const s = 1 / (1 + Math.exp(-z)); return s * (1 - s); }, name: 'sigmoïde', range: [-0.1, 1.1] },
};
const sig = z => 1 / (1 + Math.exp(-z));
const bce = (p, y) => -(y * Math.log(p + 1e-7) + (1 - y) * Math.log(1 - p + 1e-7));

function makeNet(H, seed) {
  const r = rng(seed), u = s => (r() * 2 - 1) * s;
  return { H, W1: Array.from({ length: H }, () => [u(1.2), u(1.2)]), b1: Array.from({ length: H }, () => u(.5)),
           W2: Array.from({ length: H }, () => u(1.2)), b2: u(.3) };
}
function forward(n, act, x) {
  const z1 = n.W1.map((w, j) => w[0] * x[0] + w[1] * x[1] + n.b1[j]);
  const a1 = z1.map(ACT[act].f);
  const zo = a1.reduce((s, a, j) => s + a * n.W2[j], n.b2);
  return { z1, a1, zo, yh: sig(zo) };
}
function backward(n, act, x, y, fw) {
  const d = fw.yh - y;                                     // δ sortie (sigmoïde + entropie croisée)
  const gW2 = fw.a1.map(a => d * a);
  const dh = fw.z1.map((z, j) => d * n.W2[j] * ACT[act].d(z));
  return { d, gW2, gb2: d, dh, gW1: dh.map(dj => [dj * x[0], dj * x[1]]), gb1: dh };
}
function update(n, g, lr) {
  return { H: n.H, W1: n.W1.map((w, j) => [w[0] - lr * g.gW1[j][0], w[1] - lr * g.gW1[j][1]]),
           b1: n.b1.map((b, j) => b - lr * g.gb1[j]), W2: n.W2.map((w, j) => w - lr * g.gW2[j]), b2: n.b2 - lr * g.gb2 };
}
function lerpNet(a, b, t) {
  const l = (p, q) => p + (q - p) * t;
  return { H: a.H, W1: a.W1.map((w, j) => [l(w[0], b.W1[j][0]), l(w[1], b.W1[j][1])]),
           b1: a.b1.map((v, j) => l(v, b.b1[j])), W2: a.W2.map((v, j) => l(v, b.W2[j])), b2: l(a.b2, b.b2) };
}

/* ------------------------------------------------------------------
   Dessin du réseau (utilisé par les deux modes)
------------------------------------------------------------------ */
function positions(W, Hh, H) {
  const col = [W * .15, W * .5, W * .85];
  const ys = n => { const gap = Math.min(100, (Hh - 110) / Math.max(1, n - 1));
    return Array.from({ length: n }, (_, i) => Hh / 2 + (i - (n - 1) / 2) * gap); };
  return [ys(2).map(y => ({ x: col[0], y })), ys(H).map(y => ({ x: col[1], y })), [{ x: col[2], y: Hh / 2 }]];
}

function drawNet(cv, net, o) {
  const { x: c, W, H: Hh } = fit(cv), P = pal();
  c.clearRect(0, 0, W, Hh);
  // grille de points lumineux en fond

  const L = positions(W, Hh, net.H), R = o.thumbs ? 28 : Math.min(30, Math.max(21, W / 25));
  const edges = [];
  for (let j = 0; j < net.H; j++) {
    for (let i = 0; i < 2; i++) edges.push({ id: `in${i}-${j}`, a: L[0][i], b: L[1][j], w: net.W1[j][i] });
    edges.push({ id: `out${j}`, a: L[1][j], b: L[2][0], w: net.W2[j] });
  }
  const focus = o.focus ? new Set(o.focus) : null;

  // titres des couches
  c.font = '700 12.5px Outfit,Inter,sans-serif'; c.textAlign = 'center'; c.textBaseline = 'alphabetic';
  [['ENTRÉES', 0, P.violet], ['COUCHE CACHÉE', 1, P.pos], ['SORTIE', 2, P.neg]].forEach(([t, k, col]) => { c.fillStyle = col; c.fillText(t, L[k][0].x, 24); });

  // connexions lumineuses
  for (const e of edges) {
    const on = !focus || focus.has(e.id), col = e.w >= 0 ? P.pos : P.neg;
    c.globalAlpha = focus ? (on ? 1 : .14) : .85;
    c.strokeStyle = col; c.lineCap = 'round'; c.lineWidth = .9 + Math.min(5.5, Math.abs(e.w) * 2.4);
    c.beginPath(); c.moveTo(e.a.x, e.a.y); c.lineTo(e.b.x, e.b.y); c.stroke();
  }
  c.globalAlpha = 1; c.shadowBlur = 0;

  // signaux en comètes
  if (o.pulse && focus) {
    const t = ease(o.p), col = o.pulse === 'fwd' ? '#1e3a8a' : '#92400e', halo = o.pulse === 'fwd' ? '#60a5fa' : '#fbbf24';
    for (const e of edges) if (focus.has(e.id)) {
      for (let k = 0; k < 9; k++) {
        const tt = clamp(o.pulse === 'fwd' ? t - k * .025 : 1 - t + k * .025, 0, 1);
        const px = e.a.x + (e.b.x - e.a.x) * tt, py = e.a.y + (e.b.y - e.a.y) * tt;
        c.globalAlpha = 1 - k / 9; c.fillStyle = k ? halo : col;
        c.beginPath(); c.arc(px, py, 7 - k * .6, 0, 7); c.fill();
      }
    }
    c.globalAlpha = 1; c.shadowBlur = 0;
  }

  // étiquettes sur les connexions
  if (o.edgeLabels) for (const e of edges) {
    const lab = o.edgeLabels[e.id]; if (!lab) continue;
    let t = .55;
    if (e.id.startsWith('in')) { const [i, j] = e.id.slice(2).split('-').map(Number); t = .22 + .5 * (j / Math.max(1, net.H - 1)) + i * .06; }
    const px = e.a.x + (e.b.x - e.a.x) * t, py = e.a.y + (e.b.y - e.a.y) * t;
    c.font = '700 12px Inter,sans-serif';
    const w = c.measureText(lab.t).width + 14;
    c.fillStyle = '#fff'; c.strokeStyle = lab.c; c.lineWidth = 1.8;
    c.beginPath(); c.roundRect(px - w / 2, py - 11, w, 22, 11); c.fill(); c.stroke();
    c.fillStyle = lab.c; c.textAlign = 'center'; c.textBaseline = 'middle'; c.fillText(lab.t, px, py + .5);
  }

  // neurones en orbes
  const names = [[`x${sub(1)}`, `x${sub(2)}`], L[1].map((_, j) => `h${sub(j + 1)}`), ['ŷ']];
  L.forEach((layer, k) => layer.forEach((p, i) => {
    const key = `${k}-${i}`, v = o.values ? o.values[key] : undefined, has = v !== undefined && v !== null;
    const hot = o.focusNodes && o.focusNodes.includes(key), hc = o.pulse === 'bwd' || (o.ph === 2) ? P.grad : (PHC[o.ph] || P.pos);
    if (o.thumbs && o.thumbs[key]) {
      c.shadowColor = k === 2 ? P.neg : k === 1 ? P.pos : P.violet; c.shadowBlur = 18;
      c.fillStyle = P.node; c.beginPath(); c.roundRect(p.x - R, p.y - R, 2 * R, 2 * R, 12); c.fill(); c.shadowBlur = 0;
      c.save(); c.beginPath(); c.roundRect(p.x - R, p.y - R, 2 * R, 2 * R, 12); c.clip();
      c.imageSmoothingEnabled = true; c.drawImage(o.thumbs[key], p.x - R, p.y - R, 2 * R, 2 * R); c.restore();
      c.strokeStyle = '#c4b5fd'; c.lineWidth = 1.5; c.beginPath(); c.roundRect(p.x - R, p.y - R, 2 * R, 2 * R, 12); c.stroke();
    } else {
      // anneau animé autour du neurone actif
      if (hot) {
        const pulse = 4 + 3 * Math.sin(NOW / 180);
        c.strokeStyle = hc; c.lineWidth = 3;
        c.beginPath(); c.arc(p.x, p.y, R + 7 + pulse, 0, 7); c.stroke();
      }
      // onde quand la valeur apparaît
      if (o.ripple && o.ripple.includes(key) && o.p > .6 && o.p < 1) {
        const q = (o.p - .6) / .4;
        c.globalAlpha = 1 - q; c.strokeStyle = hc; c.lineWidth = 3;
        c.beginPath(); c.arc(p.x, p.y, R + q * 42, 0, 7); c.stroke(); c.globalAlpha = 1;
      }
      // neurone clair : remplissage d'autant plus coloré que la valeur est forte
      const col = has ? (v >= 0 ? P.pos : P.neg) : '#c4b5fd', strength = has ? Math.min(1, .25 + Math.abs(v) * .75) : 0;
      c.fillStyle = '#fff'; c.shadowColor = 'rgba(70,60,160,.22)'; c.shadowBlur = 12; c.shadowOffsetY = 3;
      c.beginPath(); c.arc(p.x, p.y, R, 0, 7); c.fill(); c.shadowColor = 'transparent'; c.shadowOffsetY = 0;
      if (has) { const h = col.slice(1).match(/../g).map(x => parseInt(x, 16)); c.fillStyle = `rgba(${h},${.12 + strength * .3})`; c.fill(); }
      c.strokeStyle = col; c.lineWidth = has ? 3 : 2; c.beginPath(); c.arc(p.x, p.y, R, 0, 7); c.stroke();
      if (has) {
        c.fillStyle = v >= 0 ? '#1e3a8a' : '#831843'; c.font = '800 14px Outfit,Inter,sans-serif';
        c.textAlign = 'center'; c.textBaseline = 'middle'; c.fillText(f2(v), p.x, p.y + .5);
      }
    }
    c.fillStyle = P.ink; c.font = '700 15px Outfit,Inter,sans-serif'; c.textBaseline = 'alphabetic'; c.textAlign = 'center';
    if (k === 0) { c.textAlign = 'right'; c.fillText(names[k][i], p.x - R - 12, p.y + 5); }
    else if (k === 2) { c.textAlign = 'left'; c.fillText(names[k][i], p.x + R + 12, p.y + 5); }
    else c.fillText(names[k][i], p.x, p.y - R - (o.thumbs ? 10 : 20));
    const s = o.subs && o.subs[key];
    if (s) { c.fillStyle = s.c || P.mut; c.font = '700 12px Inter,sans-serif';
      if (k === 1) { c.textAlign = 'left'; c.fillText(s.t, p.x + R + 10, p.y + R - 2); }
      else { c.textAlign = 'center'; c.fillText(s.t, p.x, p.y + R + 20); } }
  }));
}

/* ------------------------------------------------------------------
   MODE 1 : PAS À PAS
------------------------------------------------------------------ */
const S = { H: 3, act: 'tanh', lr: .5, x: [.6, -.4], y: 1, seed: 7, it: 1, s: 0, p: 1, playing: false, speed: 2, hold: 0, hist: [] };
S.net = makeNet(S.H, S.seed);

function prep() {
  S.fw = forward(S.net, S.act, S.x);
  S.g = backward(S.net, S.act, S.x, S.y, S.fw);
  S.next = update(S.net, S.g, S.lr);
  S.L = bce(S.fw.yh, S.y);
  S.L2 = bce(forward(S.next, S.act, S.x).yh, S.y);
  S.N = 7 + 2 * S.H;
}

// Description de chaque étape : phase, texte, formule, éléments mis en avant
function info(s) {
  const H = S.H, fw = S.fw, g = S.g, n = S.net, A = ACT[S.act], x = S.x;
  if (s === 0) return { ph: 0, t: 'Les données entrent dans le réseau',
    h: `Le réseau reçoit un exemple décrit par deux valeurs. La bonne réponse attendue est <b>y = ${S.y}</b>. Pour l'instant, les poids sont ceux de l'itération ${S.it}.`,
    f: `x = (x${sub(1)}, x${sub(2)}) = (<b>${f2(x[0])}</b>, <b>${f2(x[1])}</b>) &nbsp;→&nbsp; réponse attendue y = ${S.y}`, nodes: ['0-0', '0-1'] };
  if (s <= 2 * H) {
    const j = Math.floor((s - 1) / 2), J = sub(j + 1), w = n.W1[j];
    if ((s - 1) % 2 === 0) return { ph: 0, t: `Neurone h${J} : somme pondérée`, pulse: 'fwd',
      h: `Chaque entrée voyage le long de sa connexion et est multipliée par le <b>poids</b> de cette connexion. Le neurone additionne tout, puis ajoute son <b>biais</b> b${J}.`,
      f: `z${J} = w${sub(1)}·x${sub(1)} + w${sub(2)}·x${sub(2)} + b${J}<br>= (${f2(w[0])})×(${f2(x[0])}) + (${f2(w[1])})×(${f2(x[1])}) + (${f2(n.b1[j])})<br>= <b>${f2(fw.z1[j])}</b>`,
      edges: [`in0-${j}`, `in1-${j}`], nodes: [`1-${j}`], labels: 'w' };
    return { ph: 0, t: `Neurone h${J} : activation`,
      h: `La somme z${J} passe dans la <b>fonction d'activation</b> ${A.name}. C'est elle qui rend le réseau non linéaire : sans activation, le réseau ne saurait tracer que des droites.`,
      f: `a${J} = ${A.name}(z${J}) = ${A.name}(${f2(fw.z1[j])}) = <b>${f2(fw.a1[j])}</b>`, nodes: [`1-${j}`],
      graph: { fn: A.f, range: A.range, z: fw.z1[j], a: fw.a1[j], name: A.name } };
  }
  const k = s - 2 * H;
  if (k === 1) return { ph: 0, t: 'Neurone de sortie : somme pondérée', pulse: 'fwd',
    h: `Les activations de la couche cachée deviennent les entrées du neurone de sortie. Même calcul : chaque activation est multipliée par son poids v, puis on additionne.`,
    f: `z = ${fw.a1.map((a, j) => `(${f2(n.W2[j])})×(${f2(a)})`).join(' + ')} + (${f2(n.b2)})<br>= <b>${f2(fw.zo)}</b>`,
    edges: fw.a1.map((_, j) => `out${j}`), nodes: ['2-0'], labels: 'v' };
  if (k === 2) return { ph: 0, t: 'Sortie : probabilité', h: `La sortie utilise la <b>sigmoïde</b>, qui transforme z en une probabilité entre 0 et 1. Au-dessus de 0,5 le réseau répond « classe 1 », sinon « classe 0 ».`,
    f: `ŷ = σ(z) = 1 / (1 + e<sup>−z</sup>) = σ(${f2(fw.zo)}) = <b>${f2(fw.yh)}</b> &nbsp;→ classe prédite : <b>${fw.yh >= .5 ? 1 : 0}</b>`, nodes: ['2-0'],
    graph: { fn: sig, range: [-.1, 1.1], z: fw.zo, a: fw.yh, name: 'σ' } };
  if (k === 3) return { ph: 1, t: "Calcul de l'erreur",
    h: `On compare la prédiction ŷ à la bonne réponse y avec l'<b>entropie croisée</b>. Plus le réseau est sûr de lui et se trompe, plus l'erreur est grande. ${fw.yh >= .5 === (S.y === 1) ? 'Ici la classe prédite est correcte, mais le réseau peut encore gagner en confiance.' : 'Ici le réseau se trompe de classe : l\'erreur est importante.'}`,
    f: `L = −[ y·log(ŷ) + (1−y)·log(1−ŷ) ]<br>= −[ ${S.y}·log(${f2(fw.yh)}) + ${1 - S.y}·log(${f2(1 - fw.yh)}) ] = <b>${S.L.toFixed(3)}</b>`, nodes: ['2-0'], back: true };
  if (k === 4) return { ph: 2, t: "Rétropropagation : vers la sortie", pulse: 'bwd', back: true,
    h: `L'erreur repart <b>à l'envers</b>. On calcule d'abord le signal d'erreur δ de la sortie, puis le <b>gradient</b> de chaque poids v : il dit dans quel sens et de combien ce poids a contribué à l'erreur.`,
    f: `δ = ŷ − y = ${f2(fw.yh)} − ${S.y} = <b>${f2(g.d)}</b><br>${g.gW2.map((v, j) => `∂L/∂v${sub(j + 1)} = δ·a${sub(j + 1)} = <b>${f2(v)}</b>`).join('<br>')}`,
    edges: fw.a1.map((_, j) => `out${j}`), nodes: ['2-0'], labels: 'gv' };
  if (k === 5) return { ph: 2, t: 'Rétropropagation : vers la couche cachée', pulse: 'bwd', back: true,
    h: `Chaque neurone caché reçoit une part de l'erreur, proportionnelle à son poids vers la sortie et à la <b>dérivée de son activation</b> (règle de dérivation en chaîne). On en déduit le gradient de chaque poids d'entrée.`,
    f: g.dh.map((dj, j) => `δ${sub(j + 1)} = δ·v${sub(j + 1)}·f′(z${sub(j + 1)}) = <b>${f2(dj)}</b>`).join('<br>') +
       `<br>exemple : ∂L/∂w = δ${sub(1)}·x${sub(1)} = (${f2(g.dh[0])})×(${f2(x[0])}) = <b>${f2(g.gW1[0][0])}</b>`,
    edges: Array.from({ length: H }, (_, j) => [`in0-${j}`, `in1-${j}`]).flat(), nodes: Array.from({ length: H }, (_, j) => `1-${j}`), labels: 'gw' };
  return { ph: 3, t: 'Mise à jour des poids',
    h: `Chaque poids fait un petit pas dans le sens <b>opposé</b> à son gradient : c'est la <b>descente de gradient</b>. Le taux d'apprentissage η = ${S.lr.toFixed(2)} règle la taille du pas. Regardez les connexions changer d'épaisseur.`,
    f: `w ← w − η·∂L/∂w<br>exemple : v${sub(1)} = ${f2(n.W2[0])} − ${S.lr.toFixed(2)}×(${f2(g.gW2[0])}) = <b>${f2(S.next.W2[0])}</b><br>Erreur sur cet exemple : ${S.L.toFixed(3)} → <b style="color:var(--ok)">${S.L2.toFixed(3)}</b>`,
    edges: [], nodes: [], update: true };
}

// valeurs affichées dans les neurones selon l'étape atteinte
function shownValues(s, p) {
  const H = S.H, fw = S.fw, vals = {}, subs = {}, P = pal(), done = st => st < s || (st === s && p > .65);
  if (done(0)) { vals['0-0'] = S.x[0]; vals['0-1'] = S.x[1]; }
  for (let j = 0; j < H; j++) {
    if (done(1 + 2 * j)) subs[`1-${j}`] = { t: `z = ${f2(fw.z1[j])}` };
    if (done(2 + 2 * j)) vals[`1-${j}`] = fw.a1[j];
    if (done(2 * H + 5)) subs[`1-${j}`] = { t: `δ = ${f2(S.g.dh[j])}`, c: P.grad };
  }
  if (done(2 * H + 1)) subs['2-0'] = { t: `z = ${f2(fw.zo)}` };
  if (done(2 * H + 2)) vals['2-0'] = fw.yh;
  if (done(2 * H + 3)) subs['2-0'] = { t: `L = ${S.L.toFixed(2)}`, c: P.grad };
  if (done(2 * H + 4)) subs['2-0'] = { t: `δ = ${f2(S.g.d)}`, c: P.grad };
  return { vals, subs };
}

function drawStep(cv) {
  cv = cv || $('cvNet');
  const I = info(S.s), P = pal();
  const net = I.update ? lerpNet(S.net, S.next, ease(S.p)) : S.net;
  const { vals, subs } = shownValues(S.s, S.p);
  let labels = null;
  if (I.labels === 'w') labels = Object.fromEntries(I.edges.map(id => { const [i, j] = id.slice(2).split('-').map(Number); return [id, { t: `w = ${f2(S.net.W1[j][i])}`, c: P.pos }]; }));
  if (I.labels === 'v') labels = Object.fromEntries(I.edges.map((id, j) => [id, { t: `v${sub(j + 1)} = ${f2(S.net.W2[j])}`, c: P.pos }]));
  if (I.labels === 'gv') labels = Object.fromEntries(I.edges.map((id, j) => [id, { t: `∇ ${f2(S.g.gW2[j])}`, c: P.grad }]));
  if (I.labels === 'gw' && S.p > .5 && cv.clientWidth > 560) labels = Object.fromEntries(I.edges.map(id => { const [i, j] = id.slice(2).split('-').map(Number); return [id, { t: `∇ ${f2(S.g.gW1[j][i])}`, c: P.grad }]; }));
  drawNet(cv, net, { values: vals, subs, focus: I.edges && I.edges.length ? I.edges : null,
    focusNodes: I.nodes, pulse: I.pulse, p: S.p, edgeLabels: labels, ph: I.ph, ripple: I.pulse ? null : I.nodes });
}

function drawMini(gr, cv) {
  cv = cv || $('cvMini');
  if (!gr) { cv.classList.add('hide'); return; }
  cv.classList.remove('hide');
  const { x: c, W, H } = fit(cv), P = pal(), [lo, hi] = gr.range, zmin = -4, zmax = 4, pad = 22;
  const X = z => pad + (z - zmin) / (zmax - zmin) * (W - 2 * pad), Y = a => H - pad - (a - lo) / (hi - lo) * (H - 2 * pad);
  c.clearRect(0, 0, W, H);
  c.strokeStyle = P.line; c.lineWidth = 1; c.beginPath(); c.moveTo(pad, Y(0)); c.lineTo(W - pad, Y(0)); c.moveTo(X(0), pad - 8); c.lineTo(X(0), H - pad); c.stroke();
  c.strokeStyle = P.pos; c.lineWidth = 3; c.beginPath();
  for (let i = 0; i <= 120; i++) { const z = zmin + (zmax - zmin) * i / 120; i ? c.lineTo(X(z), Y(gr.fn(z))) : c.moveTo(X(z), Y(gr.fn(z))); }
  c.stroke(); c.shadowBlur = 0;
  const zc = clamp(gr.z, zmin, zmax);
  c.setLineDash([4, 4]); c.strokeStyle = P.mut; c.beginPath(); c.moveTo(X(zc), Y(0)); c.lineTo(X(zc), Y(gr.a)); c.lineTo(X(0), Y(gr.a)); c.stroke(); c.setLineDash([]);
  c.fillStyle = P.grad; c.beginPath(); c.arc(X(zc), Y(gr.a), 7, 0, 7); c.fill();
  c.fillStyle = P.mut; c.font = '12px Inter,sans-serif'; c.textAlign = 'left';
  c.fillText(`${gr.name}(z)`, pad + 4, pad + 2); c.textAlign = 'right'; c.fillText('z', W - pad, Y(0) - 6);
}

function drawHist() {
  const { x: c, W, H } = fit($('cvHist')), P = pal(), d = [...S.hist, S.L], pad = 8;
  c.clearRect(0, 0, W, H);
  c.fillStyle = P.mut; c.font = '12px Inter,sans-serif'; c.fillText("Erreur sur cet exemple, itération après itération", pad, 13);
  if (d.length < 2) return;
  const mx = Math.max(...d) || 1, X = i => pad + i / (d.length - 1) * (W - 2 * pad), Y = v => H - pad - v / mx * (H - 30);
  c.strokeStyle = P.neg; c.shadowColor = P.neg; c.shadowBlur = 10; c.lineWidth = 2.5; c.beginPath(); d.forEach((v, i) => i ? c.lineTo(X(i), Y(v)) : c.moveTo(X(i), Y(v))); c.stroke();
}

function panel() {
  const I = info(S.s);
  const PHN = ['Propagation avant', "Calcul de l'erreur", 'Rétropropagation', 'Mise à jour'];
  $('stepNum').textContent = window.LAB && LAB.pres ? `${PHN[I.ph]} · ${S.s + 1}/${S.N}` : `Étape ${S.s + 1} / ${S.N}`;
  $('stepTitle').textContent = I.t;
  $('stepText').innerHTML = window.LAB && LAB.pres ? LAB.short(I.h) : I.h;
  $('stepBar').style.width = ((S.s + 1) / S.N * 100) + '%';
  $('stepFormula').innerHTML = I.f;
    [...$('phases').children].forEach((d, i) => d.classList.toggle('on', i === I.ph));
  $('stepCard').style.setProperty('--ph', PHC[I.ph]);
  document.documentElement.style.setProperty('--ph', PHC[I.ph]);
  drawMini(I.graph);
  $('sIt').textContent = S.it;
  $('sYh').textContent = S.s >= 2 * S.H + 2 ? f2(S.fw.yh) : '–';
  $('sL').textContent = S.s >= 2 * S.H + 3 ? S.L.toFixed(3) : '–';
  drawHist();
}

function go(s) {
  if (s >= S.N) { S.hist.push(S.L); if (S.hist.length > 60) S.hist.shift(); S.net = S.next; S.it++; prep(); s = 0; }
  S.s = clamp(s, 0, S.N - 1); S.p = 0; panel();
}
function setPlay(v) { S.playing = v; $('bPlay').textContent = v ? '❚❚ Pause' : '▶ Lecture'; }
function restart(newNet) {
  if (newNet) { S.net = makeNet(S.H, S.seed); S.hist = []; S.it = 1; }
  prep(); S.s = 0; S.p = 0; panel();
}

$('bPlay').onclick = () => setPlay(!S.playing);
$('bNext').onclick = () => { setPlay(false); go(S.s + 1); };
$('bPrev').onclick = () => { setPlay(false); S.s = Math.max(0, S.s - 1); S.p = 1; panel(); };
$('bReset').onclick = () => { setPlay(false); S.seed++; restart(true); };
$('speed').oninput = e => S.speed = +e.target.value;
const lbl = () => { $('vx1').textContent = f2(S.x[0]); $('vx2').textContent = f2(S.x[1]); $('vH').textContent = S.H; $('vlr').textContent = S.lr.toFixed(2); };
$('x1').oninput = e => { S.x[0] = +e.target.value; lbl(); restart(false); };
$('x2').oninput = e => { S.x[1] = +e.target.value; lbl(); restart(false); };
$('yT').onchange = e => { S.y = +e.target.value; restart(false); };
$('lr').oninput = e => { S.lr = +e.target.value; lbl(); restart(false); };
$('H').oninput = e => { S.H = +e.target.value; lbl(); restart(true); };
$('act').onchange = e => { S.act = e.target.value; restart(true); };
document.addEventListener('keydown', e => {
  if (!on() || mode !== 'step' || ['INPUT', 'SELECT'].includes(e.target.tagName)) return;
  if (e.code === 'Space') { e.preventDefault(); $('bPlay').click(); }
  if (e.key === 'ArrowRight') $('bNext').click();
  if (e.key === 'ArrowLeft') $('bPrev').click();
});

/* ------------------------------------------------------------------
   MODE 2 : ENTRAÎNEMENT SUR UN JEU DE DONNÉES
------------------------------------------------------------------ */
function dataset(name, seed) {
  const r = rng(seed), g = () => { let u = 0; for (let i = 0; i < 6; i++) u += r(); return (u - 3) / 1.2; }, pts = [];
  for (let i = 0; i < 220; i++) {
    let x, y;
    if (name === 'xor') { x = [r() * 2 - 1, r() * 2 - 1]; if (Math.abs(x[0]) < .08 || Math.abs(x[1]) < .08) { i--; continue; } y = x[0] * x[1] > 0 ? 1 : 0; }
    else if (name === 'circ') { const inner = i % 2, a = r() * 6.283, rad = inner ? r() * .42 : .62 + r() * .33; x = [rad * Math.cos(a), rad * Math.sin(a)]; y = inner; }
    else if (name === 'moon') { const up = i % 2, a = r() * Math.PI;
      x = up ? [Math.cos(a) * .6 - .25, Math.sin(a) * .6 - .15] : [.25 - Math.cos(a) * .6, -Math.sin(a) * .6 + .2]; x = x.map(v => v + g() * .06); y = up; }
    else { y = i % 2; x = [(y ? .4 : -.4) + g() * .25, (y ? .35 : -.35) + g() * .25]; }
    pts.push({ x: x.map(v => clamp(v, -1, 1)), y });
  }
  return pts;
}

const T = { ds: 'xor', H: 4, act: 'tanh', lr: .3, sp: 5, ep: 0, playing: false, loss: [], seed: 3 };
function tReset() { T.net = makeNet(T.H, T.seed); T.pts = dataset(T.ds, 11); T.ep = 0; T.loss = []; T.stats = evalAll(); }
function evalAll() {
  let L = 0, ok = 0;
  for (const q of T.pts) { const p = forward(T.net, T.act, q.x).yh; L += bce(p, q.y); ok += (p >= .5) === (q.y === 1); }
  return { L: L / T.pts.length, acc: ok / T.pts.length };
}
function epoch() {
  const H = T.H, acc = { gW1: Array.from({ length: H }, () => [0, 0]), gb1: Array(H).fill(0), gW2: Array(H).fill(0), gb2: 0 }, m = T.pts.length;
  for (const q of T.pts) {
    const fw = forward(T.net, T.act, q.x), g = backward(T.net, T.act, q.x, q.y, fw);
    for (let j = 0; j < H; j++) { acc.gW1[j][0] += g.gW1[j][0] / m; acc.gW1[j][1] += g.gW1[j][1] / m; acc.gb1[j] += g.gb1[j] / m; acc.gW2[j] += g.gW2[j] / m; }
    acc.gb2 += g.gb2 / m;
  }
  T.net = update(T.net, acc, T.lr); T.ep++;
}

const RES = 40, off = document.createElement('canvas'); off.width = off.height = RES;
const thumbCv = []; // une petite image par neurone
function heat(fn, cv, size, signed) {
  cv.width = cv.height = size;
  const c = cv.getContext('2d'), img = c.createImageData(size, size), P = pal(), A = hex(P.pos), B = hex(P.neg), W0 = hex(P.node);
  for (let yy = 0; yy < size; yy++) for (let xx = 0; xx < size; xx++) {
    const v = fn([xx / (size - 1) * 2 - 1, 1 - yy / (size - 1) * 2]);
    const t = signed ? clamp(v, -1, 1) : clamp(v * 2 - 1, -1, 1);
    const col = mix(W0, t >= 0 ? A : B, .12 + Math.abs(t) * .78), k = (yy * size + xx) * 4;
    img.data[k] = col[0]; img.data[k + 1] = col[1]; img.data[k + 2] = col[2]; img.data[k + 3] = 255;
  }
  c.putImageData(img, 0, 0);
  return cv;
}

function drawTrain() {
  const n = T.net, A = ACT[T.act], scale = T.act === 'relu' ? .5 : 1, thumbs = {};
  for (let j = 0; j < T.H; j++) {
    thumbCv[j] = thumbCv[j] || document.createElement('canvas');
    thumbs[`1-${j}`] = heat(p => A.f(n.W1[j][0] * p[0] + n.W1[j][1] * p[1] + n.b1[j]) * scale, thumbCv[j], 18, true);
  }
  thumbCv.out = thumbCv.out || document.createElement('canvas');
  thumbs['2-0'] = heat(p => forward(n, T.act, p).yh, thumbCv.out, 18, false);
  thumbCv.x1 = thumbCv.x1 || document.createElement('canvas'); thumbCv.x2 = thumbCv.x2 || document.createElement('canvas');
  thumbs['0-0'] = heat(p => p[0], thumbCv.x1, 18, true); thumbs['0-1'] = heat(p => p[1], thumbCv.x2, 18, true);
  drawNet($('cvNet2'), n, { thumbs });

  // frontière de décision
  heat(p => (forward(n, T.act, p).yh - .5) * 1.5 + .5, off, RES, false);
  const { x: c, W, H } = fit($('cvBound')), P = pal(), m = 10;
  c.clearRect(0, 0, W, H);
  c.save(); c.beginPath(); c.roundRect(0, 0, W, H, 16); c.clip();
  c.imageSmoothingEnabled = true; c.drawImage(off, 0, 0, W, H); c.restore();
  for (const q of T.pts) {
    const px = (q.x[0] + 1) / 2 * (W - 2 * m) + m, py = (1 - (q.x[1] + 1) / 2) * (H - 2 * m) + m;
    c.fillStyle = q.y ? '#7df0ff' : '#ffa3d4'; c.strokeStyle = '#0a0f24'; c.lineWidth = 2;
    c.beginPath(); c.arc(px, py, 4.6, 0, 7); c.stroke(); c.fill();
  }
  c.fillStyle = 'rgba(10,15,36,.75)'; c.beginPath(); c.roundRect(10, 10, 168, 26, 13); c.fill();
  c.fillStyle = '#fff'; c.font = '700 13px Outfit,Inter,sans-serif'; c.textAlign = 'left'; c.fillText('Frontière de décision', 22, 28);

  // courbe de perte
  const L = fit($('cvLoss')), lc = L.x; lc.clearRect(0, 0, L.W, L.H);
  lc.fillStyle = P.mut; lc.font = '12px Inter,sans-serif'; lc.fillText('Perte moyenne au fil des époques', 12, 18);
  if (T.loss.length > 1) {
    const mx = Math.max(...T.loss), X = i => 12 + i / (T.loss.length - 1) * (L.W - 24), Y = v => L.H - 12 - v / mx * (L.H - 40);
    lc.strokeStyle = P.neg; lc.shadowColor = P.neg; lc.shadowBlur = 10; lc.lineWidth = 2.5; lc.beginPath(); T.loss.forEach((v, i) => i ? lc.lineTo(X(i), Y(v)) : lc.moveTo(X(i), Y(v))); lc.stroke();
  }
  $('tEp').textContent = T.ep; $('tL').textContent = T.stats.L.toFixed(3); $('tAcc').textContent = Math.round(T.stats.acc * 100) + ' %';
}
function tStep(k) {
  for (let i = 0; i < k; i++) epoch();
  T.stats = evalAll(); T.loss.push(T.stats.L); if (T.loss.length > 600) T.loss.splice(0, T.loss.length - 600);
}
function tPlay(v) { T.playing = v; $('tPlay').textContent = v ? '❚❚ Pause' : '▶ Entraîner'; }
const tl = () => { $('tvH').textContent = T.H; $('tvlr').textContent = T.lr.toFixed(2); $('tvSp').textContent = T.sp; };
$('tPlay').onclick = () => tPlay(!T.playing);
$('tStep').onclick = () => { tStep(1); drawTrain(); };
$('tReset').onclick = () => { T.seed++; tReset(); drawTrain(); };
$('tDs').onchange = e => { T.ds = e.target.value; tReset(); drawTrain(); };
$('tH').oninput = e => { T.H = +e.target.value; tl(); tReset(); drawTrain(); };
$('tAct').onchange = e => { T.act = e.target.value; tReset(); drawTrain(); };
$('tLr').oninput = e => { T.lr = +e.target.value; tl(); };
$('tSp').oninput = e => { T.sp = +e.target.value; tl(); };

/* ------------------------------------------------------------------
   Onglets, boucle d'animation, branchement sur le lab
------------------------------------------------------------------ */
let mode = 'step';
function setMode(m) {
  mode = m; $('modeStep').classList.toggle('hide', m !== 'step'); $('modeTrain').classList.toggle('hide', m !== 'train');
  $('tabStep').classList.toggle('on', m === 'step'); $('tabTrain').classList.toggle('on', m === 'train');
  setPlay(false); tPlay(false);
  if (m === 'train') drawTrain(); else panel();
}
$('tabStep').onclick = () => setMode('step');
$('tabTrain').onclick = () => setMode('train');

const on = () => false; // le module générique « nn » (plus bas) remplace l'ancienne scène
let last = performance.now();
function loop(now) {
  NOW = now;
  const dt = Math.min(64, now - last); last = now;
  if (on()) {
    if (mode === 'step') {
      if (S.p < 1) S.p = Math.min(1, S.p + dt / (1300 / S.speed));
      else if (S.playing) { S.hold += dt; if (S.hold > 700 / S.speed) { S.hold = 0; go(S.s + 1); } }
      drawStep();
    } else if (T.playing) { tStep(T.sp); drawTrain(); }
  }
  requestAnimationFrame(loop);
}

const ro = new ResizeObserver(() => { if (!on()) return; if (mode === 'train') drawTrain(); else panel(); });
ro.observe(document.body);

/* ------------------------------------------------------------------
   Module générique « nn » : même écran que les autres algorithmes
   (liste Animation, 3 cartes, lecture étape par étape)
------------------------------------------------------------------ */
if (window.LAB) {
  const L = LAB, CLs = [L.C.cyan, L.C.pink];
  const PHN = ['Propagation avant', "Calculer l'erreur", 'Rétropropagation', 'Mettre à jour les poids', 'Entraîner sur des données', 'Résultat'];
  L.register({
    id: 'nn', title: 'Réseau de neurones', short: 'Réseau de neurones', family: 'Supervisé · Classification',
    phases: PHN.map((n, i) => [n, PHC[i] || L.C.violet]),
    legend: [[L.C.cyan, 'poids positif / classe 1'], [L.C.pink, 'poids négatif / classe 0'], [L.C.amber, "gradient (l'erreur remonte)"]],
    params: [
      { id: 'H', label: 'Neurones cachés', type: 'range', min: 2, max: 5, step: 1, value: 3 },
      { id: 'act', label: 'Activation', type: 'select', value: 'tanh', options: [['tanh', 'tanh'], ['relu', 'ReLU'], ['sigmoid', 'Sigmoïde']] },
      { id: 'lr', label: "Taux d'apprentissage η", type: 'range', min: .05, max: 2, step: .05, value: .5, fmt: v => v.toFixed(2) },
      { id: 'x1', label: 'Entrée x₁ (exemple)', type: 'range', min: -1, max: 1, step: .05, value: .6, fmt: v => f2(v) },
      { id: 'x2', label: 'Entrée x₂ (exemple)', type: 'range', min: -1, max: 1, step: .05, value: -.4, fmt: v => f2(v) },
      { id: 'ds', label: "Données d'entraînement", type: 'select', value: 'xor', options: [['xor', 'XOR (4 coins)'], ['circ', 'Cercles'], ['moon', 'Lunes'], ['blob', 'Deux groupes']] },
    ],
    build(P) {
      // 1) une itération détaillée sur un seul exemple
      Object.assign(S, { H: P.H, act: P.act, lr: P.lr, x: [P.x1, P.x2], y: 1, it: 1, hist: [] });
      S.net = makeNet(S.H, S.seed); prep();
      const steps = [];
      for (let s = 0; s < S.N; s++) { const I = info(s); steps.push({ ph: I.ph, s, t: I.t, h: I.h, f: I.f, dur: I.update ? 1800 : 1300 }); }
      // 2) entraînement complet sur un jeu de données (instantanés de la frontière)
      const pts = dataset(P.ds, 11), H = Math.max(3, P.H + 1), E = 900, snaps = [], loss = [];
      let net = makeNet(H, 3);
      const ev = n => { let Ls = 0, ok = 0; for (const q of pts) { const p = forward(n, P.act, q.x).yh; Ls += bce(p, q.y); ok += (p >= .5) === (q.y === 1); } return { L: Ls / pts.length, acc: ok / pts.length }; };
      const keep = new Set([0, 10, 25, 50, 80, 120, 170, 230, 300, 380, 470, 570, 680, 790, 900]);
      for (let ep = 0; ep <= E; ep++) {
        if (ep % 10 === 0) loss.push(ev(net).L);
        if (keep.has(ep)) { const n = net, st = ev(n);
          snaps.push({ ep, ...st, img: L.regionImg((x, y) => { const p = forward(n, P.act, [x, y]).yh; return { k: p >= .5 ? 0 : 1, s: Math.min(1, Math.abs(p - .5) * 2.2) }; }, [-1, 1], [-1, 1], 56, .55) }); }
        if (ep === E) break;
        const m = pts.length, acc = { gW1: Array.from({ length: H }, () => [0, 0]), gb1: Array(H).fill(0), gW2: Array(H).fill(0), gb2: 0 };
        for (const q of pts) { const fw = forward(net, P.act, q.x), g = backward(net, P.act, q.x, q.y, fw);
          for (let j = 0; j < H; j++) { acc.gW1[j][0] += g.gW1[j][0] / m; acc.gW1[j][1] += g.gW1[j][1] / m; acc.gb1[j] += g.gb1[j] / m; acc.gW2[j] += g.gW2[j] / m; } acc.gb2 += g.gb2 / m; }
        net = update(net, acc, P.act === 'sigmoid' ? 1.2 : .5);
      }
      const DSN = { xor: 'XOR (4 coins)', circ: 'cercles', moon: 'lunes', blob: 'deux groupes' }[P.ds];
      steps.push({ ph: 4, t: 'Répéter sur tout un jeu de données', sn: 0, dur: 1600, h: `On répète ces 4 étapes sur <b>${pts.length} exemples</b> (données « ${DSN} »), pendant des centaines d'<b>époques</b>. Au début, le réseau ne sait rien : la frontière est au hasard.`, f: `réseau 2 → ${H} → 1, époque 0, précision ${Math.round(snaps[0].acc * 100)} %` });
      for (let i = 1; i < snaps.length; i++) steps.push({ ph: 4, t: `Époque ${snaps[i].ep}`, sn: i, dur: 650, hold: 60, h: `La frontière de décision se déforme petit à petit pour séparer les deux classes. La <b>perte</b> diminue.`, f: `époque ${snaps[i].ep} : perte = <b>${snaps[i].L.toFixed(3)}</b>, précision = <b>${Math.round(snaps[i].acc * 100)} %</b>` });
      const F = snaps[snaps.length - 1];
      steps.push({ ph: 5, t: 'Résultat : une frontière courbe', sn: snaps.length - 1, final: true, dur: 900,
        h: `Après ${F.ep} époques, le réseau classe correctement <b>${Math.round(F.acc * 100)} %</b> des exemples. Grâce à la couche cachée et à l'activation, il trace une <b>frontière non linéaire</b>, impossible avec une simple droite.`,
        f: `perte finale = <b>${F.L.toFixed(3)}</b> &nbsp; précision = <b>${Math.round(F.acc * 100)} %</b>` });
      return { steps, pts, snaps, loss, E, H, F };
    },
    draw(c, W, Hh, k) {
      const { M, st, e } = k;
      if (st.s !== undefined) { NOW = k.now; S.s = st.s; S.p = k.p; drawStep($('gCv')); return; }
      c.clearRect(0, 0, W, Hh);
      // à gauche : frontière de décision ; à droite : courbe de perte
      const side = Math.min(Hh - 50, W * .5), Fr = L.frame(side, side, [-1, 1], [-1, 1], 0), ox = 40, oy = 22;
      const G = { ...Fr, X: v => ox + Fr.X(v), Y: v => oy + Fr.Y(v), x0: ox, x1: ox + side, y0: oy, y1: oy + side };
      const i = st.sn, sn = M.snaps[i], prev = M.snaps[Math.max(0, i - 1)];
      L.drawRegion(c, G, prev.img, 1); L.drawRegion(c, G, sn.img, st.sn === 0 ? 1 : e);
      L.box(c, G);
      for (const q of M.pts) L.dot(c, G.X(q.x[0]), G.Y(q.x[1]), 4, q.y === 1 ? CLs[0] : CLs[1], { ringW: 1.4 });
      L.pill(c, G.x0 + 8, G.y0 + 16, `époque ${sn.ep} · précision ${Math.round(sn.acc * 100)} %`, L.C.violet, { align: 'left' });
      const lx = ox + side + 70, lw = W - lx - 14;
      if (lw > 120) {
        const LF = L.frame(lw, side * .62, [0, M.E], [0, Math.max(...M.loss) * 1.05], 0), LG = { ...LF, X: v => lx + LF.X(v), Y: v => oy + 30 + LF.Y(v), x0: lx, x1: lx + lw, y0: oy + 30, y1: oy + 30 + side * .62 };
        L.axes(c, LG, 'époques', 'perte', { nx: 4, ny: 4 });
        const upto = Math.round(sn.ep / 10), pts = M.loss.slice(0, upto + 1).map((v, j) => [LG.X(j * 10), LG.Y(v)]);
        L.curve(c, pts, L.C.pink, 3);
        if (pts.length) L.dot(c, pts[pts.length - 1][0], pts[pts.length - 1][1], 6, L.C.pink);
      }
    },
    mini(c, W, Hh, k) {
      const { st } = k;
      if (st.s !== undefined) { const I = info(st.s); if (I.graph) { drawMini(I.graph, $('gMini')); return; } }
      c.clearRect(0, 0, W, Hh); L.text(c, st.s !== undefined ? "La courbe d'activation s'affiche pendant la propagation avant." : 'Voir la courbe de perte dans la démonstration.', 6, 14, L.C.mut, '600 13px Inter,sans-serif', 'left');
    },
    stats(k) {
      const { M, st } = k;
      if (st.s !== undefined) return [['Itération', 1], ['Prédiction ŷ', st.s >= 2 * S.H + 2 ? f2(S.fw.yh) : '–'], ['Erreur L', st.s >= 2 * S.H + 3 ? S.L.toFixed(3) : '–']];
      const sn = M.snaps[st.sn]; return [['Époque', sn.ep], ['Perte', sn.L.toFixed(3)], ['Précision', Math.round(sn.acc * 100) + ' %']];
    },
  });
}

window.NNLAB = {
  show() { setMode(mode); },
  hide() { setPlay(false); tPlay(false); },
  setSpeed(v) { S.speed = v; $('speed').value = v; },
};
lbl(); tl(); prep(); tReset();
requestAnimationFrame(loop);
})();
