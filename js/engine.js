/* =====================================================================
   ML Lab — moteur commun
   - outils (couleurs, aléatoire, algèbre, jeux de données)
   - dessin néon (points lumineux, lignes, étiquettes, cartes de chaleur)
   - moteur « pas à pas » : étapes, lecture, panneau d'explication, paramètres
   - menu et navigation entre les modules
   Chaque algorithme est un module indépendant enregistré avec LAB.register().
===================================================================== */
window.LAB = (() => {
  const $ = id => document.getElementById(id);

  /* ------------------------- Outils ------------------------- */
  // Palette claire (écran blanc) : couleurs saturées et lisibles sur fond blanc
  const C = { bg: '#ffffff', node: '#ffffff', ink: '#17183b', mut: '#6b6f99', line: '#e6e2fb',
              cyan: '#2563eb', pink: '#db2777', amber: '#d97706', lime: '#16a34a', violet: '#7c3aed', orange: '#ea580c' };
  const CL = [C.cyan, C.pink, C.lime, C.amber, C.violet, C.orange, '#0891b2', '#dc2626'];
  const SUBS = '₀₁₂₃₄₅₆₇₈₉';
  const sub = n => String(n).split('').map(d => SUBS[+d] ?? d).join('');
  const f2 = (v, d = 2) => (Math.abs(v) < 0.5 * 10 ** -d ? 0 : v).toFixed(d).replace('-', '−');
  const clamp = (v, a, b) => Math.max(a, Math.min(b, v));
  const ease = t => t < .5 ? 2 * t * t : 1 - (-2 * t + 2) ** 2 / 2;
  const lerp = (a, b, t) => a + (b - a) * t;
  const hex = h => [1, 3, 5].map(i => parseInt(h.slice(i, i + 2), 16));
  const mix = (a, b, t) => a.map((v, i) => Math.round(v + (b[i] - v) * t));
  const rgba = (h, a) => { const [r, g, b] = hex(h); return `rgba(${r},${g},${b},${a})`; };
  function rng(seed) {
    return () => { seed = seed + 0x6D2B79F5 | 0; let t = Math.imul(seed ^ seed >>> 15, 1 | seed);
      t = t + Math.imul(t ^ t >>> 7, 61 | t) ^ t; return ((t ^ t >>> 14) >>> 0) / 4294967296; };
  }
  const gauss = r => { let u = 0; for (let i = 0; i < 6; i++) u += r(); return (u - 3) / 0.7071; };
  function fit(cv) {
    const r = cv.getBoundingClientRect(), d = devicePixelRatio || 1;
    const w = Math.max(1, Math.round(r.width * d)), h = Math.max(1, Math.round(r.height * d));
    if (cv.width !== w || cv.height !== h) { cv.width = w; cv.height = h; }
    const c = cv.getContext('2d'); c.setTransform(d, 0, 0, d, 0, 0);
    return { c, W: r.width, H: r.height };
  }
  // Résolution d'un système linéaire A·x = b (pivot de Gauss)
  function solve(A, b) {
    const n = b.length, M = A.map((r, i) => [...r, b[i]]);
    for (let i = 0; i < n; i++) {
      let p = i; for (let k = i + 1; k < n; k++) if (Math.abs(M[k][i]) > Math.abs(M[p][i])) p = k;
      [M[i], M[p]] = [M[p], M[i]];
      const d = M[i][i] || 1e-12;
      for (let k = i + 1; k < n; k++) { const f = M[k][i] / d; for (let j = i; j <= n; j++) M[k][j] -= f * M[i][j]; }
    }
    const x = Array(n).fill(0);
    for (let i = n - 1; i >= 0; i--) { let s = M[i][n]; for (let j = i + 1; j < n; j++) s -= M[i][j] * x[j]; x[i] = s / (M[i][i] || 1e-12); }
    return x;
  }
  // Moindres carrés avec pénalité Ridge optionnelle (le premier coefficient, le biais, n'est pas pénalisé)
  function lstsq(X, y, lam = 0) {
    const p = X[0].length, A = Array.from({ length: p }, () => Array(p).fill(0)), b = Array(p).fill(0);
    X.forEach((r, n) => { for (let i = 0; i < p; i++) { b[i] += r[i] * y[n]; for (let j = 0; j < p; j++) A[i][j] += r[i] * r[j]; } });
    for (let i = 1; i < p; i++) A[i][i] += lam;
    A[0][0] += 1e-9;
    return solve(A, b);
  }

  /* ------------------------- Jeux de données (plan [-1,1]²) ------------------------- */
  function classif(name, n = 160, seed = 1, noise = .15) {
    const r = rng(seed), pts = [];
    for (let i = 0; i < n; i++) {
      let x, y = i % 2;
      if (name === 'blobs') x = [(y ? .38 : -.38) + gauss(r) * (.16 + noise * .5), (y ? .3 : -.3) + gauss(r) * (.16 + noise * .5)];
      else if (name === 'lin') { x = [r() * 1.8 - .9, r() * 1.8 - .9]; y = x[1] > -.6 * x[0] + .1 ? 1 : 0; if (r() < noise * .3) y = 1 - y; }
      else if (name === 'moons') { const a = r() * Math.PI; x = y ? [Math.cos(a) * .6 - .25, Math.sin(a) * .6 - .2] : [.25 - Math.cos(a) * .6, -Math.sin(a) * .6 + .25]; x = x.map(v => v + gauss(r) * noise * .35); }
      else if (name === 'circles') { const a = r() * 6.283, rad = y ? r() * .4 : .62 + r() * .3; x = [rad * Math.cos(a) + gauss(r) * noise * .15, rad * Math.sin(a) + gauss(r) * noise * .15]; }
      else if (name === 'xor') { x = [r() * 1.8 - .9, r() * 1.8 - .9]; if (Math.abs(x[0]) < .07 || Math.abs(x[1]) < .07) { i--; continue; } y = x[0] * x[1] > 0 ? 1 : 0; }
      else { y = i % 3; const cs = [[-.45, -.35], [.45, -.3], [0, .5]]; x = cs[y].map(v => v + gauss(r) * (.15 + noise * .4)); }
      pts.push({ x: x.map(v => clamp(v, -.98, .98)), y });
    }
    return pts;
  }
  function clusters(name, n = 150, seed = 1, k = 4) {
    const r = rng(seed), pts = [];
    if (name === 'blobs') {
      const cs = Array.from({ length: k }, (_, j) => { const a = j / k * 6.283 + r() * .6; return [Math.cos(a) * .55, Math.sin(a) * .5]; });
      for (let i = 0; i < n; i++) { const j = i % k; pts.push({ x: cs[j].map(v => clamp(v + gauss(r) * .12, -.98, .98)), t: j }); }
    } else if (name === 'moons') {
      for (let i = 0; i < n; i++) { const y = i % 2, a = r() * Math.PI;
        const x = y ? [Math.cos(a) * .6 - .25, Math.sin(a) * .6 - .2] : [.25 - Math.cos(a) * .6, -Math.sin(a) * .6 + .25];
        pts.push({ x: x.map(v => v + gauss(r) * .04), t: y }); }
    } else {
      for (let i = 0; i < n; i++) { const y = i % 3 === 0 ? 1 : 0, a = r() * 6.283, rad = y ? .25 + gauss(r) * .03 : .7 + gauss(r) * .03; pts.push({ x: [rad * Math.cos(a), rad * Math.sin(a)], t: y }); }
    }
    if (name !== 'blobs') for (let i = 0; i < n / 15; i++) pts.push({ x: [r() * 1.8 - .9, r() * 1.8 - .9], t: -1 });
    return pts;
  }

  /* ------------------------- Dessin néon ------------------------- */
  function bg(c, W, H) {
    c.clearRect(0, 0, W, H);
  }
  // Repère : convertit des coordonnées « données » en pixels
  function frame(W, H, xr = [-1, 1], yr = [-1, 1], pad = 34, square = false) {
    let x0 = pad, x1 = W - pad, y0 = pad, y1 = H - pad;
    if (square) { const s = Math.min(x1 - x0, y1 - y0); const cx = W / 2, cy = H / 2; x0 = cx - s / 2; x1 = cx + s / 2; y0 = cy - s / 2; y1 = cy + s / 2; }
    const X = v => x0 + (v - xr[0]) / (xr[1] - xr[0]) * (x1 - x0), Y = v => y1 - (v - yr[0]) / (yr[1] - yr[0]) * (y1 - y0);
    return { X, Y, x0, x1, y0, y1, xr, yr, ix: px => xr[0] + (px - x0) / (x1 - x0) * (xr[1] - xr[0]), iy: py => yr[0] + (y1 - py) / (y1 - y0) * (yr[1] - yr[0]) };
  }
  // pas « joli » pour les graduations (1, 2, 2,5 ou 5 × 10^n)
  function nice(span, n = 6) { const r = span / n, p = 10 ** Math.floor(Math.log10(r)), m = r / p; return (m < 1.5 ? 1 : m < 2.2 ? 2 : m < 3.5 ? 2.5 : m < 7 ? 5 : 10) * p; }
  const tk = v => { const t = Math.round(v * 1000) / 1000; return String(t).replace('.', ',').replace('-', '−'); };
  // Axes gradués + quadrillage léger
  function axes(c, F, xl, yl, o = {}) {
    c.save();
    const sx = nice(F.xr[1] - F.xr[0], o.nx || 8), sy = nice(F.yr[1] - F.yr[0], o.ny || 6);
    c.font = '600 11.5px Inter,system-ui,sans-serif'; c.fillStyle = '#7b80a8'; c.lineWidth = 1;
    c.textAlign = 'center'; c.textBaseline = 'top';
    for (let v = Math.ceil(F.xr[0] / sx) * sx; v <= F.xr[1] + 1e-9; v += sx) {
      const x = F.X(v); c.strokeStyle = '#f0eefb'; c.beginPath(); c.moveTo(x, F.y0); c.lineTo(x, F.y1); c.stroke();
      c.strokeStyle = '#4b4f7a'; c.beginPath(); c.moveTo(x, F.y1); c.lineTo(x, F.y1 + 4); c.stroke();
      c.fillText(tk(v), x, F.y1 + 6);
    }
    c.textAlign = 'right'; c.textBaseline = 'middle';
    for (let v = Math.ceil(F.yr[0] / sy) * sy; v <= F.yr[1] + 1e-9; v += sy) {
      const y = F.Y(v); c.strokeStyle = '#f0eefb'; c.beginPath(); c.moveTo(F.x0, y); c.lineTo(F.x1, y); c.stroke();
      c.strokeStyle = '#4b4f7a'; c.beginPath(); c.moveTo(F.x0 - 4, y); c.lineTo(F.x0, y); c.stroke();
      c.fillText(tk(v), F.x0 - 7, y);
    }
    c.strokeStyle = '#4b4f7a'; c.lineWidth = 2;
    c.beginPath(); c.moveTo(F.x0, F.y0); c.lineTo(F.x0, F.y1); c.lineTo(F.x1, F.y1); c.stroke();
    c.fillStyle = '#3a3d66'; c.font = '700 12.5px Inter,system-ui,sans-serif';
    if (xl) { c.textAlign = 'right'; c.textBaseline = 'top'; c.fillText(xl, F.x1, F.y1 + 22); }
    if (yl) { c.textAlign = 'left'; c.textBaseline = 'bottom'; c.fillText(yl, F.x0 - 2, F.y0 - 6); }
    c.restore();
  }
  function dot(c, x, y, r, col, o = {}) {
    c.save();
    c.globalAlpha = o.alpha ?? 1;
    if (o.glow !== false && (o.glow || 10) >= 16) { c.shadowColor = rgba(col, .45); c.shadowBlur = (o.glow || 10) * .5; }
    c.fillStyle = o.fill || col; c.beginPath(); c.arc(x, y, r, 0, 7); c.fill();
    c.shadowBlur = 0;
    if (o.ring !== false) { c.strokeStyle = o.ring || '#fff'; c.lineWidth = o.ringW || 2; c.stroke(); }
    c.restore();
  }
  function line(c, x1, y1, x2, y2, col, w = 2, o = {}) {
    c.save(); c.globalAlpha = o.alpha ?? 1; c.strokeStyle = col; c.lineWidth = w;
    c.lineCap = 'round';
    if (o.dash) c.setLineDash(o.dash);
    c.beginPath(); c.moveTo(x1, y1); c.lineTo(x2, y2); c.stroke(); c.restore();
  }
  function pill(c, x, y, t, col, o = {}) {
    c.save(); c.font = o.font || '700 12px Inter,sans-serif';
    const w = c.measureText(t).width + 16, h = 22;
    let px = o.align === 'left' ? x : o.align === 'right' ? x - w : x - w / 2;
    px = clamp(px, 4, (o.maxX || 1e9) - w - 4);
    c.fillStyle = '#fff'; c.strokeStyle = col; c.lineWidth = 1.8; c.shadowColor = 'rgba(70,60,160,.18)'; c.shadowBlur = 8; c.shadowOffsetY = 2;
    c.beginPath(); c.roundRect(px, y - h / 2, w, h, 11); c.fill(); c.shadowColor = 'transparent'; c.stroke();
    c.fillStyle = col; c.textAlign = 'left'; c.textBaseline = 'middle'; c.fillText(t, px + 8, y + .5);
    c.restore();
  }
  function text(c, t, x, y, col = C.ink, font = '700 13px Inter,sans-serif', align = 'center') {
    c.save(); c.font = font; c.fillStyle = col; c.textAlign = align; c.textBaseline = 'middle'; c.fillText(t, x, y); c.restore();
  }
  // Carte des régions : fn(x,y) -> {k: classe, s: confiance 0..1}
  const offs = document.createElement('canvas');
  function regions(c, F, fn, res = 60, alpha = .5) {
    offs.width = offs.height = res;
    const o = offs.getContext('2d'), img = o.createImageData(res, res), base = hex(C.node);
    for (let j = 0; j < res; j++) for (let i = 0; i < res; i++) {
      const x = F.xr[0] + (i + .5) / res * (F.xr[1] - F.xr[0]), y = F.yr[1] - (j + .5) / res * (F.yr[1] - F.yr[0]);
      const r = fn(x, y), col = mix(base, hex(CL[r.k % CL.length]), alpha * (r.s ?? 1)), k = (j * res + i) * 4;
      img.data[k] = col[0]; img.data[k + 1] = col[1]; img.data[k + 2] = col[2]; img.data[k + 3] = 255;
    }
    o.putImageData(img, 0, 0);
    c.save(); c.imageSmoothingEnabled = true; c.beginPath(); c.roundRect(F.x0, F.y0, F.x1 - F.x0, F.y1 - F.y0, 14); c.clip();
    c.drawImage(offs, F.x0, F.y0, F.x1 - F.x0, F.y1 - F.y0); c.restore();
  }
  // Image des régions calculée une seule fois (pour les modèles coûteux)
  function regionImg(fn, xr = [-1, 1], yr = [-1, 1], res = 64, alpha = .5) {
    const cv = document.createElement('canvas'); cv.width = cv.height = res;
    const o = cv.getContext('2d'), img = o.createImageData(res, res), base = hex(C.node);
    for (let j = 0; j < res; j++) for (let i = 0; i < res; i++) {
      const x = xr[0] + (i + .5) / res * (xr[1] - xr[0]), y = yr[1] - (j + .5) / res * (yr[1] - yr[0]);
      const r = fn(x, y), col = mix(base, hex(r.col || CL[r.k % CL.length]), alpha * (r.s ?? 1)), k = (j * res + i) * 4;
      img.data[k] = col[0]; img.data[k + 1] = col[1]; img.data[k + 2] = col[2]; img.data[k + 3] = 255;
    }
    o.putImageData(img, 0, 0); return cv;
  }
  function drawRegion(c, F, cv, a = 1) {
    c.save(); c.globalAlpha = a; c.imageSmoothingEnabled = true; c.beginPath(); c.roundRect(F.x0, F.y0, F.x1 - F.x0, F.y1 - F.y0, 14); c.clip();
    c.drawImage(cv, F.x0, F.y0, F.x1 - F.x0, F.y1 - F.y0); c.restore();
  }
  function box(c, F, o = {}) {
    c.save(); c.strokeStyle = '#d9d3f3'; c.lineWidth = 1.2; c.beginPath(); c.roundRect(F.x0, F.y0, F.x1 - F.x0, F.y1 - F.y0, 14); c.stroke();
    // graduations sur les grands repères (axes x₁ et x₂)
    if (o.ticks !== false && F.x1 - F.x0 > 220 && F.y1 - F.y0 > 160) {
      const s = nice(F.xr[1] - F.xr[0], 4); c.font = '600 11px Inter,system-ui,sans-serif'; c.fillStyle = '#7b80a8'; c.strokeStyle = '#4b4f7a'; c.lineWidth = 1;
      c.textAlign = 'center'; c.textBaseline = 'top';
      for (let v = Math.ceil(F.xr[0] / s) * s; v <= F.xr[1] + 1e-9; v += s) { const x = F.X(v); c.beginPath(); c.moveTo(x, F.y1); c.lineTo(x, F.y1 + 4); c.stroke(); c.fillText(tk(v), x, F.y1 + 6); }
      c.textAlign = 'right'; c.textBaseline = 'middle';
      for (let v = Math.ceil(F.yr[0] / s) * s; v <= F.yr[1] + 1e-9; v += s) { const y = F.Y(v); c.beginPath(); c.moveTo(F.x0 - 4, y); c.lineTo(F.x0, y); c.stroke(); c.fillText(tk(v), F.x0 - 7, y); }
      c.fillStyle = '#3a3d66'; c.font = '700 12px Inter,system-ui,sans-serif';
      c.textAlign = 'right'; c.textBaseline = 'top'; c.fillText(o.xl || 'x₁', F.x1, F.y1 + 20);
      c.textAlign = 'left'; c.textBaseline = 'bottom'; c.fillText(o.yl || 'x₂', F.x0 - 2, F.y0 - 4);
    }
    c.restore();
  }
  function star(c, x, y, r, col) {
    c.save(); c.fillStyle = col; c.shadowColor = rgba(col, .5); c.shadowBlur = 10; c.strokeStyle = '#fff'; c.lineWidth = 2;
    c.beginPath(); for (let i = 0; i < 10; i++) { const a = -Math.PI / 2 + i * Math.PI / 5, rr = i % 2 ? r * .45 : r; c.lineTo(x + rr * Math.cos(a), y + rr * Math.sin(a)); }
    c.closePath(); c.fill(); c.shadowBlur = 0; c.stroke(); c.restore();
  }
  function curve(c, pts, col, w = 2.5, glow = 12) {
    if (pts.length < 2) return;
    c.save(); c.strokeStyle = col; c.lineWidth = w; c.lineJoin = 'round'; c.lineCap = 'round';
    c.beginPath(); pts.forEach(([x, y], i) => i ? c.lineTo(x, y) : c.moveTo(x, y)); c.stroke(); c.restore();
  }
  // Petit graphique d'historique (panneau de droite)
  function spark(c, W, H, data, col, title, o = {}) {
    c.clearRect(0, 0, W, H);
    text(c, title, 6, 10, C.mut, '600 12px Inter,sans-serif', 'left');
    if (data.length < 1) return;
    const mx = o.max ?? Math.max(...data, 1e-9), mn = o.min ?? Math.min(0, ...data), n = Math.max(2, o.n || data.length);
    const X = i => 8 + i / (n - 1) * (W - 16), Y = v => H - 8 - (v - mn) / (mx - mn || 1) * (H - 34);
    curve(c, data.map((v, i) => [X(i), Y(v)]), col, 2.5, 10);
    const i = data.length - 1; dot(c, X(i), Y(data[i]), 4.5, col);
  }

  /* ------------------------- Textes courts ------------------------- */
  // première phrase d'une explication
  const short = h => { const m = String(h || '').match(/^[\s\S]*?[.!?](?=\s|$)/); return m ? m[0] : h; };
  const pres = true;

  /* ------------------------- Moteur « pas à pas » -------------------------
     Les petites étapes d'un module sont regroupées en grandes étapes (une par phase).
     « Étape suivante » joue UNE grande étape puis s'arrête : on peut expliquer à l'oral. */
  const mods = [], G = { mod: null, P: {}, M: null, i: 0, p: 1, playing: false, speed: 1, hold: 0, groups: [], g: 0, scale: 1 };
  let active = null, tab = 'demo';
  const FI = id => (window.FICHES && FICHES[id]) || {};

  function register(m) { mods.push(m); }

  function renderParams(m) {
    const html = m.params.map(p => {
      const v = G.P[p.id];
      if (p.type === 'select') return `<label>${p.label}<select data-id="${p.id}">${p.options.map(([val, lab]) => `<option value="${val}" ${String(val) === String(v) ? 'selected' : ''}>${lab}</option>`).join('')}</select></label>`;
      return `<label>${p.label} <b data-pv="${p.id}">${p.fmt ? p.fmt(v) : v}</b><input type="range" data-id="${p.id}" min="${p.min}" max="${p.max}" step="${p.step}" value="${v}"></label>`;
    }).join('') || '<p class="note">Pas de réglage pour cette démonstration.</p>';
    $('gParams').innerHTML = html;
    document.querySelectorAll('#gParams [data-id]').forEach(el => {
      el.addEventListener(el.tagName === 'SELECT' ? 'change' : 'input', () => {
        const p = m.params.find(q => q.id === el.dataset.id);
        G.P[p.id] = p.type === 'select' ? (isNaN(+el.value) ? el.value : +el.value) : +el.value;
        // les deux copies du réglage restent synchronisées
        document.querySelectorAll(`[data-id="${p.id}"]`).forEach(o => { if (o !== el) o.value = el.value; });
        if (p.type !== 'select') document.querySelectorAll(`[data-pv="${p.id}"]`).forEach(b => b.textContent = p.fmt ? p.fmt(G.P[p.id]) : G.P[p.id]);
        rebuild(); renderData();
      });
    });
  }
  /* ---------- Écran d'introduction : équation interactive + paramètres ---------- */
  const VC = ['#2563eb', '#db2777', '#16a34a', '#d97706', '#7c3aed', '#0891b2', '#ea580c', '#475569'];
  // {sym} ou {affiché|sym} → symbole coloré, relié à la ligne de la variable
  function eqHtml(s, keys) {
    return s.replace(/\{([^}|]+)(?:\|([^}]+))?\}/g, (_, d, k) => { k = k || d; const i = keys.indexOf(k);
      return `<span class="tok" data-v="${i}" style="--vc:${VC[i % VC.length] || '#17183b'}">${d}</span>`; });
  }
  function renderIntro() {
    $('gTitle').textContent = 'Équation et paramètres';
    $('gText').innerHTML = "On présente l'équation et le rôle de chaque variable, puis on <b>lance l'animation</b>.";
    const f = FI(G.mod.id), I = f.intro || { eq: f.eq || G.mod.title, vars: [] }, keys = I.vars.map(v => v[0]);
    $('iEqT').textContent = I.models ? 'Le critère de comparaison' : I.eqT || 'L\'équation du modèle';
    const eqh = eqHtml(I.eq, keys);
    $('iEq').innerHTML = eqh; $('iEq').classList.toggle('long', I.eq.replace(/<[^>]+>|\{[^}|]*\||[{}]/g, '').length > 17);
    $('iBut').textContent = I.but || '';
    const C = I.cost || {};
    $('iCostT').textContent = C.t || 'La fonction de coût';
    $('iCost').innerHTML = eqHtml(C.f || '', keys);
    $('iNote').innerHTML = C.n || '';
    $('iIdea').innerHTML = (I.idea || []).map(([ic, t, d], k) => `${k ? '<i>➜</i>' : ''}<div class="ix-s"><em>${ic}</em>${t}<b>${d}</b></div>`).join('');
    $('iVars').innerHTML = I.vars.map(([s, t], i) => `<li data-v="${i}" style="--vc:${VC[i % VC.length]}"><b>${s}</b><span>${t}</span></li>`).join('')
      + (I.models ? `<li class="mods">${I.models.map(m => `<i>${m}</i>`).join('')}</li>` : '');
    $('iVars').classList.toggle('two', I.vars.length > 6);
    $('iVarsT').textContent = I.models ? 'Les modèles comparés' : 'Les variables';
    // survol : la variable s'allume dans l'équation et dans la liste
    const hi = (v, on) => document.querySelectorAll(`#intro [data-v="${v}"]`).forEach(x => x.classList.toggle('hi', on));
    document.querySelectorAll('#intro [data-v]').forEach(x => { x.onmouseenter = () => hi(x.dataset.v, true); x.onmouseleave = () => hi(x.dataset.v, false); });
    const g = $('intro'); g.classList.remove('in'); void g.offsetWidth; g.classList.add('in');
    requestAnimationFrame(drawPreview);
  }
  // aperçu : l'algorithme dessiné à sa dernière étape, dans l'écran de l'ordinateur
  function drawPreview() {
    const cv = $('iPrev'); if (!cv || !G.M || !G.intro) return;
    const W = 700, H = 500; cv.width = W; cv.height = H;
    const c = cv.getContext('2d'), st = G.M.steps[G.M.steps.length - 1];
    c.clearRect(0, 0, W, H);
    try { G.mod.draw(c, W, H, { M: G.M, st, i: G.M.steps.length - 1, p: 1, e: 1, P: G.P, now: performance.now() }); } catch (err) { /* aperçu facultatif */ }
  }
  addEventListener('resize', () => { if (G.intro) drawPreview(); });
  function showIntro() {
    G.intro = true; setPlay(false); setStep(0, 0);
    $('intro').classList.remove('hide'); renderIntro();
  }
  function startAnim() {
    if (tab !== 'demo') setTab('demo');
    G.intro = false; $('intro').classList.add('hide'); playGroup(0);
  }
  // grandes étapes = suites d'étapes de la même phase
  function makeGroups() {
    const st = G.M.steps, gs = [], lab = FI(G.mod.id).labels || [];
    // une phase qui revient (boucle d'itérations) est regroupée en « Répéter … »
    const seen = new Set(), rep = FI(G.mod.id).repeat;
    st.forEach((s, i) => {
      const last = gs[gs.length - 1], again = rep && seen.has(s.ph) && last && last.ph !== s.ph;
      if (last && (last.ph === s.ph || (again && last.rep) || (last.rep && seen.has(s.ph)))) last.end = i;
      else if (again) gs.push({ ph: s.ph, start: i, end: i, rep: true, label: rep });
      else gs.push({ ph: s.ph, start: i, end: i, label: lab[s.ph] || G.mod.phases[s.ph][0] });
      seen.add(s.ph);
    });
    const fl = FI(G.mod.id).finalLabel, L = gs[gs.length - 1];
    if (fl && L) { if (L.end > L.start) { L.end--; gs.push({ ph: st[st.length - 1].ph, start: st.length - 1, end: st.length - 1, label: fl }); } else L.label = fl; }
    G.groups = gs;
  }
  const groupOf = i => Math.max(0, G.groups.findIndex(g => i >= g.start && i <= g.end));
  function rebuild() {
    G.M = G.mod.build(G.P); makeGroups();
    if (G.intro) { setPlay(false); setStep(0, 0); } else playGroup(0);
  }
  // durée réelle d'une petite étape (une grande étape dure au plus ~9 s à la vitesse 1×)
  function timing(gi) {
    const g = G.groups[gi]; let T = 0;
    for (let i = g.start; i <= g.end; i++) { const s = G.M.steps[i]; T += (s.dur || 1300) + (i < g.end ? (s.hold ?? 650) : 0); }
    G.scale = Math.max(1, T / 9000);
  }
  function playGroup(gi) {
    gi = clamp(gi, 0, G.groups.length - 1);
    timing(gi); setStep(G.groups[gi].start, 0); setPlay(true);
  }
  function showGroupEnd(gi) {
    gi = clamp(gi, 0, G.groups.length - 1);
    G.playing = false; setStep(G.groups[gi].end, 1); setPlay(false);
  }
  function setStep(i, p = 0) {
    const steps = G.M.steps;
    G.i = clamp(i, 0, steps.length - 1); G.p = p; G.hold = 0; G.g = groupOf(G.i);
    const st = steps[G.i];
    $('gTitle').textContent = st.t;
    $('gText').innerHTML = short(st.h) || '';
    $('gFormula').innerHTML = st.f || '<span class="note">—</span>';
    renderChecklist(); renderStats();
  }
  function finished() { const g = G.groups[G.g]; return !G.playing && G.i === g.end && G.p >= 1; }
  function renderChecklist() {
    const done = finished() && !G.intro;
    $('dSteps').innerHTML = `<button class="st ${G.intro ? 'on' : 'done'}" data-g="-1"><i>${G.intro ? 0 : '✓'}</i>Équation et paramètres</button>` + G.groups.map((g, k) => {
      if (G.intro) return `<button class="st" data-g="${k}"><i></i>${g.label}</button>`;
      const cls = k < G.g || (k === G.g && done && k === G.groups.length - 1) ? 'done' : k === G.g ? 'on' : '';
      return `<button class="st ${cls}" data-g="${k}"><i>${cls === 'done' ? '✓' : k === G.g ? k + 1 : ''}</i>${g.label}</button>`;
    }).join('');
    $('dSteps').querySelectorAll('.st').forEach(b => b.onclick = () => { const k = +b.dataset.g; if (k < 0) showIntro(); else if (G.intro) startAnim(); else if (k <= G.g) showGroupEnd(k); else playGroup(k); });
    const last = G.g === G.groups.length - 1;
    $('dHint').innerHTML = G.intro ? '<kbd>→</kbd> lancer l\'animation' : last && done ? '<kbd>N</kbd> algorithme suivant' : G.playing ? '<span class="live">● animation en cours…</span>' : '<kbd>→</kbd> étape suivante';
    $('nextAlgo').classList.toggle('ready', last && done);
    renderResult();
  }
  function renderStats() {
    const s = G.mod.stats ? G.mod.stats(ctx()) : [];
    const cols = ['#1d4ed8', '#7c3aed', '#be185d'], bgs = ['#eef2ff', '#f3e8ff', '#fce7f3'];
    $('gStats').innerHTML = s.map(([l, v], k) => `<div style="background:${bgs[k % 3]}"><span>${l}</span><b style="color:${cols[k % 3]}">${v}</b></div>`).join('');
    $('cVals').innerHTML = s.slice(0, 3).map(([l, v], k) => `<span style="background:${bgs[k % 3]};color:${cols[k % 3]}"><small>${l}</small>${v}</span>`).join('');
  }
  function renderResult() {
    const f = FI(G.mod.id), end = G.g === G.groups.length - 1;
    let r = '';
    try { r = end ? (typeof f.res === 'function' ? f.res(G.M, G.P) : f.res || G.M.steps[G.M.steps.length - 1].h) : (f.during || 'Les valeurs évoluent pendant l\'animation. L\'interprétation s\'affiche à la dernière étape.'); } catch (e) { r = ''; }
    $('cRes').innerHTML = `<p class="${end ? '' : 'wait'}">${r || ''}</p>`;
  }
  const ctx = () => ({ M: G.M, st: G.M.steps[G.i], i: G.i, p: G.p, e: ease(G.p), P: G.P, now: performance.now() });
  function setPlay(v) {
    G.playing = v;
    $('gPlay').innerHTML = G.intro ? '▶ Lancer l\'animation' : v ? '❚❚ Pause' : finished() ? '↻ Rejouer l\'étape' : '▶ Lecture de l\'étape';
  }

  // Onglet « Données » : aperçu du tableau de données
  function renderData() {
    const f = FI(G.mod.id), M = G.M;
    let rows = null, head = null;
    if (f.table) { try { [head, rows] = f.table(M, G.P); } catch (e) {} }
    if (!rows) {
      const A = M.pts || (M.D && (M.D.tr || M.D.pts)) || M.tr || M.X || M.te || null;
      if (A && A.length && Array.isArray(A[0])) { head = A[0].map((_, i) => 'x' + sub(i + 1)); rows = A; }
      else if (A && A.length && typeof A[0] === 'object') {
        const q = A[0];
        if (typeof q.x === 'number') { head = ['x', 'y']; rows = A.map(p => [p.x, p.y]); }
        else if (Array.isArray(q.x)) { head = q.x.map((_, i) => 'x' + sub(i + 1)); const lab = 'y' in q ? 'classe y' : null; if (lab) head.push(lab); rows = A.map(p => [...p.x, ...(lab ? [p.y] : [])]); }
      }
    }
    const fmt = v => typeof v === 'number' ? (Number.isInteger(v) ? v : f2(v)) : v;
    $('dTable').innerHTML = rows ? `<p class="note">${rows.length} exemples — les 8 premiers :</p><table><thead><tr><th>#</th>${head.map(h => `<th>${h}</th>`).join('')}</tr></thead><tbody>` +
      rows.slice(0, 8).map((r, i) => `<tr><td>${i + 1}</td>${r.map(v => `<td>${fmt(v)}</td>`).join('')}</tr>`).join('') + '</tbody></table>'
      : `<p class="note">${f.dataText || 'Les données sont générées par la démonstration.'}</p>`;
  }
  function setTab(t) {
    tab = t;
    document.querySelectorAll('#dTabs button').forEach(b => b.classList.toggle('on', b.dataset.tab === t));
    ['demo', 'data', 'code', 'res'].forEach(k => $('p_' + k).classList.toggle('hide', k !== t));
    if (t !== 'demo') setPlay(false);
    if (t === 'data') renderData();
  }

  function open(m) {
    G.mod = m; G.P = Object.fromEntries(m.params.map(p => [p.id, p.value]));
    const f = FI(m.id);
    $('gLegend').innerHTML = (m.legend || []).map(([col, t]) => `<span><i style="background:${col}"></i>${t}</span>`).join('');
    $('gMini').parentElement.classList.toggle('hide', !m.mini);
    $('gCv').style.cursor = m.click ? 'crosshair' : 'default';
    $('cData').innerHTML = f.data || '';
    $('cEq').innerHTML = f.eq || ''; $('cEq').classList.toggle('hide', !f.eq);
    $('cModel').innerHTML = f.model || '';
    $('dCode').innerHTML = hl(f.code || '# code non disponible');
    G.intro = true; $('intro').classList.remove('hide');
    renderParams(m);
    setTab('demo');
    rebuild(); renderIntro();
  }
  // coloration très simple du code Python
  function hl(code) {
    const esc = code.replace(/&/g, '&amp;').replace(/</g, '&lt;');
    return esc.split('\n').map(l => {
      const i = l.indexOf('#'); let a = i >= 0 ? l.slice(0, i) : l, b = i >= 0 ? `<span class="cm">${l.slice(i)}</span>` : '';
      a = a.replace(/(['"])(.*?)\1/g, '<span class="s">$1$2$1</span>')
           .replace(/\b(from|import|as|for|in|print|def|return|range|if|else|True|False|None)\b/g, '<span class="k">$1</span>')
           .replace(/\b(\d+\.?\d*)\b/g, '<span class="n">$1</span>');
      return a + b;
    }).join('\n');
  }

  function draw() {
    const m = G.mod, k = ctx();
    if (tab === 'demo') { const { c, W, H } = fit($('gCv')); m.draw(c, W, H, k); }
    if (tab === 'res' && m.mini) { const f = fit($('gMini')); m.mini(f.c, f.W, f.H, k); }
  }

  let last = performance.now();
  function loop(now) {
    const dt = Math.min(64, now - last); last = now;
    if (active && G.mod && G.mod.id === active) {
      const st = G.M.steps[G.i], sp = G.speed / G.scale;
      if (G.p < 1) {
        if (G.playing) { G.p = Math.min(1, G.p + dt / ((st.dur || 1300) / sp)); }
        if (G.p === 1) { renderStats(); if (!G.playing || G.i === G.groups[G.g].end) { setPlay(false); renderChecklist(); } }
      } else if (G.playing) {
        G.hold += dt;
        if (G.hold > (st.hold ?? 650) / sp) {
          if (G.i < G.groups[G.g].end) setStep(G.i + 1); else { setPlay(false); renderChecklist(); }
        }
      }
      draw();
    }
    requestAnimationFrame(loop);
  }

  /* ------------------------- Menu et navigation ------------------------- */
  // Le parcours de démonstration : chaque famille, puis sa comparaison
  const MENU = [
    ['1 · Supervisé — Régression', C.amber, ['uni', 'multi', 'poly', 'ridge', 'cmpReg']],
    ['2 · Supervisé — Classification', C.cyan, ['knn', 'tree', 'svm', 'nn', 'compare']],
    ['3 · Non supervisé', C.lime, ['kmeans', 'hier', 'dbscan', 'cmpUns']],
    ['4 · Renforcement', C.pink, ['qlearn']],
  ];
  const PILL = { uni: 'Univariée', multi: 'Multivariée', poly: 'Polynomiale', ridge: 'Ridge / Lasso', knn: 'KNN', tree: 'Arbre de décision', svm: 'SVM', nn: 'Réseau de neurones',
                 kmeans: 'K-means', hier: 'Hiérarchique', dbscan: 'DBSCAN', qlearn: 'Q-learning', cmpReg: '⚖ Comparaison', compare: '⚖ Comparaison', cmpUns: '⚖ Comparaison' };
  let ORDER = [];
  const nameOf = id => { const m = mods.find(q => q.id === id); return m ? m.short || m.title : (NAMES[id] || [id])[0]; };
  // En-tête : fil d'Ariane, titre, frise des 4 familles, bouton « Suivant »
  const CRUMB = ['Supervisé › Régression', 'Supervisé › Classification', 'Non supervisé › Clustering', 'Apprentissage par renforcement'];
  const FCOL = ['#2563eb', '#0d9488', '#16a34a', '#db2777'], FNAME = ['Régression', 'Classification', 'Non supervisé', 'Renforcement'];
  const famOf = id => MENU.findIndex(([, , ids]) => ids.includes(id));
  function renderHead() {
    const cur = ORDER.indexOf(active), fi = famOf(active);
    $('dCrumb').textContent = CRUMB[fi] || ''; $('dCrumb').style.color = FCOL[fi];
    document.documentElement.style.setProperty('--fam', FCOL[fi]);
    $('dFrise').innerHTML = FNAME.map((n, k) => `${k ? '<span class="line"></span>' : ''}<button class="f${k === fi ? ' on' : k < fi ? ' done' : ''}" style="--c:${FCOL[k]}" data-f="${k}"><b>${k < fi ? '✓' : k + 1}</b>${n}</button>`).join('');
    $('dFrise').querySelectorAll('.f').forEach(b => b.onclick = () => go(MENU[+b.dataset.f][2].find(i => ORDER.includes(i))));
    const nx = ORDER[cur + 1], pv = ORDER[cur - 1];
    $('nextAlgo').textContent = nx ? `Suivant : ${PILL[nx] && !PILL[nx].startsWith('⚖') ? PILL[nx] : 'Comparaison'} →` : 'Suivant : Conclusion →';
    $('prevAlgo').disabled = !pv;
  }
  const NAMES = { nn: ['Réseau de neurones', 'Supervisé · Classification'], data: ['Lab sur une base de données', 'Combinaison'] };

  /* ---------- Page de garde : réseau lumineux animé en fond ---------- */
  let coverRaf = 0;
  function coverAnim() {
    // bulles douces (blanc, lavande, bleu ciel) qui flottent lentement
    const cv = $('coverBg'), r = rng(11), cols = ['255,255,255', '196,181,253', '186,214,255', '255,255,255', '221,214,254'];
    const B = Array.from({ length: 26 }, (_, i) => ({ x: r(), y: r(), s: .04 + r() * .13, vx: (r() - .5) * .00012, vy: -(.00004 + r() * .00012), c: cols[i % cols.length], a: .25 + r() * .4 }));
    const frameC = () => {
      if (!document.body.classList.contains('cover')) { coverRaf = 0; return; }
      const { c, W, H } = fit(cv), M = Math.max(W, H); c.clearRect(0, 0, W, H);
      for (const b of B) {
        b.x += b.vx; b.y += b.vy; if (b.y < -b.s) { b.y = 1 + b.s; b.x = r(); }
        const R = b.s * M * .5, g = c.createRadialGradient(b.x * W - R * .3, b.y * H - R * .3, R * .1, b.x * W, b.y * H, R);
        g.addColorStop(0, `rgba(${b.c},${b.a})`); g.addColorStop(.7, `rgba(${b.c},${b.a * .45})`); g.addColorStop(1, `rgba(${b.c},0)`);
        c.fillStyle = g; c.beginPath(); c.arc(b.x * W, b.y * H, R, 0, 7); c.fill();
      }
      coverRaf = matchMedia('(prefers-reduced-motion: reduce)').matches ? 0 : requestAnimationFrame(frameC);
    };
    if (!coverRaf) frameC();
  }
  function leaveDemo() {
    document.body.classList.remove('recap');
    if (active === 'nn' && window.NNLAB) NNLAB.hide();
    if (G.mod) setPlay(false);
    active = null; document.body.classList.remove('demo');
  }
  function showCover() {
    leaveDemo();
    document.body.classList.remove('home', 'cover', 'fam', 'pse', 'pdef', 'pobj', 'pcon', 'pmer'); document.body.classList.add('cover');
    document.title = 'Mini Lab ML — Projet Machine Learning';
    if (location.hash) history.replaceState(null, '', location.pathname);
  }
  function showFam() {
    leaveDemo();
    document.body.classList.remove('cover', 'pse', 'pdef', 'pobj', 'pcon', 'pmer'); document.body.classList.add('home', 'fam');
    if (window.FAM) FAM.reset();
    document.title = 'Mini Lab ML — Trois façons d\'apprendre';
    if (location.hash) history.replaceState(null, '', location.pathname);
    window.scrollTo(0, 0);
  }
  function showHome() {
    leaveDemo();
    document.body.classList.remove('cover', 'fam', 'pse', 'pdef', 'pobj', 'pcon', 'pmer');
    document.body.classList.add('home'); document.title = 'Mini Lab ML — Laboratoire animé';
    if (location.hash) history.replaceState(null, '', location.pathname);
  }
  function go(id) {
    const m = mods.find(q => q.id === id);
    if (!m && id !== 'nn') return;
    if (active === 'nn' && window.NNLAB) NNLAB.hide();
    if (G.mod) setPlay(false);
    document.body.classList.remove('home', 'cover', 'fam', 'recap', 'pse', 'pdef', 'pobj', 'pcon', 'pmer'); document.body.classList.add('demo');
    active = id;
    const special = !m; // ancienne scène du réseau de neurones (si le module générique est absent)
    const name = m ? m.title : NAMES.nn[0];
    $('dTitle').textContent = name;
    document.title = `Mini Lab ML — ${name}`;
    $('nnWrap').classList.toggle('hide', !special);
    $('dMain').classList.toggle('hide', special); $('dCtrl').classList.toggle('hide', special);
    renderHead(); $('nextAlgo').classList.remove('ready');
    if (special) NNLAB.show(); else open(m);
    if (location.hash !== '#' + id) history.replaceState(null, '', '#' + id);
  }

  function start() {
    ORDER = MENU.flatMap(([, , ids]) => ids).filter(id => mods.some(m => m.id === id) || NAMES[id]);
    // le module « réseau de neurones » a sa propre scène : on la place dans l'écran de démonstration
    $('nnSlot').appendChild($('nnWrap'));
    $('prevAlgo').onclick = () => { const i = ORDER.indexOf(active); if (i > 0) go(ORDER[i - 1]); };
    $('nextAlgo').onclick = () => { const i = ORDER.indexOf(active); if (i < ORDER.length - 1) go(ORDER[i + 1]); else if (window.INTRO) INTRO.showConcl(); else showHome(); };
    $('dBack').onclick = () => showHome();
    document.querySelectorAll('#dTabs button').forEach(b => b.onclick = () => setTab(b.dataset.tab));
    // vitesse : 0,5× → 1× → 1,5× → 2× (1× par défaut)
    const SP = [.5, 1, 1.5, 2];
    $('dSpeed').onclick = () => {
      G.speed = SP[(SP.indexOf(G.speed) + 1) % SP.length];
      $('dSpeed').innerHTML = `${G.speed > 1 ? '🐇' : '🐢'} Vitesse : ${String(G.speed).replace('.', ',')}×`;
      if (window.NNLAB) NNLAB.setSpeed(G.speed * 1.5);
    };
    $('gPlay').onclick = () => {
      if (G.intro) return startAnim();
      if (tab !== 'demo') setTab('demo');
      if (G.playing) setPlay(false);
      else if (finished()) playGroup(G.g);
      else setPlay(true);
      renderChecklist();
    };
    $('gNext').onclick = () => {
      if (G.intro) return startAnim();
      if (tab !== 'demo') setTab('demo');
      if (G.g < G.groups.length - 1) playGroup(G.g + 1);
      else if (!finished()) showGroupEnd(G.g);
      else { $('nextAlgo').classList.remove('ready'); void $('nextAlgo').offsetWidth; $('nextAlgo').classList.add('ready'); }
    };
    $('gPrev').onclick = () => { if (tab !== 'demo') setTab('demo'); if (G.intro) return; if (G.g > 0) showGroupEnd(G.g - 1); else showIntro(); };
    $('gRestart').onclick = () => { if (tab !== 'demo') setTab('demo'); showIntro(); };
    $('iGo').onclick = () => startAnim();
    $('dFull').onclick = () => { if (document.fullscreenElement) document.exitFullscreen(); else document.documentElement.requestFullscreen?.().catch(() => {}); };
    $('gCv').addEventListener('click', e => {
      if (!G.mod || !G.mod.click || G.intro) return;
      const r = $('gCv').getBoundingClientRect();
      const res = G.mod.click(e.clientX - r.left, e.clientY - r.top, r.width, r.height, G.P);
      if (res !== false && res !== undefined) { G.M = G.mod.build(G.P); makeGroups(); playGroup(typeof res === 'number' ? groupOf(res) : 0); }
    });
    document.addEventListener('keydown', e => {
      if (!document.body.classList.contains('demo') || ['INPUT', 'SELECT', 'TEXTAREA'].includes(e.target.tagName)) return;
      if (e.key === 'Escape') { e.preventDefault(); e.stopImmediatePropagation(); showHome(); return; }
      if (e.key === 'n' || e.key === 'N') { $('nextAlgo').click(); return; }
      if (e.key === 'p' || e.key === 'P') { $('prevAlgo').click(); return; }
      if (e.key === 'f' || e.key === 'F') { $('dFull').click(); return; }
      if (!G.mod || G.mod.id !== active) return;
      if (e.code === 'Space') { e.preventDefault(); $('gPlay').click(); }
      if (e.key === 'ArrowRight' || e.key === 'Enter') { e.preventDefault(); $('gNext').click(); }
      if (e.key === 'ArrowLeft') { e.preventDefault(); $('gPrev').click(); }
    });
    addEventListener('hashchange', () => { const id = location.hash.slice(1); if (id && id !== active && ORDER.includes(id)) go(id); });
    const first = location.hash.slice(1);
    $('startBtn').onclick = () => go(ORDER[0]);
    $('homeLink').onclick = e => { e.preventDefault(); showHome(); };
    document.addEventListener('keydown', e => { if (document.body.classList.contains('home') && !document.body.classList.contains('fam') && e.key === 'Escape') showFam(); });
    document.addEventListener('keydown', e => { if (document.body.classList.contains('home') && !document.body.classList.contains('fam') && (e.key === 'Enter' || e.code === 'Space') && e.target === document.body) { e.preventDefault(); go(ORDER[0]); } });
    $('coverGo').onclick = () => window.INTRO ? INTRO.showObj() : showFam();
    $('famNext').onclick = () => { if (window.FAM) FAM.close(true); showHome(); };
    $('famBack').onclick = () => window.INTRO ? INTRO.showDef(true) : showCover();
    $('backCover2').onclick = () => showFam();
    document.addEventListener('keydown', e => { if (document.body.classList.contains('cover') && ['Enter', 'ArrowRight', ' '].includes(e.key)) { e.preventDefault(); e.stopImmediatePropagation(); if (window.INTRO) INTRO.showObj(); else showFam(); return; }
      if (document.body.classList.contains('fam')) {
        if (['Enter', 'ArrowRight', ' '].includes(e.key)) { e.preventDefault(); e.stopImmediatePropagation(); if (!(window.FAM && FAM.next())) showHome(); }
        else if (e.key === 'ArrowLeft' || e.key === 'Escape') { e.preventDefault(); e.stopImmediatePropagation(); if (!(window.FAM && FAM.back())) { if (window.INTRO) INTRO.showDef(true); else showCover(); } }
      } }, true);
    document.body.classList.add('pres');
    if (ORDER.includes(first)) go(first); else showCover();
    requestAnimationFrame(loop);
  }

  return { short, get pres() { return pres; }, C, CL, sub, f2, clamp, ease, lerp, hex, mix, rgba, rng, gauss, fit, solve, lstsq, classif, clusters,
           bg, frame, axes, dot, line, pill, text, regions, regionImg, drawRegion, box, star, curve, spark, register, start, go, showHome, showFam, showCover, leaveDemo, get active() { return active; }, get speed() { return G.speed; } };
})();
