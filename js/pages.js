/* =====================================================================
   Pages d'introduction (après la page de garde) :
   1) « Du système expert au Machine Learning » (image d'Ons, animée au clic)
   2) « Qu'est-ce que le Machine Learning ? » (définition + 3 étapes)
   Ordre : page de garde → 1 → 2 → trois façons d'apprendre → parcours → démos
===================================================================== */
window.INTRO = (() => {
  const $ = id => document.getElementById(id);
  const PAGES = ['cover', 'fam', 'home', 'demo', 'pse', 'pdef', 'pobj', 'pcon', 'pmer'];
  let seStep = 0, pdStep = 0;
  const PD = [['s1'], ['a1', 's2'], ['a2', 's3']];

  function only(cls) {
    LAB.leaveDemo();
    document.body.classList.remove(...PAGES);
    document.body.classList.add(cls);
    if (location.hash) history.replaceState(null, '', location.pathname);
  }
  // ---------- page 0 : objectif du projet (image révélée bloc par bloc) ----------
  // ordre des blocs : titre + phrase → théorie → Machine Learning → pratique → démarche
  const OB = [['hd', 'dc', 'dc2'], ['lf'], ['ct'], ['rt'], ['bt']];
  let obStep = 0;
  function setOB(k) {
    obStep = Math.max(1, Math.min(OB.length, k));
    OB.forEach((g, i) => g.forEach(n => document.querySelector('.ob-' + n).classList.toggle('on', i < obStep)));
    $('pobj').classList.toggle('full', obStep === OB.length);
  }
  function showObj(atEnd) {
    only('pobj'); document.title = 'Mini Lab ML — Objectif du projet';
    setOB(0); if (atEnd) setTimeout(() => setOB(OB.length)); else requestAnimationFrame(() => setOB(1));
  }
  function nextOB() { if (obStep < OB.length) setOB(obStep + 1); else showSE(); }
  $('obFrame').onclick = nextOB;
  // ---------- conclusion (après le dernier algorithme) ----------
  const CC = [['hd', 'dc', 'dc2'], ['n1', 'n2', 'n3', 'n4'], ['ls']];
  let ccStep = 0;
  function setCC(k) {
    ccStep = Math.max(1, Math.min(CC.length, k));
    CC.forEach((g, i) => g.forEach(n => document.querySelector('.cc-' + n).classList.toggle('on', i < ccStep)));
    $('pcon').classList.toggle('full', ccStep === CC.length);
  }
  function showConcl(atEnd) {
    only('pcon'); document.title = 'Mini Lab ML — Conclusion';
    setCC(0); requestAnimationFrame(() => setCC(atEnd ? CC.length : 1));
    if (location.hash !== '#conclusion') history.replaceState(null, '', '#conclusion');
  }
  function nextCC() { if (ccStep < CC.length) setCC(ccStep + 1); else showMerci(); }
  // ---------- dernière page : merci ----------
  function showMerci() {
    only('pmer'); document.title = 'Mini Lab ML — Merci pour votre attention';
    const f = $('pmer'); f.classList.remove('on'); void f.offsetWidth; f.classList.add('on');
  }
  $('ccFrame').onclick = nextCC;
  // ---------- page 1 : système expert ----------
  function setSE(k) {
    seStep = k;
    const f = $('pse');
    f.classList.remove('on', 'done');
    if (k === 1) { void f.offsetWidth; f.classList.add('on'); }
    if (k === 2) f.classList.add('done');
  }
  function showSE(atEnd) {
    only('pse'); document.title = 'Mini Lab ML — Du système expert au Machine Learning';
    setSE(atEnd ? 2 : 0);
  }
  function nextSE() { if (seStep === 0) setSE(1); else showDef(); }
  // ---------- page 2 : définition ----------
  function setPD(k) {
    pdStep = Math.max(0, Math.min(PD.length, k));
    PD.forEach((g, i) => g.forEach(id => $(id).classList.toggle('on', i < pdStep)));
  }
  function showDef(atEnd) {
    only('pdef'); document.title = 'Mini Lab ML — Qu\'est-ce que le Machine Learning ?';
    setPD(atEnd ? PD.length : 0);
  }
  function nextPD() { if (pdStep < PD.length) setPD(pdStep + 1); else LAB.showFam(); }

  $('seNext').onclick = nextSE;
  $('seFrame').addEventListener('click', e => { if (e.target.id !== 'seNext') nextSE(); });
  $('pdGo').onclick = () => LAB.showFam();

  document.addEventListener('keydown', e => {
    const b = document.body.classList, fwd = ['Enter', 'ArrowRight', ' '].includes(e.key), back = ['ArrowLeft', 'Escape'].includes(e.key);
    if (b.contains('pmer')) {
      if (e.key === 'ArrowLeft') showConcl(true);
      else if (e.key === 'Escape') LAB.showHome();
      else if (fwd) {}
      else return;
    } else if (b.contains('pcon')) {
      if (fwd) nextCC();
      else if (e.key === 'ArrowLeft') { if (ccStep > 1) setCC(ccStep - 1); else LAB.go('qlearn'); }
      else if (e.key === 'Escape') LAB.showHome();
      else return;
    } else if (b.contains('pobj')) {
      if (fwd) nextOB();
      else if (back) { if (obStep > 1) setOB(obStep - 1); else LAB.showCover(); }
      else return;
    } else if (b.contains('pse')) {
      if (fwd) nextSE();
      else if (back) { if (seStep > 0) setSE(0); else showObj(true); }
      else return;
    } else if (b.contains('pdef')) {
      if (fwd) nextPD();
      else if (back) { if (pdStep > 0) setPD(pdStep - 1); else showSE(true); }
      else return;
    } else return;
    e.preventDefault(); e.stopImmediatePropagation();
  }, true);

  // lien direct (#systeme-expert ou #definition), après le démarrage du lab
  setTimeout(() => { if (location.hash === '#objectif') showObj(); if (location.hash === '#conclusion') showConcl(); if (location.hash === '#merci') showMerci(); if (location.hash === '#systeme-expert') showSE(); if (location.hash === '#definition') showDef(); });
  return { showObj, showSE, showDef, showConcl, showMerci };
})();
