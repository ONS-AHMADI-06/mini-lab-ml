/* =====================================================================
   Page « Trois façons d'apprendre »
   - les cartes apparaissent une par une
   - un clic (ou → / Entrée) agrandit la carte en plein écran
   - un nouveau clic la ramène à sa place, puis la carte suivante apparaît
===================================================================== */
window.FAM = (() => {
  const $ = id => document.getElementById(id);
  const cards = [...document.querySelectorAll('.famc')];
  const zoom = $('famZoom'), box = zoom.querySelector('.fz-card'), back = zoom.querySelector('.fz-back');
  const reduce = () => matchMedia('(prefers-reduced-motion: reduce)').matches;
  let shown = cards.length, open = -1, busy = false;
  const seen = new Set();

  const nextUnseen = () => cards.findIndex((_, i) => !seen.has(i));
  function render() {
    cards.forEach((c, i) => {
      c.classList.toggle('show', i < shown);
      c.classList.toggle('next-up', i === nextUnseen() && open < 0);
    });
    if ($('famDots')) $('famDots').innerHTML = cards.map((_, i) => `<i class="${i === open ? 'on' : seen.has(i) ? 'seen' : ''}"></i>`).join('');
    $('famNext').classList.toggle('ready', seen.size === cards.length && open < 0);
  }

  // transformation qui place la grande carte exactement sur la petite
  function fromRect(i) {
    const r = cards[i].getBoundingClientRect(), R = box.getBoundingClientRect();
    return `translate(${r.left - R.left}px, ${r.top - R.top}px) scale(${r.width / R.width}, ${r.height / R.height})`;
  }

  function openCard(i) {
    if (busy || i >= shown) return;
    const c = cards[i];
    box.style.cssText = c.getAttribute('style');
    box.classList.remove('has-img');
    box.innerHTML = $('fz' + i).innerHTML + '<span class="fz-close">Cliquer pour réduire</span>';
    // image de la famille si elle existe (assets/images/famille-1.jpg, -2, -3), sinon le schéma
    const art = box.querySelector('.fz-art'), svg = c.querySelector('svg').cloneNode(true), img = new Image(); svg.classList.remove('fc-svg');
    art.appendChild(svg);
    img.alt = c.querySelector('h3').textContent;
    img.onload = () => { if (open === i) { art.innerHTML = ''; art.appendChild(img); box.classList.add('has-img'); } };
    img.src = `assets/images/famille-${i + 1}.jpg`;
    zoom.classList.add('open'); zoom.setAttribute('aria-hidden', 'false');
    open = i; seen.add(i); render();
    c.classList.add('ghost');
    if (!reduce()) {
      busy = true;
      back.animate([{ opacity: 0 }, { opacity: 1 }], { duration: 450, easing: 'ease-out' });
      box.animate([{ transform: fromRect(i), borderRadius: '20px' }, { transform: 'none', borderRadius: '28px' }],
        { duration: 520, easing: 'cubic-bezier(.2,.8,.2,1)' }).onfinish = () => { busy = false; };
    }
    box.focus({ preventScroll: true });
  }

  function close(instant) {
    if (open < 0) return;
    const i = open, done = () => {
      zoom.classList.remove('open'); zoom.setAttribute('aria-hidden', 'true');
      cards[i].classList.remove('ghost'); busy = false;
      // la carte suivante apparaît quand on referme la dernière carte visible
      cards[i].focus({ preventScroll: true });
    };
    open = -1; render();
    if (instant || reduce()) { done(); return; }
    busy = true;
    back.animate([{ opacity: 1 }, { opacity: 0 }], { duration: 400, easing: 'ease-in', fill: 'forwards' });
    box.animate([{ transform: 'none' }, { transform: fromRect(i) }], { duration: 430, easing: 'cubic-bezier(.4,0,.2,1)', fill: 'forwards' })
      .onfinish = () => { box.getAnimations().forEach(a => a.cancel()); back.getAnimations().forEach(a => a.cancel()); done(); };
  }

  // → / Entrée : avance d'un pas ; renvoie false quand tout a été présenté
  function next() {
    if (busy) return true;
    if (open >= 0) { close(); return true; }
    const i = nextUnseen();
    if (i >= 0) { openCard(i); return true; }
    return false;
  }
  // ← / Échap : referme la carte ouverte ; false sinon (retour à la page de garde)
  function back_() { if (busy) return true; if (open >= 0) { close(); return true; } return false; }

  function reset() { if (open >= 0) close(true); seen.clear(); render(); }

  cards.forEach((c, i) => {
    c.addEventListener('click', () => openCard(i));
  });
  zoom.addEventListener('click', () => { if (!busy) close(); });

  render();
  return { next, back: back_, reset, close };
})();
