"""One real browser per task (Playwright + Chromium / Edge).

The page is shown to the model as a short list of elements. Each element gets a ref
(`e12`) written into the page as `data-wa-ref`, so a tool can act on exactly that element.
"""
from __future__ import annotations

import base64
import json
import logging
import re
import time
from dataclasses import dataclass, field
from pathlib import Path
from urllib.parse import urlparse

log = logging.getLogger(__name__)

# The main content: <main> / role=main, or a lone <article>; else the whole body.
# Never just the first <article> of a list (on many shops every product card is an <article>).
MAIN_CONTENT_JS = r"""
(() => {
  const body = document.body;
  if (!body) return null;
  let el = document.querySelector('main,[role=main]');
  if (!el) { const arts = document.querySelectorAll('article'); if (arts.length === 1) el = arts[0]; }
  if (!el) return body;
  return (el.innerText || '').length >= (body.innerText || '').length * 0.3 ? el : body;
})
"""

SNAPSHOT_JS = r"""
(opts) => {
  const MAX = opts.max || 120;
  const vh = window.innerHeight, vw = window.innerWidth;
  const SEL = 'a[href],button,input,select,textarea,summary,[role=button],[role=link],[role=checkbox],' +
              '[role=radio],[role=tab],[role=menuitem],[role=option],[role=combobox],[role=searchbox],' +
              '[role=textbox],[role=switch],[role=slider],[contenteditable=""],[contenteditable=true],[onclick],' +
              '[tabindex="0"],[draggable=true],canvas';
  // Also inside web components (open shadow roots), which plain querySelectorAll does not see.
  const deepAll = (root, sel, out = []) => {
    root.querySelectorAll(sel).forEach(e => out.push(e));
    root.querySelectorAll('*').forEach(e => { if (e.shadowRoot) deepAll(e.shadowRoot, sel, out); });
    return out;
  };
  // Stable names on the page (local 9 Dec): names were given again on every look, from the top of the screen, so on
  // a Google Form that scrolls after each click "e36" was "Not Comfortable" and one step later "CANDA"; the agent
  // clicked the wrong options and typed into another question's "Other" box. Now an element keeps its name while it
  // is on the page, and new elements get new numbers. Frames (opts.start) are still numbered after the page's.
  const stable = !opts.start;
  if (!stable) deepAll(document, '[data-wa-ref]').forEach(e => e.removeAttribute('data-wa-ref'));
  const usedRefs = new Set();
  const withShadow = el => {
    if (!el) return '';
    let t = el.innerText || '';
    deepAll(el, '*').forEach(h => { if (h.shadowRoot) t += '\n' + Array.from(h.shadowRoot.children)
      .filter(c => c.tagName !== 'STYLE').map(c => c.innerText || '').join('\n'); });
    return t;
  };
  const clean = s => (s || '').replace(/\s+/g, ' ').trim();
  const visible = el => {
    const r = el.getBoundingClientRect();
    if (r.width < 2 || r.height < 2) return false;
    const st = getComputedStyle(el);
    return !(st.visibility === 'hidden' || st.display === 'none' || parseFloat(st.opacity) === 0);
  };
  const labelFor = el => {
    if (el.id) { const l = document.querySelector('label[for="' + CSS.escape(el.id) + '"]'); if (l) return clean(l.innerText); }
    const p = el.closest('label'); if (p) return clean(p.innerText);
    return '';
  };
  const nameOf = el => {
    const a = el.getAttribute('aria-label'); if (a) return clean(a);
    const lb = el.getAttribute('aria-labelledby');
    if (lb) { const t = lb.split(' ').map(id => document.getElementById(id)).filter(Boolean).map(e => e.innerText).join(' '); if (clean(t)) return clean(t); }
    const tag = el.tagName.toLowerCase();
    if (tag === 'input' || tag === 'textarea' || tag === 'select') {
      return clean(labelFor(el) || el.getAttribute('placeholder') || el.getAttribute('title') || el.getAttribute('name') || '');
    }
    let t = clean(el.innerText);
    if (!t) { const img = el.querySelector('img[alt]'); if (img) t = clean(img.getAttribute('alt')); }
    return t || clean(el.getAttribute('title') || el.getAttribute('alt') || el.getAttribute('value') || '');
  };
  const roleOf = el => {
    const r = el.getAttribute('role'); if (r) return r;
    const tag = el.tagName.toLowerCase();
    if (tag === 'a') return 'link';
    if (tag === 'input') return 'input:' + (el.getAttribute('type') || 'text').toLowerCase();
    if (tag === 'select') return 'select';
    if (tag === 'textarea') return 'textarea';
    if (tag === 'summary') return 'button';
    if (el.isContentEditable) return 'textbox';
    if (tag === 'canvas') return 'canvas';
    if (el.getAttribute('draggable') === 'true') return 'draggable';
    if (el.hasAttribute('data-wa-drop')) return 'drop area';
    if (el.hasAttribute('data-wa-hover')) return 'hover area';
    return tag === 'button' ? 'button' : 'clickable';
  };
  // Which question a radio button / checkbox answers ("yes" alone means nothing on a survey page).
  const groupOf = (el, role) => {
    if (!/^(radio|checkbox|switch|option|input:radio|input:checkbox)$/.test(role)) return '';
    const g = el.closest('[role=radiogroup],[role=group],[role=listbox],fieldset,[role=list][aria-labelledby],[role=list][aria-label]');
    if (!g) return '';
    let t = g.getAttribute('aria-label') || '';
    const lb = g.getAttribute('aria-labelledby');
    if (!t && lb) t = lb.split(' ').map(id => document.getElementById(id)).filter(Boolean).map(e => e.innerText).join(' ');
    if (!t && g.tagName === 'FIELDSET') { const lg = g.querySelector('legend'); if (lg) t = lg.innerText; }
    t = clean(t);
    return t.length > 80 ? t.slice(0, 79) + '…' : t;
  };
  const items = [];
  // Drag and drop boards: the columns a card can be dropped on (the parents of draggable cards and their
  // look-alike siblings, also an empty column), named by their heading.
  deepAll(document, '[data-wa-drop]').forEach(e => e.removeAttribute('data-wa-drop'));
  const drops = new Set();
  deepAll(document, '[draggable=true]').forEach(d => {
    const c = d.parentElement; if (!c || c === document.body) return;
    drops.add(c);
    if (c.parentElement) Array.from(c.parentElement.children)
      .filter(x => x.tagName === c.tagName && x.className === c.className).forEach(x => drops.add(x));
  });
  drops.forEach(c => c.setAttribute('data-wa-drop', '1'));
  const dropName = c => { const h = c.querySelector('h1,h2,h3,h4,h5,h6,[role=heading],header');
    return clean(c.getAttribute('aria-label') || c.getAttribute('data-col') || (h && h.innerText) || '').slice(0, 60); };
  // An open pop-up (alert, modal dialog) blocks the rest of the page: its buttons go first and it is named.
  const modal = deepAll(document, '[role=alertdialog],[aria-modal=true],dialog[open],[role=dialog]').filter(visible)
    .filter(d => { const r = d.getBoundingClientRect(); return r.bottom > 0 && r.top < vh; })
    .filter(d => d.getAttribute('role') === 'alertdialog' || d.getAttribute('aria-modal') === 'true'
      || (d.tagName === 'DIALOG' && d.matches(':modal')) || /modal/i.test(String(d.className || ''))).pop() || null;
  // Pictures and boxes that show more when the mouse is over them: a CSS ":hover" rule that shows something inside
  // or next to them, or an onmouseover handler. hover needs a ref for them (capability check 7 Dec, the-internet
  // /hovers: the user pictures had no ref, so the agent scrolled 12 times and never hovered).
  deepAll(document, '[data-wa-hover]').forEach(e => e.removeAttribute('data-wa-hover'));
  const hoverSel = new Set(['[onmouseover]', '[onmouseenter]']);
  const SHOWS = ['display', 'visibility', 'opacity', 'max-height', 'height', 'clip', 'clip-path'];
  let ruleCount = 0;
  const scanRules = rules => {
    for (const rule of rules) {
      if (++ruleCount > 6000 || hoverSel.size >= 40) return;
      if (!rule.selectorText) { if (rule.cssRules) { try { scanRules(rule.cssRules); } catch (e) {} } continue; }
      if (!rule.selectorText.includes(':hover') || !SHOWS.some(p => rule.style && rule.style.getPropertyValue(p))) continue;
      for (const part of rule.selectorText.split(',')) {
        const i = part.indexOf(':hover');
        // "box:hover .caption" / "box:hover > ul" / "box:hover + div": the rule shows another element
        if (i <= 0 || !/^(\s+|\s*[>+~]\s*)\S/.test(part.slice(i + 6))) continue;
        hoverSel.add(part.slice(0, i).trim());
      }
    }
  };
  for (const sheet of document.styleSheets) { try { scanRules(sheet.cssRules); } catch (e) {} }  // other sites' CSS can't be read
  let hoverCount = 0;
  for (const s of hoverSel) {
    let found; try { found = document.querySelectorAll(s); } catch (e) { continue; }
    for (const el of found) {
      if (hoverCount >= 30) break;
      if (el === document.body || el === document.documentElement || el.matches(SEL) || !visible(el)) continue;
      const r = el.getBoundingClientRect();
      if (r.width * r.height > vw * vh * 0.6) continue;               // a whole part of the page, not one box
      if ([...el.querySelectorAll(SEL)].some(visible)) continue;    // a link inside already takes the mouse there
      el.setAttribute('data-wa-hover', '1'); hoverCount += 1;
    }
  }
  const all = deepAll(document, SEL + ',[data-wa-drop],[data-wa-hover]').filter(visible)
    .filter(el => el.tagName !== 'CANVAS' || (el.getBoundingClientRect().width >= 120 && el.getBoundingClientRect().height >= 60));
  const seen = new Set();
  // In view first, then below (up to 2 screens), then above.
  const ranked = all.map(el => {
    const r = el.getBoundingClientRect();
    const where = r.bottom <= 0 ? 'above' : (r.top >= vh ? 'below' : 'view');
    const rank = (modal && modal.contains(el)) ? -1
      : where === 'view' ? 0 : (where === 'below' ? (r.top < vh * 3 ? 1 : 3) : 2);
    return {el, r, where, rank};
  }).sort((a, b) => a.rank - b.rank || a.r.top - b.r.top || a.r.left - b.r.left);
  let n = stable ? (window.__waRefN || 0) : (opts.start || 0);   // frames continue the numbering of the page
  for (const {el, r, where} of ranked) {
    if (items.length >= MAX) break;
    // skip a clickable wrapper whose inner element is already listed
    if (seen.has(el)) continue;
    const role = roleOf(el);
    const fullName = role === 'drop area' ? (dropName(el) || 'drop area') : role === 'canvas'
      ? (clean(el.getAttribute('aria-label') || '') || `drawing ${Math.round(r.width)}x${Math.round(r.height)}`)
      : role === 'hover area' ? (nameOf(el) || (el.querySelector('img,svg,picture') ? 'picture' : 'box')) : nameOf(el);
    let name = fullName.length > 90 ? fullName.slice(0, 89) + '…' : fullName;
    if (!name && role === 'clickable') continue;
    let ref = stable ? (el.getAttribute('data-wa-ref') || '') : '';
    if (!ref || usedRefs.has(ref)) { n += 1; ref = 'e' + n; }   // a copied element never shares a name
    usedRefs.add(ref);
    el.setAttribute('data-wa-ref', ref);
    el.querySelectorAll(SEL).forEach(c => { if (role === 'link' || role === 'button') seen.add(c); });
    const form = el.form || el.closest('form');
    items.push({
      ref, role, name, where, group: groupOf(el, role),
      // Page order (forms are shown as questions in order) and, for a text box inside a choice question (Google
      // Forms' "Other" box), the question it belongs to (local 9 Dec: "رد آخر" looked like a required question).
      y: Math.round(r.top + scrollY),
      in_group: /^(input|textarea)/.test(role) || role === 'textbox' ? groupOf(el, 'radio') : '',
      // the title of the question card a text box sits in (a long-text box is often named only "Your answer")
      in_item: /^(input|textarea)/.test(role) || role === 'textbox'
        ? (() => { const it = el.closest('[role=listitem]'); const h = it && it.querySelector('[role=heading]');
                   return h ? clean(h.innerText).slice(0, 120) : ''; })() : '',
      href: el.getAttribute('href') || '',
      // Long values (a share link in a read-only box) are kept whole up to 400 characters; a cut is marked with
      // "…" so the agent never builds an address from a cut value.
      value: (el.value !== undefined && typeof el.value === 'string')
        ? (el.value.length > 400 ? el.value.slice(0, 399) + '…' : (/^https?:\/\//.test(el.value) || el.value.length <= 80 ? el.value : el.value.slice(0, 79) + '…')) : '',
      type: (el.getAttribute('type') || '').toLowerCase(),
      autocomplete: (el.getAttribute('autocomplete') || '').toLowerCase(),
      field: ((el.getAttribute('name') || '') + ' ' + (el.id || '')).toLowerCase(),
      form: form ? clean((form.getAttribute('action') || '') + ' ' + (form.getAttribute('id') || '') + ' ' + (form.getAttribute('name') || '')).toLowerCase() : '',
      // only a method the page writes itself: a form with none may still be sent by the page's script (POST)
      method: form ? (form.getAttribute('method') || '').trim().toLowerCase() : '',
      disabled: !!el.disabled,
      // native boxes, and custom ones (Google Forms, Material, ...) that say it with aria-checked
      checked: (el.type === 'checkbox' || el.type === 'radio') ? !!el.checked
        : (/^(checkbox|radio|switch|menuitemcheckbox|menuitemradio|option)$/.test(role) && el.hasAttribute('aria-checked'))
          ? el.getAttribute('aria-checked') === 'true'
        : (role === 'option' && el.hasAttribute('aria-selected')) ? el.getAttribute('aria-selected') === 'true' : null,
      options: el.tagName === 'SELECT' ? Array.from(el.options).slice(0, 15).map(o => clean(o.text)) : null,
      range: el.type === 'range' ? [el.min || '0', el.max || '100'] :
             (el.getAttribute('role') === 'slider' ? [el.getAttribute('aria-valuemin') || '', el.getAttribute('aria-valuemax') || ''] : null),
      nav: !!el.closest('nav,header,footer,[role=navigation],[role=banner],[role=contentinfo]'),
      expanded: el.hasAttribute('aria-expanded') ? el.getAttribute('aria-expanded') === 'true' : null,
      popup: el.hasAttribute('aria-haspopup') && el.getAttribute('aria-haspopup') !== 'false',
    });
  }
  const heads = Array.from(document.querySelectorAll('h1,h2,h3')).filter(visible)
      .filter(h => { const r = h.getBoundingClientRect(); return r.bottom > 0 && r.top < vh * 2; })
      .slice(0, 12).map(h => clean(h.innerText).slice(0, 100)).filter(Boolean);
  const main = MAIN_CONTENT();
  const text = clean(withShadow(main)).slice(0, opts.textChars || 1500);
  // The text on screen now. The start of the page is not enough: in a chat or a feed the newest messages are at
  // the bottom (live run, Google Chat: the agent saw only yesterday's messages and said nothing new came today).
  let view = '';
  if (main) {
    const parts = []; let steps = 0;
    const tw = document.createTreeWalker(main, NodeFilter.SHOW_TEXT);
    while (tw.nextNode() && steps++ < 20000) {
      const s = clean(tw.currentNode.nodeValue); const par = tw.currentNode.parentElement;
      if (!s || !par || /^(SCRIPT|STYLE|NOSCRIPT)$/.test(par.tagName)) continue;
      const r = par.getBoundingClientRect();
      if (r.width < 1 || r.height < 1 || r.bottom <= 0 || r.top >= vh || r.right <= 0 || r.left >= vw) continue;
      parts.push(s);
    }
    view = parts.join(' ');
    const max = opts.viewChars || 1800;
    if (view.length > max) view = '…' + view.slice(-max);
    const tail = view.slice(-150).replace(/^…/, '');
    if (!tail || text.includes(tail)) view = '';   // already in the start of the page text
  }
  const captcha = [...document.querySelectorAll('iframe[src*="recaptcha"],iframe[src*="hcaptcha"],iframe[src*="challenges.cloudflare"],#challenge-form,.g-recaptcha,.h-captcha')].some(e => { const r = e.getBoundingClientRect(), cs = getComputedStyle(e); return r.width >= 30 && r.height >= 30 && r.right > 0 && r.bottom > 0 && cs.visibility !== 'hidden' && cs.display !== 'none' && parseFloat(cs.opacity || '1') > 0.1 && !/[?&]size=invisible/.test(e.src || ''); })
      || /verify (that )?you are (a )?human|are you a robot|not a (ro)?bot|made by a human|unusual traffic|press (and|&) hold|you have been blocked|request (was |has been )?blocked|i am (a )?human|i'?m not a robot|confirm (that )?you are (a )?human|(type|enter) the characters you see|human verification|web page blocked|attack id: ?\d+|the page cannot be displayed\. please contact the administrator/i.test(clean(document.body ? document.body.innerText : '').slice(0, 3000))
      // block pages by title (25 Nov: Lulu's "Attention Required! | Cloudflare" was not seen as a bot check)
      || /^(attention required|just a moment|access denied|pardon our interruption|request blocked|security check|web page blocked)/i.test(clean(document.title))
      // Amazon's bot check (live 3 Dec: the agent ticked its "I am human" box)
      || /\/(checkpoint\/|errors\/validatecaptcha)/i.test(location.pathname)
      // Amazon's "503 something went wrong" page when it limits a robot browser (local 6 Dec: amazon.eg 5 times)
      || !!document.querySelector('a[href*="cs_503_"]');
  if (stable) window.__waRefN = n;   // the next new element gets the next number
  const se =document.scrollingElement || document.documentElement;
  const tables = Array.from(document.querySelectorAll('table,[role=table],[role=grid]')).filter(visible)
      .filter(t => t.querySelectorAll('tr,[role=row]').length >= 2 && t.querySelectorAll('td,th,[role=cell],[role=gridcell]').length >= 4).length;
  return {
    url: location.href, title: document.title, items, heads, text, view, captcha, tables, total: all.length,
    dialog: modal ? (clean(modal.innerText) || nameOf(modal) || 'a pop-up').slice(0, 300) : '',
    scroll: {y: Math.round(se.scrollTop), max: Math.max(0, Math.round(se.scrollHeight - vh))},
  };
}
"""

READ_JS = r"""
() => {
  const pick = MAIN_CONTENT();
  let t = (pick && pick.innerText) || '';
  if (pick) {  // text inside web components (open shadow roots)
    const hosts = []; const walk = r => r.querySelectorAll('*').forEach(e => { if (e.shadowRoot) { hosts.push(e); walk(e.shadowRoot); } });
    walk(pick);
    hosts.forEach(h => { t += '\n' + Array.from(h.shadowRoot.children).filter(c => c.tagName !== 'STYLE').map(c => c.innerText || '').join('\n'); });
  }
  if (t.trim().length < 200 && document.body && (document.body.innerText || '').length > t.length) t = document.body.innerText;
  return t.replace(/[ \t]+/g, ' ').replace(/\n{3,}/g, '\n\n').trim();
}
"""

# Facts that are in the page code but not in its text: full names behind shortened ones ("A Light in the ..."),
# star ratings kept in class names ("star-rating Three"), picture descriptions (alt) and pictures that did not
# load. Capability check 7 Dec (books.toscrape.com): 40 steps and no answer, because read_page and extract only
# read the text; /broken_images took 41 steps of clicking pictures.
PAGE_FACTS_JS = r"""
() => {
  const root = MAIN_CONTENT() || document.body;
  if (!root) return '';
  const clean = s => (s || '').replace(/\s+/g, ' ').trim();
  const pageText = clean(root.innerText).toLowerCase();
  const shown = el => { const r = el.getBoundingClientRect(); if (r.width < 2 || r.height < 2) return false;
    const st = getComputedStyle(el); return st.visibility !== 'hidden' && st.display !== 'none'; };
  const menu = el => !!el.closest('header,nav,footer,[role=banner],[role=navigation],[role=contentinfo]');
  const named = new Set();
  // 1. Shortened names: the text ends with "..." and the whole name is in the title (or aria-label).
  const short = [];
  let looked = 0;
  for (const el of root.querySelectorAll('[title],[aria-label]')) {
    if (short.length >= 40 || ++looked > 4000) break;
    const t = clean(el.innerText);
    if (!/(\.\.\.|…)$/.test(t)) continue;
    const full = clean(el.getAttribute('title') || el.getAttribute('aria-label'));
    const stem = t.replace(/(\.\.\.|…)$/, '').trim().toLowerCase();
    if (!stem || full.length <= stem.length + 1 || !full.toLowerCase().startsWith(stem) || !shown(el)) continue;
    if (named.has(full.toLowerCase())) continue;
    named.add(full.toLowerCase());
    short.push(`"${t}" is "${full}"`);
  }
  // 2. Star ratings kept in the page code: class "star-rating Three", "rating-4", "stars-4-5", data-rating="4".
  const WORDS = {zero: 0, one: 1, two: 2, three: 3, four: 4, five: 5};
  const ratingOf = el => {
    const d = (el.getAttribute('data-rating') || el.getAttribute('data-score') || '').trim();
    if (/^\d+(\.\d+)?$/.test(d)) return d;
    const cls = String(typeof el.className === 'string' ? el.className : (el.getAttribute('class') || ''));
    if (!/rating|stars?\b|stars?[-_]/i.test(cls)) return null;
    for (const tok of cls.split(/\s+/)) {
      if (tok.toLowerCase() in WORDS) return String(WORDS[tok.toLowerCase()]);
      const m = /^(?:star-?rating|rating|stars?|score)[-_]?(\d(?:[-_.]\d)?)$/i.exec(tok);
      if (m) return m[1].replace(/[-_]/, '.');
    }
    return null;
  };
  const itemName = el => {
    let p = el;
    for (let i = 0; i < 5 && p && p !== document.body; i++, p = p.parentElement) {
      const a = p.querySelector('a[title],[itemprop=name]');
      if (a && a !== el) { const n = clean(a.getAttribute('title') || a.innerText); if (n) return n.slice(0, 100); }
      const h = p.querySelector('h1,h2,h3,h4,h5,h6');
      if (h && h !== el) { const n = clean(h.innerText); if (n) return n.slice(0, 100); }
    }
    return '';
  };
  const ratings = [];
  looked = 0;
  for (const el of root.querySelectorAll('[class*=rating],[class*=star],[class*=Rating],[class*=Star],[data-rating],[data-score]')) {
    if (ratings.length >= 40 || ++looked > 3000) break;
    // empty star boxes drawn by CSS can have no size: only skip the ones the page hides
    if (menu(el) || ['none'].includes(getComputedStyle(el).display) || getComputedStyle(el).visibility === 'hidden') continue;
    const n = ratingOf(el);
    if (n === null || clean(el.innerText).includes(n)) continue;          // the number is already in the text
    if (el.parentElement && el.parentElement.closest('[data-rating],[data-score]')) continue;
    ratings.push(`${itemName(el) || 'item ' + (ratings.length + 1)}: ${n}`);
  }
  // 3. Pictures (not the site's header, menu and footer): how many, which did not load, descriptions not in the text.
  const pics = [...root.querySelectorAll('img')].filter(i => !menu(i) && getComputedStyle(i).display !== 'none'
    && getComputedStyle(i).visibility !== 'hidden'
    && !(i.complete && i.naturalWidth > 0 && i.getBoundingClientRect().width <= 2 && i.getBoundingClientRect().height <= 2));  // not tracking pixels
  const broken = pics.filter(i => i.complete && i.naturalWidth === 0 && (i.getAttribute('src') || '').trim()
    && !/^data:/.test(i.getAttribute('src')));
  const file = i => { const s = i.getAttribute('src') || ''; return s.split(/[?#]/)[0].split('/').pop() || s.slice(0, 60); };
  const alts = [];
  for (const i of pics) {
    const a = clean(i.getAttribute('alt'));
    if (alts.length >= 20 || !a || a.length < 3 || named.has(a.toLowerCase()) || pageText.includes(a.toLowerCase())) continue;
    if (/^(image|picture|photo|logo|icon|img|banner|thumbnail)$/i.test(a)) continue;
    named.add(a.toLowerCase());
    alts.push(a.slice(0, 120));
  }
  if (!short.length && !ratings.length && !broken.length && !alts.length) return '';
  const lines = ['Facts from the page code (not in the page text below):'];
  if (short.length) lines.push('- Shortened names on the page, in full: ' + short.join('; '));
  if (ratings.length) lines.push('- Star ratings (from the page code, in page order): ' + ratings.join('; '));
  lines.push(`- Pictures in the main part of the page: ${pics.length}` + (broken.length
    ? `; ${broken.length} did not load (broken): ${broken.map(file).slice(0, 20).join(', ')}` : '; all loaded'));
  if (alts.length) lines.push('- Picture descriptions (alt text): ' + alts.join('; '));
  return lines.join('\n').slice(0, 3500);
}
"""


SNAPSHOT_JS = SNAPSHOT_JS.replace("MAIN_CONTENT()", MAIN_CONTENT_JS.strip() + "()")

# What scroll moves: the scrolling pane under the middle of the main content (a chat's message list, a mail
# list), else the page, else the biggest scrolling pane on screen. It is marked so the next calls find it again.
SCROLL_PICK_JS = r"""
() => {
  const vh = innerHeight, vw = innerWidth;
  document.querySelectorAll('[data-wa-scroll]').forEach(e => e.removeAttribute('data-wa-scroll'));
  const scrolls = el => { const s = getComputedStyle(el);
    return /(auto|scroll|overlay)/.test(s.overflowY) && el.scrollHeight > el.clientHeight + 4; };
  const se = document.scrollingElement || document.documentElement;
  const main = document.querySelector('main,[role=main]');
  const box = main && main.getBoundingClientRect();
  const cx = box && box.width > 50 ? Math.min(vw - 2, Math.max(1, box.left + box.width / 2)) : vw / 2;
  const cy = box && box.height > 50 ? Math.min(vh - 2, Math.max(1, (Math.max(0, box.top) + Math.min(vh, box.bottom)) / 2)) : vh / 2;
  let el = document.elementFromPoint(cx, cy), pick = null;
  while (el && el !== document.body && el !== document.documentElement) {
    if (scrolls(el)) { pick = el; break; }
    el = el.parentElement;
  }
  if (!pick && se.scrollHeight > se.clientHeight + 4) pick = se;
  if (!pick) {
    let best = 0;
    document.querySelectorAll('*').forEach(e => {
      if (!scrolls(e)) return;
      const r = e.getBoundingClientRect();
      const a = Math.max(0, Math.min(vh, r.bottom) - Math.max(0, r.top)) * Math.max(0, Math.min(vw, r.right) - Math.max(0, r.left));
      if (a > best) { best = a; pick = e; }
    });
  }
  if (!pick) return null;
  const doc = pick === se;
  if (!doc) pick.setAttribute('data-wa-scroll', '1');
  const r = doc ? {left: 0, top: 0, width: vw, height: vh} : pick.getBoundingClientRect();
  const lab = doc ? null : (pick.hasAttribute('aria-label') ? pick : pick.closest('[aria-label]'));
  const name = lab ? (lab.getAttribute('aria-label') || '').trim().slice(0, 60) : '';
  return {doc, name, top: Math.round(pick.scrollTop), max: Math.max(0, Math.round(pick.scrollHeight - pick.clientHeight)),
          x: Math.round(Math.min(vw - 2, Math.max(1, r.left + r.width / 2))),
          y: Math.round(Math.min(vh - 2, Math.max(1, r.top + r.height / 2)))};
}
"""
SCROLL_STATE_JS = r"""
() => { const el = document.querySelector('[data-wa-scroll]') || document.scrollingElement || document.documentElement;
  return {top: Math.round(el.scrollTop), max: Math.max(0, Math.round(el.scrollHeight - el.clientHeight))}; }
"""
SCROLL_BY_JS = r"""
(dy) => { const el = document.querySelector('[data-wa-scroll]') || document.scrollingElement || document.documentElement;
  el.scrollBy(0, dy); }
"""

# Is this box / radio button / option ticked now? null when the element has no such state.
STATE_JS = r"""el => {
  if (el.type === 'checkbox' || el.type === 'radio') return !!el.checked;
  const r = el.getAttribute('role') || '';
  if (!/^(checkbox|radio|switch|menuitemcheckbox|menuitemradio|option)$/.test(r)) return null;
  const v = el.hasAttribute('aria-checked') ? el.getAttribute('aria-checked') : el.getAttribute('aria-selected');
  return v === null ? null : v === 'true';
}"""

# The biggest loaded picture in view (at least 120x120 px and 4% of the screen), or null: for picture_shot.
BIGGEST_PICTURE_JS = r"""() => {
  const vw = innerWidth, vh = innerHeight;
  let best = null, bestArea = 0;
  for (const img of document.querySelectorAll('img')) {
    if (!img.complete || !img.naturalWidth) continue;
    const st = getComputedStyle(img);
    if (st.visibility === 'hidden' || st.display === 'none' || Number(st.opacity) === 0) continue;
    const r = img.getBoundingClientRect();
    const w = Math.min(r.right, vw) - Math.max(r.left, 0), h = Math.min(r.bottom, vh) - Math.max(r.top, 0);
    if (w < 120 || h < 120) continue;
    const area = w * h;
    if (area > bestArea) { best = img; bestArea = area; }
  }
  return best && bestArea >= 0.04 * vw * vh ? best : null;
}"""

# The small card around a text link (the nearest parent with a picture in it, under half the screen), or the link.
CARD_JS = r"""el => {
  const screen = innerWidth * innerHeight;
  let n = el;
  for (let k = 0; k < 6 && n.parentElement; k++) {
    n = n.parentElement;
    const r = n.getBoundingClientRect();
    if (r.width * r.height > 0.5 * screen) break;
    if (n.querySelector('img, svg, canvas') && r.height >= 60) return n;
  }
  return el;
}"""

# Where a picture is on the page: [its number, how many] among the content pictures (at least 50x50 px), top first.
PICTURE_INDEX_JS = r"""el => {
  const img = el.matches('img') ? el : el.querySelector('img');
  if (!img) return null;
  const all = [...document.querySelectorAll('img')].filter(i => {   // not the site's logo or menu pictures
    if (i.closest('header, nav, footer, [role=banner], [role=navigation], [role=contentinfo]')) return false;
    const r = i.getBoundingClientRect(); return r.width >= 50 && r.height >= 50; });
  const n = all.indexOf(img);
  return n < 0 ? null : [n + 1, all.length];
}"""
READ_JS =READ_JS.replace("MAIN_CONTENT()", MAIN_CONTENT_JS.strip() + "()")
PAGE_FACTS_JS = PAGE_FACTS_JS.replace("MAIN_CONTENT()", MAIN_CONTENT_JS.strip() + "()")

# Real tables (<table>, role=table/grid) as rows of cells, with a caption or the heading above them.
TABLES_JS = r"""
() => {
  const clean = s => (s || '').replace(/\s+/g, ' ').trim();
  const visible = el => { const r = el.getBoundingClientRect(); return r.width > 1 && r.height > 1; };
  const captionOf = t => {
    const c = t.querySelector('caption'); if (c && clean(c.innerText)) return clean(c.innerText);
    const a = t.getAttribute('aria-label'); if (a) return clean(a);
    let el = t;
    for (let i = 0; i < 6 && el; i++) {
      let prev = el.previousElementSibling;
      while (prev) {
        const h = /^H[1-6]$/.test(prev.tagName) ? prev : prev.querySelector('h1,h2,h3,h4');
        if (h && clean(h.innerText)) return clean(h.innerText);
        prev = prev.previousElementSibling;
      }
      el = el.parentElement;
    }
    return '';
  };
  const out = [];
  const tables = Array.from(document.querySelectorAll('table,[role=table],[role=grid],[role=treegrid]')).filter(visible);
  for (const t of tables) {
    const rows = [];
    if (t.tagName === 'TABLE') {
      for (const tr of Array.from(t.rows)) {
        if (tr.closest('table') !== t) continue;   // rows of a nested table belong to it
        const cells = [];
        for (const c of Array.from(tr.cells)) {
          const txt = clean(c.innerText).slice(0, 200);
          const span = Math.min(parseInt(c.getAttribute('colspan') || '1', 10) || 1, 10);
          for (let k = 0; k < span; k++) cells.push(k === 0 ? txt : '');
        }
        if (cells.some(Boolean)) rows.push(cells);
      }
    } else {
      for (const r of Array.from(t.querySelectorAll('[role=row]'))) {
        const cells = Array.from(r.querySelectorAll('[role=cell],[role=gridcell],[role=columnheader],[role=rowheader]'))
            .map(c => clean(c.innerText).slice(0, 200));
        if (cells.some(Boolean)) rows.push(cells);
      }
    }
    if (rows.length < 2 || Math.max(...rows.map(r => r.length)) < 2) continue;  // layout tables
    out.push({caption: captionOf(t).slice(0, 150), rows: rows.slice(0, 200), total: rows.length});
  }
  return out;
}
"""


def format_table(t: dict, max_chars: int = 6000) -> str:
    lines = [f"Table: {t.get('caption') or '(no title)'}  ({t.get('total', len(t['rows']))} rows)"]
    size = 0
    for row in t["rows"]:
        line = "| " + " | ".join(c.replace("|", "/") for c in row) + " |"
        size += len(line) + 1
        if size > max_chars:
            lines.append("... (more rows: use find_in_page with key words for the rest)")
            break
        lines.append(line)
    return "\n".join(lines)


def find_passages(text: str, query: str, limit: int = 3500) -> str:
    """The paragraphs of `text` that best match the words of `query`, in page order, with one line of context."""
    lines = [ln.strip() for ln in text.split("\n")]
    # The exact text first (also symbols such as ★☆☆☆☆ or "1 of 5 stars"): every line that has it, with a count,
    # so the agent can count things on the page instead of guessing.
    phrase = query.strip().lower()
    exact = [i for i, ln in enumerate(lines) if phrase and phrase in ln.lower()]
    if exact and (len(phrase) >= 3 or not re.search(r"\w", phrase)):
        out = [f"{len(exact)} line(s) contain exactly \"{query.strip()}\":"]
        hits = set(exact)
        for i in exact:
            line = lines[i][:600]
            if len(line) < 80:
                # A short line (a name, a heading) means little alone: add what follows it, such as the message
                # under a sender's name (live run: Google Chat showed "Mahmoud Ayman Sayed" 4 times, never his message).
                more, j = [], i + 1
                while j < len(lines) and len(more) < 3 and j not in hits and sum(map(len, more)) < 300:
                    if lines[j]:
                        more.append(lines[j][:300])
                    j += 1
                if more:
                    line += "  ->  " + " | ".join(more)
            out.append(line)
        if sum(len(x) + 1 for x in out) > limit:
            # Too many: keep the first and the LAST ones (in a chat the last are the newest messages; cutting the
            # end hid exactly the message the person asked about).
            head, tail, size = [], [], 0
            for x in out[1:]:
                if size + len(x) > limit // 3:
                    break
                head.append(x)
                size += len(x) + 1
            for x in reversed(out[1 + len(head):]):
                if size + len(x) > limit:
                    break
                tail.insert(0, x)
                size += len(x) + 1
            skipped = len(out) - 1 - len(head) - len(tail)
            out = [out[0]] + head + ([f"... ({skipped} more in between) ..."] if skipped else []) + tail
        if len(exact) > 1:
            out.append("(In page order: in a chat or a feed the last one is the newest.)")
        return "\n".join(out)
    words = [w for w in re.findall(r"\w+", query.lower()) if len(w) >= 3 or w.isdigit()]
    if not words:
        return ""
    scored = []
    for i, ln in enumerate(lines):
        low = ln.lower()
        hits = sum(1 for w in set(words) if w in low)
        if hits:
            scored.append((hits, i))
    if not scored:
        return ""
    best = max(h for h, _ in scored)
    # Keep the best matches first (all words > most words), then return them in page order.
    keep = sorted(scored, key=lambda x: (-x[0], x[1]))
    chosen: set[int] = set()
    size = 0
    for hits, i in keep:
        if hits < max(1, best - 1):
            break
        block = [j for j in (i - 1, i, i + 1) if 0 <= j < len(lines) and lines[j]]
        add = sum(len(lines[j]) + 1 for j in block if j not in chosen)
        if size + add > limit:
            break
        chosen.update(block)
        size += add
    out, prev = [], None
    for j in sorted(chosen):
        if prev is not None and j > prev + 1:
            out.append("...")
        out.append(lines[j][:1200])
        prev = j
    return "\n".join(out)


def _domain_match(host: str, domain: str) -> bool:
    host, domain = host.lstrip(".").lower(), domain.lstrip(".").lower()
    return bool(host) and (host == domain or host.endswith("." + domain) or domain.endswith("." + host))


def load_sessions(folder: Path | None, only: str | None = None) -> dict | None:
    """Saved logins: data/sessions/<domain>.json (Playwright storage state), each limited to its own website."""
    if not folder or not Path(folder).is_dir():
        return None
    cookies, origins = [], []
    for f in sorted(Path(folder).glob("*.json")):
        domain = f.stem
        if only and not _domain_match(only, domain):
            continue
        try:
            st = json.loads(f.read_text(encoding="utf-8"))
        except (OSError, ValueError):
            continue
        cookies += [c for c in st.get("cookies", []) if _domain_match(c.get("domain", ""), domain)]
        origins += [o for o in st.get("origins", [])
                    if _domain_match(urlparse(o.get("origin", "")).hostname or "", domain)]
    if not cookies and not origins:
        return None
    return {"cookies": cookies, "origins": origins}


GREW_MARK = "More content loaded"
SITE_BLOCKED = "blocked the browser"   # in step results: the agent must not open that site again in the task
# Live 1 Dec: weather.com showed this browser 11 empty "Advertisement" boxes and no weather at all (normal weather
# pages: no such boxes and 450+ words). The agent went back to it 4 times and ran out of steps.
HOLLOW = (f"WARNING: this page shows this browser only empty ad spaces and no real content: the site {SITE_BLOCKED} "
          "(it keeps its data from automated browsers). Do not open this site again in this task: get the same "
          "information from another website.")


def _hollow(text: str) -> bool:
    ads = len(re.findall(r"\badvertisement\b", text or "", re.I))
    words = len(re.findall(r"\w+", re.sub(r"\badvertisement\b", " ", text or "", flags=re.I)))
    return ads >= 5 and words < 200
# What to do at a bot check: never pass it yourself (live 3 Dec: the agent ticked Amazon's "I am human" box).
# Server 3 Dec (a chess task): the agent met CAPTCHAs, hopped to other sites for 37 steps and gave up; the person
# wants to be asked to pass a CAPTCHA themselves (Take over), then the agent carries on.
BOT_CHECK_NEXT = ("If a person can pass this check (a CAPTCHA, 'I am human', 'press and hold', a puzzle, 'verify you "
                  "are human'), call ask_user once for this site: \"The site shows a check that only a person may pass. "
                  "Press 'Take over', pass it yourself, then press 'Done' - or reply 'skip'.\" After 'Done', go on on "
                  "this site. After 'skip', or when it is a hard block nobody can pass ('Access denied', 'Web Page "
                  "Blocked', 'you have been blocked', 'request blocked'), get the same information from another "
                  "website, and say in your answer that this site blocked the browser.")
BLOCK_HINT = ("Do not try to solve or get around it yourself. " + BOT_CHECK_NEXT)
# The server dropped the connection before any page (25 Nov: noon.com, ERR_HTTP2_PROTOCOL_ERROR in Chromium and no
# reply at all to curl): what bot protection does to automated browsers. Not ERR_CONNECTION_REFUSED (a site that is down).
_DROPPED = re.compile(r"ERR_(HTTP2_PROTOCOL_ERROR|CONNECTION_RESET|EMPTY_RESPONSE|CONNECTION_CLOSED|BLOCKED_BY_RESPONSE)")
# Same test as in the snapshot (keep the two the same): a CAPTCHA, a bot check or a block page. Only a CAPTCHA a person
# can see counts: server 6 Dec, aljazeera.com has the hidden reCAPTCHA badge ("protected by reCAPTCHA", visibility:
# hidden) and the agent asked the person to pass a CAPTCHA that was not there.
BOT_CHECK_JS = r"""() => {
  const clean = s => (s || '').replace(/\s+/g, ' ').trim();
  return [...document.querySelectorAll('iframe[src*="recaptcha"],iframe[src*="hcaptcha"],iframe[src*="challenges.cloudflare"],#challenge-form,.g-recaptcha,.h-captcha')].some(e => { const r = e.getBoundingClientRect(), cs = getComputedStyle(e); return r.width >= 30 && r.height >= 30 && r.right > 0 && r.bottom > 0 && cs.visibility !== 'hidden' && cs.display !== 'none' && parseFloat(cs.opacity || '1') > 0.1 && !/[?&]size=invisible/.test(e.src || ''); })
    || /verify (that )?you are (a )?human|are you a robot|not a (ro)?bot|made by a human|unusual traffic|press (and|&) hold|you have been blocked|request (was |has been )?blocked|i am (a )?human|i'?m not a robot|confirm (that )?you are (a )?human|(type|enter) the characters you see|human verification|web page blocked|attack id: ?\d+|the page cannot be displayed\. please contact the administrator/i.test(clean(document.body ? document.body.innerText : '').slice(0, 3000))
    || /^(attention required|just a moment|access denied|pardon our interruption|request blocked|security check|web page blocked)/i.test(clean(document.title))
    || /\/(checkpoint\/|errors\/validatecaptcha)/i.test(location.pathname)
    || !!document.querySelector('a[href*="cs_503_"]');
}"""


# Online code editors (Ace, CodeMirror 5 and 6, Monaco): replace the whole content with the editor's own function and
# give back what it now holds; null when that function cannot be reached (then the text is inserted in one piece).
SET_CODE_JS = r"""(el, text) => {
  const b = el.closest('.ace_editor, .CodeMirror, .cm-editor, .monaco-editor');
  if (!b) return null;
  try {
    if (b.classList.contains('ace_editor') && b.env && b.env.editor) { b.env.editor.setValue(text, 1); return b.env.editor.getValue(); }
    if (b.classList.contains('CodeMirror') && b.CodeMirror) { b.CodeMirror.setValue(text); return b.CodeMirror.getValue(); }
    if (b.classList.contains('cm-editor')) {
      const c = b.querySelector('.cm-content'), v = c && c.cmView && c.cmView.view;
      if (v && v.dispatch) { v.dispatch({changes: {from: 0, to: v.state.doc.length, insert: text}}); return v.state.doc.toString(); }
    }
    if (b.classList.contains('monaco-editor') && window.monaco && monaco.editor && monaco.editor.getEditors) {
      const ed = monaco.editor.getEditors().find(e => b.contains(e.getDomNode()));
      if (ed) { ed.setValue(text); return ed.getValue(); }
    }
  } catch (e) { return null; }
  return null;
}"""
# What a code editor shows now (its own value when reachable, else the visible lines).
READ_CODE_JS = r"""el => {
  const b = el.closest('.ace_editor, .CodeMirror, .cm-editor, .monaco-editor');
  if (!b) return null;
  if (b.env && b.env.editor) return b.env.editor.getValue();
  if (b.CodeMirror) return b.CodeMirror.getValue();
  const c = b.querySelector('.cm-content'), v = c && c.cmView && c.cmView.view;
  if (v) return v.state.doc.toString();
  if (el.tagName === 'TEXTAREA' && el.value) return el.value;
  const lines = b.querySelectorAll('.cm-line, .ace_line, .CodeMirror-line, .view-line');
  return lines.length ? [...lines].map(l => l.textContent.replace(/ /g, ' ')).join('\n') : b.innerText;
}"""


# Google Sheets draws its grid on a canvas, so the page text has none of the cells. Server 6 Dec: "take this sheet
# and do some analysis" read only a notice table, looked at an empty part of the grid after scrolling, and answered
# "the sheet has no data" (it had 30 orders). The sheet's own CSV export of the open tab (File > Download > CSV),
# fetched with this browser's own access (the link sharing or the person's sign-in), gives every cell.
SHEET_URL = re.compile(r"^https://docs\.google\.com/spreadsheets/d/([A-Za-z0-9_-]{20,})")
SHEET_CELLS = "SHEET CELLS ("
SHEET_SUMMARY = "SUMMARY (worked out by code"
NOT_ADDITIVE = re.compile(r"price|rate|average|avg|percent|%|ratio|سعر|معدل|نسبة|متوسط", re.I)


def sheet_export_url(url: str) -> str | None:
    """The CSV export address of the Google Sheets tab open at this address (None for other pages)."""
    m = SHEET_URL.match(url or "")
    if not m:
        return None
    gid = re.search(r"[#?&]gid=(\d+)", url)
    return f"https://docs.google.com/spreadsheets/d/{m.group(1)}/export?format=csv" + (
        f"&gid={gid.group(1)}" if gid else "")


def sheet_page_url(url: str) -> str | None:
    """The sheet's own page for an address that only downloads it (.../export?format=csv), else None."""
    m = SHEET_URL.match(url or "")
    if not m or not re.match(r"/export\b", (url or "")[m.end():]):
        return None
    gid = re.search(r"[#?&]gid=(\d+)", url)
    return f"https://docs.google.com/spreadsheets/d/{m.group(1)}/edit" + (f"#gid={gid.group(1)}" if gid else "")


def _cell_number(value: str) -> float | None:
    s = re.sub(r"[\s$€£,%]|SAR|EGP|AED|USD|JOD", "", value or "", flags=re.I)
    return float(s) if re.fullmatch(r"[-+]?\d+(\.\d+)?", s) else None


def _fmt(v: float) -> str:
    return f"{v:,.0f}" if float(v).is_integer() else f"{v:,.2f}"


ISO_DATE = re.compile(r"(\d{4})[-/](\d{1,2})[-/](\d{1,2})\b")
DIGITS = str.maketrans("٠١٢٣٤٥٦٧٨٩۰۱۲۳۴۵۶۷۸۹", "01234567890123456789")


def date_for_input(text: str) -> str:
    """A date box (<input type=date>) takes only YYYY-MM-DD. Hosted 8 Dec: "2004-2-21" and "21/2/2004" were typed
    as keys into a mm/dd/yyyy box and the field stayed wrong. Day first unless the second number is over 12."""
    t = str(text).translate(DIGITS).strip()
    m = re.fullmatch(r"(\d{4})[-/.](\d{1,2})[-/.](\d{1,2})", t)
    if m:
        y, mo, d = int(m.group(1)), int(m.group(2)), int(m.group(3))
        if mo > 12 >= d:   # hosted 8 Dec: "2004/21/2" (year/day/month) became month 21
            mo, d = d, mo
    else:
        m = re.fullmatch(r"(\d{1,2})[-/.](\d{1,2})[-/.](\d{4})", t)
        if not m:
            return text
        a, b, y = int(m.group(1)), int(m.group(2)), int(m.group(3))
        d, mo = (b, a) if b > 12 else (a, b)
    if not (1 <= mo <= 12 and 1 <= d <= 31):
        return text
    return f"{y:04d}-{mo:02d}-{d:02d}"


def _sheet_columns(head: list[str], body: list[list[str]]) -> tuple[list[str], list[int], list[int], int | None,
                                                                     list[int], int | None]:
    """How a sheet's columns are used: names, number columns, the ones to add up, the main total (the last of
    those: Quantity, then Total Sales), the columns to group by, and a date column."""
    name = [h.strip() or f"column {i + 1}" for i, h in enumerate(head)]
    filled = [i for i in range(len(head)) if any(r[i].strip() for r in body)]
    nums = [i for i in filled if all(_cell_number(r[i]) is not None for r in body if r[i].strip())][:6]
    add = [i for i in nums if not NOT_ADDITIVE.search(name[i])][:3]
    dates = [i for i in filled if i not in nums
             and sum(1 for r in body if ISO_DATE.match(r[i].strip())) >= 0.8 * sum(1 for r in body if r[i].strip())]

    # Group by columns that repeat (Region, Category), not by an ID column where every row differs, nor by dates (a
    # time line, drawn by month or day). Local 6 Dec: Home State (13 values in 30 rows) was left out with a cap of 12,
    # the agent counted it with extract and said NY 5 (the sheet has 4).
    def groups_by(i: int) -> bool:
        n = len({r[i].strip() for r in body})
        return 1 < n < len(body) and n <= min(25, max(3, len(body) * 3 // 4))

    groups = [i for i in filled if i not in nums and i not in dates and groups_by(i)][:6]
    return name, nums, add, (add[-1] if add else None), groups, (dates[0] if dates else None)


def _grouped(body: list[list[str]], c: int, key: int | None) -> list[tuple[str, list[list[str]]]]:
    """The rows by the values of column c, biggest total (or most rows) first."""
    groups: dict[str, list[list[str]]] = {}
    for r in body:
        groups.setdefault(r[c].strip() or "(empty)", []).append(r)
    return sorted(groups.items(), key=lambda kv: (-sum(_cell_number(r[key]) or 0 for r in kv[1]) if key is not None
                                                  else -len(kv[1]), kv[0]))   # a tie in name order: 2., 3., 4.


def _sheet_summary(head: list[str], body: list[list[str]]) -> str:
    """Totals worked out in code, so the answer never depends on the model adding up 30 cells (live 6 Dec: the
    checker itself got a 5-number sum wrong)."""
    if len(body) < 2:
        return ""
    name, nums, add, key, group_cols, _ = _sheet_columns(head, body)
    out = [f"Data rows: {len(body)} (the first row is the header)."]
    for i in nums:
        vals = [_cell_number(r[i]) for r in body if r[i].strip()]
        total = "" if NOT_ADDITIVE.search(name[i]) else f"total {_fmt(sum(vals))}, "
        out.append(f"{name[i]}: {total}average {_fmt(sum(vals) / len(vals))}, lowest {_fmt(min(vals))}, "
                   f"highest {_fmt(max(vals))}")
    for c in group_cols:
        order = _grouped(body, c, key)
        parts = [f"{g}: {len(rs)} rows" + "".join(f", {name[i]} {_fmt(sum(_cell_number(r[i]) or 0 for r in rs))}"
                                                 for i in add) for g, rs in order]
        out.append(f"By {name[c]}: " + "; ".join(parts))
    return (f"{SHEET_SUMMARY} from every row: use these numbers exactly, do not add up cells yourself):\n"
            + "\n".join(out))


COUNT_WORDS = re.compile(r"\b(count\w*|how many|number of|totals?|sum|breakdown|by|per|each|group\w*)\b|عدد|مجموع|حسب|لكل",
                         re.I)


def _sheet_rows(csv_text: str) -> list[list[str]]:
    import csv
    import io

    rows = [r for r in csv.reader(io.StringIO(csv_text or "")) if any(c.strip() for c in r)]
    width = max((max((i + 1 for i, c in enumerate(r) if c.strip()), default=0) for r in rows), default=0)
    return [(r + [""] * width)[:width] for r in rows]


def sheet_counts(csv_text: str, question: str) -> str | None:
    """Counts (and totals) by the sheet columns a question names, worked out in code from every row. Local 6 Dec:
    "count of rows by Major and Class Level" through the model gave 4 wrong cells of 16 (Physics/Freshman 4, not 3)
    and the checker passed them. None when the question names no column to group by, or asks for no count."""
    rows = _sheet_rows(csv_text)
    if len(rows) < 3 or not COUNT_WORDS.search(question or ""):
        return None
    head, body = [h.strip() for h in rows[0]], rows[1:]
    q, named = question, []
    for i in sorted(range(len(head)), key=lambda i: -len(head[i])):      # "Class Level" before "Class"
        for label in dict.fromkeys(x for x in (head[i], re.sub(r"\s*\(.*?\)\s*", " ", head[i]).strip()) if len(x) > 1):
            m = re.search(rf"(?<!\w){re.escape(label)}(?!\w)", q, re.I)
            if m:
                named.append((m.start(), i))
                q = q[:m.start()] + " " * len(m.group()) + q[m.end():]
                break
    named = [i for _, i in sorted(named)]
    nums = [i for i in named if all(_cell_number(r[i]) is not None for r in body if r[i].strip())
            and any(r[i].strip() for r in body)]
    keys = [i for i in named if i not in nums and 1 < len({r[i].strip() for r in body}) < len(body)][:3]
    if not keys:
        return None
    groups: dict[tuple, list[list[str]]] = {}
    for r in body:
        groups.setdefault(tuple(r[k].strip() or "(empty)" for k in keys), []).append(r)
    cols = [head[k] for k in keys] + ["rows"] + [
        f"{head[i]} {'average' if NOT_ADDITIVE.search(head[i]) else 'total'}" for i in nums]
    lines = [" | ".join(cols)]
    for g, rs in sorted(groups.items()):
        vals = []
        for i in nums:
            v = [_cell_number(r[i]) for r in rs if r[i].strip()]
            vals.append(_fmt(sum(v) / len(v) if NOT_ADDITIVE.search(head[i]) else sum(v)) if v else "-")
        lines.append(" | ".join([*g, str(len(rs)), *vals]))
    more = f"\n(... {len(lines) - 151} more groups)" if len(lines) > 151 else ""
    return (f"COUNTED BY CODE from all {len(body)} data rows of the sheet (its CSV export), so use these numbers "
            f"exactly; a combination not listed has 0 rows:\n" + "\n".join(lines[:151]) + more)


def sheet_charts(csv_text: str, limit: int = 5) -> list[dict]:
    """Charts of a sheet tab for a dashboard, from its own numbers: the main total (or the row count) by each column
    that repeats (a pie for 2-3 parts, else bars, biggest first, the rest as "Other" past 12), and over time when a
    column holds dates (by month, or by day within one month)."""
    rows = _sheet_rows(csv_text)
    if len(rows) < 3:
        return []
    head, body = rows[0], rows[1:]
    name, _, _, key, group_cols, date = _sheet_columns(head, body)
    what = name[key] if key is not None else "Rows"

    def value(rs: list[list[str]]) -> float:
        return round(sum(_cell_number(r[key]) or 0 for r in rs), 2) if key is not None else len(rs)

    charts = []
    for c in group_cols:
        order = _grouped(body, c, key)
        labels, values = [g for g, _ in order], [value(rs) for _, rs in order]
        if len(labels) > 12:
            labels, values = labels[:11] + [f"Other ({len(labels) - 11})"], values[:11] + [round(sum(values[11:]), 2)]
        charts.append({"type": "pie" if len(labels) <= 3 else "bar", "title": f"{what} by {name[c]}",
                       "labels": labels, "values": values})
    if date is not None:
        dated = [(m, r) for r in body if (m := ISO_DATE.match(r[date].strip()))]
        months = {f"{m.group(1)}-{int(m.group(2)):02d}" for m, _ in dated}
        by: dict[str, list[list[str]]] = {}
        for m, r in dated:
            day = f"{m.group(1)}-{int(m.group(2)):02d}" + ("" if len(months) > 1 else f"-{int(m.group(3)):02d}")
            by.setdefault(day, []).append(r)
        if len(by) > 1:
            points = sorted(by.items())[-60:]
            charts.append({"type": "line", "title": f"{what} by {'month' if len(months) > 1 else 'day'} "
                                                     f"({name[date]})",
                           "labels": [p for p, _ in points], "values": [value(rs) for _, rs in points]})
    return charts[:limit]


def sheet_block(csv_text: str, gid: str | None = None, max_chars: int = 30000) -> str:
    """The cells of one sheet tab (from its CSV export) and a summary, as text for the reading tools."""
    import csv
    import io

    rows = _sheet_rows(csv_text)
    tab = f"the open tab, gid={gid}" if gid else "the open tab"
    if not rows:
        return (f"{SHEET_CELLS}{tab}): this tab has no values at all (its CSV export is empty). Other tabs may have "
                "data: click a tab name at the bottom to open it.")
    width = len(rows[0])
    buf = io.StringIO()
    csv.writer(buf, lineterminator="\n").writerows(rows)
    cells = buf.getvalue()
    cut = ""
    if len(cells) > max_chars:
        cells = cells[:max_chars].rsplit("\n", 1)[0]
        cut = f"\n(cut here: {cells.count(chr(10)) + 1} of {len(rows)} rows shown; the SUMMARY counts every row)"
    return (f"{SHEET_CELLS}{tab}: {len(rows) - 1} data rows x {width} columns, from Google Sheets' own CSV export; the "
            f"grid on screen is a drawing and shows only part of it):\n{cells}{cut}\n\n"
            + _sheet_summary(rows[0], rows[1:])
            + "\nOther tabs: click a tab name at the bottom to open it; its cells are then read the same way.")


class BrowserError(Exception):
    """A browser action failed. The message is shown to the model so it can try something else."""


@dataclass
class Snapshot:
    url: str
    title: str
    text: str                      # the list the model reads
    refs: dict[str, dict] = field(default_factory=dict)
    captcha: bool = False
    tables: int = 0                # data tables on the page (read_table can read them)

    def element(self, ref: str) -> dict:
        ref = ref.strip().lstrip("[").rstrip("]")
        if ref not in self.refs:
            raise BrowserError(f"There is no element {ref} on the current page. Use a ref from the latest page list.")
        return self.refs[ref]


def _short_href(href: str, page_url: str) -> str:
    if not href or href.startswith("javascript"):
        return ""
    try:
        p, base = urlparse(href), urlparse(page_url)
        if p.netloc and p.netloc != base.netloc:
            return p.netloc + (p.path[:40] if p.path not in ("", "/") else "")
        return (p.path or "/")[:50] + (("?" + p.query[:30]) if p.query else "")
    except ValueError:
        return href[:50]


SHOW_ITEMS = 90    # elements listed for the model; the rest keep their refs and are found with find_in_page


_CUR = r"(sar|usd|aed|egp|jod|kwd|qar|eur|gbp|\$|€|£|ريال|ر\.س|درهم|دينار|جنيه)"
PRICE_NAME = re.compile(rf"^\W*({_CUR}\s*[\d٠-٩]|[\d٠-٩][\d٠-٩.,\s]*\s*{_CUR})", re.I)   # a currency is required


def format_snapshot(raw: dict) -> Snapshot:
    lines = [f"URL: {raw['url']}", f"Title: {raw.get('title') or '(none)'}"]
    sc = raw.get("scroll") or {}
    if sc.get("max"):
        pct = int(100 * sc["y"] / sc["max"]) if sc["max"] else 0
        lines.append(f"Scroll: {pct}% down the page")
    if raw.get("captcha"):
        lines.append("WARNING: this page shows a CAPTCHA / bot check or a block page. Do not click, tick or type in it, "
                     "and do not try to get around it. " + BOT_CHECK_NEXT)
    if raw.get("dialog"):
        lines.append(f"A POP-UP IS OPEN and blocks the page: \"{raw['dialog']}\". Deal with it first: its buttons "
                     "are listed first (or keys {Escape} closes it).")
    if raw.get("heads"):
        lines.append("Headings: " + " | ".join(raw["heads"]))
    refs: dict[str, dict] = {it["ref"]: it for it in raw["items"]}
    main = [it for it in raw["items"] if it.get("frame_title") is None]
    repeats: dict[str, int] = {}
    if len(main) > SHOW_ITEMS:
        # Too many to list (shops with mega menus): keep the ones a task needs most. Page content first (in view,
        # then below, then above; form controls and buttons before links in view), then the site's menu links, then
        # the 3rd and later copies of one label ("Add to cart", "4.4 out of 5 stars"). Eval 24 Nov (amazon.sa): 35
        # of 120 lines were header links and most of the rest unnamed "Add to cart" and rating buttons, while the
        # product links below were not listed at all.
        where = {"view": 0, "below": 1, "above": 2}
        seen: dict[str, int] = {}
        copy: dict[int, int] = {}
        for it in main:
            key = str(it.get("name") or "").strip().lower()
            # Numbers are ignored for buttons ("4.4 out of 5 stars") and price links ("SAR 2,179.00"), never for other
            # links: page numbers "2", "3" and products like "ThinkPad T14" / "T490" must all stay.
            if it.get("role") not in ("link", "clickable") or PRICE_NAME.match(key):
                key = re.sub(r"[\d.,٠-٩]+", "#", key)
            if key:
                seen[key] = seen.get(key, 0) + 1
                copy[id(it)] = seen[key]
        for key, n in seen.items():
            if n > 2:
                repeats[key] = n - 2

        def prio(it):
            link = it.get("role") in ("link", "clickable")
            if copy.get(id(it), 1) > 2:
                return 6, 0
            if it.get("nav") and link:
                return (3 if it.get("where") == "view" else 5), 0
            w = where.get(it.get("where"), 1)
            return w, (1 if link else 0) if w == 0 else 0
        keep = {id(it) for it in sorted(main, key=prio)[:SHOW_ITEMS]}
    else:
        keep = {id(it) for it in main}
    shown = [it for it in raw["items"] if id(it) in keep or it.get("frame_title") is not None]
    total = raw.get("total", len(raw["items"]))
    lines.append(f"Elements ({len(shown)} of {total} shown):")
    last_where = "view"
    last_frame = None
    for it in shown:
        if it.get("frame_title") is not None and it.get("frame_title") != last_frame:
            lines.append(f"-- inside the embedded frame \"{it['frame_title']}\" (use these refs as usual) --")
            last_frame, last_where = it["frame_title"], "view"
        if it["where"] != last_where and it["where"] != "view":
            lines.append(f"-- {it['where']} the visible area (scroll to see) --")
            last_where = it["where"]
        line = f"{it['ref']} [{it['role']}] \"{it['name']}\""
        if it.get("value") and not it["role"].startswith("input:password"):
            line += f" value=\"{it['value']}\""
        if it.get("checked") is not None:
            line += " (checked)" if it["checked"] else " (not checked)"
        if it.get("group") and it["group"].lower() != str(it.get("name") or "").lower():
            line += f" in \"{it['group']}\""
        if it.get("options"):
            line += " options: " + ", ".join(it["options"][:8])
        if it.get("range"):
            line += f" (slider {it['range'][0]}-{it['range'][1]}: use type with a number)"
        if it.get("expanded") is not None:
            line += " (open)" if it["expanded"] else " (closed: click to open)"
        elif it.get("popup"):
            line += " (opens a menu)"
        if it["role"] == "canvas":
            line += " (a drawing: read it with look; use it with click and keys)"
        elif it["role"] == "draggable":
            line += " (drag it onto a drop area)"
        elif it["role"] == "hover area":
            line += " (shows more when the mouse is over it: use hover)"
        if it.get("disabled"):
            line += " (disabled)"
        href = _short_href(it.get("href", ""), raw["url"])
        if len(str(it.get("name") or "")) > 30 and len(href) > 25:
            href = ""   # a long product title says where it goes; its long address only costs tokens
        if href and it["role"] == "link":
            line += f" -> {href}"
        lines.append(line)
    if total > len(shown):
        lines.append(f"-- {total - len(shown)} more elements are not listed: find_in_page with a few words of a "
                     "button or link (e.g. 'Add to Cart') gives their refs --")
        many = sorted(repeats.items(), key=lambda kv: -kv[1])[:4]
        if many:
            lines.append("-- repeated labels listed only twice: " + ", ".join(
                f"\"{k.replace('#', 'N')[:40]}\" x{n + 2}" for k, n in many) + " (one per item: find_in_page with the "
                "item's name gives the one next to it) --")
    if raw.get("text"):
        lines.append("Page text (start): " + raw["text"])
    if raw.get("view"):
        lines.append("Text in view now (what is on screen; in a chat the newest messages are at the bottom): "
                     + raw["view"])
    return Snapshot(url=raw["url"], title=raw.get("title", ""), text="\n".join(lines), refs=refs,
                    captcha=bool(raw.get("captcha")), tables=int(raw.get("tables") or 0))


DEFAULT_VIEWPORT = (1280, 860)
# Display sizes the person can pick for the live browser (the page's size in CSS pixels).
DISPLAY_SIZES = {"720p": (1280, 720), "900p": (1600, 900), "1080p": (1920, 1080), "1440p": (2560, 1440)}


def display_viewport(name: str | None) -> tuple[int, int]:
    """The browser size for a display name ("900p"); the default size for none or an unknown name."""
    return DISPLAY_SIZES.get(name or "", DEFAULT_VIEWPORT)


class BrowserSession:
    def __init__(self, task_id: str = "local", *, headless: bool = True, channel: str | None = None,
                 live_dir: Path | None = None, viewport=DEFAULT_VIEWPORT, downloads_dir: Path | None = None,
                 sessions_dir: Path | None = None, cdp: str | None = None, live_scale: float = 1.0):
        self.task_id = task_id
        # cdp: work in tabs of an Edge window that is already open (the agent's Edge, where the person signed in
        # themselves). Only this session's own tabs are used and closed; the window stays open.
        self.cdp = cdp
        self.downloads_dir = Path(downloads_dir) if downloads_dir else None
        self.sessions_dir = Path(sessions_dir) if sessions_dir else None
        self._pending_downloads: list = []
        self._owns_browser = True
        self.downloaded: list[dict] = []   # {name, path, size, url}
        self.live_source = None            # optional callable -> jpeg bytes (the desktop app while it is used)
        self.headless = headless
        self.channel = channel
        self.live_dir = Path(live_dir) / task_id if live_dir else None
        # The live picture is drawn at this many screen pixels per page pixel (sharper when enlarged). The
        # page itself keeps its size, and the agent's own screenshots stay at 1 (scale="css").
        self.live_scale = min(max(float(live_scale or 1), 1.0), 2.0) if self.live_dir else 1.0
        self._cast = self._cast_page = None   # the frame stream of the live picture (see _follow_live)
        self._cast_at = 0.0
        self._live_size: tuple | None = None
        self.viewport = tuple(viewport)
        self._resized = False   # the person picked another size while it ran: new tabs get it too
        self._pw = self._browser = self._context = None
        self.pages: list = []
        self._frames: list = []   # embedded frames listed in the last page list
        self.active = 0
        self.last: Snapshot | None = None
        self.dialogs: list[str] = []

    # -------------------------------------------------------------- lifecycle
    def start(self) -> "BrowserSession":
        from playwright.sync_api import sync_playwright

        self._pw = sync_playwright().start()
        if self.cdp:
            try:
                self._browser = self._pw.chromium.connect_over_cdp(self.cdp, timeout=15000)
            except Exception as exc:
                self._pw.stop()
                self._pw = None
                raise BrowserError(f"The agent's Edge window is not open ({exc.__class__.__name__}).") from exc
            self._shared_context()
            self._on_page(self._context.new_page())
            return self
        kwargs = {"headless": self.headless}
        if self.channel and self.channel != "chromium":
            kwargs["channel"] = self.channel
        try:
            self._browser = self._pw.chromium.launch(**kwargs)
        except Exception as exc:
            if "channel" in kwargs:  # fall back to Playwright's own Chromium if Edge/Chrome is missing
                log.warning("Browser channel %s failed (%s); trying bundled Chromium", self.channel, exc)
                kwargs.pop("channel")
                self._browser = self._pw.chromium.launch(**kwargs)
            else:
                raise
        self._new_context()
        page = self._context.new_page()
        if not self.pages:
            self._on_page(page)
        return self

    def alive(self) -> bool:
        """The browser is still connected and has a tab open."""
        try:
            if self._browser is None or not self._browser.is_connected():
                return False
            self.pages = [p for p in self.pages if not p.is_closed()]
            self.active = min(self.active, len(self.pages) - 1) if self.pages else 0
            return bool(self.pages)
        except Exception:
            return False

    def adopt(self, task_id: str, *, live_dir: Path | None = None, downloads_dir: Path | None = None) -> None:
        """Hand this open browser (its tabs, its page, the fields already filled in) to the next task of the same
        chat (browser.pool): the live picture and the downloads now belong to that task."""
        self._stop_cast()
        self.task_id = task_id
        self.live_dir = Path(live_dir) / task_id if live_dir else None
        if downloads_dir:
            self.downloads_dir = Path(downloads_dir)
        self.downloaded, self._pending_downloads, self.dialogs = [], [], []
        self.live_source = None
        self.last = None
        self._live_size = None

    def _new_context(self) -> None:
        state = load_sessions(self.sessions_dir) if self.sessions_dir else None
        self._context = self._browser.new_context(
            viewport={"width": self.viewport[0], "height": self.viewport[1]}, locale="en-US",
            device_scale_factor=self.live_scale, accept_downloads=bool(self.downloads_dir), storage_state=state)
        self._context.set_default_timeout(15000)
        self._context.on("page", self._on_page)

    def _shared_context(self) -> None:
        """The agent's Edge: use its profile (the person's sign-ins there). Other tabs in that window are not ours:
        only tabs this session opens, and pop-ups from them, are followed."""
        self._context = self._browser.contexts[0] if self._browser.contexts else self._browser.new_context()
        self._context.set_default_timeout(15000)

    def child(self, task_id: str) -> "BrowserSession":
        """A separate browser context (own tabs and history) in the same browser, for a helper agent.
        In the agent's Edge: own tabs in the same window (same sign-ins)."""
        c = BrowserSession(task_id, headless=self.headless, channel=self.channel, viewport=self.viewport,
                           downloads_dir=self.downloads_dir, sessions_dir=self.sessions_dir, cdp=self.cdp)
        c._pw, c._browser, c._owns_browser = self._pw, self._browser, False
        if self.cdp:
            c._context = self._context
        else:
            c._new_context()
        c._on_page(c._context.new_page())
        return c

    def _on_page(self, page) -> None:
        if page in self.pages:
            return
        page.on("dialog", self._on_dialog)
        page.on("download", self._on_download)
        if self.cdp:  # shared window: follow only pop-ups of our own tabs
            page.on("popup", self._on_page)
        if self._resized:
            try:
                page.set_viewport_size({"width": self.viewport[0], "height": self.viewport[1]})
            except Exception as exc:
                log.debug("new tab not resized: %s", type(exc).__name__)
        self.pages.append(page)
        self.active = len(self.pages) - 1

    def set_viewport(self, size: tuple[int, int]) -> bool:
        """The person picked another display size: every open tab gets it (and tabs opened later).
        True when the size changed."""
        size = (int(size[0]), int(size[1]))
        if size == tuple(self.viewport):
            return False
        self.viewport, self._resized = size, True
        for p in self.pages:
            try:
                if not p.is_closed():
                    p.set_viewport_size({"width": size[0], "height": size[1]})
            except Exception as exc:  # a closing tab: the others still change
                log.debug("tab not resized: %s", type(exc).__name__)
        return True

    def _on_download(self, download) -> None:
        self._pending_downloads.append(download)  # saved (or blocked) after the action, in _save_downloads

    def _on_dialog(self, dialog) -> None:
        # alert/confirm/prompt: never accept automatically (a confirm can be "Delete?").
        self.dialogs.append(f"{dialog.type}: {dialog.message[:200]}")
        try:
            dialog.dismiss()
        except Exception:
            pass

    def close(self) -> None:
        self._stop_cast()
        if self.cdp:  # the agent's Edge: close only our tabs, leave the window (and its sign-ins) open
            for p in self.pages:
                try:
                    if not p.is_closed():
                        p.close()
                except Exception:
                    pass
            self.pages = []
            if self._owns_browser:
                try:
                    if self._pw:
                        self._pw.stop()  # disconnects; the Edge window keeps running
                except Exception:
                    pass
                self._pw = self._browser = None
            self._context = None
            return
        if not self._owns_browser:  # a helper's context: the browser belongs to the parent
            try:
                if self._context:
                    self._context.close()
            except Exception:
                pass
            self._context = None
            return
        for obj in (self._context, self._browser):
            try:
                if obj:
                    obj.close()
            except Exception:
                pass
        try:
            if self._pw:
                self._pw.stop()
        except Exception:
            pass
        self._pw = self._browser = self._context = None

    def __enter__(self):
        return self.start()

    def __exit__(self, *exc):
        self.close()

    # -------------------------------------------------------------- helpers
    @property
    def page(self):
        self.pages = [p for p in self.pages if not p.is_closed()]
        if not self.pages:
            self._on_page(self._context.new_page())
        self.active = min(self.active, len(self.pages) - 1)
        return self.pages[self.active]

    @property
    def url(self) -> str:
        try:
            return self.page.url
        except Exception:
            return ""

    def _bot_check(self) -> bool:
        """The page is a bot check or a block page. A first "yes" is looked at again after a moment: user 7 Dec
        (local), amazon.eg's search passed through a short in-between page and was called blocked, though a second
        later it showed the results (the agent read a mirror at EGP 799), so the agent then refused amazon.eg."""
        for wait in (0, 1.5):
            if wait:
                time.sleep(wait)
                self.settle(quick=True)
            try:
                if not self.page.evaluate(BOT_CHECK_JS):
                    return False
            except Exception:
                return False
        return True

    def settle(self, quick: bool = False) -> None:
        p = self.page
        try:
            p.wait_for_load_state("domcontentloaded", timeout=8000)
        except Exception:
            pass
        try:
            p.wait_for_load_state("networkidle", timeout=1200 if quick else 3000)
        except Exception:
            pass

    def _locator(self, ref: str):
        if self.last is None:
            raise BrowserError("Read the page first.")
        el = self.last.element(ref)
        root = self.page
        if el.get("frame") is not None:  # an element inside an embedded frame
            frames = getattr(self, "_frames", [])
            if el["frame"] >= len(frames) or frames[el["frame"]].is_detached():
                raise BrowserError(f"Element {ref} was in a frame that is gone. Look at the new page list.")
            root = frames[el["frame"]]
        loc = root.locator(f'[data-wa-ref="{ref}"]')
        if loc.count() == 0:
            raise BrowserError(f"Element {ref} is no longer on the page (the page changed). Look at the new page list.")
        self._show(loc.first)
        return loc.first

    @staticmethod
    def _show(loc) -> None:
        """User 9 Dec (hosted): the live picture did not show what the agent did; it ticked boxes at the very edge of
        the screen or below it. An element the agent acts on that is near an edge or out of sight is brought to the
        middle first, so the person watching sees each tick and typed answer. One already in the middle area does not
        move (an open menu is not scrolled away)."""
        try:
            loc.evaluate("""e => {
              if (e.closest('[role=menu],[role=listbox],[role=dialog],dialog')) return;
              const r = e.getBoundingClientRect(), h = window.innerHeight || 800;
              if (r.height && (r.top < h * 0.15 || r.bottom > h * 0.85))
                e.scrollIntoView({block: 'center', inline: 'nearest'});
            }""", timeout=1500)
        except Exception:
            pass

    def _body_lines(self) -> list[str]:
        try:
            text = self.page.evaluate("() => (document.body ? document.body.innerText : '').slice(0, 30000)") or ""
        except Exception:
            return []
        return [l.strip() for l in text.splitlines() if l.strip()]

    def _after_action(self, before_url: str, before_pages: int, before_lines: list[str] | None = None) -> str:
        self.settle(quick=True)
        for _ in range(4):  # let Playwright deliver a "new tab" event (it only arrives while we call into it)
            if len(self.pages) > before_pages or self._pending_downloads:
                break
            try:
                self.pages[self.active].wait_for_timeout(150)
            except Exception:
                break
        notes = []
        self._drop_browser_pages()
        saved = self._save_downloads()
        if saved:
            notes.append(saved)
        if len(self.pages) > before_pages:
            self.active = len(self.pages) - 1
            notes.append(f"A new tab opened and is now active ({len(self.pages)} tabs).")
            self.settle()
        if self.url != before_url:
            # local 6 Dec: a search on amazon.eg landed on its 503 block page and the agent did not see it
            blocked = self._bot_check()
            if blocked:
                notes.append(f"Now at {self.url} WARNING: this page is a bot check or a block page: the site "
                             f"{SITE_BLOCKED}. {BLOCK_HINT}")
            else:
                notes.append(f"Now at {self.url}" + (f" {HOLLOW}" if self._is_hollow() else ""))
        elif before_lines is not None:
            # Same page: show the text that appeared (confirmations, errors, opened menus).
            old = set(before_lines)
            after = self._body_lines()
            new = [l for l in after if l not in old]
            if new:
                notes.append("New text on the page: " + " | ".join(new)[:400])
            elif after != before_lines:
                # same text in a new order: a card moved to another column, a list was sorted (eval: a successful
                # drag reported as "nothing changed" made the agent drag the card on, into the wrong column)
                notes.append("The page changed: the same text is now in a different order.")
            else:
                notes.append("No visible text changed on the page.")
        empty = self._no_results_line()
        if empty:
            # Live run (Gmail): "No messages matched your search" was not seen as an answer, and the agent retyped
            # the same search four times until the time ran out.
            notes.append(f'The page says: "{empty}". If your search words were right, that is the answer: none. '
                         "Do not retype the same search in other forms.")
        if self.dialogs:
            notes.append("A browser dialog was dismissed: " + self.dialogs.pop())
        return " ".join(notes) or "Done."

    NO_RESULTS = re.compile(r"\b(no (messages|results|items|products|matches|emails|records|conversations) "
                            r"(matched|found|match)|did not match any|no results (for|found)|"
                            r"(found|showing|there are) 0 (results|items|matches)|0 results (for|found)|"
                            r"لا توجد نتائج|لم يتم العثور على|لم نعثر على|لا نتائج|لا توجد (رسائل|منتجات|عناصر)|"
                            r"0 نتيجة|٠ نتيجة)\b", re.I)

    def _no_results_line(self) -> str:
        try:
            lines = self._body_lines()
        except Exception:
            return ""
        for line in lines:
            if len(line) < 220 and self.NO_RESULTS.search(line):
                return line.strip()[:200]
        return ""

    def _drop_browser_pages(self) -> None:
        """Edge opens its own "Downloads" tab (edge://downloads-hub) after a download: ignore it and stay on the
        page (closing that internal tab hangs Playwright)."""
        def keep(p) -> bool:
            try:
                return not p.is_closed() and not p.url.startswith(("edge://", "chrome://"))
            except Exception:
                return False
        alive = [p for p in self.pages if keep(p)]
        if len(alive) != len(self.pages):
            current = self.pages[self.active] if self.active < len(self.pages) else None
            self.pages = alive
            self.active = alive.index(current) if current in alive else max(0, len(alive) - 1)

    def _save_downloads(self) -> str:
        from webagent import files

        out = []
        while self._pending_downloads:
            d = self._pending_downloads.pop(0)
            name = files.safe_name(d.suggested_filename or "download")
            if not self.downloads_dir or files.blocked(name):
                try:
                    d.cancel()
                except Exception:
                    pass
                out.append(f"The download of {name} was blocked (program files are never downloaded).")
                continue
            try:
                path = files.unique_path(self.downloads_dir, name)
                d.save_as(str(path))
                size = path.stat().st_size
                self.downloaded.append({"name": path.name, "path": str(path), "size": size, "url": d.url})
                out.append(f"Downloaded the file {path.name} ({files.human_size(size)}). Read it with read_file.")
            except Exception as exc:
                out.append(f"The download of {name} failed: {str(exc).splitlines()[0][:150]}")
        return " ".join(out)

    # -------------------------------------------------------------- observe
    def snapshot(self, max_items: int = 400) -> Snapshot:
        self._drop_browser_pages()
        p = self.page
        try:
            raw = p.evaluate(SNAPSHOT_JS, {"max": max_items, "textChars": 1500})
        except Exception as exc:
            # Navigation in progress: wait and try once more.
            self.settle()
            try:
                raw = p.evaluate(SNAPSHOT_JS, {"max": max_items, "textChars": 1500})
            except Exception:
                raise BrowserError(f"Could not read the page: {str(exc)[:200]}") from exc
        self._frames = []
        self._add_frames(p, raw)
        if len(self.pages) > 1:
            raw["title"] = f"{raw.get('title', '')}  [tab {self.active + 1} of {len(self.pages)}]"
        self.last = format_snapshot(raw)
        return self.last

    def _add_frames(self, p, raw: dict, max_frames: int = 4) -> None:
        """Embedded frames (sign-up widgets, payment and booking forms, maps...): list their elements too, with
        refs that go on from the page's. Tiny or hidden frames (trackers, ads) are skipped."""
        start = len(raw["items"]) and max(int(it["ref"][1:]) for it in raw["items"])
        for fr in p.frames[1:]:
            if len(self._frames) >= max_frames:
                break
            try:
                if fr.is_detached() or fr.url.startswith(("about:", "javascript:")) and not fr.child_frames:
                    continue
                el = fr.frame_element()
                box = el.bounding_box()
                if not box or box["width"] < 80 or box["height"] < 40:
                    continue
                title = el.get_attribute("title") or el.get_attribute("name") or (urlparse(fr.url).hostname or "frame")
                sub = fr.evaluate(SNAPSHOT_JS, {"max": 40, "textChars": 300, "start": start})
            except Exception:
                continue
            if not sub.get("items"):
                continue
            idx = len(self._frames)
            self._frames.append(fr)
            for it in sub["items"]:
                it["frame"], it["frame_title"] = idx, title
                raw["items"].append(it)
            start = max(int(it["ref"][1:]) for it in sub["items"])
            raw["total"] = raw.get("total", 0) + sub.get("total", 0)
            if sub.get("text"):
                raw["text"] = (raw.get("text") or "") + f" [frame \"{title}\": {sub['text'][:300]}]"

    def _is_hollow(self) -> bool:
        try:
            return _hollow(self.page.evaluate(READ_JS) or "")
        except Exception:
            return False

    def sheet_cells(self, address: str | None = None) -> str | None:
        """The cells of the Google Sheets tab open now (or at `address`, any address of a sheet, its export address
        too), or None: not a sheet, or this browser may not read it (a private sheet without the person's sign-in
        gives a sign-in page, not CSV)."""
        url = sheet_export_url(address or self.url)
        if not url or self._context is None:
            return None
        csv_text = self._get_csv(url)
        if csv_text is None:
            return None
        gid = re.search(r"gid=(\d+)", url)
        return sheet_block(csv_text, gid.group(1) if gid else None)

    def sheet_count(self, question: str) -> str | None:
        """Counts by the columns a question names, worked out in code, for the Google Sheets tab open now."""
        url = sheet_export_url(self.url)
        csv_text = self._get_csv(url) if url and self._context is not None else None
        return sheet_counts(csv_text, question) if csv_text else None

    def sheet_charts(self, address: str) -> list[dict]:
        """Dashboard charts of the Google Sheets tab at this address, from its own numbers ([] if it cannot be read)."""
        url = sheet_export_url(address)
        csv_text = self._get_csv(url) if url and self._context is not None else None
        return sheet_charts(csv_text) if csv_text else []

    def _get_csv(self, url: str) -> str | None:
        """GET a CSV with the browser's own cookies (so a sheet the person can open in this browser can be read)."""
        try:
            resp = self._context.request.get(url, timeout=20000)
            if not resp.ok or "text/csv" not in (resp.headers.get("content-type") or ""):
                return None
            return resp.text()
        except Exception as exc:
            log.info("Sheet export failed for %s: %s", url, exc)
            return None

    def _text_with_cells(self) -> str:
        """The page text, with a Google Sheet's cells first (the grid itself is a drawing)."""
        text = self.page.evaluate(READ_JS) or ""
        cells = self.sheet_cells()
        if cells:
            return f"{cells}\n\nPage text around the grid:\n{text}"
        try:
            facts = self.page.evaluate(PAGE_FACTS_JS) or ""
        except Exception:  # a page that changes while it is read: the text alone is still right
            facts = ""
        return f"{facts}\n\nPage text:\n{text}" if facts and text.strip() else (text or facts)

    def read_text(self, part: int = 1, size: int = 6000) -> str:
        text = self._text_with_cells()
        if _hollow(text):
            return f"Page text ({self.url}): {HOLLOW}"
        parts = max(1, (len(text) + size - 1) // size)
        part = max(1, min(part, parts))
        chunk = text[(part - 1) * size: part * size]
        out = f"Page text, part {part} of {parts} ({self.url}):\n{chunk}"
        if part < parts:  # models tend to scroll here, which does not change this text
            out += (f"\n[End of part {part} of {parts}. Scrolling does not change this text: call read_page with "
                    f"part={part + 1} for more, or find_in_page with key words.]")
        return out

    def full_text(self, max_chars: int = 40000) -> str:
        return self._text_with_cells()[:max_chars]

    def find_elements(self, query: str, limit: int = 12) -> list[str]:
        """Elements of the latest page list whose name has the words (also the ones not listed to the model)."""
        if not self.last or self.last.url != self.url:
            try:
                self.snapshot()
            except BrowserError:
                return []
        q = query.lower().strip()
        words = [w for w in re.findall(r"\w+", q) if len(w) > 1 or w.isdigit()]
        hits = []
        for it in self.last.refs.values():
            name = str(it.get("name") or "").lower()
            if not name:
                continue
            exact = q in name
            if exact or (words and all(w in name for w in words)):
                hits.append((0 if exact else 1, len(name), it))
        hits.sort(key=lambda h: (h[0], h[1]))
        hits = hits[:limit]
        cards = self._card_buttons([it["ref"] for _, _, it in hits[:4] if it.get("role") == "link"
                                    and len(str(it.get("name") or "")) >= 20 and it.get("frame") is None])
        out = []
        for _, _, it in hits:
            out.append(f'{it["ref"]} [{it["role"]}] "{it["name"]}"' + (" (disabled)" if it.get("disabled") else ""))
            near = [self.last.refs.get(r) or {} for r in cards.get(it["ref"], [])]
            near = [f'{b["ref"]} [{b.get("role")}] "{str(b.get("name") or "")[:40]}"' for b in near if b.get("ref")]
            if near:
                out.append("   in the same card: " + ", ".join(near))
        return out

    def _card_buttons(self, refs: list[str]) -> dict[str, list[str]]:
        """The buttons in each product card (around a product link). Live amazon.eg, 25 Nov: "Add to cart" shows
        23 times on a results page, so only 2 are listed, and the agent spent 18 find_in_page calls looking for the
        one of its product."""
        if not refs:
            return {}
        try:
            return self.page.evaluate(r"""refs => {
              const out = {};
              const isBtn = e => e.tagName === 'BUTTON' || e.getAttribute('role') === 'button'
                || (e.tagName === 'INPUT' && /^(submit|button)$/i.test(e.type));
              for (const ref of refs) {
                const el = document.querySelector('[data-wa-ref="' + ref + '"]');
                let p = el && el.parentElement;
                for (let i = 0; p && p !== document.body && i < 10; i++, p = p.parentElement) {
                  if ((p.innerText || '').length > 2000) break;
                  const btns = [...p.querySelectorAll('[data-wa-ref]')].filter(b => b !== el && isBtn(b));
                  if (btns.length) { out[ref] = btns.slice(0, 3).map(b => b.getAttribute('data-wa-ref')); break; }
                }
              }
              return out;
            }""", refs) or {}
        except Exception:
            return {}

    def find_text(self, query: str, limit: int = 3500) -> str:
        text = self._text_with_cells()
        found = find_passages(text, query, limit)
        els = self.find_elements(query)
        head = (f"Elements that match \"{query}\" (use these refs):\n" + "\n".join(els) + "\n") if els else ""
        if not found:
            return head + f"No paragraph on this page ({self.url}) contains: {query}." + (
                "" if els else " Try other words or read_page.")
        return head + f"Paragraphs that match \"{query}\" ({self.url}):\n{found}"

    def tables(self, words: str = "", index: int = 0) -> str:
        cells = self.sheet_cells()
        if cells:   # server 6 Dec: read_table on a sheet found only Google's notice table, never the cells
            return cells
        found = self.page.evaluate(TABLES_JS) or []
        if not found:
            return (f"There is no data table on this page ({self.url}). Use read_page or find_in_page (comparison "
                    "pages are often built from columns, not tables), or look.")
        if index:
            if not 1 <= index <= len(found):
                return f"There are {len(found)} tables; use index 1 to {len(found)}."
            pick = [found[index - 1]]
        elif words:
            ws = [w for w in re.findall(r"\w+", words.lower()) if len(w) > 2 or w.isdigit()]

            def score(t):
                hay = (t["caption"] + " " + " ".join(" ".join(r) for r in t["rows"][:40])).lower()
                return sum(w in hay for w in ws)
            pick = sorted(found, key=score, reverse=True)[:1]
        else:
            pick = found[:2]
        head = f"{len(found)} table(s) on {self.url}."
        others = [f"{i + 1}. {t['caption'] or '(no title)'}" for i, t in enumerate(found[:12]) if t not in pick]
        if others:
            head += " Other tables (use index): " + "; ".join(others)
        return head + "\n" + "\n\n".join(format_table(t, 6000 // len(pick)) for t in pick)

    def fill_form(self, fields: list[dict]) -> str:
        """Fill several fields at once: text fields, dropdowns (option text), checkboxes and radios (true/false)."""
        done, problems = [], []
        for f in fields:
            ref, value = str(f.get("ref", "")), str(f.get("value", ""))
            try:
                el = self.last.element(ref) if self.last else {}
                loc = self._locator(ref)
                role = el.get("role", "")
                if role == "select" or el.get("options"):
                    try:
                        loc.select_option(label=value, timeout=5000)
                    except Exception:
                        loc.select_option(value=value, timeout=5000)
                elif role in ("input:checkbox", "input:radio", "checkbox", "radio", "switch"):
                    on = value.strip().lower() not in ("false", "no", "0", "off", "uncheck", "")
                    loc.set_checked(on, timeout=5000, force=True)
                    value = "checked" if on else "not checked"
                elif role == "input:file":
                    raise BrowserError("this is a file field: use upload_file")
                else:
                    if role == "input:date":
                        value = date_for_input(value)
                    loc.scroll_into_view_if_needed(timeout=5000)
                    loc.fill(value, timeout=8000)
                done.append(f"{ref} ({el.get('name') or role}) = {value}")
            except BrowserError as exc:
                problems.append(f"{ref}: {exc}")
            except Exception as exc:
                problems.append(f"{ref}: {str(exc).splitlines()[0][:150]}")
        self.settle(quick=True)
        out = (f"Filled {len(done)} field(s): " + "; ".join(done)) if done else "No field was filled."
        if problems:
            out += " | Problems: " + "; ".join(problems)
        return out + " (Nothing was sent yet: click the form's button to send it.)"

    def upload(self, ref: str, path: Path) -> str:
        loc = self._locator(ref)
        el = self.last.element(ref)
        try:
            if el.get("role") == "input:file":
                loc.set_input_files(str(path), timeout=8000)
            else:  # a styled button that opens the file chooser
                with self.page.expect_file_chooser(timeout=8000) as fc:
                    loc.click(timeout=8000)
                fc.value.set_files(str(path))
        except Exception as exc:
            raise BrowserError(f"Could not upload into {ref}: {str(exc).splitlines()[0][:200]}") from exc
        self.settle(quick=True)
        return f"Attached {path.name} to {ref}. (Not sent yet: click the form's button to send it.)"

    def fetch_file(self, url: str) -> Path:
        """Download a file by its address with the browser's cookies (a PDF link, a CSV export...)."""
        from webagent import files

        if not self.downloads_dir:
            raise BrowserError("Downloads are switched off.")
        for d in reversed(self.downloaded):   # the same address again (part 2, then look): use the copy we have
            if d.get("url") == url and Path(d["path"]).is_file():
                return Path(d["path"])
        try:
            resp = self._context.request.get(url, timeout=30000)
        except Exception as exc:
            raise BrowserError(f"Could not download {url}: {str(exc).splitlines()[0][:200]}") from exc
        if not resp.ok:
            raise BrowserError(f"Could not download {url}: HTTP {resp.status}")
        name = files.safe_name(urlparse(url).path.rsplit("/", 1)[-1] or "download")
        ctype = (resp.headers.get("content-type") or "").lower()
        # arXiv's "/pdf/2607.17331" has a dot but no file type: name it by what the server says it is.
        kind = ".pdf" if "pdf" in ctype else ".html" if "html" in ctype else ".csv" if "csv" in ctype else ""
        if kind and not name.lower().endswith(kind):
            name += kind
        elif "." not in name:
            name += ".txt"
        if files.blocked(name):
            raise BrowserError(f"{name} is a program file: it is never downloaded.")
        path = files.unique_path(self.downloads_dir, name)
        path.write_bytes(resp.body())
        self.downloaded.append({"name": path.name, "path": str(path), "size": path.stat().st_size, "url": url})
        return path

    def load_login(self, domain: str) -> bool:
        """Add a saved login (made by the person in a login window) to this browser, without restarting it."""
        if self.cdp:  # the agent's Edge: the person signed in right in this window; the profile keeps it
            try:
                return any(_domain_match(c.get("domain", ""), domain) for c in self._context.cookies())
            except Exception:
                return False
        state =load_sessions(self.sessions_dir, only=domain) if self.sessions_dir else None
        if not state:
            return False
        if state["cookies"]:
            self._context.add_cookies(state["cookies"])
        for origin in state["origins"]:
            items = {i["name"]: i["value"] for i in origin.get("localStorage", [])}
            self._context.add_init_script(
                "(() => { const o = %s; if (location.origin === o.origin) for (const [k, v] of Object.entries(o.items))"
                " { try { localStorage.setItem(k, v); } catch (e) {} } })()" % json.dumps(
                    {"origin": origin["origin"], "items": items}))
        return True

    # -------------------------------------------------------------- take over (the person drives)
    def play(self, events: list[dict]) -> int:
        """The person's own clicks, scrolls and keys from the live view (see webagent/control.py), in this page.
        Coordinates are in screenshot pixels, which are the page's CSS pixels. Returns how many were played."""
        p = self.page
        w, h = self.viewport
        done = 0
        for e in events:
            try:
                kind = e.get("type")
                if kind in ("click", "dblclick", "move", "scroll"):
                    x = max(0.0, min(float(e.get("x", 0)), w - 1))
                    y = max(0.0, min(float(e.get("y", 0)), h - 1))
                    if kind == "click":
                        p.mouse.click(x, y)
                    elif kind == "dblclick":
                        p.mouse.dblclick(x, y)
                    elif kind == "move":
                        p.mouse.move(x, y)
                    else:
                        p.mouse.move(x, y)
                        p.mouse.wheel(0, float(e.get("dy", 0)))
                elif kind == "key":
                    p.keyboard.press(e["key"])
                elif kind == "text":
                    p.keyboard.type(e["text"])
                else:
                    continue
                done += 1
            except Exception as exc:  # a page that navigates away mid-click: carry on with the next event
                log.debug("take-over event skipped: %s", type(exc).__name__)
            p = self.page   # a click may open a new tab (a sign-in pop-up): follow it
        return done

    def save_login(self, sites: list[str]) -> list[str]:
        """After the person signed in themselves: keep this browser's cookies for these sites in the sessions
        folder (one file per site, only that site's cookies), so later tasks are signed in too."""
        from webagent import files

        if self.cdp or not self.sessions_dir or not self._context:
            return []
        try:
            state = self._context.storage_state()
        except Exception:
            return []
        saved = []
        for site in dict.fromkeys(s for s in sites if s):
            cookies = [c for c in state.get("cookies", []) if _domain_match(c.get("domain", ""), site)]
            origins = [o for o in state.get("origins", [])
                       if _domain_match(urlparse(o.get("origin", "")).hostname or "", site)]
            if not cookies:
                continue
            self.sessions_dir.mkdir(parents=True, exist_ok=True)
            target = self.sessions_dir / (files.safe_name(site) + ".json")
            tmp = target.with_suffix(".tmp")
            tmp.write_text(json.dumps({"cookies": cookies, "origins": origins}), encoding="utf-8")
            tmp.replace(target)
            saved.append(site)
        return saved

    def screenshot(self, full_page: bool = False, quality: int = 60) -> bytes:
        if self.live_source is not None:  # the desktop app the agent is using
            try:
                data = self.live_source()
                if data:
                    return data
            except Exception:
                pass
        return self.page.screenshot(type="jpeg", quality=quality, full_page=full_page, scale="css", timeout=15000)

    def picture_shot(self, ref: str = "", wait_ms: int = 3000) -> bytes | None:
        """A screenshot of ONE picture, cut out of the page: the element `ref` (or the picture inside it, for a link
        around a photo), or else the biggest loaded picture in view (an image viewer shows the opened picture
        biggest). None when there is no such picture: then look uses the whole screen.
        Host eval 3 Dec (WAQ-98): a screenshot of the whole Petra article sent the link text "Al-Khazneh
        (Treasury)" back as what the main photo shows; the photo is the Monastery."""
        if self.live_source is not None:   # a desktop app on screen, not a web page
            return None
        try:
            if ref:
                loc = self._locator(ref)
                tag = str(loc.evaluate("el => el.tagName", timeout=3000) or "").upper()
                inner = loc.locator("img, svg, canvas")
                if tag in ("IMG", "SVG", "CANVAS") or inner.count():
                    target = loc if tag in ("IMG", "SVG", "CANVAS") else inner.first
                    target.scroll_into_view_if_needed(timeout=5000)
                    return target.screenshot(type="jpeg", quality=85, scale="css", timeout=10000)
                # a text link (a product title): cut out its small card, so small pictures in it (star ratings,
                # badges) are seen big. Server eval 3 Dec: a look at the whole books page counted 5 stars, not 3.
                loc.scroll_into_view_if_needed(timeout=5000)
                card = loc.evaluate_handle(CARD_JS, timeout=3000).as_element()
                return (card or loc.element_handle(timeout=3000)).screenshot(type="jpeg", quality=85, scale="css", timeout=10000)
            deadline = time.time() + wait_ms / 1000
            while True:   # an image viewer loads the full picture a moment after the click
                el = self.page.evaluate_handle(BIGGEST_PICTURE_JS).as_element()
                if el is not None:
                    return el.screenshot(type="jpeg", quality=85, scale="css", timeout=10000)
                if time.time() >= deadline:
                    return None
                self.page.wait_for_timeout(300)
        except Exception as exc:   # a picture shot is a better view, never a reason to fail the look
            log.info("picture shot failed (%s): %s", ref or "biggest", str(exc).splitlines()[0][:200])
            return None

    def picture_index(self, ref: str) -> tuple[int, int] | None:
        """(number, how many) of the picture in element `ref` among the page's pictures, top first; None if none.
        Server eval 3 Dec (WAQ-98): "the main photo" is picture 1, but the agent answered from a lower one."""
        if self.live_source is not None or not ref:
            return None
        try:
            got = self._locator(ref).evaluate(PICTURE_INDEX_JS, timeout=3000)
            return (int(got[0]), int(got[1])) if got else None
        except Exception:
            return None

    LIVE_QUALITY = 82   # the live picture's JPEG quality (the agent's own screenshots keep theirs)

    def save_live(self) -> Path | None:
        """The live picture (`latest.jpg`, with the page's size in `latest.size`), sharp, and its frame stream
        moved to the tab in use."""
        if not self.live_dir:
            return None
        try:
            data = None
            if self.live_source is not None:  # the desktop app the agent is using
                try:
                    data = self.live_source()
                except Exception:
                    data = None
            if not data:
                data = self.page.screenshot(type="jpeg", quality=self.LIVE_QUALITY, scale="device", timeout=15000)
            target = self._write_live(data)
        except Exception as exc:  # live view must never stop a task
            log.debug("live screenshot failed: %s", exc)
            return None
        self._follow_live()
        return target

    def _write_live(self, data: bytes) -> Path:
        self.live_dir.mkdir(parents=True, exist_ok=True)
        if self._live_size != self.viewport:   # for clicks on the picture when it is drawn sharper than the page
            (self.live_dir / "latest.size").write_text(f"{self.viewport[0]}x{self.viewport[1]}", encoding="utf-8")
            self._live_size = self.viewport
        tmp = self.live_dir / "latest.tmp"
        tmp.write_bytes(data)
        target = self.live_dir / "latest.jpg"
        tmp.replace(target)
        return target

    def _follow_live(self) -> None:
        """Stream the tab in use into the live picture (Chromium's screencast), so the page shows it loading,
        scrolling and being typed into, not one picture per step. Frames come while the browser works for the
        agent; while the agent thinks, the last one stays. A frame stream that fails only loses those frames."""
        if not self.live_dir or self.live_source is not None or self._context is None:
            return
        try:
            page = self.page
            if self._cast is not None and self._cast_page is page and not page.is_closed():
                return
            self._stop_cast()
            cast = self._context.new_cdp_session(page)
            cast.on("Page.screencastFrame", lambda event, c=cast: self._on_frame(c, event))
            cast.send("Page.startScreencast", {"format": "jpeg", "quality": self.LIVE_QUALITY, "everyNthFrame": 3})
            self._cast, self._cast_page = cast, page
        except Exception as exc:
            log.debug("live frame stream not started: %s", exc)
            self._cast = self._cast_page = None

    def _on_frame(self, cast, event: dict) -> None:
        try:   # Chromium sends the next frame only after this one is acknowledged
            cast.send("Page.screencastFrameAck", {"sessionId": event.get("sessionId")})
        except Exception:
            return
        now = time.time()
        if cast is not self._cast or self.live_source is not None or now - self._cast_at < 0.12:
            return
        self._cast_at = now
        try:
            self._write_live(base64.b64decode(event.get("data") or ""))
        except Exception:   # the page is reading the last picture right now (Windows): the next frame comes soon
            pass

    def _stop_cast(self) -> None:
        cast, self._cast, self._cast_page = self._cast, None, None
        if cast is None:
            return
        try:
            cast.send("Page.stopScreencast")
            cast.detach()
        except Exception:
            pass

    # -------------------------------------------------------------- act
    def goto(self, url: str) -> str:
        url = url.strip()
        if not re.match(r"^[a-z][a-z0-9+.-]*:", url, re.I):
            url = "https://" + url
        # Opening the address the tab is already on means "reload". With a "#" in it, page.goto only jumps inside
        # the page and nothing is fetched again (eval 24 Nov: a chat at "inbox.html#" was "reloaded" twice and the
        # new message never showed).
        same = "#" in url and url == (self.url or "")
        for attempt in (1, 2):
            try:
                if same:
                    self.page.reload(wait_until="domcontentloaded", timeout=30000)
                else:
                    self.page.goto(url, wait_until="domcontentloaded", timeout=30000)
                break
            except Exception as exc:
                # A redirect or a late error page can interrupt the navigation: try once more.
                if attempt == 1 and "interrupted by another navigation" in str(exc):
                    self.page.wait_for_timeout(500)
                    continue
                dropped = _DROPPED.search(str(exc))
                if dropped:
                    raise BrowserError(f"Could not open {url}: the site {SITE_BLOCKED} (it dropped the connection, "
                                       f"{dropped.group(0)}: usually its bot protection). {BLOCK_HINT}") from exc
                raise BrowserError(f"Could not open {url}: {str(exc).splitlines()[0][:200]}") from exc
        self.settle()
        if self._bot_check():
            return f"Opened {self.url} WARNING: this page is a bot check or a block page: the site {SITE_BLOCKED}. {BLOCK_HINT}"
        if self._is_hollow():
            return f"Opened {self.url} {HOLLOW}"
        empty = self._no_results_line()
        if empty:
            return (f'Opened {self.url} The page says: "{empty}". If your search words were right, that is the '
                    "answer: none. Do not retype the same search in other forms.")
        return f"Opened {self.url}"

    def click_at(self, x: float, y: float) -> str:
        """A real mouse click at a point of the screen (page pixels of the view): for pages drawn on a canvas, where
        the thing to click is not an element (user 9 Dec: a tic-tac-toe game)."""
        w, h = self.viewport
        if not (0 <= x < w and 0 <= y < h):
            raise BrowserError(f"The point ({x:.0f}, {y:.0f}) is outside the screen ({w} x {h}).")
        before_url, before_pages, before_lines = self.url, len(self.pages), self._body_lines()
        try:
            before = self.page.screenshot(type="jpeg", quality=40, scale="css", timeout=8000)
        except Exception:
            before = b""
        self.page.mouse.move(x, y)
        self.page.mouse.click(x, y)
        out = self._after_action(before_url, before_pages, before_lines)
        self.page.wait_for_timeout(600)   # games and drawn apps animate after a click
        try:
            changed = self.page.screenshot(type="jpeg", quality=40, scale="css", timeout=8000) != before
        except Exception:
            changed = True
        if changed:   # a drawn page changes pixels, not text: "no text changed" would mislead the agent
            out = out.replace("No visible text changed on the page.", "").strip()
            note = " The screen changed."
        else:
            note = " The screen did not change: the click may have missed."
        return f"Clicked the screen at ({x:.0f}, {y:.0f}).{note} {out}".strip()

    def click(self, ref: str) -> str:
        loc = self._locator(ref)
        before_url, before_pages, before_lines = self.url, len(self.pages), self._body_lines()
        try:
            loc.scroll_into_view_if_needed(timeout=5000)
            loc.click(timeout=8000)
        except Exception as exc:
            msg = str(exc).splitlines()[0][:200]
            drawing = ((self.last.refs.get(ref) if self.last else None) or {}).get("role") == "canvas"
            try:  # covered by an overlay: a direct DOM click often still works; a drawing needs a real mouse click
                loc.click(timeout=5000, force=True) if drawing else loc.evaluate("el => el.click()")
            except Exception:
                raise BrowserError(f"Could not click {ref}: {msg}") from exc
        out = self._after_action(before_url, before_pages, before_lines)
        it = (self.last.refs.get(ref) if self.last else None) or {}
        if it.get("role") == "canvas" and self.url == before_url:
            return ("You clicked the middle of a drawing: in a spreadsheet that selects a cell in the middle, not A1. "
                    "Go to the first cell with keys {Ctrl+Home} (or type A1 in the Name box), then type with keys. "
                    "A drawing shows no text: check it with look.")
        if out.startswith("Now at") and it.get("name"):
            # Eval 25 Nov: the agent took e1 for "Next" on every page; on page 2 e1 is "Previous" (page 1, 2, 1, 2...)
            clicked = f' (you clicked {ref} "{str(it["name"])[:60]}")'
            out = re.sub(r"^Now at \S+", lambda m: m.group(0) + clicked, out, count=1)
        # Ticking a box changes no text: say what the click did, so the agent does not click it again.
        if self.url == before_url:
            try:
                state = loc.evaluate(STATE_JS, timeout=2000)
            except Exception:
                state = None
            if state is not None:
                it = (self.last.refs.get(ref) if self.last else None) or {}
                what = f'{ref} "{it.get("name", "")}"' + (f' in "{it["group"]}"' if it.get("group") else "")
                unchanged = out.startswith("No visible text changed")
                out = f"{what} is now {'checked' if state else 'NOT checked'}. " + ("" if unchanged else out)
                apply = self._apply_button(ref) if unchanged else ""
                if apply:
                    # eval: the agent ticked "16 GB", never pressed Go, and took the unfiltered list as filtered
                    out += (f"Nothing else on the page changed: if this is a filter, it is not applied yet. Click "
                            f"{apply} to apply it, then check that the list changed.")
        return out.strip()

    def _apply_button(self, ref: str) -> str:
        """The button that applies a filter ("Go", "Apply"), looked for near the box that was ticked (not the
        search box's "Go" in the header). Returns 'e12 "Go"', or ''."""
        try:
            return self._locator(ref).evaluate(r"""el => {
              const re = /^(go|apply|apply filters?|update|update results|filter|show results|refine|done)$/i;
              let p = el.parentElement;
              for (let i = 0; p && p !== document.body && i < 6; i++, p = p.parentElement) {
                const b = Array.from(p.querySelectorAll('button,input[type=submit],input[type=button],[role=button]'))
                  .find(x => re.test((x.innerText || x.value || x.getAttribute('aria-label') || '').trim()));
                if (b) return ((b.getAttribute('data-wa-ref') || '') + ' "' + (b.innerText || b.value || '').trim() + '"').trim();
              }
              return '';
            }""", timeout=2000) or ""
        except Exception:
            return ""

    def item_text(self, ref: str) -> str:
        """The text of the item a button belongs to: the smallest product card (or buy box) around it with some
        detail, plus the page heading when the card does not hold it. Used to check an "Add to cart" target."""
        try:
            return self._locator(ref).evaluate(r"""el => {
              const clean = s => (s || '').replace(/\s+/g, ' ').trim();
              const own = clean(el.innerText || el.value || '');
              const h1 = clean((document.querySelector('h1') || {}).innerText || '');
              let p = el.parentElement, best = '';
              for (let i = 0; p && p !== document.body && i < 8; i++, p = p.parentElement) {
                const t = clean(p.innerText);
                if (t.length > 1500) break;
                best = t;
                if (t.replace(own, '').trim().length >= 50 && /\d/.test(t)) break;
              }
              best = best.slice(0, 900);
              return (h1 && !best.includes(h1) ? h1.slice(0, 150) + ' | ' : '') + best;
            }""", timeout=2000) or ""
        except Exception:
            return ""

    def _code_editor(self, ref: str) -> str | None:
        """The kind of code editor around this element (ace, codemirror, codemirror6, monaco), or None."""
        try:
            return self._locator(ref).evaluate(
                "el => { const b = el.closest('.ace_editor, .CodeMirror, .cm-editor, .monaco-editor'); if (!b) return null;"
                " return b.classList.contains('ace_editor') ? 'ace' : b.classList.contains('CodeMirror') ? 'codemirror'"
                " : b.classList.contains('cm-editor') ? 'codemirror6' : 'monaco'; }", timeout=3000)
        except Exception:
            return None

    def _set_code(self, ref: str, text: str, kind: str) -> str:
        """Put code into an online code editor exactly as written. Typing it with Enter per line let the editor add
        its own indentation (6 Dec feedback: Python on programiz.com failed with IndentationError again and again, and
        each new try was added to the old code). The editor's own setValue replaces the whole content; if it cannot
        be reached, the editor is cleared and the text inserted in one piece (no Enter key, so no auto-indent)."""
        before_url, before_pages, before_lines = self.url, len(self.pages), self._body_lines()
        loc = self._locator(ref)
        text = text.replace("\r\n", "\n")
        try:
            loc.scroll_into_view_if_needed(timeout=5000)
            got = loc.evaluate(SET_CODE_JS, text, timeout=5000)
            how = "with the editor's own set-text function"
            if got is None:
                loc.click(timeout=8000)
                kb = self.page.keyboard
                kb.press("Control+A")
                kb.press("Delete")
                kb.insert_text(text)
                got = loc.evaluate(READ_CODE_JS, timeout=5000)
                how = "by clearing it and inserting the text in one piece"
        except Exception as exc:
            raise BrowserError(f"Could not put the code into the editor {ref}: {str(exc).splitlines()[0][:200]}. "
                               "Close any pop-up over it first, then try again.") from exc
        same = got is not None and [l.rstrip() for l in str(got).replace("\r\n", "\n").strip("\n").split("\n")] == \
            [l.rstrip() for l in text.strip("\n").split("\n")]
        lines = text.strip("\n").count("\n") + 1
        after = self._after_action(before_url, before_pages, before_lines)
        if same:
            return (f"Put {lines} lines of code into the {kind} code editor {how}: it now holds exactly your code, "
                    "with no extra indentation and no old code left. Next: click its Run button, then read the output "
                    "(read_page or find_in_page). " + after)
        return (f"Put {lines} lines into the {kind} code editor {how}, but reading it back gave different text: "
                f"{str(got)[:300]!r}. Check the editor (read_page) before you run it. " + after)

    def type(self, ref: str, text: str, submit: bool = False) -> str:
        el = self.last.element(ref) if self.last else {}
        role = str(el.get("role") or "")
        if role != "canvas" and not role.startswith("input"):
            kind = self._code_editor(ref)
            if kind:   # Enter in a code editor only adds a line: "submit" is ignored there
                return self._set_code(ref, text, kind)
        if role == "canvas":  # a drawn app (spreadsheet, editor): only the keyboard reaches it
            return self.keys(text + ("\n" if submit else ""), ref)
        if role in ("input:range", "slider") or el.get("range"):
            return self._set_slider(ref, text)
        if role == "textbox" and not role.startswith("input") and "\n" in text:
            return self.keys(text, ref, clear=True)  # rich text editor: real line breaks
        if role == "input:date":
            text = date_for_input(text)
        loc = self._locator(ref)
        before_url, before_pages = self.url, len(self.pages)
        before_lines = self._body_lines() if submit else None
        try:
            loc.scroll_into_view_if_needed(timeout=5000)
            try:
                loc.fill(text, timeout=8000)
            except Exception:
                loc.click(timeout=5000)
                self.page.keyboard.press("Control+A")
                self.page.keyboard.type(text, delay=10)
            if submit:
                loc.press("Enter")
        except Exception as exc:
            raise BrowserError(f"Could not type into {ref}: {str(exc).splitlines()[0][:200]}") from exc
        warn = ""
        if role.startswith("input") and ("\t" in text or "\n" in text):
            warn = (" Note: this is a one-line field, so tabs and line breaks were lost. To fill a grid or a "
                    "spreadsheet, use keys (Tab between cells, Enter at the end of a row).")
        if submit:
            return "Typed and pressed Enter. " + self._after_action(before_url, before_pages, before_lines) + warn
        return f"Typed into {ref}.{warn}"

    def _set_slider(self, ref: str, value: str) -> str:
        loc = self._locator(ref)
        try:
            got = loc.evaluate("""(el, v) => {
              if (el.type === 'range') {
                const setter = Object.getOwnPropertyDescriptor(HTMLInputElement.prototype, 'value').set;
                setter.call(el, v);
                el.dispatchEvent(new Event('input', {bubbles: true})); el.dispatchEvent(new Event('change', {bubbles: true}));
                return el.value;
              }
              return null;
            }""", value.strip())
            if got is None:  # an ARIA slider: move it with the keyboard
                loc.click(timeout=5000)
                self.page.keyboard.press("Home")
                target = float(value)
                for _ in range(200):
                    now = float(loc.get_attribute("aria-valuenow") or 0)
                    if now >= target:
                        break
                    self.page.keyboard.press("ArrowRight")
                got = loc.get_attribute("aria-valuenow")
        except Exception as exc:
            raise BrowserError(f"Could not set the slider {ref}: {str(exc).splitlines()[0][:200]}") from exc
        self.settle(quick=True)
        try:
            shown = loc.evaluate("""el => el.getAttribute('aria-valuetext') || (el.labels && el.labels[0] &&
                                   el.labels[0].innerText) || ''""") or ""
            top = loc.evaluate("el => el.max || el.getAttribute('aria-valuemax') || ''") or ""
        except Exception:
            shown, top = "", ""
        out = f"The slider {ref} is now at {got}" + (f' (it shows "{shown.strip()[:60]}")' if shown.strip() else "")
        if str(got).strip() != value.strip():
            out += (f". It did not take {value}" + (f": its steps go up to {top}, they are not {value} units" if top
                                                    else "") +
                    ". Check what it shows. For prices, the site's price links, min/max boxes, or the price in the "
                    "address (go_to) are more reliable than a slider.")
        return out + "."

    KEY_TOKEN = re.compile(r"\{([A-Za-z]+(?:\+[A-Za-z0-9]+)*)\}|\t|\n")
    # The names people (and models) write -> Playwright's names ("Ctrl" is unknown to Playwright).
    KEY_NAMES = {"ctrl": "Control", "control": "Control", "cmd": "Meta", "command": "Meta", "win": "Meta",
                 "meta": "Meta", "alt": "Alt", "option": "Alt", "shift": "Shift", "esc": "Escape", "escape": "Escape",
                 "del": "Delete", "delete": "Delete", "return": "Enter", "enter": "Enter", "tab": "Tab",
                 "backspace": "Backspace", "space": "Space", "home": "Home", "end": "End", "pageup": "PageUp",
                 "pagedown": "PageDown", "pgup": "PageUp", "pgdn": "PageDown", "up": "ArrowUp", "down": "ArrowDown",
                 "left": "ArrowLeft", "right": "ArrowRight", "arrowup": "ArrowUp", "arrowdown": "ArrowDown",
                 "arrowleft": "ArrowLeft", "arrowright": "ArrowRight", "insert": "Insert"}

    @classmethod
    def key_name(cls, combo: str) -> str:
        """'ctrl+home' -> 'Control+Home', 'Ctrl+a' -> 'Control+a', 'f5' -> 'F5'."""
        out = []
        for k in combo.split("+"):
            low = k.lower()
            out.append(cls.KEY_NAMES.get(low) or (k.upper() if re.fullmatch(r"f\d{1,2}", low) else k))
        return "+".join(out)

    def keys(self, text: str, ref: str | None = None, clear: bool = False) -> str:
        """Type like a person at the keyboard, into whatever has focus (after clicking `ref`, if given).
        Tab and line breaks are real key presses (\\t = Tab, \\n = Enter); {Ctrl+A}, {Backspace}, {ArrowDown}...
        press that key. This is how spreadsheets, canvas apps and rich editors get text."""
        if ref and "\n" in text:
            kind = self._code_editor(ref)
            if kind:   # code typed key by key into an editor gets its auto-indent: put it in whole instead
                return self._set_code(ref, text, kind)
        before_url, before_pages, before_lines = self.url, len(self.pages), self._body_lines()
        kb = self.page.keyboard
        el = (self.last.refs.get(ref) if (ref and self.last) else None) or {}
        # A table typed into a drawn grid: clicking the grid lands in a middle cell (eval: tables at C8/D8), so start
        # at the first cell like a person would, unless the agent chose the place itself ({Ctrl+Home}, {ArrowDown}..).
        table = el.get("role") == "canvas" and ("\t" in text or "\n" in text)
        to_start = table and not text.startswith("{")
        if table and not text.endswith(("\n", "\t", "}")):
            text += "\n"   # the last cell stays in edit mode (not saved) until Enter, as in Google Sheets / Excel
        try:
            if ref:
                loc = self._locator(ref)
                loc.scroll_into_view_if_needed(timeout=5000)
                try:
                    loc.click(timeout=8000 if el.get("role") != "canvas" else 3000)
                except Exception:
                    if el.get("role") != "canvas":
                        raise
                    # Google Sheets lays a clear layer over its drawn grid: click where a person would click
                    loc.click(timeout=5000, force=True)
                if el.get("role") == "canvas":
                    # Drawn grids (Google Sheets) move the focus a moment after the click: keys typed at once lost
                    # the first letter on a busy machine ("ate" instead of "Date").
                    self.page.wait_for_timeout(300)
                if clear:
                    kb.press("Control+A")
                    kb.press("Delete")
                if to_start:
                    kb.press("Control+Home")
            pos, typed = 0, 0
            for m in self.KEY_TOKEN.finditer(text):
                if m.start() > pos:
                    kb.type(text[pos:m.start()], delay=5)
                    typed += m.start() - pos
                tok = m.group(0)
                kb.press("Tab" if tok == "\t" else "Enter" if tok == "\n" else self.key_name(m.group(1)))
                pos = m.end()
            if pos < len(text):
                kb.type(text[pos:], delay=5)
                typed += len(text) - pos
        except Exception as exc:
            msg = str(exc).splitlines()[0][:200]
            if "Timeout" in msg:
                msg += (". Something covers it, often a pop-up: close the pop-up first (its OK/Close button, or "
                        "keys {Escape} with no ref), then try again.")
            raise BrowserError(f"Could not type with the keyboard: {msg}") from exc
        rows = text.count("\n")
        after = self._after_action(before_url, before_pages, before_lines)
        try:
            # the grid itself, the focus on a canvas, or a page that draws its content (Sheets types into a hidden box)
            drawn = el.get("role") == "canvas" or \
                any(it.get("role") == "canvas" for it in (self.last.refs.values() if self.last else [])) or \
                self.page.evaluate("() => (document.activeElement || {}).tagName === 'CANVAS'")
        except Exception:
            drawn = False
        if drawn and after.startswith("No visible text changed"):
            after = "The app is a drawing, so typed cells do not show as page text: check the result with look."
        elif drawn:
            after += " The app is a drawing, so typed cells may not show as page text: check the result with look."
        return (f"Typed {typed} characters with the keyboard" + (f" ({rows} line breaks / rows)" if rows else "") +
                (", starting at the first cell (Ctrl+Home)" if to_start else "") +
                ". " + after + ("" if drawn else " Check the result (read_page, or look for drawn apps)."))

    def hover(self, ref: str) -> str:
        """Move the mouse over an element: menus that open on hover show their links in the next page list."""
        loc = self._locator(ref)
        before_url, before_pages, before_lines = self.url, len(self.pages), self._body_lines()
        try:
            loc.scroll_into_view_if_needed(timeout=5000)
            loc.hover(timeout=8000)
        except Exception as exc:
            raise BrowserError(f"Could not hover over {ref}: {str(exc).splitlines()[0][:200]}") from exc
        time.sleep(0.3)
        return self._after_action(before_url, before_pages, before_lines)

    def drag(self, ref: str, to_ref: str) -> str:
        """Drag one element and drop it on another (kanban cards, sortable lists, file drop zones)."""
        src, dst = self._locator(ref), self._locator(to_ref)
        before_url, before_pages, before_lines = self.url, len(self.pages), self._body_lines()
        try:
            handles = [src.element_handle(timeout=5000), dst.element_handle(timeout=5000)]
        except Exception:
            handles = None
        try:
            src.scroll_into_view_if_needed(timeout=5000)
            src.drag_to(dst, timeout=10000)
        except Exception as exc:
            try:  # step by step with the mouse (some boards only react to real mouse moves)
                a, b = src.bounding_box(), dst.bounding_box()
                m = self.page.mouse
                m.move(a["x"] + a["width"] / 2, a["y"] + a["height"] / 2)
                m.down()
                for i in range(1, 11):
                    m.move(a["x"] + (b["x"] - a["x"]) * i / 10 + a["width"] / 2,
                           a["y"] + (b["y"] - a["y"]) * i / 10 + b["height"] / 2)
                m.up()
            except Exception:
                raise BrowserError(f"Could not drag {ref} to {to_ref}: {str(exc).splitlines()[0][:200]}") from exc
        out = self._after_action(before_url, before_pages, before_lines)
        if handles and self.url == before_url:
            try:  # say plainly where the dragged element is now: text order alone is easy to misread
                inside, what, where = self.page.evaluate(
                    "([s, d]) => [d.contains(s), (s.innerText || '').trim().split('\\n')[0].slice(0, 60),"
                    " (d.getAttribute('aria-label') || d.dataset.col || (d.querySelector('h1,h2,h3,h4,[role=heading]') || d)"
                    ".innerText || '').trim().split('\\n')[0].slice(0, 60)]", handles)
                out += (f' Done: "{what}" is now inside "{where}". Do not drag it again.' if inside else
                        f' "{what}" is not inside "{where}" (fine for re-ordering a list; for a column, check where it is).')
            except Exception:
                pass
        return out

    def select(self, ref: str, option: str) -> str:
        loc = self._locator(ref)
        try:
            try:
                loc.select_option(label=option, timeout=5000)
            except Exception:
                loc.select_option(value=option, timeout=5000)
        except Exception as exc:
            raise BrowserError(f"Could not select '{option}' in {ref}: {str(exc).splitlines()[0][:200]}") from exc
        self.settle(quick=True)
        return f"Selected '{option}'."

    def press(self, key: str) -> str:
        before_url, before_pages, before_lines = self.url, len(self.pages), self._body_lines()
        try:
            self.page.keyboard.press(self.key_name(key.strip().strip("{}")))
        except Exception as exc:
            raise BrowserError(f"Could not press {key}: {str(exc).splitlines()[0][:200]}") from exc
        return self._after_action(before_url, before_pages, before_lines)

    def scroll(self, direction: str = "down") -> str:
        """Scroll the part of the page that scrolls: the page itself, or the inner pane under the middle of the
        screen (chats, mail, web apps). The wheel used to turn wherever the mouse was, so in Google Chat nothing
        moved and the agent was told "Scrolled down." anyway."""
        before = self._text_length()
        out = self._scroll(direction)
        grown = self._text_length() - before
        if before and grown > 300 and not out.startswith("Could not"):
            # Infinite lists (feeds, some shops) load more items as you scroll: say so, so the agent reads them
            out += (f" {GREW_MARK} as you scrolled (the page text grew by {grown} characters): extract or read_page "
                    "again to see the new items.")
        return out

    def _text_length(self) -> int:
        try:
            return int(self.page.evaluate("() => document.body ? document.body.innerText.length : 0") or 0)
        except Exception:
            return 0

    def _scroll(self, direction: str) -> str:
        up = direction.lower().startswith("up")
        dy = -700 if up else 700
        word = "up" if up else "down"
        p = self.page
        try:
            t = p.evaluate(SCROLL_PICK_JS)
        except Exception:
            t = None
        if not t:
            p.mouse.wheel(0, dy)
            time.sleep(0.4)
            return f"Scrolled {word}."
        area = "the page" if t["doc"] else (f'the "{t["name"]}" area' if t.get("name") else "the scrolling area")
        if (up and t["top"] <= 1) or (not up and t["top"] >= t["max"] - 1):
            return (f"Could not scroll {word}: {area} is already at the {'top' if up else 'bottom'} "
                    f"(nothing more {'above' if up else 'below'}).")
        try:
            p.mouse.move(t["x"], t["y"])
            p.mouse.wheel(0, dy)
            time.sleep(0.4)
            now = p.evaluate(SCROLL_STATE_JS)
            if now is not None and abs(now["top"] - t["top"]) < 2:   # the wheel did not reach it: scroll it directly
                p.evaluate(SCROLL_BY_JS, dy)
                time.sleep(0.3)
                now = p.evaluate(SCROLL_STATE_JS)
        except Exception:
            now = None
        if not now:
            return f"Scrolled {word}."
        if abs(now["top"] - t["top"]) < 2:
            return f"Could not scroll {word}: {area} did not move."
        pct = int(100 * now["top"] / now["max"]) if now["max"] else 100
        end = " (the bottom)" if now["top"] >= now["max"] - 1 else " (the top)" if now["top"] <= 1 else ""
        return f"Scrolled {word} {area}: now {pct}% down{end}."

    def back(self) -> str:
        before = self.url
        try:
            self.page.go_back(wait_until="commit", timeout=10000)
        except Exception as exc:
            try:
                self.page.evaluate("() => history.back()")
                self.page.wait_for_timeout(1500)
            except Exception:
                pass
            if self.url == before:
                raise BrowserError(f"Could not go back: {str(exc).splitlines()[0][:200]}. Use go_to with the "
                                   "address you need (search pages keep their filters in the address).") from exc
        self.settle(quick=True)
        return f"Went back to {self.url}"

    def switch_tab(self, index: int) -> str:
        pages = [p for p in self.pages if not p.is_closed()]
        if not 1 <= index <= len(pages):
            raise BrowserError(f"There are {len(pages)} tabs; use a number from 1 to {len(pages)}.")
        self.pages, self.active = pages, index - 1
        self.page.bring_to_front()
        return f"Switched to tab {index}: {self.url}"
