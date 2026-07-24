#!/usr/bin/env python3
"""Equivalenti in puro Markdown (GFM) dei componenti in components.py.
Stesse firme di funzione, output testuale invece di HTML — pensati per
GitHub, che non carica CSS esterni ma renderizza bene tabelle e LaTeX.
"""
import re

_ENT_SAFE = {
    '&rsquo;': "'", '&lsquo;': "'", '&rdquo;': '"', '&ldquo;': '"',
    '&mdash;': '—', '&ndash;': '–', '&laquo;': '«', '&raquo;': '»',
    '&eacute;': 'é', '&egrave;': 'è', '&agrave;': 'à', '&igrave;': 'ì',
    '&ograve;': 'ò', '&ugrave;': 'ù', '&Egrave;': 'È', '&nbsp;': ' ',
    '&hellip;': '…', '&rarr;': '→', '&larr;': '←', '&darr;': '↓',
    '&uarr;': '↑', '&minus;': '−', '&times;': '×', '&asymp;': '≈',
    '&infin;': '∞', '&radic;': '√', '&sup2;': '²', '&sup3;': '³',
    '&middot;': '·', '&check;': '✓', '&sect;': '§', '&Sigma;': 'Σ',
    '&Vert;': '‖', '&delta;': 'δ', '&beta;': 'β', '&lambda;': 'λ',
    '&theta;': 'θ', '&omega;': 'ω', '&alpha;': 'α', '&epsilon;': 'ε',
    '&eta;': 'η', '&Phi;': 'Φ', '&deg;': '°', '&star;': '★',
    '&part;': '∂', '&#9733;': '★', '&#9251;': '␣', '&#8320;': '₀',
    '&#8321;': '₁', '&#8322;': '₂', '&#8323;': '₃', '&#8324;': '₄',
    '&#8325;': '₅', '&#8326;': '₆', '&#8327;': '₇', '&#8328;': '₈',
    '&#8329;': '₉', '&#8226;': '•', '&#8635;': '↻', '&#8660;': '⇔',
    '&#9888;': '⚠', '&#9605;': '▅', '&#10005;': '✕', '&#7488;': 'ᵀ',
    '&lang;': '⟨', '&rang;': '⟩', '&quot;': '"', '&amp;': '&',
}
# Sostituiti come ULTIMO passo, dopo aver ripulito i tag HTML veri —
# altrimenti '<bos>' verrebbe scambiato per un tag e rimosso.
_ENT_ANGLE_SPECIAL = {
    '&lt;bos&gt;': '`⟨bos⟩`', '&lt;eos&gt;': '`⟨eos⟩`',
    '&lt;': '(', '&gt;': ')',
}


def _strip_html(t):
    """Rimuove tag HTML residui e converte le entità più comuni in testo/unicode."""
    if not isinstance(t, str):
        return t
    for k, v in _ENT_SAFE.items():
        t = t.replace(k, v)
    t = re.sub(r'<sup[^>]*>(.*?)</sup>', r'^\1', t)
    t = re.sub(r'<sub[^>]*>(.*?)</sub>', r'_\1', t)
    t = re.sub(r'<b[^>]*>(.*?)</b>', r'**\1**', t)
    t = re.sub(r'<strong[^>]*>(.*?)</strong>', r'**\1**', t)
    t = re.sub(r'<i[^>]*>(.*?)</i>', r'*\1*', t)
    t = re.sub(r'<code[^>]*>(.*?)</code>', r'`\1`', t)
    t = re.sub(r'<span[^>]*>(.*?)</span>', r'\1', t)
    t = re.sub(r'<[^>]+>', '', t)
    for k, v in _ENT_ANGLE_SPECIAL.items():
        t = t.replace(k, v)
    return t.strip()


def _cell(t):
    """Sanitizza per una cella di tabella markdown: niente pipe, niente newline."""
    t = _strip_html(t)
    t = t.replace('|', '\\|').replace('\n', ' ')
    return t


def panel(inner, cls='', cap=None):
    out = inner.rstrip()
    if cap:
        out += '\n\n> 💡 ' + _strip_html(cap)
    return out + '\n'


def vectable(rows, head=None, hi=None, cls=''):
    hi = hi or set()
    out = []
    if head:
        out.append('| ' + ' | '.join(_cell(h) for h in head) + ' |')
        out.append('|' + '|'.join(
            (' ---: ' if k else ' --- ') for k in range(len(head))) + '|')
    for i, r in enumerate(rows):
        cells = [_cell(c) for c in r]
        if i in hi:
            cells[0] = '**' + cells[0] + '**'
        out.append('| ' + ' | '.join(cells) + ' |')
    return '\n'.join(out) + '\n'


def _bar_str(v, mx, width=14):
    v = max(0.0, min(1.0, v / mx if mx else 0))
    filled = round(v * width)
    return '█' * filled + '░' * (width - filled)


def bars(rows, maxv=None, unit='', cls=''):
    vals = [r[1] for r in rows]
    mx = maxv or (max(abs(v) for v in vals) if vals else 1)
    out = ['| | valore | |', '| --- | ---: | :--- |']
    for r in rows:
        lab, v = r[0], r[1]
        extra = _strip_html(r[2]) if len(r) > 2 and r[2] else ''
        bar = _bar_str(v, mx)
        out.append(f'| {_cell(lab)} | `{v:.3f}{unit}` | `{bar}` {extra} |')
    return '\n'.join(out) + '\n'


def flow(items, cls=''):
    parts = []
    for it in items:
        t = _strip_html(it[0])
        sub = _strip_html(it[1]) if len(it) > 1 and it[1] else None
        parts.append(f'**{t}**' + (f' _{sub}_' if sub else ''))
    return ' → '.join(parts) + '\n'


def steps(items, cls=''):
    out = []
    for k, it in enumerate(items):
        t = _strip_html(it[0])
        sub = _strip_html(it[1]) if len(it) > 1 and it[1] else None
        if k:
            out.append('&nbsp;')
        line = f'**{t}**'
        if sub:
            line += f' — {sub}'
        out.append(line)
    body = []
    for l in out:
        body.append('↓' if l == '&nbsp;' else l)
    return '\n'.join('> ' + l for l in body) + '\n'


def matrix(rows, cols, cells, cap=None, note=None):
    out = ['| | ' + ' | '.join(_cell(c) for c in cols) + ' |']
    out.append('| --- |' + '|'.join(' :---: ' for _ in cols) + '|')
    for i, rname in enumerate(rows):
        line = [f'**{_cell(rname)}**']
        for j in range(len(cols)):
            txt, _cl = cells[i][j]
            line.append(_cell(txt))
        out.append('| ' + ' | '.join(line) + ' |')
    res = '\n'.join(out) + '\n'
    if note:
        res += '\n_' + _strip_html(note) + '_\n'
    return res


def kv(pairs, cls=''):
    out = ['| | |', '| --- | ---: |']
    for k, v in pairs:
        out.append(f'| {_cell(k)} | {_cell(v)} |')
    return '\n'.join(out) + '\n'


def calc(lines, cls=''):
    out = ['| | |', '| --- | ---: |']
    for ln in lines:
        if isinstance(ln, str):
            out.append(f'| _{_cell(ln)}_ | |')
        else:
            expr, res = ln[0], ln[1]
            r = _cell(res)
            # non avvolgere in backtick se e' gia' vuoto o contiene markup
            # markdown (**bold**), altrimenti i backtick lo renderebbero
            # letterale invece di grassetto
            cell = r if (not r or '**' in r) else f'`{r}`'
            out.append(f'| {_cell(expr)} | {cell} |')
    return '\n'.join(out) + '\n'


def stack(layers, cls=''):
    out = ['| tensore | shape | note |', '| --- | :---: | --- |']
    for L in layers:
        name = _cell(L[0])
        shape = _cell(L[1]) if len(L) > 1 else ''
        note = _cell(L[2]) if len(L) > 2 else ''
        out.append(f'| {name} | `{shape}` | {note} |')
    return '\n'.join(out) + '\n'


def legend(items):
    return ' · '.join(f'`{_strip_html(lab)}`' for lab, _cl in items) + '\n'


def final_cleanup(text):
    """Pulizia finale da applicare a un blocco gia' assemblato: rimuove
    div/span/b letterali rimasti da concatenazioni dirette di stringhe HTML
    nelle definizioni originali, senza toccare la struttura delle tabelle."""
    if not isinstance(text, str):
        return text
    t = text
    for k, v in _ENT_SAFE.items():
        t = t.replace(k, v)
    t = re.sub(r'<div[^>]*>', '\n', t)
    t = re.sub(r'</div>', '\n', t)
    t = re.sub(r'<span[^>]*>', '', t)
    t = re.sub(r'</span>', '', t)
    t = re.sub(r'<b>', '**', t)
    t = re.sub(r'</b>', '**', t)
    t = re.sub(r'<strong>', '**', t)
    t = re.sub(r'</strong>', '**', t)
    t = re.sub(r'<i>', '*', t)
    t = re.sub(r'</i>', '*', t)
    t = re.sub(r'<code>', '`', t)
    t = re.sub(r'</code>', '`', t)
    t = re.sub(r'<sup[^>]*>(.*?)</sup>', r'^\1', t)
    t = re.sub(r'<sub[^>]*>(.*?)</sub>', r'_\1', t)
    t = re.sub(r'<[^>]+>', '', t)
    for k, v in _ENT_ANGLE_SPECIAL.items():
        t = t.replace(k, v)
    t = re.sub(r'\n{3,}', '\n\n', t)
    return t.strip() + '\n'
