#!/usr/bin/env python3
"""Genera guida-llm.html dal markdown, sostituendo i diagrammi ASCII con SVG."""
import re, html, sys
sys.path.insert(0, '/home/claude')
from figures import FIGS
from blocks import B as BLOCKS, CSS_EXTRA
from components import CSS as COMP_CSS

SRC = '/mnt/user-data/outputs/guida-llm-da-zero.md'
OUT = '/mnt/user-data/outputs/guida-llm.html'

md = open(SRC).read()

# ---- 1. sostituisci i diagrammi ASCII con placeholder --------------------
# (start_marker unico, per identificare il blocco)
REPLACE = [
    ('    "il gatto beve"  ─────►', 'BLACKBOX'),
    ('                 x  (input del blocco)', 'BLOCK'),
    ('INPUT  → [Encoder: bidirezionale] ──┐', 'ENCDEC'),
    ('                 token\n                   │\n              ┌────▼────┐', 'MOE'),
    ('                    TEST-TIME COMPUTE', 'TTC'),
    ('              [problema]', 'BEAM'),
    ('GPU 0: modello completo + batch A ─┐', 'PAR'),
    ('TESTO\n  ↓  tokenizzazione (BPE)', 'FLOW'),
]

lines = md.split('\n')
out, i = [], 0
used = set()
while i < len(lines):
    if lines[i].startswith('```') and lines[i].strip() == '```':
        # trova la chiusura
        j = i + 1
        while j < len(lines) and not lines[j].startswith('```'):
            j += 1
        body = '\n'.join(lines[i + 1:j])
        hit = None
        for marker, key in REPLACE:
            if body.startswith(marker) or marker in body[:200]:
                hit = key
                break
        if hit and hit not in used:
            out.append(f'@@FIG:{hit}@@')
            used.add(hit)
            i = j + 1
            continue
    out.append(lines[i])
    i += 1
md = '\n'.join(out)
print("figure sostituite:", sorted(used))

# il capitolo 0 contiene gia' i marcatori @@FIG:...@@ scritti nel markdown
for k in re.findall(r'@@FIG:(\w+)@@', md):
    used.add(k)
_blk = re.findall(r'@@BLK:(\w+)@@', md)
print(f"blocchi HTML: {len(_blk)} ({len(set(_blk))} unici)")
for k in set(_blk):
    if k not in BLOCKS:
        print("  !! blocco mancante:", k)

# inserisci prefill/decode
anchor2 = '#### Perché questa distinzione conta davvero'
if anchor2 in md:
    md = md.replace(anchor2, '@@FIG:PREFILL@@\n\n' + anchor2, 1)
    used.add('PREFILL')


# ---- 2. mini markdown -> html -------------------------------------------
def inline(t):
    t = html.escape(t, quote=False)
    # estrai il codice inline PRIMA di bold/italic, cosi' i marcatori
    # dentro i backtick non vengono interpretati
    slots = []
    def stash(m):
        slots.append(m.group(1))
        return f'\x00{len(slots)-1}\x00'
    t = re.sub(r'`([^`]+)`', stash, t)
    t = re.sub(r'\*\*([^*]+)\*\*', r'<strong>\1</strong>', t)
    t = re.sub(r'(?<![\w*])\*([^*\n]+)\*(?![\w*])', r'<em>\1</em>', t)
    t = re.sub(r'\[([^\]]+)\]\(([^)]+)\)', r'<a href="\2">\1</a>', t)
    t = re.sub(r'\x00(\d+)\x00', lambda m: f'<code>{slots[int(m.group(1))]}</code>', t)
    return t


def slug(t):
    t = t.lower()
    t = re.sub(r'[^\w\s-]', '', t, flags=re.UNICODE)
    return re.sub(r'\s+', '-', t.strip())


body, toc = [], []
lines = md.split('\n')
i = 0
in_p = []


def flush():
    global in_p
    if in_p:
        body.append('<p>' + inline(' '.join(in_p)) + '</p>')
        in_p = []


while i < len(lines):
    L = lines[i]

    if L.startswith('@@FIG:'):
        flush()
        body.append(FIGS[L[6:-2]])
        i += 1
        continue

    if L.startswith('@@BLK:'):
        flush()
        key = L[6:-2]
        body.append(BLOCKS[key])
        i += 1
        continue

    if L.startswith('```'):
        flush()
        lang = L[3:].strip()
        j = i + 1
        buf = []
        while j < len(lines) and not lines[j].startswith('```'):
            buf.append(lines[j]); j += 1
        cls = 'code' if lang else 'block'
        body.append(f'<pre class="{cls}"><code>' +
                    html.escape('\n'.join(buf)) + '</code></pre>')
        i = j + 1
        continue

    if L.startswith('$$'):
        flush()
        buf = [L]
        if not (L.count('$$') >= 2):
            j = i + 1
            while j < len(lines) and '$$' not in lines[j]:
                buf.append(lines[j]); j += 1
            if j < len(lines):
                buf.append(lines[j])
            i = j + 1
        else:
            i += 1
        body.append('<div class="math">' + html.escape('\n'.join(buf)) + '</div>')
        continue

    m = re.match(r'^(#{2,4})\s+(.*)', L)
    if m:
        flush()
        lvl = len(m.group(1))
        txt = m.group(2)
        sid = slug(re.sub(r'[*`]', '', txt))
        body.append(f'<h{lvl} id="{sid}">{inline(txt)}</h{lvl}>')
        if lvl == 2:
            toc.append((sid, txt))
        i += 1
        continue

    if L.startswith('|'):
        flush()
        rows = []
        while i < len(lines) and lines[i].startswith('|'):
            rows.append(lines[i]); i += 1
        cells = [[c.strip() for c in r.strip('|').split('|')] for r in rows]
        if len(cells) > 1 and set(cells[1][0]) <= set('-: '):
            head, data = cells[0], cells[2:]
        else:
            head, data = None, cells
        t = '<div class="tw"><table>'
        if head:
            t += '<thead><tr>' + ''.join(f'<th>{inline(c)}</th>' for c in head) + '</tr></thead>'
        t += '<tbody>' + ''.join(
            '<tr>' + ''.join(f'<td>{inline(c)}</td>' for c in r) + '</tr>' for r in data)
        body.append(t + '</tbody></table></div>')
        continue

    if re.match(r'^\s*[-*]\s+', L) or re.match(r'^\s*\d+\.\s+', L):
        flush()
        ordered = bool(re.match(r'^\s*\d+\.\s+', L))
        items = []
        while i < len(lines) and (re.match(r'^\s*[-*]\s+', lines[i])
                                 or re.match(r'^\s*\d+\.\s+', lines[i])
                                 or (lines[i].startswith('  ') and lines[i].strip()
                                     and items)):
            s = lines[i]
            mm = re.match(r'^\s*(?:[-*]|\d+\.)\s+(.*)', s)
            if mm:
                items.append(mm.group(1))
            elif items:
                items[-1] += ' ' + s.strip()
            i += 1
        tag = 'ol' if ordered else 'ul'
        body.append(f'<{tag}>' + ''.join(f'<li>{inline(x)}</li>' for x in items) + f'</{tag}>')
        continue

    if L.startswith('> '):
        flush()
        buf = []
        while i < len(lines) and lines[i].startswith('>'):
            buf.append(lines[i].lstrip('> ')); i += 1
        body.append('<blockquote>' + inline(' '.join(buf)) + '</blockquote>')
        continue

    if L.strip() == '---':
        flush()
        body.append('<hr>')
        i += 1
        continue

    if not L.strip():
        flush()
        i += 1
        continue

    in_p.append(L)
    i += 1

flush()
CONTENT = '\n'.join(body)

CSS = """
:root{
  --bg:#faf9f7; --ink:#1c1b19; --mut:#6b6862; --line:#e0ddd6; --card:#fff;
  --acc:#2f6f5e; --acc-bg:#e4efea; --warm:#a8622a; --warm-bg:#f7ebe0;
  --soft:#4a5b7a; --soft-bg:#e8ecf3; --dim-bg:#efece7; --bad:#a33b32;
  --code-bg:#f3f1ed;
}
@media(prefers-color-scheme:dark){:root{
  --bg:#16171a; --ink:#e8e6e1; --mut:#9a968e; --line:#31333a; --card:#1e2025;
  --acc:#7fc5ae; --acc-bg:#20342e; --warm:#d99a63; --warm-bg:#3a2b1e;
  --soft:#9db2d4; --soft-bg:#232a38; --dim-bg:#26282e; --bad:#e08b81;
  --code-bg:#202228;
}}
*{box-sizing:border-box}
body{margin:0;background:var(--bg);color:var(--ink);
  font:16px/1.68 ui-serif,Charter,"Iowan Old Style",Georgia,serif;
  -webkit-text-size-adjust:100%}
.wrap{max-width:820px;margin:0 auto;padding:0 22px 100px}
header.top{padding:64px 0 30px;border-bottom:2px solid var(--ink);margin-bottom:36px}
header.top h1{font-size:2.5rem;line-height:1.12;margin:0 0 10px;letter-spacing:-.02em}
header.top .sub{color:var(--mut);font-size:1.06rem;font-style:italic;margin:0}
h2{font-size:1.72rem;line-height:1.22;margin:3.2em 0 .7em;padding-top:.5em;
  border-top:1px solid var(--line);letter-spacing:-.015em}
h2:first-of-type{border-top:none}
h3{font-size:1.24rem;margin:2.2em 0 .6em;color:var(--acc);letter-spacing:-.01em}
h4{font-size:1.03rem;margin:1.7em 0 .4em;font-weight:700}
p{margin:0 0 1.05em}
a{color:var(--acc)}
strong{font-weight:700}
hr{border:0;border-top:1px solid var(--line);margin:2.6em 0}
blockquote{margin:1.6em 0;padding:.9em 1.2em;background:var(--acc-bg);
  border-left:3px solid var(--acc);border-radius:0 6px 6px 0;font-size:.97rem}
blockquote p{margin:0}
code{font:.87em ui-monospace,"SF Mono",Menlo,Consolas,monospace;
  background:var(--code-bg);padding:.12em .38em;border-radius:4px}
pre{background:var(--code-bg);border:1px solid var(--line);border-radius:9px;
  padding:15px 17px;overflow-x:auto;margin:1.5em 0;
  font:13px/1.55 ui-monospace,"SF Mono",Menlo,Consolas,monospace}
pre code{background:none;padding:0;font-size:inherit}
pre.block{font-size:12.5px;line-height:1.5}
.math{background:var(--card);border:1px solid var(--line);border-left:3px solid var(--soft);
  border-radius:0 8px 8px 0;padding:13px 17px;margin:1.4em 0;overflow-x:auto;
  font:14px/1.7 ui-monospace,Menlo,monospace;color:var(--soft);white-space:pre-wrap}
.tw{overflow-x:auto;margin:1.5em 0}
table{border-collapse:collapse;width:100%;font-size:.9rem;
  font-family:system-ui,-apple-system,"Segoe UI",sans-serif}
th{background:var(--dim-bg);text-align:left;font-weight:650;
  padding:9px 12px;border-bottom:2px solid var(--line)}
td{padding:8px 12px;border-bottom:1px solid var(--line);vertical-align:top}
tbody tr:last-child td{border-bottom:none}
ul,ol{margin:0 0 1.15em;padding-left:1.45em}
li{margin:.35em 0}
li::marker{color:var(--mut)}
/* ---- figure ---- */
figure.dia{margin:2em 0;padding:20px 16px 14px;background:var(--card);
  border:1px solid var(--line);border-radius:11px}
figure.dia svg{width:100%;height:auto;display:block}
figcaption{margin-top:14px;padding-top:12px;border-top:1px solid var(--line);
  font-size:.855rem;line-height:1.55;color:var(--mut);
  font-family:system-ui,sans-serif}
svg text{font-family:system-ui,-apple-system,"Segoe UI",sans-serif}
svg .lbl{font-size:13px;font-weight:600;fill:var(--ink);text-anchor:middle}
svg .lbl-l{font-size:13px;font-weight:600;fill:var(--ink)}
svg .sub{font-size:10.5px;fill:var(--mut);text-anchor:middle}
svg .ann{font-size:11px;fill:var(--mut);text-anchor:middle}
svg .ann-l{font-size:11px;fill:var(--mut)}
svg .ann.sm,svg .sm{font-size:10px}
svg .ann.bad{fill:var(--bad);font-weight:600}
svg .hd{font-size:12px;font-weight:700;fill:var(--mut);text-anchor:middle;
  letter-spacing:.09em}
svg .mono-t{font-family:ui-monospace,Menlo,monospace;font-size:14px;
  fill:var(--ink);text-anchor:middle}
svg .b{stroke-width:1.5}
svg .b.acc{fill:var(--acc-bg);stroke:var(--acc)}
svg .b.warm{fill:var(--warm-bg);stroke:var(--warm)}
svg .b.soft{fill:var(--soft-bg);stroke:var(--soft)}
svg .b.dim{fill:var(--dim-bg);stroke:var(--line)}
svg .b.dead{fill:none;stroke:var(--line);stroke-dasharray:4 3}
svg .arr{stroke:var(--mut);stroke-width:1.6;fill:none}
svg .arr.thin{stroke-width:1.2}
svg .arr.off{stroke:var(--line);stroke-dasharray:4 3}
svg .arr.skip{stroke:var(--acc);stroke-width:1.8}
svg .arr.loop{stroke:var(--warm);stroke-width:1.5;stroke-dasharray:6 4}
svg .ahd{fill:var(--mut)}
svg .plus{fill:var(--card);stroke:var(--acc);stroke-width:1.8}
svg .sep{stroke:var(--line);stroke-width:1.5;stroke-dasharray:5 4}
svg .stack{fill:none;stroke:var(--acc);stroke-width:1.5;stroke-dasharray:6 4}
svg .cell{fill:var(--acc);stroke:var(--acc);stroke-width:1}
svg .grid{stroke:var(--line);stroke-width:0.6}
svg .axis{stroke:var(--mut);stroke-width:1.4}
svg .vecA{stroke:var(--acc);stroke-width:2.4}
svg .vecB{stroke:var(--warm);stroke-width:2.4}
svg .veclbl{font-size:12px;font-weight:600}
svg .veclbl.a{fill:var(--acc)}
svg .veclbl.b{fill:var(--warm)}
svg .proj{stroke:var(--mut);stroke-width:1.2;stroke-dasharray:4 3}
svg .bowl{fill:none;stroke:var(--soft);stroke-width:2.2}
svg .ball{fill:var(--acc)}
svg .ball.step{fill:var(--mut)}
svg .ball.min{fill:var(--warm);stroke:var(--warm)}
svg .grad-arrow{stroke:var(--warm);stroke-width:2}
svg .hi-t{fill:var(--warm);font-weight:600}
svg .spine{stroke:var(--acc);stroke-width:3.5;stroke-linecap:round}
svg .gpu{fill:none;stroke:var(--line);stroke-width:1.5}
svg .gpulbl{font-size:10px;fill:var(--mut);text-anchor:middle}
svg .tag{font-size:9.5px;fill:var(--mut);text-anchor:middle;font-style:italic}
svg .lay{stroke-width:.8}
svg .lay.full{fill:var(--acc-bg);stroke:var(--acc)}
svg .lay.slice{fill:var(--warm-bg);stroke:var(--warm);stroke-dasharray:3 2}
svg .lay.empty{fill:none;stroke:var(--line);stroke-dasharray:2 2}
svg .off-t{fill:var(--line);font-style:italic}
svg .hi{fill:var(--warm);font-weight:700}
svg .cellw{fill:var(--dim-bg);stroke:var(--line);stroke-width:1}
svg .cellt{font-size:12px;fill:var(--ink);text-anchor:middle;
  font-family:ui-monospace,Menlo,monospace}
/* ---- toc ---- */
nav.toc{background:var(--card);border:1px solid var(--line);border-radius:11px;
  padding:20px 24px;margin:0 0 40px;font-family:system-ui,sans-serif;font-size:.9rem}
nav.toc h2{font-size:.78rem;text-transform:uppercase;letter-spacing:.13em;
  color:var(--mut);border:none;margin:0 0 12px;padding:0}
nav.toc ol{list-style:none;padding:0;margin:0;
  columns:2;column-gap:30px}
nav.toc li{margin:.3em 0;break-inside:avoid}
nav.toc a{text-decoration:none;color:var(--ink)}
nav.toc a:hover{color:var(--acc);text-decoration:underline}
@media(max-width:640px){
  .wrap{padding:0 16px 70px}
  header.top{padding:40px 0 22px}
  header.top h1{font-size:1.85rem}
  h2{font-size:1.4rem}
  nav.toc ol{columns:1}
  body{font-size:15.5px}
  pre{font-size:11.5px;padding:12px}
}
@media print{
  body{background:#fff;font-size:10.5pt}
  nav.toc{break-after:page}
  h2{break-before:page;border-top:none}
  h2:first-of-type{break-before:avoid}
  figure.dia,pre,table{break-inside:avoid}
}
"""

TOC = '\n'.join(f'<li><a href="#{s}">{html.escape(re.sub(r"[*`]", "", t))}</a></li>'
                for s, t in toc)

DOC = f"""<!DOCTYPE html>
<html lang="it">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width,initial-scale=1">
<title>Come funziona davvero un LLM</title>
<style>{CSS}{COMP_CSS}{CSS_EXTRA}</style>
</head>
<body>
<div class="wrap">
<header class="top">
<h1>Come funziona davvero un LLM</h1>
<p class="sub">Guida passo passo, dalla costruzione all'inferenza</p>
</header>
<nav class="toc"><h2>Capitoli</h2><ol>{TOC}</ol></nav>
{CONTENT}
</div>
</body>
</html>"""

open(OUT, 'w').write(DOC)
print(f"scritto {OUT}  ({len(DOC)/1024:.0f} KB, {len(toc)} capitoli)")
