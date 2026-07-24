#!/usr/bin/env python3
"""Divide guida-llm-da-zero.md in un file per capitolo, sostituendo
@@BLK:...@@ con markdown e @@FIG:...@@ con riferimenti alle immagini SVG.
"""
import re, os, sys, json, unicodedata

sys.path.insert(0, '/home/claude')
import components_md as cmd
import blocks_md_gen as bm
import overrides_md as ov

SRC = '/mnt/user-data/outputs/guida-llm-da-zero.md'
OUT = '/home/claude/repo_build'
CHAPTERS_DIR = f'{OUT}/chapters'
os.makedirs(CHAPTERS_DIR, exist_ok=True)

B = {k: cmd.final_cleanup(v) for k, v in bm.B.items() if v is not None}
B.update(ov.OVERRIDES)

FIG_MANIFEST = json.load(open('/home/claude/fig_manifest.json'))


def slugify(t):
    t = unicodedata.normalize('NFKD', t).encode('ascii', 'ignore').decode()
    t = t.lower()
    t = re.sub(r'[^\w\s-]', '', t)
    t = re.sub(r'[\s_]+', '-', t).strip('-')
    return t


def resolve_markers(text, depth_prefix='..'):
    def blk_sub(m):
        key = m.group(1)
        if key not in B:
            return f'\n> ⚠️ blocco mancante: {key}\n'
        return '\n' + B[key] + '\n'

    def fig_sub(m):
        key = m.group(1)
        if key not in FIG_MANIFEST:
            return f'\n> ⚠️ figura mancante: {key}\n'
        fname, cap = FIG_MANIFEST[key]
        alt = cap.replace('"', "'")[:200] if cap else key
        img = f'\n![{alt}]({depth_prefix}/assets/diagrams/{fname})\n'
        if cap:
            img += f'\n*{cap}*\n'
        return img

    text = re.sub(r'@@BLK:(\w+)@@', blk_sub, text)
    text = re.sub(r'@@FIG:(\w+)@@', fig_sub, text)
    return text


# ---------------------------------------------------------------- split
raw = open(SRC).read()

# separa l'intestazione (titolo + indice) dal primo capitolo vero
first_chapter_pos = raw.index('## 0. Prerequisiti matematici')
header = raw[:first_chapter_pos]
body = raw[first_chapter_pos:]

# trova tutte le sezioni di livello 2 "## N. Titolo" (N puo' essere 0-25)
# e anche l'appendice finale "## Il quadro in una pagina"
pattern = re.compile(r'^## (\d+)\.\s+(.+)$|^## (Il quadro in una pagina)$', re.M)
matches = list(pattern.finditer(body))

chapters = []
for i, m in enumerate(matches):
    start = m.start()
    end = matches[i + 1].start() if i + 1 < len(matches) else len(body)
    content = body[start:end].rstrip() + '\n'
    if m.group(3):
        num, title = 'X', 'Il quadro in una pagina'
    else:
        num, title = m.group(1), m.group(2).strip()
    chapters.append((num, title, content))

print(f"capitoli trovati: {len(chapters)}")

TOC_LINES = []
for num, title, content in chapters:
    if num == 'X':
        fname = '99-quadro-in-una-pagina.md'
        display = 'Il quadro in una pagina'
    else:
        n = int(num)
        fname = f'{n:02d}-{slugify(title)}.md'
        display = f'{n}. {title}'

    resolved = resolve_markers(content, depth_prefix='..')
    # ogni capitolo ha un piccolo header di navigazione
    nav = f'[← Indice](../README.md)\n\n---\n\n'
    out_text = nav + resolved
    open(f'{CHAPTERS_DIR}/{fname}', 'w').write(out_text)
    TOC_LINES.append((fname, display))

print(f"scritti {len(TOC_LINES)} file capitolo")
for f, d in TOC_LINES:
    print(f'  {f:50s} {d}')

json.dump(TOC_LINES, open('/home/claude/toc.json', 'w'), ensure_ascii=False, indent=2)
