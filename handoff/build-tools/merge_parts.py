#!/usr/bin/env python3
"""Fonde i capitoli in un numero ridotto di file, raggruppati per Parte."""
import re, os

SRC = '/home/claude/repo_build/chapters'
OUT = '/home/claude/repo_build/parts'
os.makedirs(OUT, exist_ok=True)

def load(fname):
    text = open(f'{SRC}/{fname}').read()
    # rimuovi la riga di nav + il separatore iniziale (li rimettiamo una sola
    # volta in cima al file fuso)
    text = re.sub(r'^\[← Indice\]\(\.\./README\.md\)\n\n---\n\n', '', text)
    return text.rstrip() + '\n'

GROUPS = [
    ('00-prerequisiti-matematici.md',
     'Parte 0 — Prerequisiti matematici', None,
     ['00-prerequisiti-matematici.md']),

    ('01-dai-token-allattention.md',
     'Parte I.A — Dai token all\'attention',
     'Tokenizzazione, embedding, posizione e self-attention: come un testo diventa numeri e come i token comunicano fra loro.',
     ['01-lidea-di-fondo.md',
      '02-i-dati-cosa-serve-e-in-che-proporzioni.md',
      '03-tokenizzazione-dal-testo-ai-numeri.md',
      '04-embedding-dai-numeri-allo-spazio-semantico.md',
      '05-posizione-dire-al-modello-dove-si-trova-ogni-parola.md',
      '06-self-attention-far-comunicare-i-token.md']),

    ('02-dal-residuo-alladdestramento.md',
     'Parte I.B — Dal residuo all\'addestramento',
     'Il resto del blocco Transformer (residui, feed-forward, MoE), l\'uscita, il campionamento, e come tutto questo viene addestrato.',
     ['07-connessioni-residue-e-normalizzazione.md',
      '08-il-feed-forward-dove-sta-la-conoscenza.md',
      '09-il-blocco-transformer-mettere-tutto-insieme.md',
      '10-luscita-dal-vettore-alla-parola.md',
      '11-il-campionamento-scegliere-il-token.md',
      '12-addestramento-come-il-modello-impara.md']),

    ('03-perche-e-fatto-cosi.md',
     'Parte II — Perché è fatto così',
     'Le scelte architetturali e le alternative, il conto esatto di parametri e FLOP, e la matematica dell\'addestramento per esteso.',
     ['13-le-scelte-architetturali-e-le-alternative.md',
      '14-il-conto-esatto-dimensioni-parametri-flop.md',
      '15-la-matematica-delladdestramento-per-esteso.md']),

    ('04-dal-modello-allassistente.md',
     'Parte III — Dal modello all\'assistente',
     'SFT e RLHF, e i modelli di ragionamento (test-time compute, DeepSeek-R1, GRPO).',
     ['16-dopo-il-pre-training-sft-e-rlhf.md',
      '17-i-reasoning-model-ragionare-al-momento-dellinferenza.md']),

    ('05-far-girare-il-modello.md',
     'Parte IV — Far girare il modello',
     'Inferenza (prefill/decode), le ottimizzazioni pratiche, e l\'infrastruttura hardware e distribuita.',
     ['18-inferenza-cosa-succede-quando-scrivi-un-prompt.md',
      '19-ottimizzazioni-pratiche-dellinferenza.md',
      '20-infrastruttura-lhardware-e-il-calcolo-distribuito.md']),

    ('06-domande-difficili-e-codice.md',
     'Parte V.A — Domande difficili e codice',
     '~25 domande tecniche difficili, e l\'implementazione: da GPT-2 minimo al modello moderno con RoPE/GQA/SwiGLU.',
     ['21-le-domande-difficili.md',
      '22-codice-dal-minimo-al-moderno.md']),

    ('07-valutazione-limiti-e-glossario.md',
     'Parte V.B — Valutazione, limiti e glossario',
     'Come si valuta un modello, cosa un LLM non può fare, il glossario, e il quadro riassuntivo finale.',
     ['23-valutare-un-modello-cosa-si-misura-e-cosa-sfugge.md',
      '24-cosa-un-llm-non-puo-fare-e-perche.md',
      '25-glossario.md',
      '99-quadro-in-una-pagina.md']),
]


def extract_h2_titles(text):
    return re.findall(r'^## (.+)$', text, re.M)


def slug(t):
    t = re.sub(r'[^\w\s-]', '', t.lower())
    return re.sub(r'[\s_]+', '-', t).strip('-')


manifest = []
for out_fname, part_title, intro, files in GROUPS:
    pieces = [load(f) for f in files]
    all_titles = []
    for p in pieces:
        all_titles.extend(extract_h2_titles(p))

    nav = '[← Indice](../README.md)\n\n---\n\n'
    header = f'# {part_title}\n\n'
    if intro:
        header += intro + '\n\n'

    if len(all_titles) > 1:
        mini_toc = '**In questo file:**\n\n' + '\n'.join(
            f'- [{t}](#{slug(t)})' for t in all_titles) + '\n\n---\n\n'
    else:
        mini_toc = ''

    body = ('\n\n---\n\n'.join(p.strip() for p in pieces)) + '\n'
    full = nav + header + mini_toc + body

    open(f'{OUT}/{out_fname}', 'w').write(full)
    manifest.append((out_fname, part_title, all_titles))
    print(f'{out_fname:45s} {len(full.split()):5d} parole  ({len(files)} capitoli)')

import json
json.dump(manifest, open('/home/claude/parts_manifest.json', 'w'),
           ensure_ascii=False, indent=2)
print(f'\ntotale file: {len(GROUPS)}')
