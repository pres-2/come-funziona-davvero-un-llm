#!/usr/bin/env python3
"""Converte la guida markdown in HTML con diagrammi SVG."""
import re, html, json

SRC = '/mnt/user-data/outputs/guida-llm-da-zero.md'
OUT = '/mnt/user-data/outputs/guida-llm.html'

# ---------------------------------------------------------------- SVG figures

def fig(inner, w, h, caption=None, vb=None):
    vb = vb or f"0 0 {w} {h}"
    cap = f'<figcaption>{caption}</figcaption>' if caption else ''
    return (f'<figure class="dia"><svg viewBox="{vb}" '
            f'xmlns="http://www.w3.org/2000/svg" role="img">{inner}</svg>{cap}</figure>')


def box(x, y, w, h, label, cls="b", sub=None, rx=6):
    t = f'<rect class="{cls}" x="{x}" y="{y}" width="{w}" height="{h}" rx="{rx}"/>'
    if sub:
        t += f'<text class="lbl" x="{x+w/2}" y="{y+h/2-6}">{label}</text>'
        t += f'<text class="sub" x="{x+w/2}" y="{y+h/2+12}">{sub}</text>'
    else:
        t += f'<text class="lbl" x="{x+w/2}" y="{y+h/2+5}">{label}</text>'
    return t


def arrow(x1, y1, x2, y2, label=None, dash=False):
    d = ' stroke-dasharray="5 4"' if dash else ''
    t = f'<line class="arr" x1="{x1}" y1="{y1}" x2="{x2}" y2="{y2}" marker-end="url(#ah)"{d}/>'
    if label:
        mx, my = (x1 + x2) / 2, (y1 + y2) / 2
        t += f'<text class="ann" x="{mx}" y="{my - 7}">{label}</text>'
    return t


DEFS = ('<defs><marker id="ah" viewBox="0 0 10 10" refX="9" refY="5" '
        'markerWidth="6" markerHeight="6" orient="auto-start-reverse">'
        '<path d="M0,0 L10,5 L0,10 z" class="ahd"/></marker></defs>')


# 1. scatola nera
F_BLACKBOX = fig(DEFS + ''.join([
    f'<text class="mono-t" x="105" y="88">"il gatto beve"</text>',
    f'<text class="ann" x="105" y="110">testo in ingresso</text>',
    arrow(200, 82, 258, 82),
    box(258, 48, 130, 70, 'LLM', 'b acc'),
    arrow(388, 82, 448, 82),
    f'<text class="mono-t" x="512" y="88">" latte"</text>',
    f'<text class="ann" x="512" y="110">un token</text>',
    f'<path class="arr loop" d="M 512 66 C 512 18, 105 18, 105 62" marker-end="url(#ah)"/>',
    f'<text class="ann" x="308" y="16">il token esce, si riattacca in fondo all\'input, e si ricomincia</text>',
]), 620, 126, 'Dall\'esterno un LLM fa una cosa sola: dato del testo, produce <em>un</em> token. Tutto il resto &#232; questo ciclo ripetuto.')


# 2. blocco transformer
def _transformer_block():
    """Il residuo e' una spina dorsale verticale continua; i sotto-moduli
    sono deviazioni laterali che tornano a sommarsi su di essa."""
    p = [DEFS]
    SP = 78          # x della spina dorsale
    BX, BW = 150, 200

    p.append(f'<text class="ann" x="{SP}" y="18">flusso residuo</text>')
    # spina dorsale continua, dietro a tutto
    p.append(f'<line class="spine" x1="{SP}" y1="26" x2="{SP}" y2="500"/>')

    def branch(y_out, y_in, title, sub, cls, hint):
        q = []
        # uscita laterale dalla spina
        q.append(f'<path class="arr" d="M {SP} {y_out} L {BX} {y_out}" marker-end="url(#ah)"/>')
        q.append(box(BX, y_out - 17, BW, 34, 'RMSNorm', 'b soft'))
        q.append(arrow(BX + BW/2, y_out + 17, BX + BW/2, y_out + 43))
        q.append(box(BX, y_out + 43, BW, 46, title, f'b {cls}', sub))
        # rientro sulla spina
        q.append(f'<path class="arr" d="M {BX} {y_in} L {SP + 15} {y_in}" marker-end="url(#ah)"/>')
        q.append(f'<path class="arr" d="M {BX + BW/2} {y_out + 89} L {BX + BW/2} {y_in} L {BX} {y_in}"/>')
        q.append(f'<circle class="plus" cx="{SP}" cy="{y_in}" r="14"/>')
        q.append(f'<text class="lbl" x="{SP}" y="{y_in + 6}">+</text>')
        q.append(f'<text class="ann-l sm" x="{BX + BW + 12}" y="{y_out + 70}">{hint}</text>')
        return ''.join(q)

    p.append(f'<text class="lbl-l" x="{SP - 62}" y="42">x</text>')
    p.append(branch(70, 190, 'Self-Attention', 'multi-head, causale', 'acc',
                    'i token si scambiano'))
    p.append(branch(280, 400, 'Feed-Forward', 'SwiGLU', 'warm',
                    'ogni token elabora'))
    p.append(f'<text class="lbl-l" x="{SP - 12}" y="524">output</text>')
    p.append(f'<text class="ann-l sm" x="{SP + 62}" y="{500}">la somma non cancella mai</text>')
    p.append(f'<text class="ann-l sm" x="{SP + 62}" y="{514}">quello che c\'era prima</text>')
    return ''.join(p)


F_BLOCK = fig(_transformer_block(), 470, 540,
              'Un blocco pre-norm. Il flusso residuo (a sinistra) non viene mai interrotto: ogni sotto-modulo vi <em>aggiunge</em> il proprio contributo.')


# 3. encoder-decoder
F_ENCDEC = fig(DEFS + ''.join([
    f'<text class="lbl-l" x="10" y="52">INPUT</text>',
    arrow(70, 47, 110, 47),
    box(110, 25, 210, 44, 'Encoder', 'b acc', 'bidirezionale'),
    f'<path class="arr" d="M 320 47 L 380 47 L 380 105" marker-end="url(#ah)"/>',
    f'<text class="ann" x="404" y="80">K, V</text>',
    box(110, 105, 210, 50, 'Decoder', 'b warm', 'causale + cross-attention'),
    f'<text class="ann" x="60" y="134">Q ↑</text>',
    arrow(110, 130, 70, 130),
    f'<text class="lbl-l" x="10" y="135">OUTPUT</text>',
]), 460, 175, 'L\'encoder legge senza vincoli causali; il decoder genera in autoregressione attingendo alle sue rappresentazioni.')


# 4. mixture of experts
def _moe():
    p = [DEFS]
    p.append(f'<text class="lbl" x="230" y="20">token</text>')
    p.append(arrow(230, 28, 230, 50))
    p.append(box(160, 50, 140, 36, 'Router', 'b soft'))
    p.append(f'<text class="ann" x="380" y="72">punteggi sui 64 esperti</text>')
    xs = [30, 130, 230, 330, 430]
    act = {1, 3}
    names = ['E&#8321;', 'E&#8327;', '…', 'E&#8322;&#8323;', 'E&#8326;&#8324;']
    for i, x in enumerate(xs):
        on = i in act
        p.append(f'<path class="arr{"" if on else " off"}" d="M 230 86 L {x+40} 122" marker-end="url(#ah)"/>')
        p.append(box(x, 122, 80, 40, names[i], 'b ' + ('acc' if on else 'dim')))
        if on:
            p.append(f'<path class="arr" d="M {x+40} 162 L 230 198" marker-end="url(#ah)"/>')
    p.append(f'<text class="lbl" x="230" y="216">somma pesata</text>')
    p.append(f'<text class="ann" x="230" y="244">2 esperti attivi su 64 &#8212; il calcolo &#232; quello di un modello 32&#215; pi&#249; piccolo</text>')
    return ''.join(p)

F_MOE = fig(_moe(), 520, 258,
            'Mixture of Experts: molti parametri in memoria, pochi attivi per token.')


# 5. prefill vs decode
def _prefill():
    p = [DEFS]
    p.append('<text class="hd" x="140" y="20">PREFILL</text>')
    p.append('<text class="hd" x="430" y="20">DECODE</text>')
    # prefill: tutti insieme
    for i, t in enumerate(['il', 'gatto', 'beve']):
        p.append(box(50 + i * 72, 40, 62, 32, t, 'b acc'))
        p.append(arrow(81 + i * 72, 72, 81 + i * 72, 96))
    p.append('<rect class="b soft" x="50" y="96" width="206" height="30" rx="6"/>')
    p.append('<text class="lbl" x="153" y="116">un solo forward pass</text>')
    p.append('<text class="ann" x="153" y="150">tutti i token in parallelo</text>')
    p.append('<text class="ann sm" x="153" y="170">compute-bound &#183; GPU satura</text>')
    # decode: sequenziale
    for i in range(3):
        x = 330 + i * 78
        p.append(box(x, 40, 62, 32, ['latte', ',', 'poi'][i], 'b warm'))
        if i < 2:
            p.append(arrow(x + 62, 56, x + 78, 56))
    p.append('<text class="ann" x="447" y="150">uno alla volta, in sequenza</text>')
    p.append('<text class="ann sm" x="447" y="170">memory-bound &#183; GPU al 2%</text>')
    p.append('<line class="sep" x1="290" y1="10" x2="290" y2="180"/>')
    return ''.join(p)

F_PREFILL = fig(_prefill(), 600, 190,
                'Due regimi opposti. Il prefill è limitato dai FLOP, il decode dalla banda di memoria — da qui quasi tutte le scelte di ottimizzazione e prezzo.')


# 6. test-time compute tree
def _ttc():
    p = [DEFS]
    p.append(box(200, 10, 200, 34, 'TEST-TIME COMPUTE', 'b acc'))
    p.append('<path class="arr" d="M 300 44 L 300 60 L 150 60 L 150 82" marker-end="url(#ah)"/>')
    p.append('<path class="arr" d="M 300 44 L 300 60 L 450 60 L 450 82" marker-end="url(#ah)"/>')
    p.append(box(40, 82, 220, 46, 'Ricerca con verificatori', 'b soft', 'output-focused'))
    p.append(box(340, 82, 220, 46, 'Modifica distribuzione', 'b soft', 'input-focused'))
    for x, lbl in [(45, 'maggioranza'), (150, 'Best-of-N'), (255, 'MCTS')]:
        p.append(f'<path class="arr thin" d="M 150 128 L {x+45} 152" marker-end="url(#ah)"/>')
        p.append(box(x, 152, 90, 30, lbl, 'b dim', rx=4))
    for x, lbl in [(355, 'prompting'), (475, 'STaR / RL')]:
        p.append(f'<path class="arr thin" d="M 450 128 L {x+50} 152" marker-end="url(#ah)"/>')
        p.append(box(x, 152, 100, 30, lbl, 'b dim', rx=4))
    return ''.join(p)

F_TTC = fig(_ttc(), 600, 196,
            'Le due famiglie di tecniche: filtrare a valle, oppure spostare il modello a monte.')


# 7. beam search con PRM
def _beam():
    p = [DEFS]
    p.append(box(215, 8, 110, 30, 'problema', 'b acc', rx=4))
    lvl1 = [(40, '0.9', True), (215, '0.4', False), (390, '0.8', True)]
    for x, sc, keep in lvl1:
        p.append(f'<path class="arr{"" if keep else " off"}" d="M 270 38 L {x+55} 68" marker-end="url(#ah)"/>')
        p.append(box(x, 68, 110, 36, 'passo 1', 'b ' + ('acc' if keep else 'dead'), f'PRM {sc}'))
    p.append('<text class="ann bad" x="270" y="120">&#10005; potato dal PRM</text>')
    lvl2 = [(0, '0.7', True), (110, '0.9', True), (350, '0.3', False), (460, '0.85', True)]
    for x, sc, keep in lvl2:
        src = 95 if x < 200 else 445
        p.append(f'<path class="arr{"" if keep else " off"}" d="M {src} 104 L {x+52} 136" marker-end="url(#ah)"/>')
        p.append(box(x, 136, 104, 36, 'passo 2', 'b ' + ('acc' if keep else 'dead'), f'PRM {sc}'))
    return ''.join(p)

F_BEAM = fig(_beam(), 570, 184,
             'Beam search guidata da un Process Reward Model: i rami deboli si abbandonano subito, senza sprecare calcolo fino alla risposta finale.')


# 8. parallelismo
def _par():
    """Ogni riga mostra COSA finisce su ciascuna GPU: e' li' che sta
    la differenza fra i tre parallelismi."""
    p = [DEFS]
    GX, GW, GH = 210, 74, 56
    gap = 84

    def gpus(y, painter):
        q = []
        for j in range(3):
            x = GX + j * gap
            q.append(f'<rect class="gpu" x="{x}" y="{y}" width="{GW}" height="{GH}" rx="5"/>')
            q.append(f'<text class="gpulbl" x="{x + GW/2}" y="{y + GH + 13}">GPU {j}</text>')
            q.append(painter(x, y, j))
        return ''.join(q)

    # --- DP: modello intero replicato, dati diversi
    y = 26
    p.append(f'<text class="hd sm" x="95" y="{y+18}">DATA PARALLEL</text>')
    p.append(f'<text class="ann-l sm" x="10" y="{y+38}">modello replicato</text>')
    p.append(f'<text class="ann-l sm" x="10" y="{y+52}">batch diversi</text>')
    def dp(x, yy, j):
        r = []
        for k in range(6):
            r.append(f'<rect class="lay full" x="{x+8}" y="{yy+5+k*8}" width="{GW-16}" height="5.5" rx="1.5"/>')
        r.append(f'<text class="tag" x="{x+GW/2}" y="{yy-6}">dati {chr(65+j)}</text>')
        return ''.join(r)
    p.append(gpus(y, dp))
    p.append(f'<text class="ann-l sm" x="{GX+3*gap+6}" y="{y+34}">all-reduce dei</text>')
    p.append(f'<text class="ann-l sm" x="{GX+3*gap+6}" y="{y+48}">gradienti</text>')

    # --- TP: ogni strato spezzato in verticale
    y = 132
    p.append(f'<text class="hd sm" x="95" y="{y+18}">TENSOR PARALLEL</text>')
    p.append(f'<text class="ann-l sm" x="10" y="{y+38}">ogni matrice</text>')
    p.append(f'<text class="ann-l sm" x="10" y="{y+52}">spezzata in 3</text>')
    def tp(x, yy, j):
        r = []
        for k in range(6):
            r.append(f'<rect class="lay slice" x="{x+8}" y="{yy+5+k*8}" width="{GW-16}" height="5.5" rx="1.5"/>')
        return ''.join(r)
    p.append(gpus(y, tp))
    p.append(f'<text class="ann-l sm" x="{GX+3*gap+6}" y="{y+34}">all-reduce a</text>')
    p.append(f'<text class="ann-l sm" x="{GX+3*gap+6}" y="{y+48}">ogni strato</text>')

    # --- PP: strati diversi su GPU diverse
    y = 238
    p.append(f'<text class="hd sm" x="95" y="{y+18}">PIPELINE PARALLEL</text>')
    p.append(f'<text class="ann-l sm" x="10" y="{y+38}">strati diversi</text>')
    p.append(f'<text class="ann-l sm" x="10" y="{y+52}">su GPU diverse</text>')
    def pp(x, yy, j):
        # 6 strati distribuiti: GPU0 -> 0,1 | GPU1 -> 2,3 | GPU2 -> 4,5
        r = []
        for k in range(6):
            cls = 'lay full' if k // 2 == j else 'lay empty'
            r.append(f'<rect class="{cls}" x="{x+8}" y="{yy+5+k*8}" width="{GW-16}" height="5.5" rx="1.5"/>')
        if j < 2:
            r.append(f'<path class="arr thin" d="M {x+GW} {yy+GH/2} L {x+gap-2} {yy+GH/2}" marker-end="url(#ah)"/>')
        return ''.join(r)
    p.append(gpus(y, pp))
    p.append(f'<text class="ann-l sm" x="{GX+3*gap+6}" y="{y+34}">solo attivazioni</text>')
    p.append(f'<text class="ann-l sm" x="{GX+3*gap+6}" y="{y+48}">al confine</text>')

    # legenda
    p.append(f'<rect class="lay full" x="212" y="322" width="26" height="8" rx="2"/>')
    p.append(f'<text class="ann-l sm" x="244" y="330">strato intero</text>')
    p.append(f'<rect class="lay slice" x="336" y="322" width="26" height="8" rx="2"/>')
    p.append(f'<text class="ann-l sm" x="368" y="330">frammento di strato</text>')
    p.append(f'<rect class="lay empty" x="490" y="322" width="26" height="8" rx="2"/>')
    p.append(f'<text class="ann-l sm" x="522" y="330">assente</text>')
    return ''.join(p)


F_PAR = fig(_par(), 620, 342,
            'I tre parallelismi principali. Regola pratica: TP dove la banda è massima, PP dove è minima, DP per il resto.')


# 9. pipeline flow completo
def _flow():
    p = [DEFS]
    steps = [('TESTO', 'soft'), ('ID interi', 'dim'), ('vettori [T,d]', 'dim'),
             ('+ posizione (RoPE)', 'dim')]
    y = 8
    for t, c in steps:
        p.append(box(120, y, 200, 32, t, f'b {c}', rx=5))
        y += 32
        p.append(arrow(220, y, 220, y + 14))
        y += 14
    p.append('<rect class="stack" x="60" y="192" width="320" height="96" rx="8"/>')
    p.append('<text class="hd sm" x="220" y="212">&#215; N blocchi</text>')
    p.append(box(80, 222, 280, 26, 'attention  →  + residuo', 'b acc', rx=4))
    p.append(box(80, 254, 280, 26, 'feed-forward  →  + residuo', 'b warm', rx=4))
    y = 288
    p.append(arrow(220, y, 220, y + 14))
    y += 14
    for t, c in [('LOGIT [V]', 'dim'), ('softmax + temperature', 'dim'),
                 ('PROBABILITÀ', 'dim'), ('un token', 'acc')]:
        p.append(box(120, y, 200, 32, t, f'b {c}', rx=5))
        y += 32
        if t != 'un token':
            p.append(arrow(220, y, 220, y + 14))
            y += 14
    p.append(f'<path class="arr loop" d="M 320 {y-16} C 420 {y-16}, 420 24, 324 24" marker-end="url(#ah)"/>')
    p.append(f'<text class="ann" x="432" y="{(y)/2}">autoregressione</text>')
    return ''.join(p)

F_FLOW = fig(_flow(), 500, 470, 'Il percorso completo, dall\'inizio alla fine e ritorno.')


# 10. attention weights heat strip (worked example)
F_ATTN = fig(DEFS + ''.join([
    '<text class="hd sm" x="230" y="16">pesi di attention del token "beve"</text>',
] + [
    (lambda x, w, t: (
        f'<rect class="cell" x="{x}" y="32" width="120" height="46" rx="5" '
        f'fill-opacity="{0.12 + w * 0.8:.2f}"/>'
        f'<text class="lbl" x="{x+60}" y="52">{t}</text>'
        f'<text class="sub" x="{x+60}" y="70">{w:.3f}</text>'))(60 + i * 132, w, t)
    for i, (t, w) in enumerate([('il', 0.285), ('gatto', 0.234), ('beve', 0.481)])
] + [
    '<text class="ann" x="230" y="102">somma = 1.000 &#183; il colore &#232; proporzionale al peso</text>'
]), 460, 116, 'Il token "beve" distribuisce la sua attenzione: quasi metà su sé stesso, il resto sul soggetto e sull\'articolo.')



# 11. tokenizzazione BPE: griglia composizionale
def _bpe():
    """Griglia: radici in riga, desinenze in colonna, parole nelle celle."""
    p = [DEFS]
    roots = ['&#9251;gatt', '&#9251;cagn']
    sufs = ['o', 'a', 'ino']
    words = [['&#9251;gatto', '&#9251;gatta', '&#9251;gattino'],
             ['&#9251;cagno', '&#9251;cagna', '&#9251;cagnino']]
    X0, Y0, CW, CH = 150, 62, 128, 40

    p.append('<text class="ann" x="78" y="34">radici</text>')
    p.append('<text class="ann" x="{}" y="34">desinenze</text>'.format(X0 + 1.5 * CW))
    # intestazioni desinenze
    for j, sf in enumerate(sufs):
        p.append(box(X0 + j * CW + 14, 42, CW - 28, 26, sf, 'b warm', rx=4))
    # righe
    for i, r_ in enumerate(roots):
        y = Y0 + 22 + i * CH
        p.append(box(16, y, 116, 30, r_, 'b acc', rx=4))
        for j in range(3):
            x = X0 + j * CW + 8
            p.append(f'<rect class="cellw" x="{x}" y="{y}" width="{CW-16}" height="30" rx="4"/>')
            p.append(f'<text class="cellt" x="{x + (CW-16)/2}" y="{y+20}">{words[i][j]}</text>')
    p.append('<text class="ann" x="290" y="176">5 token nel vocabolario  &#8594;  6 parole (e altre: &#9251;gattina, &#9251;cagnetto&#8230;)</text>')
    p.append('<text class="ann" x="290" y="194">con parole intere ne servirebbero 6, e ogni forma nuova sarebbe fuori vocabolario</text>')
    return ''.join(p)

F_BPE = fig(_bpe(), 580, 206,
            'Perch&#233; i sotto-token: la morfologia diventa composizionale. Il modello non impara &#8220;gattino&#8221; da zero &#8212; conosce gi&#224; la radice e sa cosa fa il suffisso.')


# 12. MoE versione compatta (per il cap 0, 4 esperti)
def _moe4():
    p = [DEFS]
    p.append('<text class="lbl" x="250" y="18">x = [0.888, -0.129, 0.379, 0.314]</text>')
    p.append('<text class="ann" x="250" y="34">"soggetto animale + azione + contesto cibo"</text>')
    p.append(arrow(250, 42, 250, 60))
    p.append(box(180, 60, 140, 32, 'Router', 'b soft'))
    names = ['animali', 'azioni', 'cibo', 'morfologia']
    scores = ['0.226', '0.100', '0.513', '0.161']
    act = {0, 2}
    for i in range(4):
        x = 20 + i * 122
        on = i in act
        p.append(f'<path class="arr{"" if on else " off"}" d="M 250 92 L {x+52} 126" marker-end="url(#ah)"/>')
        p.append(f'<text class="ann sm" x="{x+52}" y="118">{scores[i]}</text>')
        p.append(box(x, 126, 104, 44, f'E{i}', 'b ' + ('acc' if on else 'dim'), names[i]))
        if on:
            p.append(f'<path class="arr" d="M {x+52} 170 L 250 204" marker-end="url(#ah)"/>')
        else:
            p.append(f'<text class="ann sm off-t" x="{x+52}" y="188">non eseguito</text>')
    p.append('<text class="lbl" x="250" y="222">combina: 0.694&#183;E&#8322; + 0.306&#183;E&#8320;</text>')
    p.append('<text class="ann" x="250" y="244">&#8594; [0.092, -0.015, <tspan class="hi">0.486</tspan>, 0.035]   &#8212; scrive sulla dimensione CIBO</text>')
    return ''.join(p)

F_MOE4 = fig(_moe4(), 500, 256,
             'Il router legge il contesto e accende 2 esperti su 4. Gli altri due non vengono nemmeno eseguiti: met&#224; dei parametri del FFN resta spenta per questo token.')



# 13. vettori come frecce nel piano
def _vectors2d():
    p = [DEFS]
    ox, oy = 70, 260   # origine
    scale = 38
    def pt(x, y): return (ox + x*scale, oy - y*scale)
    # griglia leggera
    for gx in range(0, 6):
        x1, y1 = pt(gx, 0); x2, y2 = pt(gx, 5.2)
        p.append(f'<line class="grid" x1="{x1}" y1="{oy}" x2="{x1}" y2="{oy-5.2*scale}"/>')
    for gy in range(0, 6):
        y = oy - gy*scale
        p.append(f'<line class="grid" x1="{ox}" y1="{y}" x2="{ox+5.2*scale}" y2="{y}"/>')
    # assi
    p.append(f'<line class="axis" x1="{ox}" y1="{oy}" x2="{ox+5.2*scale}" y2="{oy}" marker-end="url(#ah)"/>')
    p.append(f'<line class="axis" x1="{ox}" y1="{oy}" x2="{ox}" y2="{oy-5.2*scale}" marker-end="url(#ah)"/>')
    # vettore a = (4,3)
    ax, ay = pt(4, 3)
    p.append(f'<line class="vecA" x1="{ox}" y1="{oy}" x2="{ax}" y2="{ay}" marker-end="url(#ah)"/>')
    p.append(f'<text class="veclbl a" x="{ax+10}" y="{ay-4}">a = (4, 3)</text>')
    # vettore b = (1,0)
    bx, by = pt(1, 0)
    p.append(f'<line class="vecB" x1="{ox}" y1="{oy}" x2="{bx}" y2="{by}" marker-end="url(#ah)"/>')
    p.append(f'<text class="veclbl b" x="{bx-6}" y="{by+20}">b = (1, 0)</text>')
    # proiezione tratteggiata di a su asse x (= su b)
    px, py = pt(4, 0)
    p.append(f'<line class="proj" x1="{ax}" y1="{ay}" x2="{px}" y2="{py}"/>')
    p.append(f'<text class="ann" x="{(ox+px)/2}" y="{oy+18}">proiezione di a su b = 4</text>')
    # angolo
    p.append(f'<text class="ann" x="{ox+58}" y="{oy-20}">&#952; &#8776; 36.9&deg;</text>')
    return ''.join(p)

F_VECTORS2D = fig(_vectors2d(), 480, 300,
    'Il vettore a = (4, 3) come freccia dall&rsquo;origine. Il prodotto scalare a&middot;b misura quanto a si proietta lungo la direzione di b &mdash; qui b ha lunghezza 1, quindi la proiezione (tratteggiata) si legge direttamente: 4.')


# 14. discesa del gradiente come una valle
def _gradient_bowl():
    p = [DEFS]
    W, H = 480, 220
    cx = W / 2
    # parabola come "valle" della loss
    import math as _m
    pts = []
    for i in range(0, 101):
        x = -1.0 + 2.0 * i / 100
        y = x * x
        px = cx + x * 170
        py = 195 - y * 150
        pts.append(f"{px:.1f},{py:.1f}")
    path = "M " + " L ".join(pts)
    p.append(f'<path class="bowl" d="{path}"/>')
    p.append(f'<line class="axis" x1="20" y1="195" x2="{W-20}" y2="195"/>')
    p.append(f'<text class="ann-l sm" x="{W-90}" y="212">peso w</text>')
    p.append(f'<text class="ann-l sm" x="24" y="30">loss L(w)</text>')
    # palla di partenza
    x0 = -0.72
    bx0 = cx + x0*170; by0 = 195 - (x0*x0)*150
    p.append(f'<circle class="ball" cx="{bx0}" cy="{by0}" r="7"/>')
    p.append(f'<text class="ann sm" x="{bx0-10}" y="{by0-14}">partenza</text>')
    # gradiente (tangente, pendenza negativa dalla parte sx quindi si scende verso dx)
    slope = 2*x0
    tx = bx0 + 60; ty = by0 - slope*60*150/170
    p.append(f'<line class="grad-arrow" x1="{bx0}" y1="{by0}" x2="{tx}" y2="{ty}" marker-end="url(#ah)"/>')
    p.append(f'<text class="ann sm hi-t" x="{tx+8}" y="{ty}">&minus;gradiente</text>')
    # passi verso il minimo
    for i, xi in enumerate([-0.72, -0.5, -0.32, -0.18, -0.08]):
        bx = cx + xi*170; by = 195 - (xi*xi)*150
        op = 0.35 + 0.65*i/4
        p.append(f'<circle class="ball step" cx="{bx}" cy="{by}" r="4" opacity="{op:.2f}"/>')
    p.append(f'<circle class="ball min" cx="{cx}" cy="195" r="6"/>')
    p.append(f'<text class="ann sm" x="{cx}" y="212">minimo</text>')
    return ''.join(p)

F_GRADIENT_BOWL = fig(_gradient_bowl(), 480, 224,
    'La discesa del gradiente: a ogni passo ci si muove nella direzione <b>opposta</b> al gradiente (che punta in salita), verso il minimo della loss. Ogni pallino è un aggiornamento dei pesi.')


FIGS = {
    'BLACKBOX': F_BLACKBOX, 'BLOCK': F_BLOCK, 'ENCDEC': F_ENCDEC, 'MOE': F_MOE,
    'PREFILL': F_PREFILL, 'TTC': F_TTC, 'BEAM': F_BEAM, 'PAR': F_PAR,
    'FLOW': F_FLOW, 'ATTN': F_ATTN, 'BPE': F_BPE, 'MOE4': F_MOE4,
    'VECTORS2D': F_VECTORS2D, 'GRADIENT_BOWL': F_GRADIENT_BOWL,
}
