#!/usr/bin/env python3
"""Blocchi HTML che sostituiscono i diagrammi ASCII della guida.
Chiave = marcatore @@BLK:nome@@ ; valore = HTML."""
import sys
sys.path.insert(0, '/home/claude')
from components import (panel, vectable, bars, flow, steps, matrix, kv,
                        calc, stack, legend)

B = {}

# ================================================================ CAP 0
B['BPE_MERGE'] = panel(
    steps([
        ('l o w &nbsp; l o w e r &nbsp; l o w e s t', 'corpus iniziale: singoli caratteri'),
        ('lo w &nbsp; lo w e r &nbsp; lo w e s t', 'fondi "l"+"o" &rarr; <b>lo</b>', 'soft'),
        ('low &nbsp; low e r &nbsp; low e s t', 'fondi "lo"+"w" &rarr; <b>low</b>', 'acc'),
        ('&hellip; e cos&igrave; via, fino alla dimensione voluta', None, 'dash'),
    ]),
    cap='BPE fonde ripetutamente la coppia adiacente pi&ugrave; frequente. Le parole comuni finiscono per essere un solo token, quelle rare restano scomposte in pezzi riutilizzabili.')

B['BPE_COMPOSE'] = panel(
    '<div class="cgrid">' + ''.join(
        f'<div class="cg-item"><code>{a}</code> + <code>{b}</code>'
        f'<span class="cg-ar">&rarr;</span><b>{c}</b></div>'
        for a, b, c in [
            ('␣gatt', 'o', ' gatto'), ('␣gatt', 'a', ' gatta'),
            ('␣gatt', 'ino', ' gattino'), ('␣cagn', 'o', ' cagno'),
            ('␣bev', 'e', ' beve'), ('␣latt', 'e', ' latte'),
        ]) + '</div>',
    cap='Il modello non impara &laquo;gattino&raquo; da zero: conosce gi&agrave; la radice e sa cosa fa il suffisso.')

B['TOKENIZE'] = panel(
    flow([('&lt;bos&gt;', 'id 0', 'soft'), ('il', 'id 1', 'acc'),
          ('␣gatt', 'id 2', 'acc'), ('o', 'id 3', 'warm'),
          ('␣bev', 'id 4', 'acc')]) +
    '<div class="mnote"><b>T = 5 token</b> per 3 parole e 13 caratteri &mdash; '
    'in italiano il rapporto &egrave; peggiore che in inglese</div>',
    cap='Le radici (verde) portano il significato, le desinenze (ambra) la morfologia.')

_EMB = [
    ('&lt;bos&gt;', '0.0', '0.0', '0.0', '0.0', ''),
    ('il', '0.2', '0.1', '0.0', '0.6', ''),
    ('␣gatt', '0.9', '-0.1', '0.0', '0.1', 'animale'),
    ('o', '0.0', '0.0', '0.0', '0.9', 'pura morfologia'),
    ('␣bev', '-0.2', '0.9', '0.3', '-0.1', 'azione, un po&rsquo; di cibo'),
    ('e', '0.0', '0.0', '0.0', '0.8', ''),
    ('␣latt', '0.1', '0.0', '0.9', '0.2', 'cibo'),
    ('␣pan', '0.0', '0.0', '0.8', '0.3', 'cibo'),
    ('␣cagn', '0.8', '-0.2', '0.0', '0.1', 'animale'),
    ('a', '0.0', '0.0', '0.0', '0.7', ''),
    ('ino', '0.1', '0.0', '0.0', '0.5', ''),
    ('&lt;eos&gt;', '0.0', '0.0', '0.0', '0.0', ''),
]
B['EMB_TABLE'] = panel(
    vectable([[r[0], r[1], r[2], r[3], r[4],
               f'<span class="dimnote">{r[5]}</span>' if r[5] else '']
              for r in _EMB],
             head=['token', 'dim0', 'dim1', 'dim2', 'dim3', ''],
             hi={2, 4, 6}) +
    '<div class="mnote">dim0 = <i>animale</i> &middot; dim1 = <i>azione</i> &middot; '
    'dim2 = <i>cibo</i> &middot; dim3 = <i>morfologia</i></div>',
    cap='In un modello reale le dimensioni <b>non</b> hanno significati puliti come questi: le feature sono sovrapposte su direzioni quasi ortogonali.')

B['COSINE'] = panel(
    bars([('␣gatt &middot; ␣cagn', 0.991, '<span class="bnote">due animali</span>'),
          ('␣latt &middot; ␣pan', 0.984, '<span class="bnote">due cibi</span>'),
          ('o &middot; e', 1.000, '<span class="bnote">due desinenze</span>'),
          ('␣gatt &middot; ␣latt', 0.130, '<span class="bnote">animale vs cibo</span>'),
          ('o &middot; ␣bev', -0.103, '<span class="bnote">scorrelati</span>')],
         maxv=1.0),
    cap='Similarit&agrave; coseno. Nessuno ha etichettato le dimensioni: la struttura emerge perch&eacute; token in contesti simili ricevono gradienti simili.')

B['X_MATRIX'] = panel(
    vectable([['&lt;bos&gt;', '0.0', '0.0', '0.0', '0.0', '<span class="dimnote">pos 0</span>'],
              ['il', '0.2', '0.1', '0.0', '0.6', '<span class="dimnote">pos 1</span>'],
              ['␣gatt', '0.9', '-0.1', '0.0', '0.1', '<span class="dimnote">pos 2</span>'],
              ['o', '0.0', '0.0', '0.0', '0.9', '<span class="dimnote">pos 3</span>'],
              ['␣bev', '-0.2', '0.9', '0.3', '-0.1', '<span class="dimnote">pos 4</span>']],
             head=['token', 'dim0', 'dim1', 'dim2', 'dim3', '']),
    cap='La matrice <b>X</b>, di forma [T=5, d=4]. Da qui in poi &egrave; tutta algebra lineare.')

B['ROPE_FREQ'] = panel(
    kv([('coppia 0 &nbsp;(dim0, dim1)',
         'freq = 100<sup>0</sup> = 1.0 &nbsp;&rarr;&nbsp; angolo = pos &times; 1.0'),
        ('coppia 1 &nbsp;(dim2, dim3)',
         'freq = 100<sup>-0.5</sup> = 0.1 &nbsp;&rarr;&nbsp; angolo = pos &times; 0.1')]),
    cap='Come le lancette di un orologio: alta frequenza per il dettaglio locale, bassa per la struttura globale.')

B['ROPE_TABLE'] = panel(
    vectable([
        ['0 &nbsp;&lt;bos&gt;', '[0.000, 0.000, 0.000, 0.000]', '&rarr;',
         '[0.000, 0.000, 0.000, 0.000]'],
        ['1 &nbsp;il', '[0.200, 0.100, 0.000, 0.600]', '&rarr;',
         '[0.024, 0.222, -0.060, 0.597]'],
        ['2 &nbsp;␣gatt', '[0.900, -0.100, 0.000, 0.100]', '&rarr;',
         '[-0.284, 0.860, -0.020, 0.098]'],
        ['3 &nbsp;o', '[0.000, 0.000, 0.000, 0.900]', '&rarr;',
         '[0.000, 0.000, -0.266, 0.860]'],
        ['4 &nbsp;␣bev', '[-0.200, 0.900, 0.300, -0.100]', '&rarr;',
         '[0.812, -0.437, 0.315, 0.025]'],
    ], head=['pos &nbsp;token', 'prima', '', 'dopo RoPE'], hi={4}),
    cap='La rotazione dipende dalla posizione: lo stesso token in posizioni diverse esce ruotato diversamente.')

B['ROPE_PROOF'] = panel(
    calc([
        ('&lang;RoPE(u, <b>1</b>), RoPE(w, <b>3</b>)&rang;', '&minus;0.609826', 'hl'),
        ('&lang;RoPE(u, <b>2</b>), RoPE(w, <b>4</b>)&rang;', '&minus;0.609826', 'hl'),
        ('&lang;RoPE(u, <b>5</b>), RoPE(w, <b>7</b>)&rang;', '&minus;0.609826', 'hl'),
        'in tutti e tre i casi la distanza &egrave; m &minus; n = &minus;2: identici alla sesta cifra',
    ]),
    cap='La propriet&agrave; che rende RoPE speciale: il prodotto scalare dipende <b>solo dalla distanza</b>, non dalle posizioni assolute.')

B['HEADS'] = panel(
    '<div class="two">'
    '<div class="hcard acc"><div class="hh">testa 0</div>'
    '<div class="hd2">dimensioni [0, 1]</div>'
    '<div class="hn">animale &middot; azione</div>'
    '<div class="hq">&laquo;chi fa cosa&raquo;</div></div>'
    '<div class="hcard soft"><div class="hh">testa 1</div>'
    '<div class="hd2">dimensioni [2, 3]</div>'
    '<div class="hn">cibo &middot; morfologia</div>'
    '<div class="hq">&laquo;di cosa si parla&raquo;</div></div>'
    '</div>',
    cap='Con d=4 e h=2, ogni testa lavora su d_head = 2 dimensioni. Il costo totale &egrave; lo stesso di una testa piena, ma il modello guadagna prospettive indipendenti.')

B['SCORES_H0'] = panel(
    calc([
        'q(␣bev) = [0.812, &minus;0.437] &nbsp;&mdash;&nbsp; prodotti scalari contro ogni key',
        ('contro &lt;bos&gt; &nbsp;[0.000, 0.000]', '0.000'),
        ('contro il &nbsp;&nbsp;&nbsp;&nbsp;[0.024, 0.222]', '&minus;0.078'),
        ('contro ␣gatt &nbsp;[&minus;0.284, 0.860]', '&minus;0.606'),
        ('contro o &nbsp;&nbsp;&nbsp;&nbsp;&nbsp;[0.000, 0.000]', '0.000'),
        ('contro ␣bev &nbsp;&nbsp;[0.812, &minus;0.437]', '0.850', 'hl'),
        'divisi per &radic;d_k = &radic;2 = 1.414',
        ('[0.000, &minus;0.055, &minus;0.428, 0.000, 0.601]', '', 'hl'),
    ]))

B['MASK'] = panel(
    matrix(['&lt;bos&gt;', 'il', '␣gatt', 'o', '␣bev'],
           ['&lt;bos&gt;', 'il', '␣gatt', 'o', '␣bev'],
           [[('0.000', 'diag'), ('&minus;&infin;', 'off'), ('&minus;&infin;', 'off'),
             ('&minus;&infin;', 'off'), ('&minus;&infin;', 'off')],
            [('&middot;', 'on'), ('&middot;', 'diag'), ('&minus;&infin;', 'off'),
             ('&minus;&infin;', 'off'), ('&minus;&infin;', 'off')],
            [('&middot;', 'on'), ('&middot;', 'on'), ('&middot;', 'diag'),
             ('&minus;&infin;', 'off'), ('&minus;&infin;', 'off')],
            [('&middot;', 'on'), ('&middot;', 'on'), ('&middot;', 'on'),
             ('&middot;', 'diag'), ('&minus;&infin;', 'off')],
            [('0.000', 'on'), ('-0.055', 'on'), ('-0.428', 'on'),
             ('0.000', 'on'), ('0.601', 'diag')]],
           note='ogni riga vede solo s&eacute; stessa e ci&ograve; che la precede') +
    legend([('visibile', 'acc'), ('mascherato (&minus;&infin;)', 'dim')]),
    cap='La maschera causale permette di calcolare <b>tutte</b> le posizioni in parallelo mantenendo il compito onesto: 5 esempi di addestramento da una sola sequenza.')

B['SOFTMAX_CALC'] = panel(
    calc([
        ('e<sup>0.000</sup>', '1.000'),
        ('e<sup>&minus;0.055</sup>', '0.947'),
        ('e<sup>&minus;0.428</sup>', '0.651'),
        ('e<sup>0.000</sup>', '1.000'),
        ('e<sup>0.601</sup>', '1.824'),
        ('<b>somma</b>', '<b>5.422</b>', 'hl'),
    ]) +
    bars([('&lt;bos&gt;', 0.184), ('il', 0.175), ('␣gatt', 0.120),
          ('o', 0.184), ('␣bev', 0.336)], maxv=0.4) +
    '<div class="mnote">somma dei pesi = 1.000 &check;</div>')

B['HEAD1'] = panel(
    bars([('&lt;bos&gt;', 0.199), ('il', 0.198), ('␣gatt', 0.198),
          ('o', 0.190), ('␣bev', 0.214)], maxv=0.4),
    cap='<b>Testa 1</b>: distribuzione quasi uniforme. Su queste dimensioni ␣bev non trova nulla di rilevante. Le due teste si comportano diversamente sullo stesso input &mdash; esattamente il loro scopo.')

B['ATTN_MOMENT'] = panel(
    vectable([['prima <span class="dimnote">(post-RoPE)</span>',
               '0.812', '-0.437', '0.315', '0.025'],
              ['contributo attn', '0.076', '0.308', '0.064', '0.289']],
             head=['', 'dim0', 'dim1', 'dim2', 'dim3'], hi={1}),
    cap='Il contributo dell&rsquo;attention porta un pezzo di <b>␣gatt</b> e di <b>il</b> dentro la rappresentazione di <b>␣bev</b>. L&rsquo;informazione ha attraversato le posizioni.')

B['RESID1'] = panel(
    calc([
        ('x post-RoPE &nbsp;[0.812, &minus;0.437, 0.315, 0.025]', 'norma 0.975'),
        ('+ attn out &nbsp;&nbsp;&nbsp;[0.076, 0.308, 0.064, 0.289]', ''),
        ('= <b>residuo</b> &nbsp;&nbsp;&nbsp;<b>[0.888, &minus;0.129, 0.379, 0.314]</b>',
         '<b>norma 1.023</b>', 'hl'),
    ]),
    cap='La norma cresce a ogni strato: &egrave; il comportamento normale di un&rsquo;architettura additiva.')

B['ROUTER'] = panel(
    bars([('E&#8320; animali', 0.226), ('E&#8321; azioni', 0.100),
          ('E&#8322; cibo', 0.513), ('E&#8323; morfologia', 0.161)], maxv=0.55) +
    '<div class="mnote"><b>top-2 selezionati:</b> E&#8322; (cibo) e E&#8320; (animali) '
    '&mdash; pesi rinormalizzati 0.694 e 0.306</div>',
    cap='Il router legge il contesto &laquo;soggetto animale + azione + cibo&raquo; e accende gli esperti giusti. E&#8321; e E&#8323; non vengono nemmeno eseguiti.')

B['MOE_OUT'] = panel(
    calc([
        ('E&#8322; (cibo) &nbsp;&nbsp;&nbsp;&nbsp;[0.000, 0.000, <b>0.700</b>, 0.050]',
         '&times; 0.694'),
        ('E&#8320; (animali) &nbsp;[0.300, &minus;0.050, 0.000, 0.000]', '&times; 0.306'),
        ('= <b>[0.092, &minus;0.015, <span class="hit">0.486</span>, 0.035]</b>', '', 'hl'),
        '+0.486 sulla dimensione <b>cibo</b>: il modello scrive nel residuo &laquo;qui ci vuole qualcosa di commestibile&raquo;',
    ]))

B['RESID2'] = panel(
    calc([
        ('residuo 1 &nbsp;&nbsp;[0.888, &minus;0.129, 0.379, 0.314]', ''),
        ('+ MoE out &nbsp;&nbsp;[0.092, &minus;0.015, 0.486, 0.035]', ''),
        ('= <b>x_finale</b> &nbsp;<b>[0.979, &minus;0.144, 0.865, 0.348]</b>',
         '<b>norma 1.360</b>', 'hl'),
    ]))

B['RMSNORM'] = panel(
    calc([
        ('componenti al quadrato', '[0.958, 0.021, 0.748, 0.121]'),
        ('rms = &radic;(media)', '0.680'),
        ('x / rms', '<b>[1.440, &minus;0.212, 1.273, 0.512]</b>', 'hl'),
    ]))

B['LOGITS_CALC'] = panel(
    calc([
        'h_final = [1.440, &minus;0.212, 1.273, 0.512] &nbsp;&mdash;&nbsp; prodotto scalare con ogni embedding',
        ('logit(␣latt) = 1.440(0.1) + (&minus;0.212)(0.0) + 1.273(0.9) + 0.512(0.2)',
         '+1.392', 'hl'),
        ('logit(␣gatt) = 1.440(0.9) + (&minus;0.212)(&minus;0.1) + 1.273(0.0) + 0.512(0.1)',
         '+1.368'),
        ('logit(␣pan) &nbsp;= 1.440(0.0) + (&minus;0.212)(0.0) + 1.273(0.8) + 0.512(0.3)',
         '+1.172'),
        ('logit(␣bev) &nbsp;= 1.440(&minus;0.2) + (&minus;0.212)(0.9) + 1.273(0.3) + 0.512(&minus;0.1)',
         '&minus;0.148'),
    ]))

_DIST = [('␣latt', 1.392, 0.1589, 0.159, True), ('␣gatt', 1.368, 0.1552, 0.314, False),
         ('␣cagn', 1.245, 0.1373, 0.451, False), ('␣pan', 1.172, 0.1275, 0.579, False),
         ('il', 0.574, 0.0702, 0.649, False), ('o', 0.461, 0.0627, 0.712, False),
         ('e', 0.410, 0.0595, 0.771, False), ('ino', 0.400, 0.0590, 0.830, False),
         ('a', 0.359, 0.0566, 0.887, False), ('&lt;bos&gt;', 0.0, 0.0395, 0.926, False),
         ('&lt;eos&gt;', 0.0, 0.0395, 0.966, False), ('␣bev', -0.148, 0.0341, 1.000, False)]
B['DIST'] = panel(
    '<table class="vt dist"><thead><tr><th>token</th><th class="num">logit</th>'
    '<th class="num">P</th><th>distribuzione</th><th class="num">cumulata</th>'
    '</tr></thead><tbody>' + ''.join(
        f'<tr{" class=hi" if star else ""}><td class="lab">{t}</td>'
        f'<td class="num">{lg:+.3f}</td><td class="num">{p:.4f}</td>'
        f'<td class="dbar"><span style="width:{100*p/0.17:.0f}%"></span></td>'
        f'<td class="num">{c:.3f}</td></tr>'
        for t, lg, p, c, star in _DIST) + '</tbody></table>' +
    '<div class="mnote">&#9733; <b>␣latt</b> in cima. Ma <b>␣pan</b> &egrave; subito dietro: '
    'entrambi sono cibi, e con 4 dimensioni il modello non ha modo di sapere che '
    '<i>bere</i> richiede un liquido. <b>␣bev</b> ha la probabilit&agrave; pi&ugrave; bassa: '
    'una radice verbale non si ripete subito.</div>')

B['CAUSAL_CHAIN'] = panel(
    steps([('attention', 'porta ␣gatt dentro il vettore di ␣bev', 'acc'),
           ('router', 'riconosce il contesto e sceglie l&rsquo;esperto <i>cibo</i>', 'soft'),
           ('esperto', 'scrive +0.486 sulla dimensione cibo', 'warm'),
           ('unembedding', '␣latt e ␣pan hanno dim2 alta &rarr; logit alti', 'acc')]),
    cap='La catena causale che porta alla predizione corretta, tracciabile end-to-end.')

B['TEMPERATURE'] = panel(
    '<table class="vt"><thead><tr><th>T</th><th class="num">␣latt</th>'
    '<th class="num">␣gatt</th><th class="num">␣cagn</th><th></th></tr></thead><tbody>'
    '<tr><td class="lab">0.5</td><td class="num">0.234</td><td class="num">0.224</td>'
    '<td class="num">0.175</td><td><span class="dimnote">pi&ugrave; appuntita</span></td></tr>'
    '<tr class="hi"><td class="lab">1.0</td><td class="num">0.159</td><td class="num">0.155</td>'
    '<td class="num">0.137</td><td><span class="dimnote">nativa</span></td></tr>'
    '<tr><td class="lab">1.5</td><td class="num">0.132</td><td class="num">0.130</td>'
    '<td class="num">0.120</td><td><span class="dimnote">pi&ugrave; piatta</span></td></tr>'
    '</tbody></table>',
    cap='T &rarr; 0 tende all&rsquo;argmax, T &rarr; &infin; all&rsquo;uniforme. La temperatura non aggiunge informazione: allarga solo la finestra da cui si pesca.')

B['GRADIENT'] = panel(
    '<table class="vt"><thead><tr><th>token</th><th class="num">p</th>'
    '<th class="num">y</th><th class="num">p &minus; y</th><th></th></tr></thead><tbody>' +
    ''.join(
        f'<tr{" class=hi" if t=="␣latt" else ""}><td class="lab">{t}</td>'
        f'<td class="num">{p:.4f}</td><td class="num">{y}</td>'
        f'<td class="num"><b>{g:+.4f}</b></td><td><span class="dimnote">{n}</span></td></tr>'
        for t, p, y, g, n in [
            ('␣gatt', 0.1552, 0, 0.1552, 'abbassa'),
            ('␣cagn', 0.1373, 0, 0.1373, 'abbassa'),
            ('␣latt', 0.1589, 1, -0.8411, 'ALZA, molto'),
            ('␣pan', 0.1275, 0, 0.1275, 'abbassa'),
            ('il', 0.0702, 0, 0.0702, ''),
        ]) +
    '<tr><td class="lab">&hellip;</td><td class="num"></td><td class="num"></td>'
    '<td class="num"><b>somma = 0.000000</b></td><td></td></tr></tbody></table>',
    cap='La somma dei gradienti &egrave; <b>sempre</b> zero: la softmax conserva la massa totale, quindi alzare un logit implica abbassare gli altri.')

B['SHAPES_CAP0'] = panel(
    stack([
        ('testo', '', '"il gatto beve"'),
        ('ID token', '[T=5]', 'dopo BPE', 'soft'),
        ('vettori', '[5, 4]', 'lookup in E [12, 4]', 'acc'),
        ('X ruotata', '[5, 4]', 'RoPE su Q e K', 'acc'),
        ('Q, K, V', '[5, 2] &times;2', 'una coppia per testa'),
        ('punteggi', '[5, 5]', 'QUADRATICO in T', 'warm'),
        ('pesi attention', '[5, 5]', 'maschera + softmax', 'warm'),
        ('attn out', '[5, 4]', 'concat delle teste', 'acc'),
        ('+ residuo', '[5, 4]', ''),
        ('MoE out', '[5, 4]', 'top-2 di 4 esperti', 'soft'),
        ('+ residuo, RMSNorm', '[5, 4]', ''),
        ('logit', '[12]', 'solo ultima riga', 'warm'),
        ('probabilit&agrave;', '[12]', 'softmax'),
        ('un token', '', 'campionamento', 'acc'),
    ]),
    cap='Due forme sono i colli di bottiglia dei modelli reali: <b>[T, T]</b> dei punteggi (4,3 GB per strato con T=8192) e <b>[T, V]</b> dei logit. Ogni ottimizzazione del manuale attacca una delle due.')

# ================================================================ CAP 3
B['BPE_MERGE2'] = B['BPE_MERGE']

B['TOK_EXAMPLES'] = panel(
    '<table class="vt"><tbody>' + ''.join(
        f'<tr><td class="lab">{a}</td><td>&rarr;</td><td><code>{b}</code></td>'
        f'<td><span class="dimnote">{c}</span></td></tr>'
        for a, b, c in [
            ('"intelligenza"', '["intellig", "enza"]', '2 token'),
            ('"the"', '["the"]', '1 token'),
            ('"antidisestablish"', '["anti", "dis", "establ", "ish"]', '4 token'),
        ]) + '</tbody></table>')

B['TOK_GREEDY'] = panel(
    '<table class="vt"><tbody>'
    '<tr><td class="lab">"unbelievable"</td><td>&rarr;</td>'
    '<td><code>["un", "bel", "ievable"]</code></td></tr>'
    '<tr class="hi"><td class="lab">"&#9251;unbelievable"</td><td>&rarr;</td>'
    '<td><code>["unbeliev", "able"]</code></td></tr>'
    '</tbody></table>',
    cap='Un solo spazio iniziale cambia tutta la scomposizione, quindi i vettori che il modello riceve, quindi la risposta. La tokenizzazione <b>non &egrave; composizionale</b>.')

# ================================================================ CAP 6/7
B['MASK_EN'] = panel(
    matrix(['the', 'cat', 'sat', 'on'], ['the', 'cat', 'sat', 'on'],
           [[('0', 'diag'), ('&minus;&infin;', 'off'), ('&minus;&infin;', 'off'), ('&minus;&infin;', 'off')],
            [('0', 'on'), ('0', 'diag'), ('&minus;&infin;', 'off'), ('&minus;&infin;', 'off')],
            [('0', 'on'), ('0', 'on'), ('0', 'diag'), ('&minus;&infin;', 'off')],
            [('0', 'on'), ('0', 'on'), ('0', 'on'), ('0', 'diag')]]) +
    legend([('visibile', 'acc'), ('mascherato', 'dim')]))

B['MASK_BIDIR'] = panel(
    matrix(['il', 'gatto', '???', 'sul', 'tavolo'],
           ['il', 'gatto', '???', 'sul', 'tavolo'],
           [[('&check;', 'on')] * 5 for _ in range(5)],
           note='ogni token vede tutti gli altri, anche quelli successivi'),
    cap='Attention <b>bidirezionale</b> (BERT). Per questo non si addestra sulla predizione del token successivo &mdash; sarebbe banale &mdash; ma con masked language modeling.')

B['ENC_DEC_FLOW'] = None  # gia' coperto da F_ENCDEC

# ================================================================ CAP 8
B['TENSOR_SHAPES'] = panel(
    stack([
        ('input ids', '[B, T]', 'interi'),
        ('embedding lookup', '[B, T, d]', 'float', 'acc'),
        ('RMSNorm', '[B, T, d]', ''),
        ('q = x W_q', '[B, h, T, d_k]', 'h teste', 'soft'),
        ('k = x W_k', '[B, g, T, d_k]', 'g gruppi (GQA)', 'soft'),
        ('v = x W_v', '[B, g, T, d_k]', 'g gruppi (GQA)', 'soft'),
        ('scores = q @ k&#7488;', '[B, h, T, T]', '&#9888; esplode con T', 'warm'),
        ('attn out', '[B, T, d]', 'dopo softmax e @ v', 'acc'),
        ('W_o, + residuo', '[B, T, d]', ''),
        ('hidden FFN', '[B, T, d_ff]', 'espansione', 'soft'),
        ('W_down, + residuo', '[B, T, d]', ''),
        ('logits', '[B, T, V]', '&#9888; anche questo enorme', 'warm'),
    ]) +
    '<div class="mnote"><b>scores</b> con B=1, h=32, T=8192 in bf16: '
    '32 &times; 8192&sup2; &times; 2 byte = <b>4,3 GB per singolo strato</b><br>'
    '<b>logits</b> con T=8192, V=128k in fp32: <b>4,2 GB</b></div>',
    cap='&Egrave; esattamente il tensore [B,h,T,T] che FlashAttention non materializza mai.')

B['PARAM_COUNT'] = panel(
    calc([
        ('embedding &nbsp;&nbsp;&nbsp;&nbsp;V &times; d = 128.000 &times; 4096', '524,3 M'),
        ('32 strati &nbsp;&nbsp;&nbsp;&nbsp;&nbsp;32 &times; 177,2 M', '5.670,4 M', 'hl'),
        ('norm finale &nbsp;&nbsp;d', '0,004 M'),
        ('unembedding &nbsp;d &times; V', '524,3 M'),
        ('<b>totale</b>', '<b>&asymp; 6.719 M &rarr; "7B"</b>', 'hl'),
    ]))

B['MEM_INFER'] = panel(
    calc([
        ('pesi &nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;7e9 &times; 2 byte', '14,0 GB'),
        ('KV cache &nbsp;&nbsp;2 &times; 32 &times; 32000 &times; 8 &times; 128 &times; 2', '4,2 GB'),
        ('<b>totale per sequenza</b>', '<b>18,2 GB</b>', 'hl'),
        'senza GQA (g=32) la KV cache sarebbe 16,8 GB &mdash; quattro volte tanto',
    ]))

# ================================================================ CAP 13
B['MAJORITY'] = panel(
    '<div class="votes">'
    '<div class="vq">domanda</div><div class="varr">&rarr;</div>'
    '<div class="vlist">'
    '<div class="vrow"><span class="vp">ragionamento A</span>'
    '<span class="vres ok">42</span></div>'
    '<div class="vrow"><span class="vp">ragionamento B</span>'
    '<span class="vres ok">42</span></div>'
    '<div class="vrow"><span class="vp">ragionamento C</span>'
    '<span class="vres no">17</span></div>'
    '<div class="vrow"><span class="vp">ragionamento D</span>'
    '<span class="vres ok">42</span></div>'
    '</div><div class="varr">&rarr;</div>'
    '<div class="vfinal">42</div></div>',
    cap='Gli errori divergono in direzioni diverse (infiniti modi di sbagliare), le risposte corrette convergono (un modo solo di avere ragione). La maggioranza filtra il rumore.')

B['STAR'] = panel(
    '<div class="star">'
    '<div class="sbox soft">il modello genera<br><b>ragionamento + risposta</b></div>'
    '<div class="sfork">'
    '<div class="sbranch"><div class="slab ok">risposta corretta</div>'
    '<div class="sbox acc">salva la tripla<br>(domanda, ragionamento, risposta)</div></div>'
    '<div class="sbranch"><div class="slab no">risposta sbagliata</div>'
    '<div class="sbox warm">fornisci la risposta come <i>hint</i>,<br>'
    'chiedi di ragionare a ritroso sul perch&eacute;</div></div>'
    '</div>'
    '<div class="sarr">&darr;</div>'
    '<div class="sbox acc wide">fine-tuning supervisionato sul dataset raccolto</div>'
    '<div class="sloop">&#8635; ripeti</div>'
    '</div>',
    cap='Il ramo con l&rsquo;<i>hint</i> (&laquo;rationalization&raquo;) &egrave; la parte astuta: recupera segnale anche dai fallimenti, che altrimenti andrebbero persi.')

# ================================================================ CAP 14
B['INFER_STEPS'] = panel(
    steps([('RMSNorm sui vettori', None, 'soft'),
           ('proietta in Q, K, V', None, 'acc'),
           ('punteggi QK&#7488;/&radic;d_k', None, 'acc'),
           ('maschera causale', None, 'acc'),
           ('softmax &rarr; pesi', None, 'acc'),
           ('media pesata dei V', None, 'acc'),
           ('salva K, V nella cache', 'per il prossimo token', 'warm'),
           ('somma residua', None),
           ('RMSNorm', None, 'soft'),
           ('feed-forward', 'espandi &rarr; SwiGLU &rarr; comprimi', 'soft'),
           ('somma residua', None)]),
    cap='Ripetuto per ciascuno degli N blocchi.')

B['GEN_LOOP'] = panel(
    '<div class="genloop">' + ''.join(
        f'<div class="grow"><code>{ctx}</code>'
        f'<span class="garr">&rarr;</span><b class="gtok">{tok}</b></div>'
        for ctx, tok in [
            ('La capitale della Francia &egrave;', '" Parigi"'),
            ('La capitale della Francia &egrave; Parigi', '","'),
            ('&hellip;Parigi,', '" situata"'),
            ('&hellip;', '&lt;EOS&gt; &rarr; stop'),
        ]) + '</div>',
    cap='Ogni token generato rientra nell&rsquo;input per generare il successivo. &Egrave; l&rsquo;autoregressione.')

B['PIPE_BUBBLE'] = panel(
    '<div class="gantt">' + ''.join(
        f'<div class="grow2"><span class="glab">GPU {i}</span>'
        f'<span class="gtrack">' + ''.join(
            f'<span class="gc {c}">{t}</span>' for t, c in row) + '</span></div>'
        for i, row in enumerate([
            [('F0', 'f'), ('F1', 'f'), ('F2', 'f'), ('F3', 'f'), ('', 'e'), ('', 'e'),
             ('B3', 'b'), ('B2', 'b'), ('B1', 'b'), ('B0', 'b')],
            [('', 'e'), ('F0', 'f'), ('F1', 'f'), ('F2', 'f'), ('F3', 'f'),
             ('B3', 'b'), ('B2', 'b'), ('B1', 'b'), ('B0', 'b'), ('', 'e')],
            [('', 'e'), ('', 'e'), ('F0', 'f'), ('F1', 'f'), ('F2', 'f'),
             ('F3', 'f'), ('B3', 'b'), ('B2', 'b'), ('B1', 'b'), ('B0', 'b')],
        ])) + '</div>' +
    legend([('forward', 'acc'), ('backward', 'warm'), ('bolla (idle)', 'dim')]),
    cap='La <b>bolla</b>: le GPU a valle aspettano. Si spezza il batch in micro-batch per riempire i buchi &mdash; con P=8 stadi e m=64 micro-batch lo spreco scende al 10%.')

B['TP_SPLIT'] = panel(
    '<div class="tpsplit">'
    '<div class="tpm"><div class="tpn">W_up &nbsp;[d, d_ff]</div>'
    '<div class="tpcols"><span class="tpc a">GPU 0</span><span class="tpc b">GPU 1</span></div>'
    '<div class="tpd">diviso per <b>colonne</b></div></div>'
    '<div class="tpm"><div class="tpn">W_down &nbsp;[d_ff, d]</div>'
    '<div class="tprows"><span class="tpr a">GPU 0</span><span class="tpr b">GPU 1</span></div>'
    '<div class="tpd">diviso per <b>righe</b></div></div>'
    '</div>' +
    '<div class="mnote">ogni GPU calcola la propria met&agrave;, poi <b>all-reduce</b> '
    'delle uscite parziali</div>',
    cap='Il taglio colonne-poi-righe fa s&igrave; che serva una sola sincronizzazione per FFN invece di due.')

B['PAR_CONFIG'] = panel(
    kv([('TP = 8', 'dentro il nodo &mdash; NVLink, 900 GB/s'),
        ('PP = 8', 'fra nodi vicini &mdash; poca comunicazione'),
        ('DP = 64', 'replica del resto'),
        ('<b>totale</b>', '<b>8 &times; 8 &times; 64 = 4096 GPU</b>')]),
    cap='La regola: <b>TP dove la banda &egrave; massima, PP dove &egrave; minima, DP per il resto.</b>')

# ================================================================ CAP 18
B['BUDGET_OUT'] = panel(
    kv([('Parametri', '5.93 B'), ('Per strato', '177.2 M'), ('Quota FFN', '76%'),
        ('Training 2T token', '3.6 giorni su 512 GPU'), ('', '1852 GPU-giorni'),
        ('Pesi', '11.9 GB'), ('KV cache (32k)', '4.3 GB'), ('Totale', '17.8 GB'),
        ('Decode bf16', '3.5 ms/token &middot; 282 token/s'),
        ('Decode int4', '<b>1129 token/s</b>')]),
    cap='Il salto da 282 a 1129 token/s con int4 &egrave; <b>esattamente</b> il fattore 4 di riduzione dei byte: conferma numerica che il decode &egrave; puramente memory-bound.')

CSS_EXTRA = """
.dimnote{font-size:10.5px;color:var(--mut);font-style:italic;
  font-family:system-ui,sans-serif}
.hit{color:var(--warm);font-weight:700}
/* composizione BPE */
.cgrid{display:grid;grid-template-columns:repeat(auto-fit,minmax(178px,1fr));gap:7px}
.cg-item{display:flex;align-items:center;gap:5px;padding:6px 10px;
  background:var(--dim-bg);border-radius:5px;font-size:12px;
  font-family:ui-monospace,Menlo,monospace}
.cg-item code{background:var(--acc-bg);padding:1px 5px;font-size:11.5px}
.cg-ar{color:var(--mut)}
.cg-item b{color:var(--acc)}
/* teste */
.two{display:grid;grid-template-columns:1fr 1fr;gap:12px}
.hcard{padding:12px 14px;border-radius:8px;border:1.5px solid var(--line);
  text-align:center;font-family:system-ui,sans-serif}
.hcard.acc{background:var(--acc-bg);border-color:var(--acc)}
.hcard.soft{background:var(--soft-bg);border-color:var(--soft)}
.hh{font-size:13px;font-weight:700}
.hd2{font:11px ui-monospace,Menlo,monospace;color:var(--mut);margin-top:3px}
.hn{font-size:12px;margin-top:5px}
.hq{font-size:11px;color:var(--mut);font-style:italic;margin-top:4px}
/* distribuzione con barre */
td.dbar{width:38%;padding:4px 9px !important}
td.dbar span{display:block;height:11px;background:var(--acc);
  border-radius:2px;min-width:1px}
tr.hi td.dbar span{background:var(--warm)}
/* votes */
.votes{display:flex;align-items:center;gap:12px;justify-content:center;
  flex-wrap:wrap;font-family:system-ui,sans-serif}
.vq{padding:9px 14px;background:var(--soft-bg);border:1.5px solid var(--soft);
  border-radius:7px;font-size:12.5px;font-weight:600}
.varr{color:var(--mut);font-size:16px}
.vlist{display:flex;flex-direction:column;gap:4px}
.vrow{display:flex;align-items:center;gap:9px}
.vp{font-size:11.5px;color:var(--mut);min-width:118px}
.vres{padding:2px 10px;border-radius:4px;font-weight:700;font-size:12px;
  font-family:ui-monospace,Menlo,monospace}
.vres.ok{background:var(--acc-bg);color:var(--acc)}
.vres.no{background:var(--dim-bg);color:var(--mut)}
.vfinal{padding:11px 18px;background:var(--acc-bg);border:2px solid var(--acc);
  border-radius:8px;font-size:17px;font-weight:700;color:var(--acc);
  font-family:ui-monospace,Menlo,monospace}
/* STaR */
.star{display:flex;flex-direction:column;align-items:center;gap:7px;
  font-family:system-ui,sans-serif}
.sbox{padding:9px 15px;border-radius:7px;border:1.5px solid var(--line);
  background:var(--dim-bg);text-align:center;font-size:12px;line-height:1.45}
.sbox.acc{background:var(--acc-bg);border-color:var(--acc)}
.sbox.warm{background:var(--warm-bg);border-color:var(--warm)}
.sbox.soft{background:var(--soft-bg);border-color:var(--soft)}
.sbox.wide{min-width:320px}
.sfork{display:grid;grid-template-columns:1fr 1fr;gap:14px;width:100%}
.sbranch{display:flex;flex-direction:column;align-items:center;gap:5px}
.slab{font-size:11px;font-weight:700;padding:2px 9px;border-radius:4px}
.slab.ok{background:var(--acc-bg);color:var(--acc)}
.slab.no{background:var(--warm-bg);color:var(--warm)}
.sarr{color:var(--mut);font-size:15px}
.sloop{font-size:11px;color:var(--mut);font-style:italic}
/* gen loop */
.genloop{display:flex;flex-direction:column;gap:5px}
.grow{display:flex;align-items:center;gap:10px;padding:6px 11px;
  background:var(--dim-bg);border-radius:5px;font-size:12px}
.grow code{background:none;padding:0;color:var(--mut);flex:1;font-size:11.5px}
.garr{color:var(--mut)}
.gtok{color:var(--acc);font-family:ui-monospace,Menlo,monospace;font-size:12px}
/* gantt pipeline */
.gantt{display:flex;flex-direction:column;gap:4px;font-family:system-ui,sans-serif}
.grow2{display:flex;align-items:center;gap:9px}
.glab{width:48px;flex:none;font-size:11px;color:var(--mut);
  font-family:ui-monospace,Menlo,monospace}
.gtrack{display:flex;gap:2px;flex:1}
.gc{flex:1;text-align:center;font-size:10px;padding:5px 0;border-radius:3px;
  font-family:ui-monospace,Menlo,monospace}
.gc.f{background:var(--acc-bg);color:var(--acc);border:1px solid var(--acc)}
.gc.b{background:var(--warm-bg);color:var(--warm);border:1px solid var(--warm)}
.gc.e{background:var(--dim-bg);border:1px dashed var(--line)}
/* tensor parallel */
.tpsplit{display:grid;grid-template-columns:1fr 1fr;gap:16px;
  font-family:system-ui,sans-serif}
.tpm{text-align:center}
.tpn{font:11.5px ui-monospace,Menlo,monospace;color:var(--mut);margin-bottom:7px}
.tpcols{display:flex;gap:3px;height:56px}
.tpc{flex:1;display:flex;align-items:center;justify-content:center;
  border-radius:5px;font-size:11px;font-weight:600}
.tprows{display:flex;flex-direction:column;gap:3px;height:56px}
.tpr{flex:1;display:flex;align-items:center;justify-content:center;
  border-radius:5px;font-size:11px;font-weight:600}
.tpc.a,.tpr.a{background:var(--acc-bg);border:1.5px solid var(--acc);color:var(--acc)}
.tpc.b,.tpr.b{background:var(--warm-bg);border:1.5px solid var(--warm);color:var(--warm)}
.tpd{font-size:11px;color:var(--mut);margin-top:6px}
@media(max-width:640px){
  .two,.sfork,.tpsplit{grid-template-columns:1fr}
  .votes{flex-direction:column}
  td.dbar{width:26%}
  .gc{font-size:8px}
}
"""

# ---- blocchi finali ----
B['DIMS_MEANING'] = panel(
    '<div class="dimrow">' + ''.join(
        f'<div class="dimc"><div class="dimn">dim{i}</div>'
        f'<div class="dimv">{n}</div></div>'
        for i, n in enumerate(['animale', 'azione', 'cibo', 'morfologia'])) + '</div>',
    cap='Per leggibilit&agrave; immaginiamo che le 4 dimensioni si siano specializzate cos&igrave;. In un modello reale non &egrave; mai cos&igrave; pulito.')

B['SCORES_SCALED'] = panel(
    '<div class="scaled"><span class="sl">punteggi / &radic;2</span>'
    '<code>[0.000, &minus;0.055, &minus;0.428, 0.000, 0.601]</code></div>')

B['VALUE_MIX'] = panel(
    calc([
        'media pesata dei Value, testa 0 (dimensioni 0-1)',
        ('0.184&middot;v[&lt;bos&gt;] + 0.175&middot;v[il] + 0.120&middot;v[␣gatt] '
         '+ 0.184&middot;v[o] + 0.336&middot;v[␣bev]', ''),
        ('dim0 = 0.184(0.0) + 0.175(0.2) + 0.120(0.9) + 0.184(0.0) + 0.336(&minus;0.2)',
         '0.076', 'hl'),
        ('dim1 = 0.184(0.0) + 0.175(0.1) + 0.120(&minus;0.1) + 0.184(0.0) + 0.336(0.9)',
         '0.308', 'hl'),
    ]))

B['ATTN_CONCAT'] = panel(
    '<div class="concat">'
    '<span class="cl">attn_out[␣bev] =</span>'
    '<span class="cseg acc">0.076, 0.308<span class="cs">testa 0</span></span>'
    '<span class="cseg soft">0.064, 0.289<span class="cs">testa 1</span></span>'
    '</div>',
    cap='Le uscite delle due teste vengono concatenate per riformare un vettore di dimensione d = 4.')

B['ROMA'] = panel(
    bars([('&quot;Roma&quot;', 0.71), ('&quot;Milano&quot;', 0.09),
          ('&quot;Parigi&quot;', 0.04), ('&quot;Napoli&quot;', 0.03)], maxv=0.75) +
    '<div class="mnote">&hellip; e altri 99.996 token con probabilit&agrave; residue</div>')

B['PARIGI'] = panel(
    bars([('&quot; Parigi&quot;', 0.89), ('&quot; la&quot;', 0.03),
          ('&quot; una&quot;', 0.02)], maxv=0.95))

B['PROMPT_TOK'] = panel(
    flow([('&quot;La&quot;', '2361', 'acc'), ('&quot; capitale&quot;', '18453', 'acc'),
          ('&quot; della&quot;', '3037', 'acc'), ('&quot; Francia&quot;', '25516', 'acc'),
          ('&quot; è&quot;', '1122', 'warm')]),
    cap='Il prompt tokenizzato. L&rsquo;ultima posizione &egrave; quella che produrr&agrave; la predizione.')

CSS_EXTRA += """
.dimrow{display:grid;grid-template-columns:repeat(4,1fr);gap:8px;text-align:center}
.dimc{padding:9px 6px;background:var(--dim-bg);border-radius:6px}
.dimn{font:11px ui-monospace,Menlo,monospace;color:var(--mut)}
.dimv{font-size:12.5px;font-weight:600;margin-top:3px;font-family:system-ui,sans-serif}
.scaled{display:flex;align-items:center;gap:12px;justify-content:center;
  font-family:system-ui,sans-serif}
.sl{font-size:11.5px;color:var(--mut)}
.scaled code{font-size:12.5px;background:var(--acc-bg);padding:5px 11px;border-radius:5px}
.concat{display:flex;align-items:center;gap:8px;justify-content:center;flex-wrap:wrap;
  font-family:system-ui,sans-serif}
.cl{font:12px ui-monospace,Menlo,monospace;color:var(--mut)}
.cseg{position:relative;padding:9px 14px 17px;border-radius:6px;
  font:12.5px ui-monospace,Menlo,monospace;border:1.5px solid var(--line)}
.cseg.acc{background:var(--acc-bg);border-color:var(--acc)}
.cseg.soft{background:var(--soft-bg);border-color:var(--soft)}
.cs{position:absolute;left:0;right:0;bottom:4px;text-align:center;font-size:9.5px;
  color:var(--mut);font-family:system-ui,sans-serif}
@media(max-width:640px){.dimrow{grid-template-columns:repeat(2,1fr)}}
"""

# ================================================================ PARTE 0
B['VEC_ADD'] = panel(
    kv([('a = (2, 1)', ''), ('b = (1, 3)', ''),
        ('a + b = (2+1, 1+3)', '<b>(3, 4)</b>')]),
    cap='Sommare due vettori: si sommano le componenti una per una. Geometricamente: metti la coda di b sulla punta di a, il risultato va dall&rsquo;origine alla nuova punta.')

B['DOT_ORTHO'] = panel(
    calc([
        ('a = (2, 0), &nbsp; b = (0, 3)', ''),
        ('a &middot; b = (2)(0) + (0)(3)', '<b>0</b>', 'hl'),
        'prodotto scalare zero &nbsp;&#8660;&nbsp; vettori <b>ortogonali</b> (ad angolo retto)',
    ]))

B['DOT_PROJ'] = panel(
    calc([
        ('a = (4, 3), &nbsp; b = (1, 0) &nbsp; <span class="dimnote">(b lungo 1, sull&rsquo;asse x)</span>', ''),
        ('a &middot; b = (4)(1) + (3)(0)', '<b>4</b>', 'hl'),
        'e 4 &egrave; esattamente la componente x di a: il prodotto scalare con un vettore di lunghezza 1 &laquo;legge&raquo; quanto a punta in quella direzione',
    ]) +
    kv([('cos(angolo) = a&middot;b / (|a||b|)', '4 / (5 &times; 1) = 0.8'),
        ('angolo', '&asymp; 36.9&deg;')]),
    cap='Il prodotto scalare misura quanto due vettori puntano nella stessa direzione: massimo se paralleli, zero se ortogonali, negativo se opposti. &Egrave; esattamente la similarit&agrave; coseno usata nel capitolo 4.')

B['NORM_EX'] = panel(
    calc([
        ('a = (3, 4)', ''),
        ('a &middot; a = 3&sup2; + 4&sup2;', '25'),
        ('|a| = &radic;25', '<b>5</b>', 'hl'),
    ]),
    cap='La norma &egrave; la lunghezza del vettore: la radice quadrata della somma dei quadrati delle componenti. &Egrave; il building block di RMSNorm (&sect;7).')

B['MATVEC_EX'] = panel(
    '<div class="matvec">'
    '<span class="mv-mat">M = [ 2&nbsp;&nbsp;0<br>0&nbsp;&nbsp;3 ]</span>'
    '<span class="mv-op">&times;</span>'
    '<span class="mv-vec">v = (1, 1)</span>'
    '<span class="mv-op">=</span>'
    '<span class="mv-vec res">(2, 3)</span>'
    '</div>' +
    calc([
        ('componente 0: (2)(1) + (0)(1)', '2'),
        ('componente 1: (0)(1) + (3)(1)', '3'),
    ]),
    cap='Ogni componente del risultato &egrave; il prodotto scalare fra una riga di M e il vettore. Questa matrice M &laquo;allunga&raquo; lo spazio: raddoppia la prima direzione, la triplica sulla seconda &mdash; &egrave; una trasformazione.')

B['MAT_ATTN_LINK'] = panel(
    flow([('X', '[T, d]', 'acc'), ('&times; W_Q', '', 'soft'),
          ('Q', '[T, d]', 'warm')]),
    cap='Nel capitolo 6, <code>Q = X W_Q</code> &egrave; esattamente questo: ogni riga (token) di X viene trasformata dalla stessa matrice W_Q. Moltiplicare una matrice per un&rsquo;altra applica la trasformazione a <b>ogni riga insieme</b>.')

B['DERIV_EX'] = panel(
    calc([
        ('f(x) = x&sup2;, &nbsp; punto x = 3', ''),
        ('f(3)', '9'),
        ('f(3.001) &nbsp;<span class="dimnote">(x spostato di poco)</span>', '9.006001'),
        ('variazione / spostamento &nbsp;=&nbsp; (9.006001 &minus; 9) / 0.001', '&asymp; 6.001'),
        ('formula esatta: f&rsquo;(x) = 2x &nbsp;&rarr;&nbsp; f&rsquo;(3)', '<b>6</b>', 'hl'),
    ]),
    cap='La derivata &egrave; la pendenza della funzione in un punto: di quanto cambia l&rsquo;output per un cambiamento infinitesimo dell&rsquo;input. Muovendo x di poco, f cambia di circa 6 volte tanto.')

B['CHAIN_EX'] = panel(
    flow([('x', '', 'soft'), ('f(x) = x&sup2;', 'f&rsquo;(x) = 2x', 'acc'),
          ('g(y) = y + 1', 'g&rsquo;(y) = 1', 'warm'), ('h(x)', '', 'soft')]) +
    calc([
        'h(x) = g(f(x)) = x&sup2; + 1 &nbsp;&mdash;&nbsp; la composizione delle due funzioni',
        ('regola della catena: h&rsquo;(x) = g&rsquo;(f(x)) &middot; f&rsquo;(x) = 1 &middot; 2x',
         '2x'),
        ('a x = 3: h&rsquo;(3) = 2 &times; 3', '<b>6</b>', 'hl'),
        'verifica diretta: h(3)=10, h(3.001)=10.006001 &rarr; pendenza &asymp; 6 &check;',
    ]),
    cap='La derivata di una catena di funzioni &egrave; il <b>prodotto</b> delle derivate di ogni anello. Questa singola regola, applicata a centinaia di strati, &egrave; tutta la backpropagation (&sect;15).')

B['JACOBIAN_EX'] = panel(
    '<div class="mnote">softmax su 2 soli input, entrambi 0: z = (0, 0) &rarr; p = (0.5, 0.5)</div>' +
    matrix(['&part;p&#8321;', '&part;p&#8322;'], ['&part;z&#8321;', '&part;z&#8322;'],
           [[('0.25', 'diag'), ('&minus;0.25', 'off')],
            [('&minus;0.25', 'off'), ('0.25', 'diag')]],
           note='formula: &part;p_i/&part;z_j = p_i(&delta;_ij &minus; p_j)'),
    cap='Quando una funzione ha <b>pi&ugrave; input e pi&ugrave; output</b>, la derivata diventa una matrice di tutte le derivate parziali: la Jacobiana. Qui l&rsquo;elemento (i,j) dice quanto p_i cambia se muovo z_j.')

B['ENTROPY_TABLE'] = panel(
    '<table class="vt"><thead><tr><th>distribuzione</th><th class="num">H (bit)</th>'
    '<th></th></tr></thead><tbody>'
    '<tr><td class="lab">moneta equa [0.5, 0.5]</td><td class="num">1.00</td>'
    '<td><span class="dimnote">1 bit: serve esattamente una domanda s&igrave;/no</span></td></tr>'
    '<tr><td class="lab">dado a 6 facce [1/6,&hellip;]</td><td class="num">2.58</td>'
    '<td><span class="dimnote">pi&ugrave; esiti possibili &rarr; pi&ugrave; incertezza</span></td></tr>'
    '<tr class="hi"><td class="lab">quasi certa [0.97, 0.01, 0.01, 0.01]</td><td class="num">0.24</td>'
    '<td><span class="dimnote">un esito domina &rarr; poca sorpresa attesa</span></td></tr>'
    '<tr><td class="lab">uniforme su 4 esiti [0.25&times;4]</td><td class="num">2.00</td>'
    '<td><span class="dimnote">massima incertezza possibile su 4 esiti</span></td></tr>'
    '</tbody></table>',
    cap='L&rsquo;entropia misura l&rsquo;incertezza media di una distribuzione. Più è concentrata su pochi esiti, più è bassa; è massima quando tutti gli esiti sono equiprobabili.')

B['SURPRISE_EX'] = panel(
    kv([('evento quasi certo, p = 0.99', '&minus;log&#8322;(0.99) = 0.014 bit &nbsp;<span class="dimnote">poca sorpresa</span>'),
        ('evento raro, p = 0.01', '&minus;log&#8322;(0.01) = 6.644 bit &nbsp;<span class="dimnote">molta sorpresa</span>')]),
    cap='La &laquo;sorpresa&raquo; di un evento è &minus;log(p): rara la sorpresa se l&rsquo;evento era già atteso, grande se era improbabile. L&rsquo;entropia è la sorpresa <b>media</b>, pesata dalla probabilità di ciascun esito.')

B['CE_VS_KL'] = panel(
    calc([
        'target vero: one-hot su &laquo;A&raquo; &nbsp;&nbsp; p = [1, 0, 0]',
        'il modello predice: &nbsp;&nbsp; q = [0.7, 0.2, 0.1]',
        ('cross-entropy = &minus;log(0.7)', '0.357', 'hl'),
        'poich&eacute; il target è certo (H(p)=0), qui cross-entropy e KL divergence coincidono',
    ]) +
    '<div class="mnote" style="margin-top:10px">caso generale, due distribuzioni non degeneri (rilevante per RLHF, &sect;16):</div>' +
    calc([
        'p (riferimento) = [0.5, 0.3, 0.2] &nbsp;&nbsp; q (policy nuova) = [0.7, 0.2, 0.1]',
        ('KL(p &Vert; q) = &Sigma; p&middot;log(p/q)', '0.092'),
        ('KL(q &Vert; p) = &Sigma; q&middot;log(q/p)', '0.085'),
        '<b>non sono uguali</b>: la KL divergence non è simmetrica, misura quanto è &laquo;sorprendente&raquo; q partendo da p, non il contrario',
    ]),
    cap='Cross-entropy = entropia del target + KL divergence fra target e predizione. Quando il target è una certezza (come nella nostra loss di training), l&rsquo;entropia è zero e i due coincidono: è per questo che nel resto della guida si parla sempre e solo di cross-entropy.')

CSS_EXTRA += """
.matvec{display:flex;align-items:center;justify-content:center;gap:14px;
  font:13px ui-monospace,Menlo,monospace;margin:6px 0}
.mv-mat{white-space:pre;background:var(--soft-bg);padding:8px 14px;
  border-radius:6px;border:1px solid var(--soft);line-height:1.5}
.mv-vec{background:var(--dim-bg);padding:8px 14px;border-radius:6px}
.mv-vec.res{background:var(--acc-bg);border:1px solid var(--acc);font-weight:700}
.mv-op{color:var(--mut);font-size:16px}
@media(max-width:640px){.matvec{flex-direction:column;gap:6px}}
"""
