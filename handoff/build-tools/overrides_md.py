#!/usr/bin/env python3
"""Override manuali in Markdown puro per i blocchi che, nella versione
HTML originale, usavano layout troppo custom per una conversione
automatica pulita (griglie, gantt, split di matrici, ecc.)."""

OVERRIDES = {}

OVERRIDES['BPE_COMPOSE'] = """| composizione | risultato |
| --- | --- |
| `␣gatt` + `o` | **␣gatto** |
| `␣gatt` + `a` | **␣gatta** |
| `␣gatt` + `ino` | **␣gattino** |
| `␣cagn` + `o` | **␣cagno** |
| `␣bev` + `e` | **␣beve** |
| `␣latt` + `e` | **␣latte** |

> 💡 Il modello non impara «gattino» da zero: conosce già la radice e sa cosa fa il suffisso.
"""

OVERRIDES['DIST'] = """| token | logit | P | cumulata |
| --- | ---: | ---: | ---: |
| **␣latt** ★ | +1.392 | 0.1589 | 0.159 |
| ␣gatt | +1.368 | 0.1552 | 0.314 |
| ␣cagn | +1.245 | 0.1373 | 0.451 |
| ␣pan | +1.172 | 0.1275 | 0.579 |
| il | +0.574 | 0.0702 | 0.649 |
| o | +0.461 | 0.0627 | 0.712 |
| e | +0.410 | 0.0595 | 0.771 |
| ino | +0.400 | 0.0590 | 0.830 |
| a | +0.359 | 0.0566 | 0.887 |
| `⟨bos⟩` | 0.000 | 0.0395 | 0.926 |
| `⟨eos⟩` | 0.000 | 0.0395 | 0.966 |
| ␣bev | −0.148 | 0.0341 | 1.000 |

★ **␣latt** in cima. Ma **␣pan** è subito dietro: entrambi sono cibi, e con 4 dimensioni il modello non ha modo di sapere che *bere* richiede un liquido. **␣bev** ha la probabilità più bassa: una radice verbale non si ripete subito.
"""

OVERRIDES['TEMPERATURE'] = """| T | ␣latt | ␣gatt | ␣cagn | |
| --- | ---: | ---: | ---: | --- |
| 0.5 | 0.234 | 0.224 | 0.175 | _più appuntita_ |
| **1.0** | **0.159** | **0.155** | **0.137** | _nativa_ |
| 1.5 | 0.132 | 0.130 | 0.120 | _più piatta_ |

> 💡 T → 0 tende all'argmax, T → ∞ all'uniforme. La temperatura non aggiunge informazione: allarga solo la finestra da cui si pesca.
"""

OVERRIDES['GRADIENT'] = """| token | p | y | p − y | |
| --- | ---: | ---: | ---: | --- |
| ␣gatt | 0.1552 | 0 | **+0.1552** | abbassa |
| ␣cagn | 0.1373 | 0 | **+0.1373** | abbassa |
| **␣latt** | 0.1589 | 1 | **−0.8411** | **ALZA, molto** |
| ␣pan | 0.1275 | 0 | **+0.1275** | abbassa |
| il | 0.0702 | 0 | +0.0702 | |
| … | … | … | **somma = 0.000000** | |

> 💡 La somma dei gradienti è **sempre** zero: la softmax conserva la massa totale, quindi alzare un logit implica abbassare gli altri.
"""

OVERRIDES['TOK_EXAMPLES'] = """| parola | scomposizione | token |
| --- | --- | ---: |
| "intelligenza" | `["intellig", "enza"]` | 2 |
| "the" | `["the"]` | 1 |
| "antidisestablish" | `["anti", "dis", "establ", "ish"]` | 4 |
"""

OVERRIDES['MAJORITY'] = """```
domanda → ragionamento A → 42  ✓
          ragionamento B → 42  ✓
          ragionamento C → 17  ✗
          ragionamento D → 42  ✓
                             ↓
                         maggioranza → 42
```

> 💡 Gli errori divergono in direzioni diverse (infiniti modi di sbagliare), le risposte corrette convergono (un modo solo di avere ragione). La maggioranza filtra il rumore.
"""

OVERRIDES['STAR'] = """```
                  il modello genera
                 ragionamento + risposta
                          │
            ┌─────────────┴─────────────┐
            │                           │
     risposta CORRETTA           risposta SBAGLIATA
            │                           │
   salva (domanda,              fornisci la risposta
   ragionamento,                come "hint", chiedi di
   risposta)                    ragionare a ritroso
            │                           │
            └─────────────┬─────────────┘
                           ↓
          fine-tuning supervisionato sul dataset raccolto
                           ↓
                       ↻ ripeti
```

> 💡 Il ramo con l'*hint* («rationalization») è la parte astuta: recupera segnale anche dai fallimenti, che altrimenti andrebbero persi.
"""

OVERRIDES['GEN_LOOP'] = """| contesto | token generato |
| --- | --- |
| `La capitale della Francia è` | **" Parigi"** |
| `La capitale della Francia è Parigi` | **","** |
| `…Parigi,` | **" situata"** |
| `…` | `⟨eos⟩` → stop |

> 💡 Ogni token generato rientra nell'input per generare il successivo. È l'autoregressione.
"""

OVERRIDES['PIPE_BUBBLE'] = """```
tempo →
GPU0: [F0][F1][F2][F3]..........[B3][B2][B1][B0]
GPU1: ....[F0][F1][F2][F3][B3][B2][B1][B0]....
GPU2: ........[F0][F1][F2][F3][B3][B2][B1][B0]

        [Fn] = forward micro-batch n
        [Bn] = backward micro-batch n
        .... = bolla (GPU in attesa, nessun lavoro)
```

> 💡 La **bolla**: le GPU a valle aspettano. Si spezza il batch in micro-batch per riempire i buchi — con P=8 stadi e m=64 micro-batch lo spreco scende al 10%.
"""

OVERRIDES['TP_SPLIT'] = """```
W_up  [d, d_ff]  divisa per COLONNE:
    GPU 0 ──▶ colonne 1..d_ff/2
    GPU 1 ──▶ colonne d_ff/2..d_ff

W_down  [d_ff, d]  divisa per RIGHE:
    GPU 0 ──▶ righe 1..d_ff/2
    GPU 1 ──▶ righe d_ff/2..d_ff
```

Ogni GPU calcola la propria metà, poi **all-reduce** delle uscite parziali.

> 💡 Il taglio colonne-poi-righe fa sì che serva una sola sincronizzazione per FFN invece di due.
"""

OVERRIDES['DIMS_MEANING'] = """| dim0 | dim1 | dim2 | dim3 |
| :---: | :---: | :---: | :---: |
| animale | azione | cibo | morfologia |

> 💡 Per leggibilità immaginiamo che le 4 dimensioni si siano specializzate così. In un modello reale non è mai così pulito.
"""

OVERRIDES['SCORES_SCALED'] = """punteggi / √2 = `[0.000, −0.055, −0.428, 0.000, 0.601]`
"""

OVERRIDES['ATTN_CONCAT'] = """```
attn_out[␣bev] = [0.076, 0.308 | 0.064, 0.289]
                  └─ testa 0 ─┘ └─ testa 1 ─┘
```

> 💡 Le uscite delle due teste vengono concatenate per riformare un vettore di dimensione d = 4.
"""

OVERRIDES['MATVEC_EX'] = """```
M = [ 2  0 ]      v = (1, 1)      M·v = (2, 3)
    [ 0  3 ]
```

| componente | calcolo | risultato |
| --- | --- | ---: |
| 0 | (2)(1) + (0)(1) | `2` |
| 1 | (0)(1) + (3)(1) | `3` |

> 💡 Ogni componente del risultato è il prodotto scalare fra una riga di M e il vettore. Questa matrice M «allunga» lo spazio: raddoppia la prima direzione, la triplica sulla seconda — è una trasformazione.
"""

OVERRIDES['ENTROPY_TABLE'] = """| distribuzione | H (bit) | |
| --- | ---: | --- |
| moneta equa [0.5, 0.5] | 1.00 | _1 bit: basta una domanda sì/no_ |
| dado a 6 facce [1/6, …] | 2.58 | _più esiti possibili → più incertezza_ |
| **quasi certa** [0.97, 0.01, 0.01, 0.01] | 0.24 | _un esito domina → poca sorpresa attesa_ |
| uniforme su 4 esiti [0.25×4] | 2.00 | _massima incertezza possibile su 4 esiti_ |

> 💡 L'entropia misura l'incertezza media di una distribuzione. Più è concentrata su pochi esiti, più è bassa; è massima quando tutti gli esiti sono equiprobabili.
"""

OVERRIDES['HEADS'] = """| | testa 0 | testa 1 |
| --- | :---: | :---: |
| dimensioni | [0, 1] | [2, 3] |
| cattura | animale · azione | cibo · morfologia |
| tipo di domanda | «chi fa cosa» | «di cosa si parla» |

> 💡 Con d=4 e h=2, ogni testa lavora su d_head = 2 dimensioni. Il costo totale è lo stesso di una testa piena, ma il modello guadagna prospettive indipendenti.
"""

OVERRIDES['TENSOR_SHAPES'] = """| tensore | shape | note |
| --- | :---: | --- |
| input ids | `[B, T]` | interi |
| embedding lookup | `[B, T, d]` | float |
| RMSNorm | `[B, T, d]` | |
| q = x W_q | `[B, h, T, d_k]` | h teste |
| k = x W_k | `[B, g, T, d_k]` | g gruppi (GQA) |
| v = x W_v | `[B, g, T, d_k]` | g gruppi (GQA) |
| scores = q @ kᵀ | `[B, h, T, T]` | ⚠ esplode con T |
| attn out | `[B, T, d]` | dopo softmax e @ v |
| W_o, + residuo | `[B, T, d]` | |
| hidden FFN | `[B, T, d_ff]` | espansione |
| W_down, + residuo | `[B, T, d]` | |
| logits | `[B, T, V]` | ⚠ anche questo enorme |

**scores** con B=1, h=32, T=8192 in bf16: 32 × 8192² × 2 byte = **4,3 GB per singolo strato**.
**logits** con T=8192, V=128k in fp32: **4,2 GB**.

> 💡 È esattamente il tensore [B,h,T,T] che FlashAttention non materializza mai.
"""
