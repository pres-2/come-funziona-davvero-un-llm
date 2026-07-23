[← Indice](../README.md)

---

## 3. Tokenizzazione: dal testo ai numeri

### Il problema

Una rete neurale manipola numeri, non caratteri. Serve un dizionario testo → interi. Ma quale unità scegliere?

| Unità | Problema fatale |
|---|---|
| **Parole intere** | Vocabolario infinito. "gattino", "gattini", "gattone" sarebbero token separati e scorrelati. Ogni refuso o nome proprio diventa `<UNK>`, informazione persa. |
| **Caratteri singoli** | Sequenze lunghissime. L'attention costa `O(T²)`: quadruplicare T significa 16× il calcolo. |

### La soluzione: sotto-parole

Le parole frequenti restano intere, quelle rare si spezzano in pezzi **riutilizzabili**.

L'algoritmo standard è **BPE** (*Byte Pair Encoding*): si parte dai singoli byte e si fonde ripetutamente la coppia adiacente più frequente nel corpus, fino a raggiungere la dimensione di vocabolario voluta (tipicamente 32k–256k).


> **l o w   l o w e r   l o w e s t** — corpus iniziale: singoli caratteri
> ↓
> **lo w   lo w e r   lo w e s t** — fondi "l"+"o" → **lo**
> ↓
> **low   low e r   low e s t** — fondi "lo"+"w" → **low**
> ↓
> **… e così via, fino alla dimensione voluta**

> 💡 BPE fonde ripetutamente la coppia adiacente più frequente. Le parole comuni finiscono per essere un solo token, quelle rare restano scomposte in pezzi riutilizzabili.



**Byte-level BPE** (usato da GPT-2 in poi) opera sui **byte UTF-8** anziché sui caratteri Unicode. Vantaggio decisivo: il vocabolario di base ha esattamente 256 simboli e **nessun testo è mai fuori vocabolario**. Non esiste il token `<UNK>`.

### Le tre famiglie di algoritmi

| Algoritmo | Criterio di fusione | Usato da |
|---|---|---|
| **BPE** | la coppia più **frequente** | GPT, Llama, la maggioranza |
| **WordPiece** | la coppia che massimizza la **verosimiglianza** del corpus | BERT |
| **Unigram** | parte da un vocabolario grande e **rimuove** i token meno utili | T5, SentencePiece |

WordPiece sceglie la coppia che massimizza `P(ab)/(P(a)·P(b))` — quella la cui unione è più *informativa*, non semplicemente la più comune. Unigram lavora al contrario: stima un modello probabilistico sui token e pota iterativamente quelli il cui rimuovere costa meno.

### La tokenizzazione è greedy, e questo causa problemi

L'encoding applica le regole di fusione **nell'ordine in cui sono state apprese**, non cercando la segmentazione ottimale. Conseguenza: la tokenizzazione **non è composizionale**.


"unbelievable"→`["un", "bel", "ievable"]`"␣unbelievable"→`["unbeliev", "able"]`

> 💡 Un solo spazio iniziale cambia tutta la scomposizione, quindi i vettori che il modello riceve, quindi la risposta. La tokenizzazione **non è composizionale**.



Un semplice spazio iniziale cambia tutta la scomposizione, quindi i vettori che il modello riceve, quindi può cambiare la risposta. È la causa profonda di una classe di fenomeni fastidiosi:

- **Sensibilità alla spaziatura del prompt.** Uno spazio finale può degradare le prestazioni: il modello si aspetta di generare un token che *inizia* con lo spazio, ma quello spazio è già stato consumato.
- **Numeri.** `"1234"` può diventare `["123","4"]` o `["1","234"]` secondo il contesto. L'aritmetica ne soffre direttamente. Alcuni tokenizer moderni forzano le cifre a token singoli proprio per questo.
- **Glitch token.** Token presenti nel vocabolario ma quasi assenti nei dati (avanzi di deduplicazione, artefatti di scraping). Il loro embedding resta sostanzialmente casuale, e il modello si comporta in modo imprevedibile quando li incontra. Il caso famoso è `SolidGoldMagikarp` in GPT-2/3.

### Scegliere la dimensione del vocabolario

| V piccolo (32k) | V grande (256k) |
|---|---|
| Meno parametri di embedding | Più parametri (`V × d`) |
| Sequenze più lunghe → attention più costosa | Sequenze più corte → contesto effettivo maggiore |
| Softmax finale economica | Softmax finale costosa |
| Multilinguismo penalizzato | Multilinguismo migliore |

La tendenza recente è verso vocabolari grandi: con contesti lunghi, accorciare le sequenze vale più di quanto costino i parametri di embedding. Un vocabolario multilingue mal dimensionato penalizza pesantemente le lingue sottorappresentate — lo stesso contenuto può costare 2–3× più token in una lingua non latina.

---

### ▸ Il nostro modello — tokenizzazione

Immaginiamo che BPE, girato su un corpus italiano, abbia prodotto questi 12 token:

| ID | token | note |
|---|---|---|
| 0 | `<bos>` | inizio sequenza |
| 1 | `il` | articolo frequente → token intero |
| 2 | `␣gatt` | **radice**, senza desinenza |
| 3 | `o` | desinenza maschile singolare |
| 4 | `␣bev` | **radice** verbale |
| 5 | `e` | desinenza 3ª persona |
| 6 | `␣latt` | radice |
| 7 | `␣pan` | radice |
| 8 | `␣cagn` | radice |
| 9 | `a` | desinenza femminile |
| 10 | `ino` | suffisso diminutivo |
| 11 | `<eos>` | fine sequenza |

`␣` indica uno spazio iniziale. **Lo spazio fa parte del token**: `␣gatt` e `gatt` sarebbero token *diversi*, con ID e vettori diversi.

**Perché questo vocabolario è efficiente.** Con 8 radici e 4 desinenze si compongono decine di parole:


![Perché i sotto-token: la morfologia diventa composizionale. Il modello non impara “gattino” da zero — conosce già la radice e sa cosa fa il suffisso.](../assets/diagrams/bpe-composizionale.svg)

*Perché i sotto-token: la morfologia diventa composizionale. Il modello non impara “gattino” da zero — conosce già la radice e sa cosa fa il suffisso.*



| composizione | risultato |
| --- | --- |
| `␣gatt` + `o` | **␣gatto** |
| `␣gatt` + `a` | **␣gatta** |
| `␣gatt` + `ino` | **␣gattino** |
| `␣cagn` + `o` | **␣cagno** |
| `␣bev` + `e` | **␣beve** |
| `␣latt` + `e` | **␣latte** |

> 💡 Il modello non impara «gattino» da zero: conosce già la radice e sa cosa fa il suffisso.



Il modello non deve imparare "gattino" da zero: sa già cos'è `␣gatt`, sa già cosa fa `ino`. **La struttura morfologica della lingua diventa composizionale.** È questo che rende BPE potente, non solo la compressione.

Tokenizziamo la nostra frase:


**`⟨bos⟩`** _id 0_ → **il** _id 1_ → **␣gatt** _id 2_ → **o** _id 3_ → **␣bev** _id 4_

**T = 5 token** per 3 parole e 13 caratteri — in italiano il rapporto è peggiore che in inglese

> 💡 Le radici (verde) portano il significato, le desinenze (ambra) la morfologia.



Nota: `"il gatto beve"` è 3 parole ma **5 token**. In italiano il rapporto token/parola è peggiore che in inglese, perché i tokenizer sono ottimizzati sui corpora anglofoni: lo stesso testo costa di più.

> **Il costo nascosto della tokenizzazione.** Il modello da qui in avanti non vedrà mai più le lettere. Chiedergli "quante 'a' in *gatta*?" è come chiedere a qualcuno quante curve ha un logo che riconosce a colpo d'occhio: l'informazione è stata compressa via. Vedi §21 per le conseguenze.

---
