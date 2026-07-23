[← Indice](../README.md)

---

## 18. Inferenza: cosa succede quando scrivi un prompt

Ora mettiamo tutto insieme e seguiamo un prompt reale, passo dopo passo.

**Prompt:** `"La capitale della Francia è"`

---

### 18.1 Prefill e decode: i due regimi

Prima di seguire l'esempio, va chiarita una distinzione che spiega gran parte del comportamento pratico degli LLM: la generazione avviene in **due fasi con caratteristiche computazionali opposte**.

#### Prefill

Elaborazione del prompt. Tutti i token dell'input vengono processati **contemporaneamente**, in un unico forward pass, sfruttando la maschera causale che permette di calcolare tutte le posizioni in parallelo mantenendo la correttezza.

Le matrici in gioco sono grandi (`[T, d] × [d, d]`), la GPU lavora a pieno regime. È una fase **compute-bound**: il limite sono i FLOP disponibili.

#### Decode

Generazione. Si produce **un token alla volta**, e ogni token dipende dal precedente — è irriducibilmente sequenziale.

Qui la matrice è degenere: un solo vettore `[1, d]` moltiplicato per i pesi. Il calcolo è banale, ma per farlo bisogna comunque **leggere dalla memoria l'intero modello** — decine di GB di pesi — per produrre un singolo token. È una fase **memory-bandwidth-bound**: il limite è quanto velocemente si spostano i dati dalla VRAM ai core, non quanti calcoli si sanno fare.

| | Prefill | Decode |
|---|---|---|
| Token processati | tutti insieme | uno alla volta |
| Parallelizzabile | sì | no |
| Collo di bottiglia | calcolo (FLOP) | banda di memoria |
| Utilizzo GPU | alto (>50%) | basso (spesso <10%) |
| Metrica associata | TTFT — *time to first token* | TPOT — *time per output token* |
| Scala con | lunghezza del prompt | lunghezza dell'output |

#### Perché questa distinzione conta davvero

Spiega diverse cose che si osservano usando un LLM:

- **La prima parola tarda, poi il testo scorre fluido.** Il ritardo iniziale è il prefill; il flusso successivo è il decode.
- **Un prompt lunghissimo rallenta l'avvio ma non la velocità di scrittura.** Sono due fasi distinte.
- **Il prezzo dei token di input è inferiore a quello dei token di output.** L'input si elabora in parallelo, l'output no: costa strutturalmente di più.
- **Il batching è essenziale.** Poiché il decode è limitato dalla memoria e non dal calcolo, servire 32 richieste insieme costa quasi quanto servirne una: si legge il modello una volta sola per tutte. È la ragione economica per cui l'inferenza si serve in batch.
- **La quantizzazione accelera moltissimo il decode.** Dimezzare i byte dei pesi dimezza il tempo di lettura — attacca esattamente il collo di bottiglia.
- **Lo speculative decoding funziona** proprio perché *verificare* k token è compute-bound e parallelizzabile, mentre generarli uno a uno è memory-bound. Si converte lavoro sequenziale in lavoro parallelo.

---

### Fase A — Prefill (elaborazione del prompt)

Tutti i token del prompt vengono processati **in un colpo solo, in parallelo**.

**Passo 1 — Tokenizzazione**

**"La"** _2361_ → **" capitale"** _18453_ → **" della"** _3037_ → **" Francia"** _25516_ → **" è"** _1122_

> 💡 Il prompt tokenizzato. L'ultima posizione è quella che produrrà la predizione.



**Passo 2 — Embedding**
Ogni ID diventa un vettore leggendo la riga corrispondente di `E`. Ottieni una matrice `[5, 4096]`.

**Passo 3 — Posizione**
RoPE ruota le componenti di query e key in base all'indice di posizione.

**Passo 4 — Attraversamento dei blocchi**

Per ciascuno degli N blocchi:


> **RMSNorm sui vettori**
> ↓
> **proietta in Q, K, V**
> ↓
> **punteggi QKᵀ/√d_k**
> ↓
> **maschera causale**
> ↓
> **softmax → pesi**
> ↓
> **media pesata dei V**
> ↓
> **salva K, V nella cache** — per il prossimo token
> ↓
> **somma residua**
> ↓
> **RMSNorm**
> ↓
> **feed-forward** — espandi → SwiGLU → comprimi
> ↓
> **somma residua**

> 💡 Ripetuto per ciascuno degli N blocchi.



**Cosa succede qualitativamente, strato per strato**

Non c'è una divisione netta, ma le analisi di interpretabilità indicano una progressione approssimativa:

| Profondità | Tipo di elaborazione |
|---|---|
| **Strati iniziali** | Caratteristiche superficiali: ricomposizione dei token in parole, categoria grammaticale, identità lessicale |
| **Strati intermedi** | Struttura sintattica, risoluzione dei riferimenti, recupero di fatti dal FFN, costruzione del significato di frase |
| **Strati finali** | Consolidamento verso la predizione: la rappresentazione si allinea allo spazio del vocabolario |

Per il nostro esempio, da qualche parte negli strati intermedi il vettore associato a `" è"` avrà raccolto — via attention — l'informazione da `" capitale"` e `" Francia"`, e il FFN avrà attivato i circuiti che codificano il fatto geografico.

**Passo 5 — Logit e softmax**

L'ultimo vettore (posizione 5) viene proiettato su `[V]` e normalizzato:


| | valore | |
| --- | ---: | :--- |
| " Parigi" | `0.890` | `█████████████░`  |
| " la" | `0.030` | `░░░░░░░░░░░░░░`  |
| " una" | `0.020` | `░░░░░░░░░░░░░░`  |



---

### Fase B — Decoding (generazione token per token)

Ora si sceglie un token e lo si aggiunge alla sequenza. Poi si ripete. Questa fase è memory-intensive: si genera **un token per volta**, quindi è intrinsecamente sequenziale.

#### Le strategie di campionamento

**Greedy** — prendi sempre il token con probabilità massima. Deterministico, ma tende a testo ripetitivo e piatto.

**Temperature** — si riscalano i logit prima della softmax:

$$P_i = \frac{e^{z_i/T}}{\sum_j e^{z_j/T}}$$

- `T < 1` → distribuzione più appuntita, output più prevedibile e conservativo
- `T = 1` → distribuzione originale del modello
- `T > 1` → distribuzione più piatta, output più vario e imprevedibile

**Top-k** — considera solo i k token più probabili, azzera il resto, rinormalizza. Impedisce di pescare code assurde.

**Top-p (nucleus)** — considera il più piccolo insieme di token la cui probabilità cumulata raggiunge `p` (es. 0,9). Adattivo: quando il modello è sicuro considera pochi token, quando è incerto ne considera molti. È la scelta più usata.

**Repetition penalty** — riduce i logit dei token già emessi, per contrastare i loop.

#### Il ciclo


| contesto | token generato |
| --- | --- |
| `La capitale della Francia è` | **" Parigi"** |
| `La capitale della Francia è Parigi` | **","** |
| `…Parigi,` | **" situata"** |
| `…` | `⟨eos⟩` → stop |

> 💡 Ogni token generato rientra nell'input per generare il successivo. È l'autoregressione.



Si termina al token speciale di fine sequenza, al raggiungimento del limite di lunghezza, o su una stop-sequence definita dall'applicazione.

---
