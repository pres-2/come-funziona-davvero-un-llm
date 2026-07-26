[← Indice](../README.md)

---

# Parte 5 — Far girare il modello

Inferenza (prefill/decode), le ottimizzazioni pratiche, e l'infrastruttura hardware e distribuita.

**In questo file:**

- [5.1 Inferenza: cosa succede quando scrivi un prompt](#51-inferenza-cosa-succede-quando-scrivi-un-prompt)
- [5.2 Ottimizzazioni pratiche dell'inferenza](#52-ottimizzazioni-pratiche-dellinferenza)
- [5.3 Infrastruttura: l'hardware e il calcolo distribuito](#53-infrastruttura-lhardware-e-il-calcolo-distribuito)

---

## 5.1 Inferenza: cosa succede quando scrivi un prompt

Ora mettiamo tutto insieme e seguiamo un prompt reale, passo dopo passo.

**Prompt:** `"La capitale della Francia è"`

---

### 5.1.1 Prefill e decode: i due regimi

Prima di seguire l'esempio, va chiarita una distinzione che spiega gran parte del comportamento pratico degli LLM: la generazione avviene in **due fasi con caratteristiche computazionali opposte**.

![Due regimi opposti. Il prefill è limitato dal calcolo, il secondo dalla banda di memoria — da qui quasi tutte le scelte di ottimizzazione e prezzo.](../assets/diagrams/prefill-vs-decode.svg)

*Due regimi opposti. Il prefill è limitato dal calcolo, il decode dalla banda di memoria — da qui quasi tutte le scelte di ottimizzazione e prezzo.*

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

---

## 5.2 Ottimizzazioni pratiche dell'inferenza

### KV cache

**Il problema.** Per generare il token 101 servono le Key e Value dei token 1–100. Ricalcolarle a ogni passo significa ripetere lo stesso lavoro migliaia di volte.

**La soluzione.** Si memorizzano K e V di ogni token in ogni strato. Al passo successivo si calcolano solo quelli del token nuovo.

**Il costo.** La memoria cresce linearmente col contesto:

$$\text{memoria} = 2 \times N_{\text{strati}} \times T \times d_{kv} \times \text{byte per elemento}$$

Per un modello da 70B con contesto lungo, questo arriva facilmente a decine di GB — spesso più dei pesi del modello stessi. È il motivo per cui esistono GQA e MQA (§2.6).

### PagedAttention: la matematica dell'indirizzamento

La KV cache di ogni sequenza cresce token dopo token, e la sua lunghezza finale non si conosce in anticipo. Allocarla **contigua** in memoria costringe a riservare in anticipo il caso peggiore (la lunghezza massima di contesto supportata), anche se la sequenza reale si ferma molto prima — memoria riservata ma mai usata, sprecata per **frammentazione**.

**▸ Esempio numerico.** Contesto massimo `2048` token, sequenza reale lunga `220` token:

| allocazione | slot riservati | spreco |
| --- | ---: | ---: |
| contigua (worst-case) | 2048 | **89,3%** |
| a blocchi, `block_size=16` | `⌈220/16⌉ × 16 = 224` | **1,8%** |

**PagedAttention** (§5.3) risolve questo esattamente come la memoria virtuale di un sistema operativo risolve lo stesso problema per la RAM: la KV cache è divisa in **blocchi di dimensione fissa** (`block_size`, tipicamente 16 token), allocati **non contigui** e assegnati alla sequenza solo mano a mano che servono. Ogni sequenza ha una **tabella delle pagine** che mappa il suo indice di blocco *logico* (0, 1, 2, ...) al blocco *fisico* effettivo in memoria (che può stare ovunque):

$$\text{blocco\_logico}(i) = \left\lfloor \frac{i}{\text{block\_size}} \right\rfloor, \qquad \text{offset}(i) = i \bmod \text{block\_size}$$

$$\text{blocco\_fisico} = \text{tabella\_pagine}[\text{sequenza}][\text{blocco\_logico}(i)]$$

dove `i` è la posizione logica del token nella sequenza. Per leggere o scrivere la Key/Value del token `i`, si calcola prima a quale blocco logico appartiene e con quale offset (aritmetica pura, nessun accesso a memoria), poi si consulta la tabella delle pagine di quella sequenza per trovare **dove quel blocco vive fisicamente**, ed è lì — non in una posizione calcolabile direttamente dalla posizione logica — che si legge o scrive.

**▸ Esempio di indirizzamento.** Token in posizione logica `i=37`, `block_size=16`:

$$\text{blocco\_logico} = \lfloor 37/16 \rfloor = 2, \qquad \text{offset} = 37 \bmod 16 = 5$$

Il token 37 è il 6° elemento (offset 5, contando da 0) del 3° blocco logico (indice 2) della sua sequenza — ma quel blocco logico 2 potrebbe fisicamente risiedere ovunque nella memoria GPU (es. nel blocco fisico 47, se è lì che l'allocatore lo ha messo): la tabella delle pagine è l'unica cosa che collega le due cose. Esattamente questa indirezione è ciò che permette il **prefix caching** e la condivisione copy-on-write discussi in §5.3: due sequenze con lo stesso prefisso possono avere voci di tabella diverse che puntano **allo stesso blocco fisico**, senza mai duplicare i dati.

### FlashAttention

La matrice di attention `[T, T]` per T = 32.000 avrebbe un miliardo di elementi. Scriverla e rileggerla dalla memoria della GPU è il vero collo di bottiglia — non i FLOP.

FlashAttention riorganizza il calcolo a blocchi che stanno nella memoria veloce on-chip (SRAM), calcolando la softmax in modo incrementale. **Non materializza mai la matrice completa.** Stesso risultato matematico, molte volte più veloce e con memoria lineare in T.

#### Il problema che sembra impedirlo: la softmax "vede" tutta la riga

La softmax di una riga di punteggi `s_1, \dots, s_T` è:

$$\text{softmax}(s)_j = \frac{e^{s_j - m}}{\sum_i e^{s_i - m}}, \qquad m = \max_i s_i$$

Il massimo `m` si sottrae per stabilità numerica (§3.3.5): senza, `e^{s_j}` con punteggi anche moderatamente grandi esplode in overflow. Il problema è che calcolare `m` e la somma al denominatore richiede, apparentemente, di aver già visto **tutti** i `T` punteggi — il che sembra costringere a materializzare l'intera riga prima di poter scrivere anche un solo peso normalizzato. Se questo fosse vero, elaborare l'attention a blocchi (necessario per stare nella SRAM) sarebbe impossibile per la softmax, anche se lo è per gli altri passaggi (i prodotti matriciali).

#### L'idea: una softmax "in streaming"

Il trucco è aggiornare **in modo incrementale** una stima parziale di `m`, della somma, e dell'output pesato, mano a mano che nuovi blocchi di key/value arrivano — **correggendo retroattivamente** ciò che era già stato accumulato, ogni volta che si scopre un massimo più grande di quello visto finora.

Si mantengono tre quantità, aggiornate blocco per blocco:

- `m` — il massimo dei punteggi visti finora (non quello vero e definitivo, solo quello **fin qui**)
- `l` — la somma di `e^{s_j - m}` per i punteggi visti finora, riferita all'`m` corrente
- `O` — l'output pesato **non normalizzato**, `Σ e^{s_j-m} \cdot V_j`, anch'esso riferito all'`m` corrente

Quando arriva un nuovo blocco con punteggi `s_j` (`j` nel blocco) e massimo locale `m_{\text{loc}}`:

$$m_{\text{new}} = \max(m_{\text{old}}, m_{\text{loc}})$$

Se il nuovo massimo è più grande di quello vecchio, tutto ciò che era stato accumulato finora è riferito a un `m` ormai troppo piccolo — va **riscalato**:

$$\alpha = e^{m_{\text{old}} - m_{\text{new}}}$$

$$l_{\text{new}} = \alpha \cdot l_{\text{old}} + \sum_{j \in \text{blocco}} e^{s_j - m_{\text{new}}}, \qquad O_{\text{new}} = \alpha \cdot O_{\text{old}} + \sum_{j \in \text{blocco}} e^{s_j - m_{\text{new}}} V_j$$

`α ≤ 1` sempre (perché `m_new ≥ m_old`): è un fattore di correzione che "sgonfia" i contributi passati esattamente della quantità giusta per renderli coerenti con il nuovo massimo — nessuna informazione viene persa, non serve mai tornare indietro sui blocchi già processati. Dopo l'ultimo blocco, l'output vero è semplicemente `O / l`.

**Perché è corretto.** Per induzione: dopo ogni blocco, `(m, l, O)` rappresentano esattamente il massimo, la somma e l'output pesato di *tutti* i token visti finora — solo espressi relativamente al massimo corrente invece che al massimo finale (che non si conosce ancora). Il passo successivo semplicemente li "ri-esprime" rispetto a un massimo aggiornato. Il risultato finale, dopo l'ultimo blocco, è identico bit per bit (a meno di arrotondamento) alla softmax calcolata in un colpo solo su tutta la riga.

---

### ▸ Il nostro modello — online softmax a blocchi

Prendiamo la testa 0 dell'ultima posizione (`␣bev`), con i 5 punteggi già calcolati in §2.6 (`Q·K/√d_k`): `[0,000, -0,055, -0,428, 0,000, 0,601]` per `⟨bos⟩, il, ␣gatt, o, ␣bev`, e i rispettivi Value (dimensioni 0-1): `(0,0), (0.2,0.1), (0.9,-0.1), (0,0), (-0.2,0.9)`.

Dividiamo le 5 posizioni in **due blocchi**: `{⟨bos⟩, il, ␣gatt}` e `{o, ␣bev}` — come farebbe FlashAttention processandole una alla volta invece che tutte insieme.

**Blocco 1** (`m` parte da `-∞`, quindi il primo blocco non ha nulla da correggere: `α=0`):

| | valore |
| --- | ---: |
| punteggi del blocco | 0,000 · -0,055 · -0,428 |
| m_locale | 0,000 |
| m_new = max(-∞, 0,000) | **0,000** |
| exp(s_j - m_new) | 1,0000 · 0,9465 · 0,6518 |
| l: 0 → | **2,5983** |
| O: (0,0) → | **(0,7759, 0,0295)** |

**Blocco 2** (arriva un punteggio più alto, 0,601: bisogna correggere tutto l'accumulato finora):

| | valore |
| --- | ---: |
| punteggi del blocco | 0,000 · 0,601 |
| m_locale | 0,601 |
| m_new = max(0,000, 0,601) | **0,601** |
| α = exp(m_old − m_new) = exp(−0,601) | **0,5483** |
| exp(s_j − m_new) | 0,5483 · 1,0000 |
| l: 2,5983·0,5483 + (0,5483+1,0000) = | **2,9728** |
| O: 0,7759·0,5483+... , 0,0295·0,5483+... = | **(0,2254, 0,9162)** |

**Output finale** = `O / l` = `(0,2254/2,9728, 0,9162/2,9728)` = **`(0,0758, 0,3082)`**.

> 💡 Confronto con la softmax calcolata in un colpo solo su tutta la riga (§2.6): pesi `[0,184, 0,175, 0,120, 0,184, 0,336]`, output `(0,0758, 0,3082)`. **Identico**, cifra per cifra, all'output ottenuto processando due blocchi separatamente e correggendo in corsa. Questo è tutto ciò che FlashAttention fa in più rispetto a un'attention "ingenua": stessa matematica, mai più di un blocco in memoria veloce alla volta.

Con `T` grande, il guadagno è che `m`, `l`, `O` occupano uno spazio **costante** (non `O(T)`): la matrice `[T,T]` non esiste mai per intero, né in SRAM né in memoria principale — da qui la memoria lineare in `T` invece che quadratica.

### Quantizzazione

Ridurre la precisione numerica dei pesi: da fp16 (16 bit) a int8 o int4. Un modello da 70B passa da ~140 GB a ~35 GB in int4, con perdita di qualità contenuta se si usano schemi accorti (GPTQ, AWQ, che preservano i pesi più sensibili).

### Speculative decoding

Un modello piccolo e veloce propone k token; il modello grande li verifica tutti **in un unico forward pass** (verificare è parallelizzabile, generare no). I token corretti si accettano in blocco, dal primo errore si riparte. Risultato identico al decoding normale, ma 2–3× più veloce.

### Continuous batching

Servire più richieste insieme sfrutta meglio la GPU. Invece di aspettare che l'intero batch finisca, le sequenze completate escono e nuove richieste entrano immediatamente negli slot liberi. È il meccanismo alla base di server come vLLM.

---

---

## 5.3 Infrastruttura: l'hardware e il calcolo distribuito

Questa sezione risponde alle domande "come si addestra davvero", "perché servono migliaia di GPU", "cosa succede quando la memoria non basta".

---

### 5.3.1 Come è fatta una GPU e perché conta

Una GPU non è "un processore veloce": è una macchina progettata per fare **la stessa operazione su moltissimi dati insieme**.

**Gerarchia di memoria** (esempio H100, gli ordini di grandezza sono ciò che conta):

| Livello | Capacità | Banda | Latenza |
|---|---|---|---|
| Registri | ~256 KB per SM | enorme | ~1 ciclo |
| SRAM / shared memory | ~228 KB per SM | ~20 TB/s | ~20 cicli |
| L2 cache | 50 MB | ~7 TB/s | ~200 cicli |
| HBM (VRAM) | 80 GB | 3,35 TB/s | ~500 cicli |
| Host RAM (via PCIe) | TB | 64 GB/s | ~10.000 cicli |

**Il punto fondamentale:** ogni livello è ~10× più grande e ~5× più lento del precedente. Un kernel efficiente massimizza il riuso dei dati nei livelli veloci. FlashAttention è esattamente questo: una riscrittura dell'attention che tiene i blocchi in SRAM.

**Tensor Core.** Unità dedicate alle moltiplicazioni matriciali su piccoli blocchi (es. 16×16). Sono ~10× più veloci dei core generici, ma solo per operazioni matriciali in precisione ridotta. È la ragione hardware per cui il Transformer domina: quasi ogni sua operazione è una matmul.

**Utilizzo pratico:** un'operazione elemento-per-elemento (aggiungere due tensori) non usa i Tensor Core ed è memory-bound. Da qui l'importanza del **kernel fusion**: combinare più operazioni elementari in un solo kernel per leggere la memoria una volta sola. `torch.compile` fa questo automaticamente.

---

### 5.3.2 Le cinque dimensioni del parallelismo

Nessuna GPU può contenere un modello frontiera. Le strategie si combinano.

#### 1. Data Parallelism (DP)

Ogni GPU ha una **copia completa** del modello e processa un mini-batch diverso. Dopo il backward, i gradienti vengono mediati con un **all-reduce**.

![I tre parallelismi principali. Regola pratica: TP dove la banda è massima, PP dove è minima, DP per il resto.](../assets/diagrams/parallelismo.svg)

*I tre parallelismi principali. Regola pratica: TP dove la banda è massima, PP dove è minima, DP per il resto.*

- **Comunicazione:** `2 × N` byte per passo (ring all-reduce), indipendente dal numero di GPU
- **Limite:** ogni GPU deve contenere modello + ottimizzatore (16 byte/parametro). Impossibile oltre ~3B parametri su una H100 da 80 GB.

#### 2. ZeRO / FSDP — sharding dello stato

Invece di replicare, si **partiziona**. Tre stadi progressivi:

| Stadio | Cosa partiziona | Memoria per GPU (N param, P GPU) |
|---|---|---|
| ZeRO-1 | stati ottimizzatore | `4N + 12N/P` |
| ZeRO-2 | + gradienti | `2N + 14N/P` |
| ZeRO-3 (FSDP) | + pesi | `16N/P` |

Con ZeRO-3, i pesi di uno strato vengono raccolti (**all-gather**) subito prima di usarlo e scartati subito dopo. Si scambia comunicazione con memoria.

Costo: ~1,5× la comunicazione del DP puro, ma consente di addestrare modelli che altrimenti non entrerebbero. È la base di PyTorch FSDP e DeepSpeed.

#### 3. Tensor Parallelism (TP)

Si divide **una singola matrice** fra GPU. Per il FFN:


```
W_up  [d, d_ff]  divisa per COLONNE:
    GPU 0 ──▶ colonne 1..d_ff/2
    GPU 1 ──▶ colonne d_ff/2..d_ff

W_down  [d_ff, d]  divisa per RIGHE:
    GPU 0 ──▶ righe 1..d_ff/2
    GPU 1 ──▶ righe d_ff/2..d_ff
```

Ogni GPU calcola la propria metà, poi **all-reduce** delle uscite parziali.

> 💡 Il taglio colonne-poi-righe fa sì che serva una sola sincronizzazione per FFN invece di due.



Ogni GPU calcola `x @ W_up^(i)`, applica l'attivazione, calcola `@ W_down^(i)`, e si fa un **all-reduce** delle uscite parziali. Per l'attention si dividono le teste.

- **Comunicazione:** 2 all-reduce per strato — **enorme**
- **Vincolo:** praticabile solo **dentro un nodo**, su NVLink (900 GB/s). Attraverso Ethernet/InfiniBand (~50–400 GB/s) la latenza uccide le prestazioni.
- **Uso tipico:** TP=8 (le 8 GPU di un nodo DGX)

#### 4. Pipeline Parallelism (PP)

Strati diversi su GPU diverse. GPU 0 tiene gli strati 0–7, GPU 1 gli 8–15, ecc.

**Il problema della bolla.** Ingenuamente, GPU 1 aspetta GPU 0:


```
tempo →
GPU0: [F0][F1][F2][F3]..........[B3][B2][B1][B0]
GPU1: ....[F0][F1][F2][F3][B3][B2][B1][B0]....
GPU2: ........[F0][F1][F2][F3][B3][B2][B1][B0]

        [Fn] = forward micro-batch n
        [Bn] = backward micro-batch n
        .... = bolla (GPU in attesa, nessun lavoro)
```

> 💡 La **bolla**: le GPU a valle aspettano. Si spezza il batch in micro-batch per riempire i buchi — con P=8 stadi e m=64 micro-batch lo spreco scende al 10%.



Si spezza il batch in **micro-batch** per riempire i buchi. La frazione di tempo sprecato è:

$$\text{bolla} = \frac{P - 1}{m + P - 1}$$

con P stadi e m micro-batch. Con P=8 e m=64: 10% di spreco. Schedule avanzate (1F1B interleaved) lo riducono ulteriormente.

- **Comunicazione:** minima — solo le attivazioni al confine fra stadi. Adatta a collegamenti lenti fra nodi.

#### 5. Sequence / Context Parallelism

Si divide la **sequenza** fra GPU. Necessario per contesti molto lunghi, dove anche una sola sequenza non entra in memoria. Richiede scambio di K/V fra GPU durante l'attention (**Ring Attention**: i blocchi K/V circolano fra le GPU in anello mentre si accumula il risultato).

#### Come si combinano

Configurazione tipica per un training frontiera su 4096 GPU:


| | |
| --- | ---: |
| TP = 8 | dentro il nodo — NVLink, 900 GB/s |
| PP = 8 | fra nodi vicini — poca comunicazione |
| DP = 64 | replica del resto |
| **totale** | **8 × 8 × 64 = 4096 GPU** |

> 💡 La regola: **TP dove la banda è massima, PP dove è minima, DP per il resto.**



La regola: **TP dove la banda è massima, PP dove è minima, DP per il resto.**

---

### 5.3.3 Le primitive di comunicazione

| Operazione | Cosa fa | Volume |
|---|---|---|
| **All-reduce** | somma su tutte le GPU, risultato a tutte | `2(P−1)/P × S` |
| **All-gather** | ogni GPU raccoglie i pezzi delle altre | `(P−1)/P × S` |
| **Reduce-scatter** | somma e distribuisce i pezzi | `(P−1)/P × S` |
| **All-to-all** | ogni GPU manda un pezzo diverso a ciascuna | `S` |

`all-reduce = reduce-scatter + all-gather`. L'implementazione **ring** raggiunge il volume ottimale ed è quella usata da NCCL.

L'all-to-all è la primitiva dei MoE (instradare i token verso gli esperti) ed è la più costosa — motivo per cui i MoE hanno requisiti di rete particolarmente severi.

---

### 5.3.4 Gradient checkpointing

Le attivazioni salvate per il backward dominano la memoria. Il checkpointing le **ricalcola** invece di conservarle.

- Salvi solo l'ingresso di ogni blocco (o di ogni gruppo di blocchi)
- Nel backward, rifai il forward di quel blocco per rigenerare le attivazioni interne

**Trade-off:** memoria da `O(L)` a `O(√L)` con checkpoint ogni `√L` strati; costo ~33% di FLOP in più (un forward extra su tre passaggi totali).

Il **checkpointing selettivo** è la pratica moderna: si ricalcolano solo le operazioni economiche ma voluminose (attivazioni, softmax) e si conservano quelle costose (le matmul). Recupera gran parte della memoria a costo quasi nullo.

---

### 5.3.5 Cosa va storto in un training reale

**Loss spike.** La loss salta improvvisamente di ordini di grandezza. Cause tipiche: un batch con dati anomali, instabilità numerica, learning rate troppo alto per la fase corrente. Rimedi: gradient clipping aggressivo, rollback all'ultimo checkpoint saltando i dati incriminati, riduzione temporanea del LR.

**Divergenza silenziosa.** La loss non esplode ma smette di scendere. Spesso è saturazione delle attivazioni o collasso dell'attention (tutte le teste che guardano lo stesso token). Si diagnostica monitorando la norma delle attivazioni e l'entropia dell'attention per strato.

**Guasti hardware.** Su 4096 GPU per settimane, i guasti sono **certi**, non probabili. Un training frontiera fa checkpoint ogni 15–60 minuti e ha logica di riavvio automatico. Il MTBF effettivo di un cluster di quel tipo si misura in ore.

**Straggler.** Una GPU più lenta (throttling termico, ECC error recovery) rallenta l'intero all-reduce, che è un'operazione sincrona. Si monitora la varianza dei tempi per passo e si esclude il nodo lento.

**Non determinismo.** Anche con lo stesso seed, l'ordine di riduzione in floating point varia fra esecuzioni: `(a+b)+c ≠ a+(b+c)`. Riprodurre bit-per-bit un training richiede impostazioni deterministiche che costano prestazioni. In pratica si accetta la riproducibilità statistica.

---

### 5.3.6 Servire il modello in produzione

#### Le metriche

| Metrica | Definizione | Cosa influenza |
|---|---|---|
| **TTFT** | tempo al primo token | qualità percepita, dipende dal prefill |
| **TPOT** | tempo per token successivo | velocità di scrittura percepita |
| **Throughput** | token/s totali del sistema | costo per richiesta |
| **Goodput** | richieste/s che rispettano l'SLA | metrica economicamente rilevante |

Latenza e throughput sono in **tensione diretta**: batch più grandi aumentano il throughput ma allungano il TTFT delle richieste in coda.

#### Continuous batching

Il batching statico aspetta che tutta la coorte finisca — se una richiesta genera 1000 token e le altre 10, le altre 9 GPU-slot restano ferme.

Il **continuous batching** (o *iteration-level scheduling*) opera a livello di singolo passo di decode: appena una sequenza emette il token di fine, il suo slot viene immediatamente riempito da una richiesta in attesa. Guadagno tipico: 2–4× di throughput.

#### PagedAttention

La KV cache ha lunghezza imprevedibile a priori. Allocare contiguamente il caso peggiore spreca l'80% della memoria per frammentazione.

**PagedAttention** (alla base di vLLM) applica l'idea della memoria virtuale: la cache è divisa in **blocchi di dimensione fissa** (es. 16 token), non contigui, con una tabella di pagine per sequenza. Vantaggi:

- frammentazione ridotta a <4%
- **condivisione di prefisso**: più richieste con lo stesso prompt di sistema condividono fisicamente i blocchi, con copy-on-write
- batch effettivi molto più grandi a parità di VRAM

#### Prefix caching

Se molte richieste condividono un prefisso (system prompt, few-shot examples, un documento lungo), se ne calcola la KV cache **una volta sola** e la si riusa. È ciò che i provider commercializzano come "prompt caching": riduce sia latenza sia costo, tipicamente di un ordine di grandezza sui token cacheati.

#### Disaggregated serving

Prefill e decode hanno profili opposti (compute-bound vs memory-bound). Eseguirli sulle stesse GPU significa che uno dei due usa male l'hardware, e che un prefill lungo blocca il decode di altre richieste.

L'architettura moderna li **separa su pool distinti**: GPU dedicate al prefill (ottimizzate per FLOP), GPU dedicate al decode (ottimizzate per banda e batch grandi), con trasferimento della KV cache fra i due. Elimina l'interferenza e permette di scalare i due pool indipendentemente.

---

### 5.3.7 Quantizzazione: i metodi in dettaglio

#### La formula base

Quantizzazione affine a b bit:

$$s = \frac{\max(x) - \min(x)}{2^b - 1}, \qquad q = \text{round}\left(\frac{x}{s}\right) + z$$

Dequantizzazione: `x̂ = s(q − z)`. L'errore è limitato da `s/2`.

**Granularità:** per-tensore (un solo `s`, veloce ma impreciso), per-canale (uno per riga, standard), per-gruppo (uno ogni 64–128 pesi, massima qualità).

#### Il problema degli outlier

Nei LLM oltre ~6B parametri emergono **outlier sistematici**: poche dimensioni del flusso residuo assumono valori 10–100× più grandi delle altre, in modo consistente. Un solo outlier gonfia il range e schiaccia tutti gli altri pesi in pochi livelli di quantizzazione.

Soluzioni:

- **LLM.int8()** — isola le dimensioni outlier e le calcola in fp16, il resto in int8
- **GPTQ** — quantizza una colonna alla volta, aggiornando le rimanenti per compensare l'errore introdotto (usa un'approssimazione dell'hessiana)
- **AWQ** — identifica il ~1% di pesi *salienti* (quelli con attivazioni grandi) e li riscala prima di quantizzare, proteggendoli
- **SmoothQuant** — sposta matematicamente la difficoltà dalle attivazioni ai pesi con una trasformazione equivalente

#### Cosa quantizzare

| Target | Guadagno | Rischio |
|---|---|---|
| Solo pesi (W8A16, W4A16) | memoria e banda | basso |
| Pesi + attivazioni (W8A8) | anche calcolo (int8 tensor core) | medio |
| KV cache (int8/fp8) | contesti molto più lunghi | medio-basso |
| Sotto 4 bit | massimo | degrado spesso inaccettabile |

**Quantization-aware training** (simulare la quantizzazione durante il fine-tuning) recupera gran parte del degrado, ma richiede un ciclo di training aggiuntivo.

**Nota controintuitiva:** quantizzare accelera il decode più di quanto ci si aspetti dai FLOP, perché il collo di bottiglia è la lettura dei pesi. Dimezzare i byte dimezza quasi esattamente il tempo per token.


---
