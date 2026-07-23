[← Indice](../README.md)

---

## 20. Infrastruttura: l'hardware e il calcolo distribuito

Questa sezione risponde alle domande "come si addestra davvero", "perché servono migliaia di GPU", "cosa succede quando la memoria non basta".

---

### 20.1 Come è fatta una GPU e perché conta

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

### 20.2 Le cinque dimensioni del parallelismo

Nessuna GPU può contenere un modello frontiera. Le strategie si combinano.

#### 1. Data Parallelism (DP)

Ogni GPU ha una **copia completa** del modello e processa un mini-batch diverso. Dopo il backward, i gradienti vengono mediati con un **all-reduce**.

```
GPU 0: modello completo + batch A ─┐
GPU 1: modello completo + batch B ─┼─→ all-reduce gradienti → stesso update
GPU 2: modello completo + batch C ─┘
```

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

### 20.3 Le primitive di comunicazione

| Operazione | Cosa fa | Volume |
|---|---|---|
| **All-reduce** | somma su tutte le GPU, risultato a tutte | `2(P−1)/P × S` |
| **All-gather** | ogni GPU raccoglie i pezzi delle altre | `(P−1)/P × S` |
| **Reduce-scatter** | somma e distribuisce i pezzi | `(P−1)/P × S` |
| **All-to-all** | ogni GPU manda un pezzo diverso a ciascuna | `S` |

`all-reduce = reduce-scatter + all-gather`. L'implementazione **ring** raggiunge il volume ottimale ed è quella usata da NCCL.

L'all-to-all è la primitiva dei MoE (instradare i token verso gli esperti) ed è la più costosa — motivo per cui i MoE hanno requisiti di rete particolarmente severi.

---

### 20.4 Gradient checkpointing

Le attivazioni salvate per il backward dominano la memoria. Il checkpointing le **ricalcola** invece di conservarle.

- Salvi solo l'ingresso di ogni blocco (o di ogni gruppo di blocchi)
- Nel backward, rifai il forward di quel blocco per rigenerare le attivazioni interne

**Trade-off:** memoria da `O(L)` a `O(√L)` con checkpoint ogni `√L` strati; costo ~33% di FLOP in più (un forward extra su tre passaggi totali).

Il **checkpointing selettivo** è la pratica moderna: si ricalcolano solo le operazioni economiche ma voluminose (attivazioni, softmax) e si conservano quelle costose (le matmul). Recupera gran parte della memoria a costo quasi nullo.

---

### 20.5 Cosa va storto in un training reale

**Loss spike.** La loss salta improvvisamente di ordini di grandezza. Cause tipiche: un batch con dati anomali, instabilità numerica, learning rate troppo alto per la fase corrente. Rimedi: gradient clipping aggressivo, rollback all'ultimo checkpoint saltando i dati incriminati, riduzione temporanea del LR.

**Divergenza silenziosa.** La loss non esplode ma smette di scendere. Spesso è saturazione delle attivazioni o collasso dell'attention (tutte le teste che guardano lo stesso token). Si diagnostica monitorando la norma delle attivazioni e l'entropia dell'attention per strato.

**Guasti hardware.** Su 4096 GPU per settimane, i guasti sono **certi**, non probabili. Un training frontiera fa checkpoint ogni 15–60 minuti e ha logica di riavvio automatico. Il MTBF effettivo di un cluster di quel tipo si misura in ore.

**Straggler.** Una GPU più lenta (throttling termico, ECC error recovery) rallenta l'intero all-reduce, che è un'operazione sincrona. Si monitora la varianza dei tempi per passo e si esclude il nodo lento.

**Non determinismo.** Anche con lo stesso seed, l'ordine di riduzione in floating point varia fra esecuzioni: `(a+b)+c ≠ a+(b+c)`. Riprodurre bit-per-bit un training richiede impostazioni deterministiche che costano prestazioni. In pratica si accetta la riproducibilità statistica.

---

### 20.6 Servire il modello in produzione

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

### 20.7 Quantizzazione: i metodi in dettaglio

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
