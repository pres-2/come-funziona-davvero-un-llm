# Mappa dei contenuti — cosa c'è, cosa manca

Analisi capitolo per capitolo della guida *"Come funziona davvero un LLM"*, con proposte di sottocapitoli per chi vuole arrivare a una comprensione **matematicamente completa** del funzionamento di un LLM da zero.

**Legenda**

- ✅ **presente** — già nella guida oggi
- 🆕 **proposto** — assente, con priorità:
  - 🔴 **essenziale** — buco che compromette la comprensione matematica
  - 🟡 **utile** — completa il quadro, non indispensabile
  - ⚪ **avanzato** — per chi vuole andare oltre il funzionamento core

---

## Come leggere questo documento

Per ogni capitolo esistente: cosa c'è già (in breve) e cosa proporrei di aggiungere, con una riga che dice *cosa coprirebbe matematicamente* — non solo il nome. In fondo, una mappa indice unica con tutto (esistente + proposto) e una sezione di priorità.

---

## Parte 0 — Prerequisiti matematici *(capitolo che non esiste ancora)*

La guida oggi dà per scontati: prodotto scalare, moltiplicazione matriciale, derivata, gradiente, regola della catena, distribuzione di probabilità, entropia. Sono usati correttamente ma mai introdotti da zero. Per un lettore che vuole davvero partire "da zero matematico", manca il capitolo 0.

- 🆕 🔴 **0.1 Algebra lineare essenziale** — vettori come liste di numeri e come frecce; prodotto scalare e suo significato geometrico (proiezione, coseno); norma; moltiplicazione matrice-vettore e matrice-matrice come composizione di trasformazioni; perché l'attention è "tutta" moltiplicazioni matriciali
- 🆕 🔴 **0.2 Derivate, gradiente, Jacobiana** — derivata come tasso di variazione; gradiente come vettore delle derivate parziali; Jacobiana per funzioni vettoriali (necessaria per capire il backward dell'attention in §15.1); la regola della catena come concetto, prima di vederla applicata
- 🆕 🔴 **0.3 Probabilità e teoria dell'informazione** — distribuzione di probabilità discreta; valore atteso; entropia `H(p) = -Σ p log p` e cosa misura; KL divergence (usata in §16 senza essere mai definita da zero); cross-entropy come caso particolare
- 🆕 🟡 **0.4 Notazione usata nella guida** — glossario dei simboli (`d_model`, `d_k`, `⊙`, `⟨·,·⟩`, ecc.) in un unico posto, invece che sparsi

> Perché conta: oggi §15.1 (derivate di softmax, LayerNorm, attention) presuppone che il lettore sappia già cos'è una Jacobiana. §16 usa la KL divergence come se fosse ovvia. Un capitolo 0 renderebbe la guida davvero autosufficiente.

---

## Capitolo 1 — L'idea di fondo

**Presente:** cosa fa un LLM, formula autoregressiva, regola della catena della probabilità, il modello giocattolo che accompagna la guida.

**Proposte:**
- 🆕 🟡 **Breve storia evolutiva** — n-gram → RNN/LSTM → seq2seq con attention → Transformer. Ogni passaggio risolve matematicamente un limite del precedente (n-gram: nessuna generalizzazione oltre il contesto fisso; RNN: vanishing gradient su sequenze lunghe, `∂h_t/∂h_0 = Π Jacobiane`; attention: accesso diretto a ogni posizione senza catena di moltiplicazioni). Aiuta a capire *perché* l'architettura è quella e non un'altra, prima ancora di vederne i pezzi.
- 🆕 ⚪ **La regola della catena della probabilità, dimostrata** — oggi è enunciata; una derivazione con un esempio a 3 parole renderebbe esplicito perché la fattorizzazione è sempre esatta (non un'approssimazione).

---

## Capitolo 2 — I dati

**Presente:** legge di scala Chinchilla (rapporto token/parametri), ruolo del codice, deduplicazione.

**Proposte:**
- 🆕 🔴 **La formula di Chinchilla per esteso** — `L(N,D) = E + A/N^α + B/D^β`, e la derivazione del punto ottimo: minimizzare `L` sotto il vincolo di calcolo fisso `C ≈ 6ND` con un moltiplicatore di Lagrange. Oggi la guida dà solo la conclusione ("~20 token per parametro"); la derivazione matematica manca.
- 🆕 🟡 **Deduplicazione, la matematica** — MinHash e Locality-Sensitive Hashing: come si stima la similarità Jaccard fra documenti senza confrontarli tutti a coppie (`O(n²) → O(n)`)
- 🆕 🟡 **Data mixing fra domini** — il *temperature sampling* fra fonti: `p_i ∝ (n_i)^(1/T)`, e come T regola quanto si sovracampionano le fonti piccole
- 🆕 ⚪ **Curriculum e ordinamento dei dati** — packing delle sequenze, document masking (già citato in §6 come nota, potrebbe avere qui la sede propria)

---

## Capitolo 3 — Tokenizzazione

**Presente:** perché non parole/caratteri, BPE con esempio di merge, WordPiece/Unigram a confronto, problema del greedy encoding, dimensione del vocabolario, il nostro vocabolario giocattolo.

**Proposte:**
- 🆕 🟡 **L'algoritmo BPE per esteso, in pseudocodice** — oggi si vede *un* esempio di merge; manca il ciclo di training completo (conta le coppie su tutto il corpus, fondi la più frequente, ripeti fino a raggiungere V) che mostrerebbe perché l'algoritmo è deterministico e riproducibile
- 🆕 ⚪ **Tokenizer-free: modelli a livello di byte** — approcci recenti (MEGABYTE e simili) che eliminano del tutto il tokenizer, con il trade-off sequenze più lunghe / nessuna perdita morfologica
- 🆕 ⚪ **Normalizzazione Unicode** — NFKC, gestione di spazi/accenti prima della tokenizzazione, rilevante per lingue non inglesi (l'italiano lo è)

---

## Capitolo 4 — Embedding

**Presente:** matrice E, spazio semantico, similarità coseno, sovrapposizione delle feature, il nostro esempio.

**Proposte:**
- 🆕 🟡 **Perché si scala l'embedding per `√d_model`** — trick del paper originale (`embedding × √d`), con la ragione: mantenere la varianza comparabile a quella del positional encoding sommato
- 🆕 🟡 **Tied vs untied embeddings, la matematica del risparmio** — oggi il weight tying è menzionato nel cap. 10 in uscita; varrebbe la pena avere qui il conteggio esplicito dei parametri risparmiati (`V×d`) e i casi in cui *non* conviene (vocabolari molto diversi in ingresso/uscita, es. modelli multilingue asimmetrici)
- 🆕 ⚪ **Inizializzazione della matrice di embedding** — collegamento esplicito a §15.6, specializzato per il caso embedding (perché la varianza iniziale conta meno qui che nei layer profondi)

---

## Capitolo 5 — Posizione

**Presente:** encoding sinusoidale, RoPE con derivazione, dimostrazione numerica della proprietà relativa.

**Proposte:**
- 🆕 🔴 **ALiBi** — alternativa a RoPE: invece di ruotare Q/K, si somma un bias lineare ai punteggi di attention proporzionale alla distanza (`score -= m·|i-j|`). Formula esplicita e confronto diretto con RoPE su semplicità ed estrapolazione a contesti lunghi
- 🆕 🔴 **Estensione del contesto, con le formule** — Position Interpolation, NTK-aware scaling, YaRN. Oggi sono solo *nominati* nelle domande difficili (§21); la guida li tratterebbe come argomento a sé con le formule di riscalamento delle frequenze RoPE, dato che la sezione 5 già introduce tutto l'apparato necessario
- 🆕 🟡 **Positional encoding relativo classico (T5-style)** — bucket discreti di distanza con bias appreso, il predecessore concettuale di ALiBi
- 🆕 ⚪ **NoPE** — esperimenti che rimuovono completamente l'informazione posizionale esplicita, lasciando che la causalità della maschera basti

---

## Capitolo 6 — Self-attention

**Presente:** Q/K/V con l'analogia biblioteca, formula completa scomposta pezzo per pezzo, perché `√d_k`, maschera causale, softmax, multi-head, GQA/MQA, l'esempio calcolato a mano.

**Proposte:**
- 🆕 🟡 **La complessità `O(T²·d)`, derivata esplicitamente** — oggi si menziona "costa quadratico" più volte (qui, in §13, in §14); varrebbe la pena avere qui il conteggio dei FLOP passo-passo (QKᵀ costa `T²d`, softmax `T²`, ·V costa `T²d`) prima di rimandare al capitolo 14 per l'analisi di sistema
- 🆕 🟡 **Sliding window attention** — finestra fissa invece di contesto completo (stile Mistral): ogni token vede solo gli ultimi `w` invece di tutti i precedenti, complessità `O(T·w)` invece di `O(T²)`
- 🆕 ⚪ **Attention pattern e cosa imparano le teste** — collegamento esplicito a §22.4 (introspezione), che oggi esiste ma non è linkato da qui

---

## Capitolo 7 — Residui e normalizzazione

**Presente:** perché sommare (gradiente + canale condiviso), LayerNorm e RMSNorm con formule, pre-norm vs post-norm, il nostro esempio.

**Proposte:**
- 🆕 🟡 **DeepNorm e varianti per reti ultra-profonde** — quando anche pre-norm non basta (1000+ strati), la modifica `x + α·F(x)` con `α` calcolato per compensare la crescita della varianza
- 🆕 🟡 **La crescita della norma, derivata formalmente** — oggi è un'osservazione empirica ("la norma cresce"); §15.3 tocca il tema lato gradiente ma non lato *varianza del segnale*. Una derivazione di come cresce `Var(x_L)` in funzione di `L` sotto ipotesi di indipendenza chiuderebbe il cerchio

---

## Capitolo 8 — Feed-forward e MoE

**Presente:** formula FFN, perché la non-linearità, SwiGLU, perché l'espansione 4×, il FFN come memoria chiave-valore, MoE completo (router, gating, load-balancing loss), il nostro esempio con router e 4 esperti.

**Proposte:**
- 🆕 🟡 **Varianti GLU a confronto** — GEGLU, ReGLU, formule affiancate a SwiGLU per mostrare che sono la stessa famiglia con attivazioni diverse
- 🆕 🟡 **Switch Transformer: routing top-1** — il caso limite k=1, con il *capacity factor* e il problema del token dropping quando un esperto riceve più token della sua capacità
- 🆕 🟡 **Esperti condivisi (DeepSeek-MoE)** — l'innovazione di avere alcuni esperti sempre attivi (catturano conoscenza comune) più esperti instradati (catturano specializzazione), con la motivazione matematica (riduce la ridondanza fra esperti)
- 🆕 ⚪ **Soft-MoE** — routing continuo invece che discreto top-k, elimina il problema del gradiente non differenziabile nella selezione

---

## Capitolo 9 — Il blocco Transformer

**Presente:** la pila di blocchi, perché sono identici, cosa succede (approssimativamente) strato per strato.

**Proposte:**
- 🆕 🟡 **Stochastic depth** — durante il training, saltare casualmente interi blocchi (analogo del dropout ma a livello di strato); perché funziona come regolarizzazione e accelera il training
- 🆕 ⚪ **Perché non semplicemente aggiungere strati all'infinito** — rendimenti decrescenti della profondità, difficoltà di training che nemmeno pre-norm risolve del tutto oltre una certa soglia

---

## Capitolo 10 — L'uscita

**Presente:** proiezione finale, weight tying, softmax, il nostro esempio con i 12 logit.

**Proposte:**
- 🆕 ⚪ **Softmax gerarchica / adaptive softmax** — tecnica (storicamente importante, oggi meno usata con GPU potenti) per vocabolari enormi: raggruppare i token per frequenza e evitare di calcolare la normalizzazione su tutti i `V` insieme
- 🆕 ⚪ **Noise Contrastive Estimation** — come si approssimava la softmax durante il training prima che diventasse economico calcolarla per intero; utile per capire storicamente il problema che risolve

---

## Capitolo 11 — Il campionamento

**Presente:** greedy, temperature, top-k, top-p, repetition penalty, confronto sul nostro esempio.

**Proposte:**
- 🆕 🔴 **Beam search, con la formula** — mantiene le `k` sequenze a probabilità cumulata più alta invece di un solo percorso greedy. Oggi appare nel capitolo 17 (reasoning) applicato al ragionamento, ma come *strategia di decoding di base* manca qui, dove sarebbe la sede naturale — con la spiegazione di perché non si usa quasi mai per generazione libera lunga (favorisce risposte brevi e generiche, "il problema della lunghezza")
- 🆕 🟡 **Min-p e typical sampling, le formule** — oggi solo nominate in una riga; meriterebbero la formula esplicita accanto a top-p per il confronto diretto
- 🆕 🟡 **Decoding vincolato (structured generation)** — come si forza l'output a rispettare una grammatica o uno schema JSON: si azzera (`-∞`) la probabilità dei token che violerebbero la struttura, prima della softmax. Rilevante e sempre più usato in pratica

---

## Capitolo 12 — Addestramento

**Presente:** cross-entropy con motivazione, backpropagation a alto livello, AdamW a alto livello, dettagli pratici (warmup, clipping, mixed precision), il nostro esempio di loss e gradiente.

**Proposte:**
- 🆕 🟡 **La superficie di loss, formalizzata** — loss come funzione ad alta dimensione dei pesi; perché la non-convessità (milioni di minimi locali) non è in pratica un ostacolo per le reti neurali profonde (i minimi locali "cattivi" sono statisticamente rari in alta dimensione — intuizione da spiegare, non solo affermare)
- 🆕 ⚪ **Packing e curriculum, il dettaglio tecnico** — come più documenti brevi vengono concatenati in una sequenza di lunghezza fissa per non sprecare calcolo su padding, con il masking associato (collegato a un punto già toccato in §6)

---

## Capitolo 13 — Scelte architetturali e alternative

**Presente:** encoder/decoder/encoder-decoder, scelte dimensionali (profondità/larghezza, `d_head`), alternative al Transformer (attention sparsa, SSM/Mamba, ibridi, attention lineare).

**Proposte:**
- 🆕 🟡 **RWKV e RetNet** — altre alternative ricorrenti-lineari recenti, con la formula di ricorrenza a confronto con Mamba (già presente)
- 🆕 ⚪ **xLSTM** — il tentativo di modernizzare le LSTM classiche con gating esponenziale e memoria a matrice, interessante come "ritorno" dopo il ciclo RNN→Transformer→ricorrenti-di-nuovo

---

## Capitolo 14 — Il conto esatto

**Presente:** shape dei tensori, conteggio parametri, la regola 6N/2N, MFU, intensità aritmetica (il concetto più citato nel resto della guida), budget di memoria.

**Proposte:**
- 🆕 🟡 **La frontiera compute-optimal, derivata** — collegamento diretto al capitolo 2: qui è la sede naturale per la derivazione completa con moltiplicatori di Lagrange di `N*(C)` e `D*(C)` dato `C = 6ND` fisso, che nel cap. 2 è solo citata come risultato

Questo capitolo è già il più quantitativamente completo della guida; non ha bisogno di molto altro.

---

## Capitolo 15 — La matematica dell'addestramento, per esteso

**Presente:** derivate esatte (lineare, softmax, cross-entropy+softmax combinate, LayerNorm, attention), derivazione di `√d_k`, perché i residui salvano il gradiente, AdamW nel dettaglio, stabilità numerica (softmax stabile, log-sum-exp, bf16 vs fp16), inizializzazione.

**Proposte:**
- 🆕 🔴 **Vanishing/exploding gradient, trattazione formale** — oggi §15.3 mostra `c^L` euristicamente; manca il collegamento esplicito agli **autovalori della matrice Jacobiana** (`‖J‖` è il raggio spettrale) e il confronto quantitativo con le RNN classiche, dove lo stesso problema è più grave perché la Jacobiana si ripete identica a ogni passo temporale invece di essere diversa per ogni strato
- 🆕 🟡 **Perché non Newton** — l'ottimizzazione del second'ordine userebbe la Hessiana per passi più efficienti, ma costa `O(n²)` in memoria per `n` parametri (miliardi): impraticabile. Spiega perché tutta l'ottimizzazione dei LLM è first-order
- 🆕 🟡 **SGD vs Adam, il perché formale** — SGD tratta tutte le direzioni allo stesso modo; Adam adatta il learning rate per-parametro dividendo per `√v̂`. La derivazione di perché questo aiuta su superfici di loss con curvatura molto diversa lungo direzioni diverse (il caso comune nei Transformer) manca

---

## Capitolo 16 — SFT e RLHF

**Presente:** SFT, Bradley-Terry per il reward model, obiettivo RL con vincolo KL, PPO (con clipping), derivazione completa di DPO, RLAIF/Constitutional AI.

**Proposte:**
- 🆕 🟡 **Formule di KTO, IPO, ORPO** — oggi nominate in una riga come "varianti"; meriterebbero, come DPO, la formula esplicita e cosa correggono rispetto a DPO (KTO non richiede coppie, lavora su giudizi binari; IPO corregge l'overfitting di DPO)
- 🆕 🟡 **Instruction tuning: come si costruisce il dataset SFT** — diversità dei task, self-instruct (il modello genera le proprie istruzioni di training), filtri di qualità — oggi la fase SFT è descritta nel *cosa fa*, non nel *come si costruiscono i dati*
- 🆕 ⚪ **Reward hacking, esempi matematici concreti** — oggi è menzionato come rischio; un esempio numerico di come un reward model mal calibrato viene "ingannato" (es. risposte più lunghe → reward sistematicamente più alto anche a parità di qualità) renderebbe il fenomeno più tangibile

---

## Capitolo 17 — I reasoning model

**Presente:** perché test-time compute, le due famiglie di tecniche, ORM/PRM, majority voting → Best-of-N → beam search → MCTS (con UCT), STaR, DeepSeek-R1 per esteso (R1-Zero, GRPO derivato, pipeline in 5 fasi, distillazione).

Questo è già uno dei capitoli più completi e aggiornati della guida.

**Proposte:**
- 🆕 ⚪ **Reasoning nascosto vs visibile** — la differenza fra modelli che mostrano la catena di pensiero per esteso e quelli che la nascondono mostrando solo un riassunto, con le implicazioni (nessuna, in termini di calcolo speso; solo di cosa viene esposto all'utente)

---

## Capitolo 18 — Inferenza

**Presente:** la distinzione prefill/decode con tutte le conseguenze pratiche, il flusso completo del prompt d'esempio.

Capitolo già solido e ben collegato al resto (in particolare al capitolo 14 per l'intensità aritmetica). Nessuna proposta prioritaria.

---

## Capitolo 19 — Ottimizzazioni pratiche dell'inferenza

**Presente:** KV cache, FlashAttention (a livello concettuale), quantizzazione (rimando al cap. 20), speculative decoding, continuous batching.

**Proposte:**
- 🆕 🔴 **FlashAttention, l'algoritmo per esteso** — oggi è spiegato *cosa* ottiene (non materializza mai la matrice `[T,T]`) ma non *come*: manca la derivazione dell'**online softmax** — la tecnica che permette di calcolare la softmax a blocchi, aggiornando incrementalmente massimo e somma senza mai vedere tutta la riga in una volta. È il cuore matematico dell'algoritmo e oggi è assente
- 🆕 🟡 **PagedAttention, la matematica dell'indirizzamento** — oggi descritto concettualmente nel cap. 20; la struttura dati (tabella delle pagine per sequenza, blocchi di dimensione fissa) meriterebbe di essere collegata esplicitamente da qui

---

## Capitolo 20 — Infrastruttura

**Presente:** gerarchia di memoria GPU, i cinque parallelismi (DP, ZeRO/FSDP, TP, PP, sequence) con formule di comunicazione, primitive di comunicazione, gradient checkpointing, cosa va storto in un training reale, serving (PagedAttention, prefix caching, disaggregated serving), quantizzazione nel dettaglio (GPTQ, AWQ, SmoothQuant).

Capitolo già molto completo, probabilmente il più maturo della guida insieme al 14 e al 17. Nessuna proposta prioritaria.

---

## Capitoli 21–25 — Sintesi (domande difficili, codice, valutazione, limiti, glossario)

Questi capitoli hanno funzione diversa (sintesi e consultazione, non teoria progressiva) e sono coerenti con il loro scopo. Le uniche proposte:

- 🆕 🟡 **§21 — una domanda sul reasoning nascosto**: "il modello sta davvero ragionando o sta razionalizzando dopo?", tema molto dibattuto e assente dalle ~25 domande attuali
- 🆕 🟡 **§22 — implementazione di FlashAttention** — se si aggiunge la teoria in §19, un'implementazione didattica (anche non ottimizzata) chiuderebbe il cerchio teoria→codice come fatto per il resto

---

## Capitoli interi mancanti — non hanno una sede oggi

Questi argomenti non hanno *nessun* capitolo dedicato, in nessun punto della guida attuale.

### A — RAG (Retrieval-Augmented Generation) 🔴

Manca del tutto. È probabilmente il gap più rilevante per completezza pratica.

- **A.1 Embedding per la ricerca semantica** — diverso dall'embedding del vocabolario (cap. 4): qui l'obiettivo è che frasi semanticamente simili abbiano vettori vicini, addestrato con loss contrastive (`InfoNCE`), non con predizione del token successivo
- **A.2 Ricerca approssimata del vicino più prossimo (ANN)** — perché la ricerca esatta è impraticabile su milioni di vettori; strutture dati come HNSW (grafi navigabili gerarchici)
- **A.3 Chunking** — come si spezza un documento lungo in pezzi indicizzabili, e i trade-off (chunk troppo piccoli perdono contesto, troppo grandi diluiscono la rilevanza)
- **A.4 Come il contesto recuperato entra nel prompt** — nessuna modifica architetturale: è concatenazione nel contesto, il che spiega anche perché RAG "funziona" senza toccare il modello

### B — Fine-tuning efficiente (PEFT) 🔴

Citato una riga nelle domande difficili (§21), mai spiegato.

- **B.1 LoRA — la matematica** — invece di aggiornare `W` (enorme), si apprende `ΔW = BA` con `B: [d,r]`, `A: [r,d]`, `r ≪ d`. Il numero di parametri addestrabili crolla da `d²` a `2dr`. Derivazione di perché funziona (l'aggiornamento necessario per un compito specifico ha spesso rango intrinseco basso)
- **B.2 QLoRA** — LoRA sopra pesi quantizzati a 4 bit: come si mantiene la qualità del training nonostante la quantizzazione aggressiva dei pesi congelati
- **B.3 Altri metodi PEFT** — adapter layers (moduli inseriti fra gli strati), prefix tuning, prompt tuning (si apprendono solo alcuni token virtuali in ingresso)
- **B.4 Quando conviene PEFT vs full fine-tuning** — trade-off qualità/costo/rischio di catastrophic forgetting

### C — Multimodalità 🟡

Assente del tutto. La guida tratta solo il testo.

- **C.1 Come un'immagine entra in un Transformer** — patch dell'immagine come "token": si divide l'immagine in blocchi, ogni blocco diventa un vettore tramite una proiezione lineare (Vision Transformer), poi tutto procede come per il testo
- **C.2 Fusione precoce vs tardiva** — interleaving diretto di token immagine e testo nella stessa sequenza (early fusion) contro un encoder visivo separato collegato via cross-attention (late fusion)
- **C.3 Audio** — tokenizzazione del parlato (codec neurali che discretizzano la forma d'onda), o feature continue processate da un encoder dedicato

### D — Agenti e tool use 🟡

Assente. Rilevante perché è il modo in cui i LLM vengono usati in pratica oggi.

- **D.1 Function calling** — come il modello viene addestrato a produrre output strutturato che rappresenta una chiamata di funzione, invece di testo libero
- **D.2 Il pattern ReAct** — alternanza di ragionamento esplicito e azione, con il risultato dell'azione reiniettato nel contesto
- **D.3 Limiti architetturali per compiti multi-step lunghi** — perché la finestra di contesto finita pone un tetto alla lunghezza di un piano eseguibile senza qualche forma di memoria esterna

### E — Model editing e merging ⚪

Toccato solo di striscio (ROME è menzionato in un box del cap. 8).

- **E.1 Model soup / weight averaging** — mediare i pesi di più modelli fine-tuned indipendentemente spesso migliora le prestazioni rispetto a ciascuno singolarmente; perché funziona (i modelli fine-tuned dallo stesso checkpoint restano vicini nello spazio dei pesi)
- **E.2 Task vector** — la differenza `θ_finetuned - θ_base` come vettore che rappresenta "il compito"; si possono sommare, sottrarre, scalare vettori di compiti diversi
- **E.3 Catastrophic forgetting, formalizzato** — perché il fine-tuning su un compito nuovo degrada le prestazioni su compiti vecchi, e le strategie di mitigazione (replay, regolarizzazione elastica)

---

## Mappa indice completa — tutto insieme

Numerazione **ipotetica** (indicativa, non vincolante) che mostra dove si inserirebbe ogni proposta se venisse accettata integralmente.

```
Parte 0 — Prerequisiti matematici                              🆕 nuova
 0.1  Algebra lineare essenziale                                🆕 🔴
 0.2  Derivate, gradiente, Jacobiana                             🆕 🔴
 0.3  Probabilità e teoria dell'informazione                     🆕 🔴
 0.4  Notazione usata nella guida                                🆕 🟡

Parte I — Il percorso di un token
 1    L'idea di fondo                                            ✅
   ·  Breve storia evolutiva (n-gram→RNN→attention)               🆕 🟡
   ·  Derivazione della regola della catena                       🆕 ⚪
 2    I dati                                                     ✅
   ·  Formula di Chinchilla per esteso                            🆕 🔴
   ·  Deduplicazione: MinHash/LSH                                 🆕 🟡
   ·  Data mixing: temperature sampling fra domini                🆕 🟡
   ·  Curriculum e ordinamento                                    🆕 ⚪
 3    Tokenizzazione                                              ✅
   ·  Algoritmo BPE in pseudocodice completo                      🆕 🟡
   ·  Tokenizer-free (byte-level)                                 🆕 ⚪
   ·  Normalizzazione Unicode                                     🆕 ⚪
 4    Embedding                                                   ✅
   ·  Scaling per √d_model                                        🆕 🟡
   ·  Tied vs untied: la matematica del risparmio                 🆕 🟡
   ·  Inizializzazione specifica                                  🆕 ⚪
 5    Posizione                                                   ✅
   ·  ALiBi                                                       🆕 🔴
   ·  Estensione del contesto (PI, NTK, YaRN) con formule          🆕 🔴
   ·  Positional encoding relativo (T5-style)                     🆕 🟡
   ·  NoPE                                                        🆕 ⚪
 6    Self-attention                                              ✅
   ·  Complessità O(T²d) derivata                                 🆕 🟡
   ·  Sliding window attention                                    🆕 🟡
   ·  Collegamento a §22.4 (introspezione)                        🆕 ⚪
 7    Residui e normalizzazione                                   ✅
   ·  DeepNorm e varianti per reti ultra-profonde                 🆕 🟡
   ·  Crescita della norma, derivata formalmente                  🆕 🟡
 8    Feed-forward e MoE                                          ✅
   ·  Varianti GLU (GEGLU, ReGLU)                                 🆕 🟡
   ·  Switch Transformer: routing top-1, capacity factor           🆕 🟡
   ·  Esperti condivisi (DeepSeek-MoE)                            🆕 🟡
   ·  Soft-MoE                                                    🆕 ⚪
 9    Il blocco Transformer                                       ✅
   ·  Stochastic depth                                            🆕 🟡
   ·  Perché non aggiungere strati all'infinito                   🆕 ⚪
 10   L'uscita                                                    ✅
   ·  Softmax gerarchica / adaptive softmax                       🆕 ⚪
   ·  Noise Contrastive Estimation                                🆕 ⚪
 11   Il campionamento                                            ✅
   ·  Beam search, con formula                                    🆕 🔴
   ·  Min-p e typical sampling, formule                           🆕 🟡
   ·  Decoding vincolato / structured generation                  🆕 🟡
 12   Addestramento                                                ✅
   ·  La superficie di loss, formalizzata                         🆕 🟡
   ·  Packing e curriculum, dettaglio tecnico                     🆕 ⚪

Parte II — Perché è fatto così
 13   Scelte architetturali e alternative                         ✅
   ·  RWKV e RetNet                                                🆕 🟡
   ·  xLSTM                                                        🆕 ⚪
 14   Il conto esatto                                              ✅ (già molto completo)
   ·  Frontiera compute-optimal, derivazione con Lagrange           🆕 🟡
 15   La matematica dell'addestramento, per esteso                 ✅
   ·  Vanishing/exploding gradient: autovalori della Jacobiana      🆕 🔴
   ·  Perché non Newton (costo della Hessiana)                     🆕 🟡
   ·  SGD vs Adam, il perché formale                                🆕 🟡

Parte III — Dal modello all'assistente
 16   SFT e RLHF                                                   ✅
   ·  KTO, IPO, ORPO: formule esplicite                            🆕 🟡
   ·  Come si costruisce il dataset SFT (self-instruct)             🆕 🟡
   ·  Reward hacking: esempio numerico                             🆕 ⚪
 17   I reasoning model                                            ✅ (già molto completo)
   ·  Reasoning nascosto vs visibile                                🆕 ⚪

Parte IV — Far girare il modello
 18   Inferenza                                                    ✅ (nessuna proposta prioritaria)
 19   Ottimizzazioni pratiche dell'inferenza                       ✅
   ·  FlashAttention: online softmax derivato                      🆕 🔴
   ·  PagedAttention: matematica dell'indirizzamento                🆕 🟡
 20   Infrastruttura                                                ✅ (già molto completo)

Parte V — Approfondimenti
 21   Le domande difficili                                         ✅
   ·  "Il modello ragiona o razionalizza dopo?"                    🆕 🟡
 22   Codice: dal minimo al moderno                                 ✅
   ·  Implementazione di FlashAttention                             🆕 🟡
 23   Valutare un modello                                           ✅ (nessuna proposta prioritaria)
 24   Cosa un LLM non può fare                                      ✅ (nessuna proposta prioritaria)
 25   Glossario                                                     ✅

Parte VI — Oltre il modello di base                              🆕 nuova
 26   RAG (Retrieval-Augmented Generation)                          🆕 🔴 capitolo intero mancante
   ·  Embedding per la ricerca semantica (loss contrastiva)
   ·  Ricerca approssimata (ANN, HNSW)
   ·  Chunking
   ·  Come il contesto recuperato entra nel prompt
 27   Fine-tuning efficiente (PEFT)                                 🆕 🔴 capitolo intero mancante
   ·  LoRA: la matematica del rango basso
   ·  QLoRA
   ·  Adapter, prefix tuning, prompt tuning
   ·  PEFT vs full fine-tuning
 28   Multimodalità                                                 🆕 🟡 capitolo intero mancante
   ·  Immagini come patch/token (ViT)
   ·  Fusione precoce vs tardiva
   ·  Audio
 29   Agenti e tool use                                             🆕 🟡 capitolo intero mancante
   ·  Function calling
   ·  Il pattern ReAct
   ·  Limiti architetturali per compiti lunghi
 30   Model editing e merging                                       🆕 ⚪ capitolo intero mancante
   ·  Model soup / weight averaging
   ·  Task vector
   ·  Catastrophic forgetting, formalizzato
```

---

## Priorità — cosa aggiungere per primo

Se l'obiettivo è la comprensione **matematica** completa del funzionamento di un LLM, in ordine di impatto:

### 1. Prerequisiti matematici (Parte 0)
Senza questo, alcune derivazioni già presenti (§15.1, la KL divergence in §16) restano opache per chi non ha già background. È il singolo blocco che alzerebbe di più l'autosufficienza della guida.

### 2. I quattro buchi 🔴 dentro capitoli esistenti
Sono le lacune più stridenti perché il resto del capitolo intorno è già rigoroso:
- **ALiBi ed estensione del contesto** (cap. 5) — la guida spiega RoPE benissimo ma si ferma prima di trattare cosa succede quando il contesto si allunga oltre l'addestramento, un tema molto pratico
- **Beam search** (cap. 11) — manca nel capitolo che tratta esplicitamente le strategie di campionamento, pur comparendo altrove
- **Vanishing/exploding gradient formale** (cap. 15) — la guida usa il fenomeno (`c^L`) ma non lo ancora agli autovalori della Jacobiana, il collegamento che spiegherebbe anche perché le RNN ne soffrono di più
- **Online softmax di FlashAttention** (cap. 19) — è probabilmente il singolo algoritmo più citato-ma-mai-derivato di tutta la guida (appare in §6, §14, §19, §21)

### 3. RAG e PEFT (Parte VI)
Sono i due argomenti **completamente assenti** con l'impatto pratico più immediato: quasi ogni uso reale di un LLM oggi passa per RAG o per un fine-tuning leggero (LoRA). Aggiungerli chiuderebbe il divario più visibile fra "come funziona il modello" e "come si usa il modello" nella pratica corrente.

### 4. Formula di Chinchilla derivata (cap. 2/14)
Oggi la guida cita il risultato ma non la derivazione, in un capitolo (14) che è altrimenti il più quantitativo di tutti. È un tassello matematico a basso costo di aggiunta e alto valore didattico.

Tutto il resto (🟡 e ⚪) arricchisce ma non lascia buchi percepibili nella progressione attuale.
