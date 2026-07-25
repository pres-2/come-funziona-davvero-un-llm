[← Indice](../README.md)

---

# Parte 7 — Oltre il modello di base

Come si estende un LLM già addestrato senza riaddestrarlo da zero: recuperare conoscenza esterna (RAG), specializzarlo a basso costo (il resto del fine-tuning efficiente, oltre a LoRA/QLoRA già visti in §1.6), fargli leggere immagini e audio, farlo agire nel mondo tramite strumenti, e combinare/modificare modelli già addestrati.

**In questo file:**

- [7.1 RAG: recuperare conoscenza esterna](#71-rag-recuperare-conoscenza-esterna)
- [7.2 Fine-tuning efficiente: il resto del PEFT](#72-fine-tuning-efficiente-il-resto-del-peft)
- [7.3 Multimodalità](#73-multimodalità)
- [7.4 Agenti e tool use](#74-agenti-e-tool-use)
- [7.5 Model editing e merging](#75-model-editing-e-merging)

---

## 7.1 RAG: recuperare conoscenza esterna

Un LLM sa solo ciò che era nei suoi dati di addestramento, congelato al momento del training. Il **RAG** (*Retrieval-Augmented Generation*) aggira il problema senza toccare i pesi del modello: prima di rispondere, si **recuperano** documenti rilevanti da una base di conoscenza esterna e si **inseriscono nel prompt** come contesto aggiuntivo. Il modello non "sa" di più — legge di più, nel momento in cui risponde.

### 7.1.1 Embedding per la ricerca semantica

L'embedding del vocabolario (§1.4) mappa *token* in vettori, addestrato a predire il token successivo. Per il retrieval serve un embedding diverso: mappare **frasi o documenti interi** in vettori tali che testi semanticamente simili abbiano vettori vicini — indipendentemente dalle parole esatte usate.

L'obiettivo di addestramento non è più predire il prossimo token, ma il **contrastive learning**: dato un testo di query e un testo "positivo" (rilevante) più alcuni testi "negativi" (irrilevanti), si vuole che la similarità coseno (§0.1) fra query e positivo sia alta, e quella con i negativi bassa. La loss standard è **InfoNCE**:

$$L = -\log \frac{e^{\,\text{sim}(q, d^+)/\tau}}{e^{\,\text{sim}(q, d^+)/\tau} + \sum_{i} e^{\,\text{sim}(q, d_i^-)/\tau}}$$

dove `sim` è la similarità coseno, e `τ` una temperatura che controlla quanto "aggressivamente" la loss penalizza i negativi quasi-vicini. È, nella forma, la stessa cross-entropy della softmax (§0.3) applicata a un problema di classificazione "quale fra questi documenti è quello giusto?" invece che "quale token viene dopo?".

**▸ Esempio numerico.** Query `q` e tre documenti (vettori 3D illustrativi, non dal modello giocattolo — qui l'embedding rappresenterebbe frasi intere, non singoli token), con `τ=0,2`:

| documento | similarità coseno con q | sim/τ | softmax |
| --- | ---: | ---: | ---: |
| d+ (rilevante) | 0,9883 | 4,9415 | **0,9726** |
| d1- (poco rilevante) | 0,2089 | 1,0443 | 0,0197 |
| d2- (irrilevante) | 0,0196 | 0,0978 | 0,0077 |

$$L = -\log(0{,}9726) = 0{,}0278$$

> 💡 Una loss vicina a zero indica che il modello ha già assegnato quasi tutta la probabilità al documento giusto — l'addestramento contrastivo spinge esattamente in questa direzione: separare sempre più nettamente il positivo dai negativi nello spazio degli embedding.

### 7.1.2 Ricerca approssimata del vicino più prossimo (ANN)

Trovare i documenti più simili a una query richiederebbe, in linea di principio, calcolare la similarità con **ogni** documento indicizzato — costo `O(n)` per query. Con `n` nell'ordine dei milioni, e migliaia di query al secondo, è impraticabile.

**HNSW** (*Hierarchical Navigable Small World*) è la struttura dati standard per la ricerca approssimata: un grafo a più livelli, dove il livello più alto ha pochissimi nodi molto connessi (per "saltare" velocemente verso la zona giusta dello spazio) e i livelli inferiori via via più densi (per rifinire la ricerca localmente). La ricerca parte dall'alto e scende, seguendo a ogni livello gli archi che si avvicinano di più alla query — un percorso greedy, non esaustivo.

**▸ Il guadagno, in numeri.** Con `n = 10.000.000` vettori:

| metodo | confronti per query |
| --- | ---: |
| ricerca esatta | 10.000.000 |
| HNSW (~`log₂(n)` per livello di navigazione) | ~465 |

$$\frac{10.000.000}{465} \approx 21.500\times$$

Il prezzo pagato è che il risultato è **approssimato**: HNSW può occasionalmente mancare il vicino esatto più prossimo a favore di uno quasi altrettanto buono, un compromesso quasi sempre accettabile per il retrieval (il modello a valle è comunque robusto a un documento "quasi" perfetto invece che perfetto).

### 7.1.3 Chunking

I documenti reali sono più lunghi di quanto convenga indicizzare in un solo vettore (un embedding di un documento intero da 50 pagine perde troppo dettaglio locale). Si spezzano in **chunk** più piccoli, ciascuno indicizzato separatamente.

Il trade-off è diretto:
- **Chunk troppo piccoli** perdono il contesto necessario a interpretarli (una frase isolata da un paragrafo può essere ambigua)
- **Chunk troppo grandi** diluiscono la rilevanza: l'embedding media informazioni eterogenee, e un chunk "quasi" rilevante in una piccola parte compete male con uno interamente rilevante

Si usa tipicamente un **overlap** fra chunk consecutivi, per non spezzare un'informazione importante esattamente al confine. Con un documento di `N` token, chunk di dimensione `C` e overlap `O`:

$$\text{numero di chunk} = \left\lceil \frac{N - O}{C - O} \right\rceil$$

**▸ Esempio:** documento da `N=10.000` token, chunk `C=512`, overlap `O=50`:

$$\left\lceil \frac{10.000 - 50}{512 - 50} \right\rceil = \lceil 21{,}55 \rceil = 22 \text{ chunk}$$

### 7.1.4 Come il contesto recuperato entra nel prompt

Qui sta la ragione per cui RAG "funziona" senza modificare il modello: i chunk recuperati vengono semplicemente **concatenati nel prompt**, di solito con un template esplicito:

```
Usa il contesto seguente per rispondere alla domanda.

Contesto:
[chunk 1]
[chunk 2]
[chunk 3]

Domanda: {query dell'utente}
```

Nessuna modifica architetturale, nessun training aggiuntivo (a meno di voler affinare ulteriormente l'embedding di retrieval o insegnare al modello a citare le fonti): il modello legge il contesto recuperato come leggerebbe qualunque altra parte del prompt, con l'attention (§2.6) che collega la domanda ai fatti rilevanti appena inseriti. È anche il limite di RAG: se il retrieval sbaglia (documento irrilevante recuperato, o quello rilevante mancato), il modello non ha modo di accorgersene da solo — genera comunque una risposta, basata su ciò che gli è stato dato.

---

## 7.2 Fine-tuning efficiente: il resto del PEFT

LoRA e QLoRA (§1.6) sono le tecniche di *parameter-efficient fine-tuning* (PEFT) più diffuse oggi. Il paradigma è più ampio: tutte queste tecniche condividono l'idea di **congelare il modello pre-addestrato** e allenare solo un piccolo numero di parametri aggiuntivi.

### 7.2.1 Adapter layers

Si inserisce, dopo ogni strato del Transformer (o dopo l'attention e dopo il feed-forward), un piccolo blocco **bottleneck**: proietta da `d_model` a una dimensione ridotta `r`, applica una non-linearità, riproietta a `d_model`, e si somma al flusso residuo (§1.7):

$$\text{Adapter}(x) = x + W_{\text{up}}\, f(W_{\text{down}}\, x)$$

con `W_down: [d,r]`, `W_up: [r,d]`. A differenza di LoRA (che modifica una proiezione *esistente* con una correzione a basso rango), l'adapter è un **modulo nuovo** inserito nel flusso — il modello originale resta del tutto intatto, l'adapter si limita ad aggiungere una correzione.

### 7.2.2 Prefix tuning e prompt tuning

Due varianti che non aggiungono pesi dentro gli strati, ma agiscono sull'input:

**Prefix tuning** antepone, a **ogni strato** di attention, un piccolo numero `p` di coppie Key/Value **apprese direttamente** (non derivate da token veri: sono parametri liberi), che si comportano come un contesto "virtuale" sempre presente al quale ogni query può fare attention. Poiché sono inserite a ogni strato, il numero di parametri cresce con la profondità della rete.

**Prompt tuning** è la versione più leggera: si apprendono solo `p` **embedding virtuali** aggiunti all'inizio della sequenza di input, **una volta sola** (non ripetuti a ogni strato) — è quindi molto più economico, ma anche meno espressivo, perché la sua influenza su strati profondi passa solo indirettamente, attraverso l'elaborazione degli strati precedenti.

### ▸ Confronto numerico: tutte le tecniche PEFT a confronto

Su un modello con `d_model=4096`, `L=32` strati (parametri totali stimati con la regola `~12·L·d²` di §2.2.2: **6.442.450.944**, circa 6,4 miliardi):

| Tecnica | Formula parametri allenabili | Parametri (r/p come sotto) | % del modello |
| --- | --- | ---: | ---: |
| Full fine-tuning | tutti i pesi | 6.442.450.944 | 100% |
| LoRA, r=8 (su Q,K,V,O) | `4 · 2dr · L` | 8.388.608 | 0,1302% |
| Adapter, r=8 | `L·(2dr+d+r)` | 2.228.480 | 0,0346% |
| Prefix tuning, p=10 | `L·2pd` | 2.621.440 | 0,0407% |
| Prompt tuning, p=10 | `p·d` | 40.960 | 0,000636% |

> 💡 Il prompt tuning è l'estremo: **150.000 volte** meno parametri del full fine-tuning. Il prezzo è una capacità di adattamento molto più limitata — funziona bene per compiti "vicini" a ciò che il modello sa già fare, meno per specializzazioni profonde.

### 7.2.3 Quando conviene PEFT vs full fine-tuning

| Criterio | Full fine-tuning | PEFT (LoRA e simili) |
| --- | --- | --- |
| Memoria (gradienti + stato ottimizzatore) | su *tutti* i parametri | solo sui parametri PEFT — enormemente inferiore |
| Dimensione del checkpoint per compito | intero modello (GB-TB) | solo i pesi PEFT (MB) |
| Multi-tenancy (molti compiti sullo stesso modello base) | serve una copia completa per compito | un unico modello base + tanti piccoli adapter intercambiabili |
| Capacità di adattamento | massima | buona per la maggior parte dei compiti, limitata per cambiamenti molto estesi |
| Rischio di *catastrophic forgetting* (§7.5.3) | più alto (tutto può muoversi) | più basso (il modello base resta fermo) |

La scelta pratica più comune oggi è **LoRA come default**, full fine-tuning riservato ai casi in cui serve davvero cambiare il comportamento del modello in modo esteso (es. un dominio linguistico o di conoscenza molto lontano dal pre-training) e si dispone del budget di calcolo necessario.

---

## 7.3 Multimodalità

La guida, finora, tratta solo testo. Estendere un LLM ad altre modalità (immagini, audio) segue uno schema comune: **trasformare il segnale non testuale in una sequenza di vettori** che il Transformer può trattare esattamente come tratterebbe token di testo.

### 7.3.1 Immagini come patch: il Vision Transformer

Un'immagine si divide in una griglia di **patch** quadrate non sovrapposte; ogni patch, appiattita in un vettore, viene proiettata linearmente in `d_model` — esattamente la stessa operazione della matrice di embedding (§1.4), solo che l'input non è un ID discreto ma i pixel grezzi di quella patch:

$$\text{patch}_{i} \in \mathbb{R}^{P \times P \times 3} \quad\longrightarrow\quad \text{flatten} \quad\longrightarrow\quad \mathbb{R}^{P^2 \cdot 3} \quad\longrightarrow\quad W_{\text{patch}} \quad\longrightarrow\quad \mathbb{R}^{d_{\text{model}}}$$

**▸ Esempio numerico.** Immagine `224×224` pixel, 3 canali colore, patch `16×16`:

$$n_{\text{patch}} = \left(\frac{224}{16}\right)^2 = 14^2 = 196 \text{ patch}, \qquad \dim(\text{patch appiattita}) = 16 \times 16 \times 3 = 768$$

Ogni immagine diventa quindi una sequenza di **196 "token"**, ciascuno ottenuto proiettando linearmente un vettore a 768 dimensioni in `d_model` — dopodiché si aggiunge un positional encoding (§1.5, adattato a una griglia 2D) e la sequenza attraversa un Transformer **identico** nella struttura a quello testuale.

### 7.3.2 Fusione precoce vs tardiva

Due modi di collegare la parte visiva al modello linguistico:

- **Early fusion (fusione precoce):** i token immagine (dalla proiezione delle patch) vengono **interlacciati direttamente** nella stessa sequenza dei token di testo, ed elaborati insieme dallo stesso stack di strati — un unico flusso, una sola attention che vede tutto.
- **Late fusion (fusione tardiva):** un encoder visivo separato (spesso un ViT pre-addestrato indipendentemente, es. CLIP) produce le sue rappresentazioni, che si collegano al modello linguistico tramite **cross-attention** dedicata (le Query vengono dal testo, Key/Value dall'encoder visivo) — due flussi, connessi solo in punti specifici.

La fusione precoce è concettualmente più semplice e spesso più performante (l'attention può mescolare modalità liberamente fin dal primo strato), ma più costosa: ogni immagine aggiunge centinaia di "token" alla sequenza, con il costo quadratico dell'attention (§1.6) che se ne accorge.

### 7.3.3 Audio

Due approcci paralleli a quelli visti per il testo e le immagini:

- **Discretizzazione tramite codec neurali:** un codec (es. Encodec, SoundStream) comprime la forma d'onda in una sequenza di simboli discreti da un **codebook** appreso (concettualmente vicino a un vocabolario BPE, §1.3, ma per l'audio) — l'audio diventa allora una sequenza di "token audio" trattabile come testo.
- **Feature continue:** un encoder dedicato (es. quello di Whisper) trasforma l'audio in una sequenza di vettori continui, collegata al modello linguistico via cross-attention — lo stesso schema della fusione tardiva vista per le immagini.

---

## 7.4 Agenti e tool use

Un LLM che si limita a generare testo diventa un **agente** quando il testo che genera può **innescare azioni** nel mondo esterno (chiamare un'API, eseguire codice, interrogare un database) il cui risultato rientra nel contesto per il passo successivo.

### 7.4.1 Function calling

Il modello viene addestrato (o guidato con prompt e decoding vincolato, §1.11) a produrre, quando serve, un output **strutturato** che rappresenta una chiamata di funzione invece di testo libero:

```json
{"function": "get_weather", "arguments": {"city": "Roma", "unit": "celsius"}}
```

L'applicazione che ospita il modello esegue davvero la funzione (il modello non ha accesso diretto a nulla: genera solo la *richiesta* di chiamata), e il risultato viene reinserito nel contesto perché il modello lo usi per continuare. La generazione vincolata (§1.11: azzerare la probabilità dei token che violerebbero uno schema JSON) è ciò che garantisce che l'output sia sempre sintatticamente valido.

### 7.4.2 Il pattern ReAct

**ReAct** (*Reasoning + Acting*) struttura l'interazione in un ciclo esplicito:

```
Thought: per rispondere mi serve sapere la popolazione attuale di Roma
Action: search("popolazione Roma 2025")
Observation: "Roma conta circa 2,75 milioni di abitanti (2025)"
Thought: ora ho l'informazione, posso rispondere
Answer: Roma ha circa 2,75 milioni di abitanti.
```

Ogni `Observation` (il risultato dell'azione) viene **reiniettato nel contesto** prima del prossimo `Thought`: il modello alterna esplicitamente ragionamento e azione, invece di dover produrre in un colpo solo un piano completo senza mai verificarne i passi intermedi contro la realtà.

### 7.4.3 Limiti architetturali per compiti multi-step lunghi

La finestra di contesto è finita (§4.1, §1.6): ogni `Thought`/`Action`/`Observation` consuma token, e un compito con molti passi può esaurire il contesto disponibile prima di completarsi.

**▸ Esempio numerico.** Con un contesto di `128.000` token e circa `800` token consumati per ciclo completo Thought+Action+Observation:

$$\frac{128.000}{800} \approx 160 \text{ passi}$$

Oltre questa soglia (in pratica molto prima, perché serve tenere spazio anche per il prompt di sistema e la risposta finale) il modello deve **comprimere** la cronologia — riassumendo i passi passati, scartando dettagli non più rilevanti, o delegando la memoria a un sistema esterno (una forma di RAG applicata alla cronologia delle proprie azioni, §7.1). Non è un limite che più scala del modello risolve: è strutturale alla finestra di contesto finita, e riguarda ogni LLM allo stesso modo.

---

## 7.5 Model editing e merging

Tecniche che operano direttamente sui **pesi** di modelli già addestrati, senza altro training (o con training minimo).

### 7.5.1 Model soup / weight averaging

Se si fanno più fine-tuning indipendenti dello **stesso** checkpoint pre-addestrato (stessi dati o dati diversi, iperparametri diversi), mediare i pesi risultanti spesso dà un modello migliore di ciascuno dei singoli fine-tuning:

$$\theta_{\text{soup}} = \frac{1}{k}\sum_{i=1}^{k} \theta_i$$

**Perché funziona:** modelli fine-tuned dallo stesso checkpoint restano, empiricamente, nella stessa "valle" della superficie di loss (*linear mode connectivity*) — il segmento che li congiunge nello spazio dei pesi resta a loss bassa lungo tutto il percorso, invece di dover attraversare una barriera di loss alta come accadrebbe mediando due modelli allenati da inizializzazioni casuali indipendenti (che vivono in valli diverse, e la cui media può cadere in una zona di loss alta, "fra" le due valli).

### 7.5.2 Task vector

La differenza fra i pesi di un modello fine-tuned e il suo checkpoint base è un **vettore nello spazio dei pesi** che rappresenta, in un certo senso, "il compito" appreso:

$$\tau_{\text{task}} = \theta_{\text{finetuned}} - \theta_{\text{base}}$$

Questi vettori si comportano, empiricamente, in modo sorprendentemente **algebrico**:

- **Sommare** due task vector (`θ_base + τ_1 + τ_2`) spesso produce un modello competente su *entrambi* i compiti, senza aver mai fatto training congiunto
- **Sottrarre** un task vector (`θ_base - τ`) tende ad **attenuare** quel comportamento — usato per rimuovere capacità indesiderate senza un fine-tuning "negativo" esplicito

### 7.5.3 Catastrophic forgetting, formalizzato

Fine-tuning su un compito B, partendo da un modello già bravo su un compito A, tende a **degradare** le prestazioni su A. Il collegamento formale è con la curvatura della superficie di loss (già introdotta in astratto in §2.3.3 e §3.3 tramite gli autovalori della Jacobiana): vicino a un minimo `θ_A^*` della loss del compito A, l'espansione di Taylor al secondo ordine è

$$L_A(\theta_A^* + \Delta) \approx L_A(\theta_A^*) + \tfrac{1}{2}\Delta^\top H_A \Delta$$

dove `H_A` è l'**Hessiana** della loss di A in quel punto (la generalizzazione della Jacobiana quando si deriva due volte — §0.2). Se l'aggiornamento del fine-tuning su B, `Δ = θ_B - θ_A^*`, ha una componente lungo una direzione con **autovalore grande** di `H_A` (una direzione in cui la loss di A cresce rapidamente allontanandosi dal minimo), le prestazioni su A crollano; se `Δ` si muove soprattutto lungo direzioni con autovalori piccoli di `H_A` (direzioni "piatte", che a A non importano), il forgetting resta contenuto.

**Mitigazioni standard:**
- **Replay** — mischiare nei dati di fine-tuning anche una piccola quota di dati del compito originale, così il gradiente non spinge mai esclusivamente verso B
- **Elastic Weight Consolidation (EWC)** — aggiungere alla loss un termine di penalità proporzionale a `H_A` stimata, che frena esplicitamente il movimento nelle direzioni che contano di più per A:

$$L_{\text{tot}} = L_B(\theta) + \lambda \sum_i H_{A,ii} \, (\theta_i - \theta_{A,i}^*)^2$$

(una versione diagonale/approssimata di `H_A`, per renderla economica da calcolare su un modello con miliardi di parametri).

---
