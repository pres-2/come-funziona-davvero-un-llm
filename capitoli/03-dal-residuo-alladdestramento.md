[← Indice](../README.md)

---

# Parte 2 — Dal residuo all'addestramento

Il resto del blocco Transformer (residui, feed-forward, MoE), l'uscita, il campionamento, e come tutto questo viene addestrato.

**In questo file:**

- [2.7 Connessioni residue e normalizzazione](#27-connessioni-residue-e-normalizzazione)
- [2.8 Il feed-forward: dove sta la conoscenza](#28-il-feed-forward-dove-sta-la-conoscenza)
- [2.9 Il blocco Transformer: mettere tutto insieme](#29-il-blocco-transformer-mettere-tutto-insieme)
- [2.10 L'uscita: dal vettore alla parola](#210-luscita-dal-vettore-alla-parola)
- [2.11 Il campionamento: scegliere il token](#211-il-campionamento-scegliere-il-token)
- [2.12 Addestramento: come il modello impara](#212-addestramento-come-il-modello-impara)

---

## 2.7 Connessioni residue e normalizzazione

Due accorgimenti tecnici senza i quali reti profonde semplicemente non si addestrano.

### Connessioni residue

$$x_{\ell+1} = x_\ell + F(x_\ell)$$

Il blocco non sostituisce l'input: **aggiunge** il proprio contributo. Due benefici indipendenti.

**1. Il gradiente sopravvive.** Senza residuo, il gradiente attraverso L strati è un prodotto di L jacobiane: se la norma media è `c`, scala come `c^L`. Con c=0.9 e L=50: `0.9^50 ≈ 0.005`, svanisce. Con c=1.1: `1.1^50 ≈ 117`, esplode. La finestra utile è impossibilmente stretta.

Con il residuo la derivata diventa `I + ∂F/∂x`: l'identità garantisce un **percorso diretto** dal loss a ogni strato. Derivazione completa in §3.3.3.

**2. Il flusso residuo è un canale condiviso.** Poiché ogni blocco *aggiunge*, può leggere ciò che i precedenti hanno scritto senza distruggerlo. Diverse informazioni occupano sottospazi approssimativamente diversi delle d dimensioni.

È la lente più utile per capire l'intera pila: non una catena in cui ogni anello passa il testimone, ma una **lavagna comune** su cui tutti scrivono per addizione. Spiega anche perché rimuovere un singolo blocco intermedio da un modello addestrato degrada le prestazioni solo marginalmente.

### Normalizzazione

Mantiene le attivazioni in un intervallo stabile. **LayerNorm** normalizza ogni vettore rispetto a media e varianza delle sue componenti:

$$\text{LN}(x) = \gamma \cdot \frac{x - \mu}{\sqrt{\sigma^2 + \epsilon}} + \beta$$

**RMSNorm**, oggi preferita, omette il centraggio sulla media:

$$\text{RMSNorm}(x) = \gamma \odot \frac{x}{\sqrt{\frac{1}{d}\sum_i x_i^2 + \epsilon}}$$

Meno operazioni, praticamente stessa qualità.

**Pre-norm vs post-norm.** Applicare la normalizzazione *prima* del sotto-modulo invece che dopo rende l'addestramento di reti molto profonde molto più stabile, perché lascia il flusso residuo "pulito". È lo standard attuale.

---

### ▸ Il nostro modello — primo residuo


| | |
| --- | ---: |
| x post-RoPE  [0.812, −0.437, 0.315, 0.025] | `norma 0.975` |
| + attn out    [0.076, 0.308, 0.064, 0.289] |  |
| = **residuo**    **[0.888, −0.129, 0.379, 0.314]** | **norma 1.023** |

> 💡 La norma cresce a ogni strato: è il comportamento normale di un'architettura additiva.



La norma è cresciuta (0.975 → 1.023). È il comportamento normale: cresce a ogni strato, spesso di un ordine di grandezza lungo tutta la rete.

---

---

## 2.8 Il feed-forward: dove sta la conoscenza

### Cosa fa e perché

L'attention ha raccolto il contesto rilevante. Ora serve *elaborarlo*: applicare ciò che il modello sa. Dopo l'attention, ogni vettore token passa **indipendentemente** attraverso una piccola rete densa:

$$\text{FFN}(x) = W_2 \cdot \sigma(W_1 x + b_1) + b_2$$

La dimensione interna è tipicamente **4× la dimensione del modello** (es. 4096 → 16384 → 4096): espandi, applica una non-linearità, comprimi.

Nessuna comunicazione fra token, a differenza dell'attention. Se l'attention è *"raccogliere il contesto rilevante"*, il FFN è *"consultare ciò che so su questo"*.

### Perché serve una non-linearità

Senza, una pila di trasformazioni lineari collasserebbe in un'unica trasformazione lineare — `W₃(W₂(W₁x)) = (W₃W₂W₁)x` — e la profondità sarebbe inutile.

| Funzione | Formula | Note |
|---|---|---|
| **ReLU** | `max(0, x)` | Semplice, veloce, storica |
| **GELU** | `x · Φ(x)` | Più liscia; Φ = CDF della normale |
| **SwiGLU** | `(W₁x ⊗ σ(W₃x)) W₂` | Usa un *gate* moltiplicativo; standard attuale |

**SwiGLU** aggiunge una terza matrice che agisce da valvola: modula quanto ogni componente passa. Costa più parametri ma dà consistentemente risultati migliori a parità di calcolo. Con SwiGLU l'espansione è ~2,7× invece di 4×, perché ci sono tre matrici invece di due.

### Perché l'espansione 4×

L'intuizione: lo strato di espansione proietta il vettore in uno spazio dove le feature rilevanti diventano **linearmente separabili**, la non-linearità le filtra, la compressione riporta il risultato nel flusso residuo.

Con un fattore troppo basso lo spazio intermedio è troppo angusto per separare i pattern; troppo alto, i parametri aggiuntivi rendono meno di quanto renderebbero altrove. 4× è il punto d'equilibrio trovato empiricamente e mai davvero superato.

### Dove sta la conoscenza

Il FFN contiene tipicamente **due terzi dei parametri totali** del modello. La lettura corrente (Geva et al., ROME/MEMIT) è che funzioni come **memoria chiave-valore**:

$$\text{FFN}(x) = \sum_i \underbrace{\sigma(k_i \cdot x)}_{\text{quanto è attiva la chiave } i} \cdot \underbrace{v_i}_{\text{cosa scrive nel residuo}}$$

dove `k_i` è la riga i-esima di `W_up` e `v_i` la colonna i-esima di `W_down`. Un pattern nell'input attiva certe chiavi, che iniettano i valori associati nel flusso residuo.

Il **model editing** sfrutta questo: ROME identifica lo strato e i neuroni responsabili di un fatto e modifica `W_down` con un aggiornamento di rango 1 per cambiarlo chirurgicamente. Funziona, ma con effetti collaterali su fatti correlati — la conoscenza è distribuita, non atomica.

---

### Mixture of Experts

#### Il problema di scala

Più parametri nel FFN = più conoscenza. Ma anche più calcolo per **ogni** token generato. Le due cose sono rigidamente accoppiate.

**MoE le disaccoppia.** Si sostituisce il singolo FFN con **E esperti paralleli**, più una piccola rete di **routing** che decide, token per token, quali `k` attivare (tipicamente k = 2 su E = 8, 64 o più).


![Mixture of Experts: molti parametri in memoria, pochi attivi per token.](../assets/diagrams/moe-generico.svg)

*Mixture of Experts: molti parametri in memoria, pochi attivi per token.*


Il router calcola i punteggi e applica softmax:

$$g = \text{softmax}(W_r \cdot x)$$

seleziona i top-k, e combina le uscite pesandole con quei punteggi rinormalizzati:

$$\text{MoE}(x) = \sum_{e \in \text{top-}k} g_e \cdot \text{FFN}_e(x)$$

#### Perché conviene

| | Modello denso | Modello MoE |
|---|---|---|
| Parametri totali | 70B | 400B |
| Parametri **attivi** per token | 70B | ~40B |
| Costo per token | alto | più basso |
| Conoscenza immagazzinabile | limitata dai 70B | proporzionale ai 400B |

Si ottiene la capacità di memorizzazione di un modello enorme al costo computazionale di uno molto più piccolo. **Il prezzo:** tutti i parametri devono comunque stare in memoria, anche quelli spenti. MoE scambia calcolo con memoria.

#### Le difficoltà

**Collasso del router.** Senza correttivi, il router impara a mandare tutto ai soliti pochi esperti, che diventano bravi, mentre gli altri non ricevono mai gradiente e restano inutili. Si aggiunge una **auxiliary load-balancing loss** che penalizza le distribuzioni sbilanciate:

$$\mathcal{L}_{aux} = \alpha \cdot E \sum_{e=1}^{E} f_e \cdot P_e$$

dove `f_e` è la frazione di token instradati all'esperto `e` e `P_e` la probabilità media assegnatagli. Il prodotto è minimo quando il carico è uniforme.

**Complessità distribuita.** Gli esperti stanno su GPU diverse; ogni token va instradato attraverso la rete con un'operazione **all-to-all** — la primitiva di comunicazione più costosa (§5.3.3).

**Instabilità.** Il routing è una decisione discreta dentro un sistema addestrato con gradienti continui: è una fonte nota di irregolarità in addestramento.

---

### ▸ Il nostro modello — il MoE in azione

Il FFN del nostro modello è un MoE con 4 esperti, top-2 attivi. Immaginiamo che si siano specializzati così:

| Esperto | Specializzazione |
|---|---|
| 0 | soggetti animali |
| 1 | verbi e azioni |
| 2 | cibo e liquidi |
| 3 | morfologia e suffissi |

*(La specializzazione non viene imposta: emerge dall'addestramento. Qui la nominiamo per leggibilità.)*

#### Il router legge il contesto

Input: il residuo `[0.888, -0.129, 0.379, 0.314]` — un vettore che dice "soggetto animale, con azione, in contesto di cibo".


![Il router legge il contesto e accende 2 esperti su 4. Gli altri due non vengono nemmeno eseguiti: metà dei parametri del FFN resta spenta per questo token.](../assets/diagrams/moe-4-esperti.svg)

*Il router legge il contesto e accende 2 esperti su 4. Gli altri due non vengono nemmeno eseguiti: metà dei parametri del FFN resta spenta per questo token.*



| | valore | |
| --- | ---: | :--- |
| E₀ animali | `0.226` | `██████░░░░░░░░`  |
| E₁ azioni | `0.100` | `███░░░░░░░░░░░`  |
| E₂ cibo | `0.513` | `█████████████░`  |
| E₃ morfologia | `0.161` | `████░░░░░░░░░░`  |

**top-2 selezionati:** E₂ (cibo) e E₀ (animali) — pesi rinormalizzati 0.694 e 0.306

> 💡 Il router legge il contesto «soggetto animale + azione + cibo» e accende gli esperti giusti. E₁ e E₃ non vengono nemmeno eseguiti.



Il router ha capito il contesto: siamo dopo "il gatto beve", quindi servono gli esperti "cibo" e "animali". Gli esperti 1 e 3 **non vengono nemmeno eseguiti**.

#### L'output combinato


| | |
| --- | ---: |
| E₂ (cibo)     [0.000, 0.000, **0.700**, 0.050] | `× 0.694` |
| E₀ (animali)  [0.300, −0.050, 0.000, 0.000] | `× 0.306` |
| = **[0.092, −0.015, 0.486, 0.035]** |  |
| _+0.486 sulla dimensione **cibo**: il modello scrive nel residuo «qui ci vuole qualcosa di commestibile»_ | |



**Questo è il momento in cui la conoscenza entra in gioco.** Il modello sta scrivendo nel flusso residuo: *"qui ci vuole qualcosa di commestibile"*. È esattamente ciò che serve per predire `␣latt`.

#### Secondo residuo e normalizzazione


| | |
| --- | ---: |
| residuo 1   [0.888, −0.129, 0.379, 0.314] |  |
| + MoE out   [0.092, −0.015, 0.486, 0.035] |  |
| = **x_finale**  **[0.979, −0.144, 0.865, 0.348]** | **norma 1.360** |



Il ciclo attention → FFN si ripete **L volte**. In GPT-2 piccolo 12, in un modello frontiera 80–120. Ogni giro raffina un po'. Nel nostro caso ci fermiamo dopo uno.

Prima dell'uscita, RMSNorm finale:


| | |
| --- | ---: |
| componenti al quadrato | `[0.958, 0.021, 0.748, 0.121]` |
| rms = √(media) | `0.680` |
| x / rms | **[1.440, −0.212, 1.273, 0.512]** |



---

---

## 2.9 Il blocco Transformer: mettere tutto insieme

Abbiamo visto i pezzi separatamente. Un LLM è una pila di **N blocchi identici**, ciascuno dei quali combina esattamente ciò che abbiamo costruito:


![Un blocco pre-norm. Il flusso residuo (a sinistra) non viene mai interrotto: ogni sotto-modulo vi aggiunge il proprio contributo.](../assets/diagrams/blocco-transformer.svg)

*Un blocco pre-norm. Il flusso residuo (a sinistra) non viene mai interrotto: ogni sotto-modulo vi aggiunge il proprio contributo.*


Due sotto-moduli con ruoli distinti, alternati:

- **Attention** → i token *comunicano fra loro*. È dove avviene lo scambio di informazione contestuale.
- **Feed-forward** → ogni token *elabora individualmente*. È dove sta la maggior parte della conoscenza memorizzata.

Entrambi preceduti da normalizzazione e seguiti da una somma residua.

### Perché tutti i blocchi sono identici

Non c'è nessuna ragione teorica per cui il blocco 3 debba avere la stessa forma del blocco 30. Sono identici per motivi pratici:

- **Uniformità di implementazione** — un solo kernel ottimizzato, riusato N volte
- **Facilità di scala** — cambiare dimensione del modello significa cambiare un numero
- **Nessuna evidenza che l'eterogeneità aiuti** — è stata provata, senza guadagni che giustifichino la complessità

La specializzazione emerge comunque **durante l'addestramento**: strati diversi imparano ruoli diversi pur avendo forma identica.

### Cosa succede strato per strato

Non c'è una divisione netta, ma le analisi di interpretabilità indicano una progressione approssimativa:

| Profondità | Tipo di elaborazione |
|---|---|
| **Strati iniziali** | Caratteristiche superficiali: ricomposizione dei token in parole, categoria grammaticale, identità lessicale |
| **Strati intermedi** | Struttura sintattica, risoluzione dei riferimenti, recupero di fatti dal FFN, costruzione del significato di frase |
| **Strati finali** | Consolidamento verso la predizione: la rappresentazione si allinea allo spazio del vocabolario |

Lo strumento per osservarlo è la **logit lens**: applicare la testa di unembedding alle attivazioni intermedie per vedere "cosa predirebbe il modello se si fermasse qui". Tipicamente la risposta corretta emerge verso il 60–70% della profondità e poi si consolida.

---

---

## 2.10 L'uscita: dal vettore alla parola

### Proiezione finale

Dopo l'ultimo blocco e la normalizzazione finale, il vettore va convertito in una distribuzione di probabilità su tutto il vocabolario:

$$\mathbf{z} = W_U \, h_{\text{final}} \in \mathbb{R}^{V}$$

`W_U` ha dimensione `[V, d]`. Il risultato `z` è il vettore dei **logit**: un punteggio grezzo, non normalizzato, per ogni token del vocabolario.

**Weight tying.** Spesso `W_U` è vincolata a essere la trasposta della matrice di embedding `E`. Risparmia `V × d` parametri e ha senso concettualmente: la stessa geometria che descrive i token in ingresso li descrive in uscita. Il logit di ogni token diventa il **prodotto scalare fra lo stato finale e l'embedding di quel token** — cioè "quanto lo stato punta nella direzione di questo token".

### Da logit a probabilità

$$P(x_t = i) = \text{softmax}(\mathbf{z})_i = \frac{e^{z_i}}{\sum_{j=1}^{V} e^{z_j}}$$

---

### ▸ Il nostro modello — unembedding


| | |
| --- | ---: |
| _h_final = [1.440, −0.212, 1.273, 0.512]  —  prodotto scalare con ogni embedding_ | |
| logit(␣latt) = 1.440(0.1) + (−0.212)(0.0) + 1.273(0.9) + 0.512(0.2) | `+1.392` |
| logit(␣gatt) = 1.440(0.9) + (−0.212)(−0.1) + 1.273(0.0) + 0.512(0.1) | `+1.368` |
| logit(␣pan)  = 1.440(0.0) + (−0.212)(0.0) + 1.273(0.8) + 0.512(0.3) | `+1.172` |
| logit(␣bev)  = 1.440(−0.2) + (−0.212)(0.9) + 1.273(0.3) + 0.512(−0.1) | `−0.148` |



Softmax su tutti i 12 token del vocabolario:


| token | logit | P | cumulata |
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



**Il modello mette `␣latt` in cima.** Con un solo strato e pesi scelti a mano è in parte fortuna, ma la catena causale è quella giusta:


> **attention** — porta ␣gatt dentro il vettore di ␣bev
> ↓
> **router** — riconosce il contesto e sceglie l'esperto *cibo*
> ↓
> **esperto** — scrive +0.486 sulla dimensione cibo
> ↓
> **unembedding** — ␣latt e ␣pan hanno dim2 alta → logit alti

> 💡 La catena causale che porta alla predizione corretta, tracciabile end-to-end.



Nota che `␣pan` (0.128) è subito dietro `␣latt` (0.159): entrambi sono cibi, il modello non ha elementi per distinguerli. Ed è **corretto** che sia così — "il gatto beve pane" è agrammaticale, ma serve la nozione che *bere* richiede un liquido, e a un modello con 4 dimensioni non la si può chiedere.

Nota anche che `␣bev` ha la probabilità **più bassa**: il modello ha imparato che una radice verbale non si ripete subito. È l'unico logit negativo.

---

---

## 2.11 Il campionamento: scegliere il token

Abbiamo una distribuzione. Ora bisogna estrarne un token.

### Greedy

Prendi sempre l'argmax. Deterministico, ma tende a testo ripetitivo e piatto.

### Beam search

Il greedy ha un difetto strutturale: sceglie il token migliore *a ogni passo*, ma il token localmente migliore può portare a una continuazione complessivamente peggiore di quella raggiungibile partendo da un token leggermente meno probabile. Una volta scelto, il greedy non può tornare indietro.

Il beam search attenua il problema mantenendo, a ogni passo, le **`B` sequenze parziali a probabilità congiunta più alta** (non solo la migliore), invece di un singolo percorso. `B` si chiama *beam width*.

**L'algoritmo, passo per passo:**

1. Al primo passo, prendi i `B` token più probabili: sono le `B` sequenze iniziali (i "beam").
2. Per ciascuno dei `B` beam, calcola la distribuzione sul token successivo ed espandilo in tutte le continuazioni possibili.
3. Fra tutte le `B × V` continuazioni ottenute, tieni solo le `B` a **log-probabilità cumulata più alta**:

$$\log P(t_1, \dots, t_n) = \sum_{i=1}^n \log P(t_i \mid t_1, \dots, t_{i-1})$$

(si lavora in log-probabilità, non in probabilità dirette, perché il prodotto di molti numeri piccoli va rapidamente in underflow numerico — si sommano i logaritmi invece di moltiplicare le probabilità).

4. Ripeti finché ogni beam non raggiunge `⟨eos⟩` o la lunghezza massima. Restituisci il beam con la log-probabilità più alta.

Con `B=1` il beam search **è** il greedy: è il caso particolare in cui si tiene una sola ipotesi.

**Perché non si usa quasi mai per generazione libera lunga.** Il beam search massimizza la probabilità *congiunta* della sequenza intera, ed è ottimo per compiti con una risposta "corretta" relativamente breve e ben definita (traduzione automatica, sottotitoli). Per testo generato libero e lungo ha un difetto noto come **problema della lunghezza**: la log-probabilità cumulata di una sequenza è la somma di termini negativi, quindi cresce (in valore assoluto) con la lunghezza — il beam search tende sistematicamente a preferire sequenze **più corte e più generiche** (fatte di token ad alta probabilità individuale) rispetto a risposte più lunghe, specifiche e interessanti ma con qualche token localmente meno probabile. Per questo, per la generazione di testo libero si preferiscono le strategie di campionamento (temperature, top-p), riservando il beam search a compiti con output vincolato o al ragionamento guidato da un verificatore (§4.2.4).

### Temperature

Si riscalano i logit prima della softmax:

$$P_i = \frac{e^{z_i/T}}{\sum_j e^{z_j/T}}$$

- `T → 0⁺`: il termine col logit massimo domina → distribuzione degenere sull'argmax (è il greedy)
- `T = 1`: distribuzione nativa del modello
- `T → ∞`: distribuzione uniforme sul vocabolario, testo casuale

**Nota sottile:** `T > 1` non "rende il modello più creativo" in senso utile — appiattisce la distribuzione includendo token che il modello considera improbabili *per buone ragioni*. La temperatura non aggiunge informazione: allarga solo la finestra da cui si pesca.

### Top-k

Considera solo i k token più probabili, azzera il resto, rinormalizza. Impedisce di pescare code assurde.

### Top-p (nucleus)

Considera il più piccolo insieme di token la cui probabilità cumulata raggiunge `p` (es. 0,9).

**Perché è meglio di top-k.** La forma della distribuzione varia enormemente da contesto a contesto:

- Dopo "La capitale della Francia è", la distribuzione è appuntita: un token ha 0,95. Con top-k=50 si includono 49 token assurdi, che a temperatura alta possono essere pescati.
- Dopo "Ieri ho visto un", la distribuzione è piatta: mille token sono plausibili. Con top-k=50 si tronca arbitrariamente la creatività.

Top-p è **adattivo**: prende quanti token servono a coprire massa `p`. La distribuzione decide da sé quanto ampia debba essere la scelta.

**Varianti recenti:** *min-p* (soglia relativa al token più probabile: tieni i token con `P > p_min × P_max`), che si comporta meglio a temperature alte; *typical sampling*, che seleziona in base alla vicinanza all'entropia della distribuzione.

### Repetition penalty

Riduce i logit dei token già emessi, per contrastare i loop.

---

### ▸ Il nostro modello — le strategie a confronto

**Greedy** → sempre `␣latt`.

**Temperature:**


| T | ␣latt | ␣gatt | ␣cagn | |
| --- | ---: | ---: | ---: | --- |
| 0.5 | 0.234 | 0.224 | 0.175 | _più appuntita_ |
| **1.0** | **0.159** | **0.155** | **0.137** | _nativa_ |
| 1.5 | 0.132 | 0.130 | 0.120 | _più piatta_ |

> 💡 T → 0 tende all'argmax, T → ∞ all'uniforme. La temperatura non aggiunge informazione: allarga solo la finestra da cui si pesca.



**Top-p = 0.9.** Guardando la colonna cumulata della tabella precedente, servono **10 token** per raggiungere 0.9. La distribuzione è piatta perché il modello è molto incerto — con un solo strato non poteva essere altrimenti.

**Beam search, `B=2`, due passi.** Dopo `⟨bos⟩ il ␣gatt o ␣bev`, i due token di partenza più probabili sono `␣latt` (P=0,1589) e `␣gatt` (P=0,1552). Si espande ciascuno di un altro passo (ricalcolando il forward pass del modello sulla sequenza di 6 token) e si confrontano le probabilità congiunte:

| beam iniziale | + continuazione | P passo 2 | log P totale | P totale |
| --- | --- | ---: | ---: | ---: |
| `␣latt` | `␣latt` | 0,1912 | **-3,4937** | **0,03039** |
| `␣latt` | `␣pan` | 0,1798 | -3,5553 | 0,02857 |
| `␣gatt` | `␣cagn` | 0,1623 | -3,6808 | 0,02520 |
| `␣gatt` | `␣gatt` | 0,1589 | -3,7023 | 0,02467 |

> 💡 La sequenza a probabilità congiunta più alta è `␣latt ␣latt` — che è anche ciò che il greedy avrebbe scelto seguendo sempre l'argmax. Su questo esempio a due passi i due metodi concordano: il modello giocattolo, con un solo strato, non genera casi in cui il greedy si "intrappola". Con un modello vero, molti più passi e un vocabolario enorme, è invece frequente che la scelta migliore al passo 1 non sia quella che porta alla sequenza complessiva migliore — è esattamente il caso in cui il beam search, esplorando `B` ipotesi invece di una sola, trova un risultato che il greedy si sarebbe lasciato sfuggire.

**Un esempio illustrativo di dove il greedy fallisce** (numeri di fantasia, non dal modello giocattolo, solo per l'intuizione): se al passo 1 il token `A` ha P=0,6 ma ogni sua continuazione ha P≤0,1 (P totale ≤0,06), mentre il token `B`, con P=0,5 solo leggermente inferiore, ha una continuazione con P=0,9 (P totale =0,45), il greedy sceglierebbe sempre `A` e resterebbe bloccato su una sequenza finale peggiore. Il beam search, tenendo *entrambi* i beam al passo 1, arriva comunque a scoprire la continuazione migliore di `B`.

---

---

## 2.12 Addestramento: come il modello impara

### La funzione di perdita

Si usa la **cross-entropy**, che misura quanto la distribuzione predetta si discosta da quella reale:

$$\mathcal{L} = -\frac{1}{T}\sum_{t=1}^{T} \log P(x_t \mid x_{<t})$$

In parole: *"prendi la probabilità che il modello ha assegnato al token che effettivamente compariva, fanne il logaritmo negativo, media su tutti i token"*.

- Modello sicuro e corretto (P ≈ 0,99) → `−log(0,99) ≈ 0,01` → perdita quasi nulla
- Modello sicuro ma sbagliato (P ≈ 0,001) → `−log(0,001) ≈ 6,9` → penalità pesante

La cross-entropy non premia solo la risposta giusta: **punisce severamente la certezza sbagliata**.

**Perché la cross-entropy e non l'errore quadratico:**

1. **Gradiente sano.** Con MSE su output softmax, `∂L/∂z` contiene un fattore `p(1−p)` che svanisce quando il modello è molto sicuro — anche se ha torto. Con la cross-entropy il gradiente è `p − y`, massimo proprio quando l'errore è grande.
2. **Interpretazione probabilistica.** Minimizzarla è esattamente la **massima verosimiglianza**.
3. **Teoria dell'informazione.** Misura i bit necessari a codificare i dati veri usando la distribuzione predetta. Minimizzarla è comprimere. **Un LLM è, letteralmente, un compressore del suo corpus.**

**Perplexity.** Metrica derivata: `PPL = e^L`. Si interpreta come "fra quanti token equiprobabili il modello sta effettivamente scegliendo".

### Backpropagation

1. **Forward pass** — l'input attraversa la rete, si calcola la perdita
2. **Backward pass** — via regola della catena si calcola `∂L/∂w` per ogni parametro: *quanto la perdita cambierebbe se muovessi leggermente questo peso*
3. **Update** — si aggiornano i pesi nella direzione che riduce la perdita

**La semplificazione elegante.** Combinando softmax e cross-entropy, il gradiente sui logit è:

$$\frac{\partial \mathcal{L}}{\partial z_i} = p_i - \mathbb{1}[i = \text{target}]$$

**Probabilità predetta meno probabilità vera.** Nient'altro. Per questo i framework implementano `cross_entropy` fusa con la softmax: è numericamente più stabile e computazionalmente banale. Le derivate di tutti gli altri componenti sono in §3.3.1.

### L'ottimizzatore

**AdamW** è lo standard. Mantiene per ogni parametro due medie mobili:

$$m_t = \beta_1 m_{t-1} + (1-\beta_1) g_t \qquad \text{(momento: direzione media recente)}$$
$$v_t = \beta_2 v_{t-1} + (1-\beta_2) g_t^2 \qquad \text{(varianza: quanto oscilla)}$$

$$w_{t+1} = w_t - \eta \frac{\hat{m}_t}{\sqrt{\hat{v}_t} + \epsilon} - \eta \lambda w_t$$

L'effetto: parametri con gradienti stabili ricevono passi ampi; parametri con gradienti rumorosi ricevono passi cauti. L'ultimo termine (`weight decay`) tira i pesi verso zero, contrastando l'overfitting. Dettagli completi in §3.3.4.

### Dettagli pratici che fanno la differenza

- **Learning rate schedule.** Un *warmup* iniziale evita di distruggere i pesi casuali nei primi passi; poi un decadimento coseno porta gradualmente il learning rate quasi a zero.
- **Gradient clipping.** Se la norma del gradiente supera una soglia, la si riscala. Previene che un batch anomalo mandi in divergenza l'addestramento.
- **Mixed precision.** Calcoli in bf16 con accumulo dei pesi in fp32: dimezza memoria e raddoppia velocità.
- **Batch grandi.** Milioni di token per passo, aggregati su migliaia di GPU. Riduce il rumore della stima del gradiente.
- **Parallelismo.** Data, tensor e pipeline parallel combinati (§5.3.2).

---

### ▸ Il nostro modello — la loss e il gradiente

Il token corretto era `␣latt`, a cui il modello ha dato `P = 0.159`.

$$\mathcal{L} = -\log(0.159) = 1.839 \qquad \text{PPL} = e^{1.839} = 6.29$$

Il modello sta scegliendo con l'incertezza di un dado a ~6 facce. Con 12 token nel vocabolario, è già meglio del caso puro (che darebbe PPL = 12) — ragionevole per un modello a un solo strato con pesi inventati.


| token | p | y | p − y | |
| --- | ---: | ---: | ---: | --- |
| ␣gatt | 0.1552 | 0 | **+0.1552** | abbassa |
| ␣cagn | 0.1373 | 0 | **+0.1373** | abbassa |
| **␣latt** | 0.1589 | 1 | **−0.8411** | **ALZA, molto** |
| ␣pan | 0.1275 | 0 | **+0.1275** | abbassa |
| il | 0.0702 | 0 | +0.0702 | |
| … | … | … | **somma = 0.000000** | |

> 💡 La somma dei gradienti è **sempre** zero: la softmax conserva la massa totale, quindi alzare un logit implica abbassare gli altri.



La somma è **sempre** esattamente zero: la softmax conserva la massa totale, quindi alzare un logit implica abbassare gli altri.

Il gradiente risale poi attraverso tutta la rete — unembedding, RMSNorm, residui, MoE (solo gli esperti attivati!), attention, RoPE, embedding — e ogni peso si muove di un passo nella direzione che ridurrebbe questa loss.

**Ripeti su 2.000.000.000.000 di token.** Non c'è altro. Ciò che chiamiamo "conoscenza del mondo" è il punto fisso di questo processo, iterato migliaia di miliardi di volte.

---

### ▸ Il quadro completo del nostro modello

Abbiamo attraversato l'intera architettura. Ecco le forme di ogni tensore lungo il percorso:


| tensore | shape | note |
| --- | :---: | --- |
| testo | `` | "il gatto beve" |
| ID token | `[T=5]` | dopo BPE |
| vettori | `[5, 4]` | lookup in E [12, 4] |
| X ruotata | `[5, 4]` | RoPE su Q e K |
| Q, K, V | `[5, 2] ×2` | una coppia per testa |
| punteggi | `[5, 5]` | QUADRATICO in T |
| pesi attention | `[5, 5]` | maschera + softmax |
| attn out | `[5, 4]` | concat delle teste |
| + residuo | `[5, 4]` |  |
| MoE out | `[5, 4]` | top-2 di 4 esperti |
| + residuo, RMSNorm | `[5, 4]` |  |
| logit | `[12]` | solo ultima riga |
| probabilità | `[12]` | softmax |
| un token | `` | campionamento |

> 💡 Due forme sono i colli di bottiglia dei modelli reali: **[T, T]** dei punteggi (4,3 GB per strato con T=8192) e **[T, V]** dei logit. Ogni ottimizzazione del manuale attacca una delle due.



Due forme meritano attenzione perché sono i colli di bottiglia dei modelli veri:

- **`[T, T]`** dei punteggi — con T=8192 e 32 teste in bf16 sono 4,3 GB **per strato**. È ciò che FlashAttention elimina (§5.2).
- **`[T, V]`** dei logit — con V=128.000 sono gigabyte. Per questo in inferenza si calcolano solo per l'ultima posizione.

Tenere a mente queste forme rende leggibile tutto il resto del manuale. Ogni ottimizzazione che vedremo — GQA, KV cache, quantizzazione, PagedAttention — è un modo di rendere questi **stessi** passaggi più veloci o meno affamati di memoria. Non sono passaggi diversi.

---
