[← Indice](../README.md)

---

## 21. Le domande difficili

Questa sezione raccoglie le domande che emergono quando si va oltre la spiegazione di superficie — quelle a cui è facile rispondere in modo vago e difficile rispondere con precisione.

---

### Sull'architettura

**Se l'attention è permutazione-invariante e serve RoPE, cosa succede esattamente con più di 8k token se il modello è stato addestrato su 4k?**

Il modello degrada, ma il *modo* dipende dallo schema posizionale. Con RoPE, le frequenze di rotazione producono angoli mai visti in addestramento: il prodotto scalare Q·K assume valori fuori distribuzione e l'attention diventa rumorosa. Sintomo tipico: il modello perde coerenza nella seconda metà del contesto esteso.

Le tecniche di estensione:
- **Position Interpolation** — comprimi le posizioni nel range visto (posizione 8000 → 4000). Semplice, richiede un breve fine-tuning.
- **NTK-aware scaling** — invece di scalare uniformemente, modifica la base di RoPE (da 10000 a un valore più alto). Preserva le alte frequenze (dettaglio locale) e comprime solo le basse (contesto globale). Funziona anche senza fine-tuning.
- **YaRN** — combina i due con una correzione della temperatura dell'attention.

---

**Perché la maschera causale non "spreca" metà del calcolo?**

Lo spreca eccome, in un'implementazione ingenua: si calcola la matrice `T×T` completa e se ne butta metà. Le implementazioni ottimizzate (FlashAttention con `is_causal=True`) **saltano interamente i blocchi sopra la diagonale**, dimezzando FLOP e memoria. Il risparmio è reale solo con un kernel consapevole della causalità.

---

**Un LLM può "vedere avanti" durante l'addestramento?**

No, ed è garantito matematicamente dalla maschera: la posizione `i` ha peso esattamente 0 su ogni `j > i` dopo la softmax. Ma attenzione a due sottigliezze:

1. **A livello di batch**, sequenze diverse sono indipendenti — nessuna contaminazione.
2. **A livello di documento**, se si concatenano documenti diversi nella stessa sequenza senza reset della maschera, il documento 2 *vede* il documento 1. Non è "vedere il futuro" (resta causale), ma è contesto spurio. Le implementazioni serie usano **document masking** o attention block-diagonale per isolarli.

---

**Perché il softmax nell'attention e non un'altra normalizzazione?**

Il softmax fa tre cose insieme che servono tutte:
1. Produce pesi **non negativi** che sommano a 1 → l'output è una combinazione convessa dei Value, quindi resta nello stesso range dimensionale.
2. È **differenziabile ovunque**, a differenza di un hard-max.
3. Il rapporto fra due pesi dipende solo dalla **differenza** dei punteggi (`e^{z_i}/e^{z_j} = e^{z_i − z_j}`), il che rende il meccanismo invariante a offset costanti.

Alternative provate: sigmoid per elemento (perde la normalizzazione, l'output cresce con T), ReLU normalizzata (sparse ma instabile), attention lineare con kernel (più veloce, qualità inferiore). Nessuna ha rimpiazzato il softmax nella pratica.

---

**Cosa sono gli "attention sink" e perché il primo token è sempre importante?**

Osservazione empirica sistematica: una frazione enorme del peso di attention finisce sul **primo token della sequenza**, anche quando è semanticamente irrilevante (spesso un token BOS).

Spiegazione: il softmax **deve** distribuire massa totale 1. Quando una testa non trova nulla di rilevante, deve comunque mettere quel peso da qualche parte. Il modello impara a usare il primo token come **discarica** — un posto dove scaricare attenzione senza effetti collaterali, perché quel token ha imparato a portare Value ≈ 0.

Conseguenza pratica importante: nel **streaming** a finestra scorrevole, se si scartano i primi token la qualità crolla immediatamente. StreamingLLM risolve mantenendo sempre i primi 4 token in cache, indipendentemente dalla finestra.

Rimedio architetturale: aggiungere un logit costante alla softmax (`softmax1`, o "attention off-by-one") che permette all'attention di non attendere a nulla.

---

**Perché GQA funziona? Non si perde informazione condividendo K/V?**

Sì, si perde — ma poco, e per una ragione precisa: le teste di attention nello stesso strato imparano pattern di rilevanza **correlati**. Analisi delle matrici K/V mostrano che il loro rango effettivo è molto inferiore al numero di teste. Condividerle fra gruppi rimuove ridondanza più che informazione.

Le Query restano invece **tutte distinte**, ed è lì che sta la specializzazione delle teste: la domanda è diversa, la biblioteca consultata è la stessa.

Con MQA (g=1) il degrado diventa misurabile; con g=8 su h=32 è tipicamente sotto la soglia di rilevanza statistica sui benchmark.

---

**Dove sta "memorizzato" un fatto in un LLM?**

Prevalentemente nei **pesi del FFN degli strati intermedi**. La lettura corrente (Geva et al., ROME/MEMIT) è che il FFN funzioni come memoria chiave-valore:

$$\text{FFN}(x) = \sum_i \underbrace{\sigma(k_i \cdot x)}_{\text{quanto è attiva la chiave } i} \cdot \underbrace{v_i}_{\text{cosa scrive nel residuo}}$$

dove `k_i` è la riga i-esima di `W_up` e `v_i` la colonna i-esima di `W_down`. Un pattern nell'input attiva certe chiavi, che iniettano i valori associati nel flusso residuo.

Il **model editing** sfrutta questo: ROME identifica lo strato e i neuroni responsabili di un fatto e modifica `W_down` con un aggiornamento di rango 1 per cambiarlo chirurgicamente. Funziona, ma con effetti collaterali su fatti correlati — la conoscenza è distribuita, non atomica.

---

**Perché i modelli sbagliano a contare le lettere di una parola?**

Tre cause sovrapposte:

1. **Tokenizzazione** — "strawberry" è forse `["straw", "berry"]`. Il modello non ha mai visto i caratteri individuali di quel token; ha un vettore che rappresenta il blocco intero. Chiedere quante 'r' contiene è come chiedere a qualcuno quante curve ha il logo di un marchio che riconosce a colpo d'occhio.
2. **Nessun meccanismo di conteggio** — un Transformer a L strati esegue un numero fisso di passaggi. Contare è un algoritmo iterativo con stato; l'architettura non ha un loop.
3. **Obiettivo di addestramento** — predire il token successivo non premia quasi mai il conteggio esatto di caratteri.

Il modello *può* farcela se costretto a esplicitare i caratteri uno per uno nell'output (chain-of-thought), perché così usa il proprio contesto come memoria di lavoro esterna. È il caso paradigmatico di come il CoT aggiri limiti architetturali.

---

### Sulla matematica

**Perché la cross-entropy e non l'errore quadratico medio?**

Tre ragioni:

1. **Gradiente sano.** Con MSE su output softmax, `∂L/∂z` contiene un fattore `p(1−p)` che svanisce quando il modello è molto sicuro — anche se ha torto. Con la cross-entropy il gradiente è `p − y`, che è massimo proprio quando l'errore è grande.
2. **Interpretazione probabilistica.** Minimizzare la cross-entropy è esattamente la **massima verosimiglianza**: si stanno stimando i parametri che rendono i dati osservati più probabili.
3. **Teoria dell'informazione.** La cross-entropy misura i bit necessari a codificare i dati veri usando la distribuzione predetta. Minimizzarla è comprimere. Un LLM è, letteralmente, un compressore del suo corpus di addestramento.

---

**Il modello ha davvero una distribuzione di probabilità calibrata?**

I modelli **pre-addestrati** sono sorprendentemente ben calibrati: se assegnano 0,7 a un token, quel token è corretto circa il 70% delle volte.

Il fine-tuning con **RLHF degrada la calibrazione**: il modello viene spinto verso risposte che gli umani preferiscono, e gli umani preferiscono risposte sicure. Il risultato è sovraconfidenza sistematica. È una delle ragioni per cui la probabilità assegnata da un modello allineato non va letta come stima di verità.

Metrica standard: **Expected Calibration Error**, che misura la discrepanza media fra confidenza dichiarata e accuratezza osservata, raggruppando per livelli di confidenza.

---

**Cosa succede matematicamente con temperature = 0? E con temperature → ∞?**

$$P_i = \frac{e^{z_i/T}}{\sum_j e^{z_j/T}}$$

- `T → 0⁺`: il termine col logit massimo domina infinitamente → distribuzione degenere sull'argmax. È il greedy decoding. (Nel codice non si divide per zero: si passa direttamente ad argmax.)
- `T = 1`: distribuzione nativa del modello.
- `T → ∞`: tutti gli esponenti → 0 → distribuzione uniforme sul vocabolario. Testo completamente casuale.

**Nota sottile:** `T > 1` non "rende il modello più creativo" in senso utile — appiattisce la distribuzione includendo token che il modello considera improbabili *per buone ragioni*. Ecco perché in pratica si combina una temperatura moderata con top-p, che taglia la coda prima di campionare.

---

**Perché top-p è meglio di top-k?**

Perché la forma della distribuzione varia enormemente da contesto a contesto.

- Dopo "La capitale della Francia è", la distribuzione è appuntita: un token ha 0,95. Con top-k=50 si includono 49 token assurdi, che con temperatura alta possono essere pescati.
- Dopo "Ieri ho visto un", la distribuzione è piatta: mille token sono plausibili. Con top-k=50 si tronca arbitrariamente la creatività.

Top-p è **adattivo**: prende quanti token servono a coprire massa `p`. Nel primo caso ne prende 1–2, nel secondo centinaia. La distribuzione decide da sé quanto ampia deve essere la scelta.

**Varianti recenti:** *min-p* (soglia relativa al token più probabile: tieni i token con `P > p_min × P_max`), che si comporta meglio a temperature alte; *typical sampling*, che seleziona in base alla vicinanza all'entropia della distribuzione.

---

**Se il decoding è stocastico, come si ottengono risposte riproducibili?**

Servono tre cose insieme:
1. `temperature = 0` (greedy)
2. stesso seed, se c'è qualunque campionamento residuo
3. **stessa dimensione di batch e stessa configurazione hardware**

Il terzo punto sorprende: le riduzioni floating point non sono associative, e i kernel GPU cambiano strategia di riduzione in base alla dimensione del batch. Due richieste identiche in batch di dimensione diversa possono divergere di 1 ULP nei logit, e se due token sono quasi pari quella differenza cambia l'argmax — dopodiché le traiettorie divergono completamente. **Il determinismo bit-esatto in produzione è un problema aperto non banale.**

---

**Cosa significa che un Transformer è Turing-completo?**

È un risultato teorico con asterischi grandi. Un Transformer con precisione arbitraria e attention hard può simulare una macchina di Turing (Pérez et al.), **ma** solo assumendo un numero illimitato di passi autoregressivi.

Con L strati fissi e un solo forward pass, un Transformer sta in una classe di complessità limitata (circuiti a profondità costante, uniformemente `TC⁰` sotto ipotesi ragionevoli). Non può risolvere problemi intrinsecamente sequenziali in un singolo passaggio.

**Questo è precisamente il motivo teorico per cui il chain-of-thought funziona**: ogni token generato è un passo di computazione aggiuntivo, e il contesto fa da nastro. Il CoT trasforma un circuito a profondità costante in un calcolo di profondità proporzionale alla lunghezza dell'output.

---

### Sul comportamento

**Perché i modelli allucinano?**

Non è un bug, è la conseguenza dell'obiettivo. Il modello è addestrato a produrre continuazioni **plausibili**, non vere. La plausibilità e la verità coincidono spesso ma non sempre, e nulla nella loss distingue i due casi.

Meccanismi concorrenti:

- **Interpolazione.** Il modello ha visto milioni di citazioni bibliografiche; sa la *forma* di una citazione. Se non ha il dato preciso, genera qualcosa della forma giusta — autori plausibili, rivista plausibile, anno plausibile.
- **Pressione del formato.** Il decoding autoregressivo non ha un'opzione "non so" a metà frase. Iniziata la frase "Il teorema è stato dimostrato nel", deve uscire un anno.
- **Effetto RLHF.** L'allineamento premia risposte utili e sicure. Un modello che dice spesso "non lo so" riceve punteggi umani più bassi. Si insegna la sicurezza, e la sicurezza senza conoscenza è allucinazione.
- **Contaminazione del contesto.** Una volta emesso un fatto falso, resta nel contesto e viene trattato come premessa nei token successivi.

Mitigazioni: RAG (fornire le fonti nel contesto), citazioni verificabili, calibrazione esplicita, campionamento multiplo con verifica di consistenza.

---

**Cos'è l'in-context learning e perché funziona senza aggiornare i pesi?**

Il modello impara un compito dagli esempi nel prompt, senza gradient descent. Due spiegazioni complementari, entrambe supportate da evidenze:

**1. Induction heads.** Circuiti a due strati identificati da Olsson et al.: una testa nel primo strato copia informazione dal token precedente, una testa nel secondo cerca occorrenze passate del token corrente e copia ciò che le seguiva. Implementa il pattern `[A][B] ... [A] → [B]`. La loro formazione durante l'addestramento coincide con un salto improvviso nelle capacità in-contesto — è visibile come una discontinuità nella curva di loss.

**2. Meta-ottimizzazione implicita.** Alcuni lavori mostrano che l'attention può implementare qualcosa di equivalente a passi di discesa del gradiente sui dati del contesto. Il forward pass diventa un piccolo processo di ottimizzazione su un modello lineare implicito.

Non sono alternative: la prima spiega il meccanismo di copia, la seconda l'adattamento a compiti nuovi.

---

**Perché il chain-of-thought migliora le prestazioni?**

Tre ragioni distinte, spesso confuse fra loro:

1. **Profondità computazionale** (la ragione forte). Come discusso sopra, ogni token è un passo di calcolo. Un problema che richiede 20 passi sequenziali è irrisolvibile in un forward pass a 32 strati ma risolvibile in 200 token di ragionamento.
2. **Memoria di lavoro esterna.** Il contesto diventa un blocco per appunti. Risultati intermedi vengono scritti e riletti invece di dover essere mantenuti nelle attivazioni.
3. **Condizionamento della distribuzione.** Testi che contengono ragionamento passo-passo, nel corpus di addestramento, sono più spesso corretti. Generare quel formato sposta il modello in una regione della distribuzione dove le risposte corrette sono più probabili.

Corollario: il CoT aiuta molto sui problemi **compositivi** (matematica, logica multi-passo) e quasi nulla sui **richiami fattuali** (o sai la capitale del Burkina Faso, o non la sai — ragionarci non aiuta).

---

**Cosa significa "capacità emergenti" e sono reali?**

L'osservazione: alcune capacità sono assenti fino a una certa scala e poi compaiono bruscamente.

**La critica (Schaeffer et al., 2023)** è seria: molte "emergenze" sono artefatti della **metrica**. Con accuratezza esatta su un problema a 5 passi, un modello che passa dal 60% al 75% di correttezza per passo va da `0,6⁵ = 7,8%` a `0,75⁵ = 23,7%` — sembra un salto. Con una metrica continua (log-likelihood della risposta corretta) la curva è liscia.

**Ma non spiega tutto.** Alcuni fenomeni mostrano transizioni anche su metriche continue — la formazione delle induction head, per esempio, è una fase transition visibile direttamente nella loss. E il **grokking** (generalizzazione improvvisa dopo lunga memorizzazione) è un fenomeno reale in setting controllati.

Posizione ragionevole: la scala produce miglioramenti prevalentemente lisci, con alcune vere transizioni di fase nella formazione dei circuiti interni.

---

**Perché aumentare la temperatura non rende il modello più intelligente, mentre il sampling multiplo sì?**

Alzare T non aggiunge informazione: allarga solo la distribuzione da cui si pesca, includendo opzioni che il modello ha valutato peggiori.

Il **self-consistency** invece funziona: si generano k risposte indipendenti a T moderata e si prende la maggioranza. Il ragionamento sta nel fatto che gli errori sono **decorrelati** (percorsi di ragionamento sbagliati divergono in direzioni diverse) mentre le risposte corrette **convergono** (c'è un solo modo di avere ragione). La maggioranza filtra il rumore.

È lo stesso principio degli ensemble, applicato al campionamento invece che a modelli distinti.

---

### Su costi e limiti

**Perché il contesto lungo è così costoso se l'attention "è solo" quadratica?**

Perché in produzione i costi si sommano su tre fronti:

1. **Prefill quadratico.** Raddoppiare il prompt quadruplica il tempo di elaborazione iniziale.
2. **KV cache lineare ma persistente.** Occupa VRAM per **tutta la durata** della sessione, riducendo il batch size possibile — e quindi il throughput di tutte le altre richieste.
3. **Degrado qualitativo.** Il fenomeno *lost in the middle*: l'informazione a metà di un contesto lungo viene recuperata molto peggio di quella all'inizio o alla fine. Un contesto da 200k token non equivale a 200k token utilizzabili.

Il terzo punto è quello che più spesso sorprende: la finestra dichiarata è una capacità tecnica, non una garanzia di uso efficace.

---

**Un LLM può imparare cose nuove dopo l'addestramento?**

Va distinto per meccanismo:

| Meccanismo | Modifica i pesi | Persistente | Costo |
|---|---|---|---|
| In-context (prompt) | No | Solo nella sessione | Token |
| RAG | No | Sì (nel database) | Retrieval + token |
| Fine-tuning / LoRA | Sì | Sì | Training |
| Model editing (ROME) | Sì, chirurgicamente | Sì | Basso ma fragile |

Il fine-tuning per **aggiungere conoscenza fattuale** funziona peggio di quanto ci si aspetti: tende a insegnare lo *stile* più che i fatti, e rischia il **catastrophic forgetting** su ciò che il modello sapeva già. Per la conoscenza, RAG è quasi sempre la scelta corretta; il fine-tuning serve per comportamento, formato e dominio.

---

**Perché non si addestra semplicemente un modello 10× più grande?**

Vincoli concreti, in ordine di severità:

1. **Dati.** Il testo umano di alta qualità è finito. Le stime del testo web utilizzabile sono nell'ordine di 10¹³–10¹⁴ token; i modelli frontiera ne consumano già una frazione significativa. Da qui l'interesse per i dati sintetici e per un uso più efficiente dei dati esistenti.
2. **Costo di inferenza.** Un modello si addestra una volta e si serve per anni. Raddoppiare i parametri raddoppia il costo di ogni richiesta, per sempre. Spesso conviene un modello più piccolo addestrato più a lungo.
3. **Energia e hardware.** Un training frontiera consuma decine di GWh e richiede cluster che pochi possono costruire.
4. **Rendimenti decrescenti.** Le scaling law sono **logaritmiche**: 10× di calcolo dà un miglioramento incrementale, non 10×.

Da qui lo spostamento dell'attenzione verso qualità dei dati, MoE, distillazione e calcolo al momento dell'inferenza (ragionamento esteso) invece della sola crescita dei parametri.

---

**Cosa limita davvero la velocità di generazione?**

In ordine di importanza pratica:

1. **Banda di memoria** — il decode legge tutti i pesi per ogni token (vedi 8.5). È il limite dominante.
2. **Sequenzialità** — il token N+1 richiede il token N. Non parallelizzabile per costruzione; solo aggirabile (speculative decoding).
3. **Lettura della KV cache** — cresce col contesto e si somma alla lettura dei pesi.
4. **Latenza di rete** — se il modello è distribuito su più GPU, ogni strato può richiedere una sincronizzazione.
5. **Calcolo** — quasi mai il vero limite in decode.

Corollario pratico: comprare GPU con più TFLOP non accelera la generazione a batch piccolo. Servono più banda o meno byte.


---
