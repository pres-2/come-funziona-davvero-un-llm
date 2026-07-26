[← Indice](../README.md)

---

# Parte 6 — Domande difficili e codice

~25 domande tecniche difficili, e l'implementazione: da GPT-2 minimo al modello moderno con RoPE/GQA/SwiGLU.

**In questo file:**

- [6.1 Le domande difficili](#61-le-domande-difficili)
- [6.2 Codice: dal minimo al moderno](#62-codice-dal-minimo-al-moderno)

---

## 6.1 Le domande difficili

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

**Il modello sta davvero ragionando o sta razionalizzando dopo?**

Il paragrafo precedente mostra che il CoT **può** causare davvero un risultato migliore (più passi di calcolo disponibili). Ma questo non garantisce che la catena di testo generata sia un resoconto **fedele** di come il modello è arrivato alla risposta — potrebbe invece essere una narrazione plausibile costruita *dopo* che il risultato era già, in qualche misura, determinato altrove nella rete.

**Evidenza di infedeltà.** Studi sulla *faithfulness* del chain-of-thought (Lanham et al., 2023, Anthropic) hanno testato la catena di ragionamento perturbandola deliberatamente — troncandola a metà, o inserendo un errore in un passo intermedio — e osservando se la risposta finale cambia di conseguenza. Se il modello usasse davvero solo ciò che ha scritto per arrivare alla conclusione, un errore introdotto a metà dovrebbe quasi sempre propagarsi. In pratica, questo succede in modo **incoerente**: in alcuni casi la risposta finale cambia come atteso, in altri il modello arriva comunque alla stessa conclusione di prima nonostante il ragionamento scritto sia stato alterato — un segnale che il testo generato non è sempre la causa reale della risposta, a volte è un resoconto **a posteriori**.

**Non è un fenomeno binario.** Le due letture (calcolo genuino vs. razionalizzazione) non si escludono: la stessa generazione può contenere passi che *sono* causalmente necessari (dove troncare la catena danneggia davvero l'accuratezza, coerente con l'argomento della "profondità computazionale" sopra) insieme a passi che sono solo **narrazione plausibile** aggiunta per rendere l'output leggibile e convincente per chi legge, senza che il modello li abbia "usati" internamente nel senso in cui userebbe un calcolo esplicito.

**Perché è rilevante in pratica.** È la ragione per cui non ci si può fidare ciecamente di una catena di ragionamento come spiegazione, anche quando la risposta finale è corretta: una spiegazione dall'aspetto rigoroso non garantisce che descriva il meccanismo reale. È anche il motivo per cui alcuni modelli di reasoning (§4.2.7) nascondono la catena di pensiero grezza e mostrano solo un riassunto — se la catena non è comunque garantita fedele al calcolo interno, esporla per intero ha meno valore esplicativo di quanto sembri, e i produttori preferiscono non rivelare dettagli che potrebbero comunque fuorviare l'utente sul "perché" della risposta.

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

---

## 6.2 Codice: dal minimo al moderno

### 6.2.1 Un modello minimo (GPT-2 in 120 righe)

Implementazione compatta ma funzionante, per fissare i concetti. Con PyTorch.

```python
import torch
import torch.nn as nn
import torch.nn.functional as F


class Config:
    vocab_size = 50257
    n_layer = 6
    n_head = 6
    d_model = 384
    block_size = 256   # lunghezza massima del contesto


class CausalSelfAttention(nn.Module):
    """Multi-head attention con maschera causale."""

    def __init__(self, cfg):
        super().__init__()
        assert cfg.d_model % cfg.n_head == 0
        self.n_head = cfg.n_head
        self.d_head = cfg.d_model // cfg.n_head
        # una sola proiezione per Q, K, V (più efficiente)
        self.qkv = nn.Linear(cfg.d_model, 3 * cfg.d_model, bias=False)
        self.proj = nn.Linear(cfg.d_model, cfg.d_model, bias=False)

    def forward(self, x):
        B, T, C = x.shape                      # batch, tempo, canali
        q, k, v = self.qkv(x).split(C, dim=2)

        # [B, T, C] -> [B, n_head, T, d_head]
        reshape = lambda t: t.view(B, T, self.n_head, self.d_head).transpose(1, 2)
        q, k, v = reshape(q), reshape(k), reshape(v)

        # attention causale (PyTorch usa FlashAttention se disponibile)
        y = F.scaled_dot_product_attention(q, k, v, is_causal=True)

        y = y.transpose(1, 2).contiguous().view(B, T, C)
        return self.proj(y)


class FeedForward(nn.Module):
    """Espandi 4x, non-linearità, comprimi."""

    def __init__(self, cfg):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(cfg.d_model, 4 * cfg.d_model, bias=False),
            nn.GELU(),
            nn.Linear(4 * cfg.d_model, cfg.d_model, bias=False),
        )

    def forward(self, x):
        return self.net(x)


class Block(nn.Module):
    """Blocco Transformer pre-norm con connessioni residue."""

    def __init__(self, cfg):
        super().__init__()
        self.ln1 = nn.LayerNorm(cfg.d_model)
        self.attn = CausalSelfAttention(cfg)
        self.ln2 = nn.LayerNorm(cfg.d_model)
        self.ffn = FeedForward(cfg)

    def forward(self, x):
        x = x + self.attn(self.ln1(x))   # i token comunicano
        x = x + self.ffn(self.ln2(x))    # ogni token elabora
        return x


class MiniLLM(nn.Module):

    def __init__(self, cfg):
        super().__init__()
        self.cfg = cfg
        self.tok_emb = nn.Embedding(cfg.vocab_size, cfg.d_model)
        self.pos_emb = nn.Embedding(cfg.block_size, cfg.d_model)
        self.blocks = nn.ModuleList([Block(cfg) for _ in range(cfg.n_layer)])
        self.ln_f = nn.LayerNorm(cfg.d_model)
        self.head = nn.Linear(cfg.d_model, cfg.vocab_size, bias=False)
        self.head.weight = self.tok_emb.weight   # weight tying

    def forward(self, idx, targets=None):
        B, T = idx.shape
        pos = torch.arange(T, device=idx.device)

        x = self.tok_emb(idx) + self.pos_emb(pos)   # [B, T, d_model]
        for block in self.blocks:
            x = block(x)
        x = self.ln_f(x)
        logits = self.head(x)                        # [B, T, vocab_size]

        loss = None
        if targets is not None:
            loss = F.cross_entropy(
                logits.view(-1, logits.size(-1)),
                targets.view(-1),
            )
        return logits, loss

    @torch.no_grad()
    def generate(self, idx, max_new_tokens, temperature=1.0, top_k=None):
        for _ in range(max_new_tokens):
            # taglia il contesto se supera block_size
            idx_cond = idx[:, -self.cfg.block_size:]
            logits, _ = self(idx_cond)
            logits = logits[:, -1, :] / temperature   # solo l'ultima posizione

            if top_k is not None:
                v, _ = torch.topk(logits, min(top_k, logits.size(-1)))
                logits[logits < v[:, [-1]]] = -float("inf")

            probs = F.softmax(logits, dim=-1)
            next_token = torch.multinomial(probs, num_samples=1)
            idx = torch.cat([idx, next_token], dim=1)
        return idx


# ---- uso ----
cfg = Config()
model = MiniLLM(cfg)
print(f"Parametri: {sum(p.numel() for p in model.parameters()) / 1e6:.1f}M")

# training step
x = torch.randint(0, cfg.vocab_size, (4, 128))
y = torch.randint(0, cfg.vocab_size, (4, 128))
logits, loss = model(x, y)
loss.backward()

# generazione
prompt = torch.zeros((1, 1), dtype=torch.long)
out = model.generate(prompt, max_new_tokens=20, temperature=0.8, top_k=50)
```

Questo è, nella sostanza, GPT-2. La differenza con un modello frontiera sta nella **scala** (parametri, dati, calcolo) e in una serie di raffinamenti (RoPE, SwiGLU, RMSNorm, GQA) — non in un'architettura concettualmente diversa.

---

### 6.2.2 Il modello moderno: RoPE, RMSNorm, SwiGLU, GQA, KV cache

Il codice sopra è GPT-2. Ecco le differenze che separano un modello del 2019 da uno attuale.

```python
import math
import torch
import torch.nn as nn
import torch.nn.functional as F
from dataclasses import dataclass


@dataclass
class ModernConfig:
    vocab_size: int = 32000
    n_layer: int = 32
    n_head: int = 32
    n_kv_head: int = 8        # GQA: 4 query heads per gruppo KV
    d_model: int = 4096
    d_ff: int = 11008         # ~2.7x per SwiGLU (3 matrici invece di 2)
    max_seq_len: int = 4096
    rope_theta: float = 10000.0
    norm_eps: float = 1e-5


class RMSNorm(nn.Module):
    """Normalizza sulla radice quadratica media. Niente centraggio, niente bias."""

    def __init__(self, d, eps=1e-5):
        super().__init__()
        self.weight = nn.Parameter(torch.ones(d))
        self.eps = eps

    def forward(self, x):
        # calcolo in fp32 per stabilita', poi ritorno al dtype originale
        dtype = x.dtype
        x = x.float()
        rms = torch.rsqrt(x.pow(2).mean(-1, keepdim=True) + self.eps)
        return (x * rms).to(dtype) * self.weight


def build_rope_cache(seq_len, d_head, theta=10000.0, device="cpu"):
    """Precalcola cos/sin per RoPE. Si calcola una volta sola."""
    # frequenze: una per ogni coppia di dimensioni
    freqs = 1.0 / (theta ** (torch.arange(0, d_head, 2, device=device).float() / d_head))
    pos = torch.arange(seq_len, device=device).float()
    angles = torch.outer(pos, freqs)             # [seq_len, d_head/2]
    return torch.cos(angles), torch.sin(angles)


def apply_rope(x, cos, sin):
    """Ruota le coppie di dimensioni. x: [B, n_head, T, d_head]"""
    x1, x2 = x.chunk(2, dim=-1)                  # split in due meta'
    cos = cos[None, None, :, :]                  # broadcast su B e head
    sin = sin[None, None, :, :]
    # rotazione 2D applicata a ogni coppia (x1_i, x2_i)
    return torch.cat([x1 * cos - x2 * sin,
                      x1 * sin + x2 * cos], dim=-1)


def repeat_kv(x, n_rep):
    """Espande i gruppi KV per matchare il numero di query heads."""
    B, n_kv, T, d = x.shape
    if n_rep == 1:
        return x
    return x[:, :, None].expand(B, n_kv, n_rep, T, d).reshape(B, n_kv * n_rep, T, d)


class GQAttention(nn.Module):
    """Grouped-Query Attention con RoPE e KV cache."""

    def __init__(self, cfg):
        super().__init__()
        self.n_head = cfg.n_head
        self.n_kv_head = cfg.n_kv_head
        self.n_rep = cfg.n_head // cfg.n_kv_head
        self.d_head = cfg.d_model // cfg.n_head

        self.wq = nn.Linear(cfg.d_model, cfg.n_head * self.d_head, bias=False)
        self.wk = nn.Linear(cfg.d_model, cfg.n_kv_head * self.d_head, bias=False)
        self.wv = nn.Linear(cfg.d_model, cfg.n_kv_head * self.d_head, bias=False)
        self.wo = nn.Linear(cfg.n_head * self.d_head, cfg.d_model, bias=False)

    def forward(self, x, cos, sin, kv_cache=None):
        B, T, _ = x.shape

        q = self.wq(x).view(B, T, self.n_head, self.d_head).transpose(1, 2)
        k = self.wk(x).view(B, T, self.n_kv_head, self.d_head).transpose(1, 2)
        v = self.wv(x).view(B, T, self.n_kv_head, self.d_head).transpose(1, 2)

        q = apply_rope(q, cos, sin)
        k = apply_rope(k, cos, sin)

        # KV cache: concatena i K/V nuovi a quelli gia' calcolati
        if kv_cache is not None:
            k_prev, v_prev = kv_cache
            if k_prev is not None:
                k = torch.cat([k_prev, k], dim=2)
                v = torch.cat([v_prev, v], dim=2)
            new_cache = (k, v)
        else:
            new_cache = None

        # espandi i gruppi KV per matchare le query heads
        k = repeat_kv(k, self.n_rep)
        v = repeat_kv(v, self.n_rep)

        # is_causal solo in prefill; in decode T=1 e vede tutto il passato
        causal = kv_cache is None or T > 1
        out = F.scaled_dot_product_attention(q, k, v, is_causal=causal)

        out = out.transpose(1, 2).contiguous().view(B, T, -1)
        return self.wo(out), new_cache


class SwiGLU(nn.Module):
    """FFN con gate moltiplicativo: (SiLU(W_gate x) * W_up x) W_down"""

    def __init__(self, cfg):
        super().__init__()
        self.w_gate = nn.Linear(cfg.d_model, cfg.d_ff, bias=False)
        self.w_up = nn.Linear(cfg.d_model, cfg.d_ff, bias=False)
        self.w_down = nn.Linear(cfg.d_ff, cfg.d_model, bias=False)

    def forward(self, x):
        return self.w_down(F.silu(self.w_gate(x)) * self.w_up(x))


class ModernBlock(nn.Module):
    def __init__(self, cfg):
        super().__init__()
        self.attn_norm = RMSNorm(cfg.d_model, cfg.norm_eps)
        self.attn = GQAttention(cfg)
        self.ffn_norm = RMSNorm(cfg.d_model, cfg.norm_eps)
        self.ffn = SwiGLU(cfg)

    def forward(self, x, cos, sin, kv_cache=None):
        attn_out, new_cache = self.attn(self.attn_norm(x), cos, sin, kv_cache)
        x = x + attn_out
        x = x + self.ffn(self.ffn_norm(x))
        return x, new_cache


class ModernLLM(nn.Module):
    def __init__(self, cfg):
        super().__init__()
        self.cfg = cfg
        self.tok_emb = nn.Embedding(cfg.vocab_size, cfg.d_model)
        self.layers = nn.ModuleList([ModernBlock(cfg) for _ in range(cfg.n_layer)])
        self.norm = RMSNorm(cfg.d_model, cfg.norm_eps)
        self.head = nn.Linear(cfg.d_model, cfg.vocab_size, bias=False)

        cos, sin = build_rope_cache(cfg.max_seq_len, cfg.d_model // cfg.n_head,
                                    cfg.rope_theta)
        self.register_buffer("cos", cos, persistent=False)
        self.register_buffer("sin", sin, persistent=False)

        self.apply(self._init_weights)
        # scaling delle proiezioni residue: 1/sqrt(2L)
        for name, p in self.named_parameters():
            if name.endswith("wo.weight") or name.endswith("w_down.weight"):
                nn.init.normal_(p, std=0.02 / math.sqrt(2 * cfg.n_layer))

    def _init_weights(self, m):
        if isinstance(m, (nn.Linear, nn.Embedding)):
            nn.init.normal_(m.weight, mean=0.0, std=0.02)

    def forward(self, idx, kv_caches=None, start_pos=0):
        B, T = idx.shape
        x = self.tok_emb(idx)

        cos = self.cos[start_pos:start_pos + T]
        sin = self.sin[start_pos:start_pos + T]

        new_caches = []
        for i, layer in enumerate(self.layers):
            cache = kv_caches[i] if kv_caches is not None else None
            x, nc = layer(x, cos, sin, cache)
            new_caches.append(nc)

        x = self.norm(x)
        return self.head(x), new_caches


@torch.no_grad()
def generate_with_cache(model, idx, max_new_tokens, temperature=0.8, top_p=0.9):
    """Generazione con KV cache: prefill + decode incrementale."""
    model.eval()

    # --- PREFILL: tutto il prompt in un colpo ---
    caches = [(None, None) for _ in range(model.cfg.n_layer)]
    logits, caches = model(idx, kv_caches=caches, start_pos=0)
    pos = idx.shape[1]

    for _ in range(max_new_tokens):
        # --- DECODE: solo l'ultima posizione ---
        logits = logits[:, -1, :] / max(temperature, 1e-6)

        # nucleus (top-p) sampling
        probs = F.softmax(logits, dim=-1)
        sorted_probs, sorted_idx = torch.sort(probs, descending=True, dim=-1)
        cumsum = sorted_probs.cumsum(dim=-1)
        # tieni i token fino a superare p (almeno uno)
        mask = cumsum - sorted_probs > top_p
        sorted_probs[mask] = 0.0
        sorted_probs /= sorted_probs.sum(dim=-1, keepdim=True)

        choice = torch.multinomial(sorted_probs, num_samples=1)
        next_token = sorted_idx.gather(-1, choice)

        idx = torch.cat([idx, next_token], dim=1)
        logits, caches = model(next_token, kv_caches=caches, start_pos=pos)
        pos += 1

    return idx
```

**Le differenze rispetto a GPT-2, riassunte:**

| Componente | GPT-2 (2019) | Moderno |
|---|---|---|
| Posizione | embedding appresi, sommati | RoPE, rotazione di Q/K |
| Normalizzazione | LayerNorm (con bias) | RMSNorm (senza bias) |
| Attivazione FFN | GELU | SwiGLU (3 matrici) |
| Attention | MHA piena | GQA |
| Bias nei Linear | sì | no (non servono, meno parametri) |
| Inferenza | ricalcola tutto | KV cache |

---

### 6.2.3 Calcolatore di budget: parametri, memoria, tempo

Script pratico per dimensionare un modello prima di addestrarlo.

```python
def analyze(d_model, n_layer, n_head, n_kv_head, d_ff, vocab, tied=False):
    d_head = d_model // n_head

    per_layer = (
        d_model * d_model                    # W_q
        + 2 * d_model * n_kv_head * d_head   # W_k, W_v (GQA)
        + d_model * d_model                  # W_o
        + 3 * d_model * d_ff                 # SwiGLU
        + 2 * d_model                        # 2x RMSNorm
    )
    emb = vocab * d_model
    total = emb * (1 if tied else 2) + n_layer * per_layer + d_model

    return {
        "params_B": total / 1e9,
        "per_layer_M": per_layer / 1e6,
        "ffn_share": 3 * d_model * d_ff / per_layer,
    }


def training_cost(params, tokens, n_gpu, tflops_peak=989, mfu=0.45):
    flops = 6 * params * tokens
    eff = n_gpu * tflops_peak * 1e12 * mfu
    seconds = flops / eff
    return {
        "total_flops": flops,
        "gpu_days": n_gpu * seconds / 86400,
        "wall_days": seconds / 86400,
    }


def inference_memory(params, n_layer, n_kv_head, d_head,
                     seq_len, batch=1, w_bytes=2, kv_bytes=2):
    weights = params * w_bytes
    kv = 2 * n_layer * batch * seq_len * n_kv_head * d_head * kv_bytes
    return {
        "weights_GB": weights / 1e9,
        "kv_cache_GB": kv / 1e9,
        "total_GB": (weights + kv) * 1.1 / 1e9,   # +10% overhead
    }


def decode_speed(params, bandwidth_GBs=3350, w_bytes=2, batch=1):
    """Il decode e' memory-bound: tempo = byte letti / banda."""
    bytes_read = params * w_bytes
    t = bytes_read / (bandwidth_GBs * 1e9)
    return {"ms_per_token": t * 1000, "tokens_per_s": batch / t}


if __name__ == "__main__":
    cfg = dict(d_model=4096, n_layer=32, n_head=32,
               n_kv_head=8, d_ff=11008, vocab=32000)

    a = analyze(**cfg)
    print(f"Parametri:        {a['params_B']:.2f} B")
    print(f"Per strato:       {a['per_layer_M']:.1f} M")
    print(f"Quota FFN:        {a['ffn_share']:.0%}")

    t = training_cost(a["params_B"] * 1e9, tokens=2e12, n_gpu=512)
    print(f"\nTraining 2T tok:  {t['wall_days']:.1f} giorni su 512 GPU")
    print(f"                  {t['gpu_days']:.0f} GPU-giorni")

    m = inference_memory(a["params_B"] * 1e9, 32, 8, 128, seq_len=32768)
    print(f"\nPesi:             {m['weights_GB']:.1f} GB")
    print(f"KV cache (32k):   {m['kv_cache_GB']:.1f} GB")
    print(f"Totale:           {m['total_GB']:.1f} GB")

    s = decode_speed(a["params_B"] * 1e9)
    print(f"\nDecode (bf16):    {s['ms_per_token']:.1f} ms/token")
    print(f"                  {s['tokens_per_s']:.0f} token/s (max teorico)")

    s4 = decode_speed(a["params_B"] * 1e9, w_bytes=0.5)
    print(f"Decode (int4):    {s4['tokens_per_s']:.0f} token/s")
```

Output (configurazione tipo Llama-7B):


| | |
| --- | ---: |
| Parametri | 5.93 B |
| Per strato | 177.2 M |
| Quota FFN | 76% |
| Training 2T token | 3.6 giorni su 512 GPU |
|  | 1852 GPU-giorni |
| Pesi | 11.9 GB |
| KV cache (32k) | 4.3 GB |
| Totale | 17.8 GB |
| Decode bf16 | 3.5 ms/token · 282 token/s |
| Decode int4 | **1129 token/s** |

> 💡 Il salto da 282 a 1129 token/s con int4 è **esattamente** il fattore 4 di riduzione dei byte: conferma numerica che il decode è puramente memory-bound.



Il salto da 282 a 1129 token/s con int4 è **esattamente** il fattore 4 di riduzione dei byte — conferma numerica che il decode è puramente memory-bound.

---

### 6.2.4 Osservare l'attention dall'interno

Per capire cosa fa davvero il modello, conviene guardarci dentro.

```python
import torch
import torch.nn.functional as F


def attention_maps(model, tokens, layer_idx):
    """Estrae i pesi di attention di uno strato. Serve calcolarli
    esplicitamente: scaled_dot_product_attention non li espone."""
    maps = {}

    def hook(module, args, output):
        x = args[0]
        B, T, _ = x.shape
        h, dh = module.n_head, module.d_head

        q = module.wq(x).view(B, T, h, dh).transpose(1, 2)
        k = module.wk(x).view(B, T, module.n_kv_head, dh).transpose(1, 2)
        k = repeat_kv(k, module.n_rep)

        scores = q @ k.transpose(-2, -1) / (dh ** 0.5)
        mask = torch.triu(torch.full((T, T), float("-inf")), diagonal=1)
        maps["w"] = F.softmax(scores + mask.to(scores.device), dim=-1)

    handle = model.layers[layer_idx].attn.register_forward_hook(hook)
    with torch.no_grad():
        model(tokens)
    handle.remove()
    return maps["w"]      # [B, n_head, T, T]


def diagnose(attn, token_strings):
    """Metriche utili per capire cosa fa ogni testa."""
    B, H, T, _ = attn.shape
    for head in range(H):
        A = attn[0, head]

        # entropia media: alta = attenzione diffusa, bassa = focalizzata
        ent = -(A * (A + 1e-10).log()).sum(-1).mean()

        # quanto peso finisce sul primo token (attention sink)
        sink = A[:, 0].mean()

        # distanza media all'indietro
        pos = torch.arange(T).float()
        dist = ((pos[:, None] - pos[None, :]) * A).sum(-1).mean()

        print(f"head {head:2d} | entropia {ent:5.2f} | "
              f"sink {sink:.2f} | distanza {dist:5.1f}")


def residual_norms(model, tokens):
    """La norma del flusso residuo strato per strato.
    Cresce sempre — e' la firma dell'architettura additiva."""
    norms = []
    h = model.tok_emb(tokens)
    norms.append(h.norm(dim=-1).mean().item())

    cos = model.cos[:tokens.shape[1]]
    sin = model.sin[:tokens.shape[1]]
    with torch.no_grad():
        for layer in model.layers:
            h, _ = layer(h, cos, sin)
            norms.append(h.norm(dim=-1).mean().item())
    return norms


def logit_lens(model, tokens, tokenizer=None):
    """Applica la testa di unembedding alle attivazioni intermedie:
    'cosa predirebbe il modello se si fermasse a questo strato?'
    Mostra come la predizione si forma gradualmente."""
    h = model.tok_emb(tokens)
    cos, sin = model.cos[:tokens.shape[1]], model.sin[:tokens.shape[1]]
    out = []
    with torch.no_grad():
        for i, layer in enumerate(model.layers):
            h, _ = layer(h, cos, sin)
            logits = model.head(model.norm(h))[:, -1, :]
            top = logits.softmax(-1).topk(5)
            out.append((i, top.indices[0].tolist(), top.values[0].tolist()))
    return out
```

**Cosa aspettarsi osservando:**

- **Entropia per testa.** Alcune teste sono molto focalizzate (entropia < 1: guardano 1–2 token), altre diffuse (entropia alta: mediano su tutto). Le prime fanno lavoro sintattico preciso, le seconde aggregano contesto.
- **Attention sink.** Molte teste avranno `sink > 0,5` — mettono metà del peso sul primo token. È il fenomeno descritto nella §6.1.
- **Norma residua crescente.** Aumenta monotonicamente con la profondità, spesso di un ordine di grandezza. Conseguenza diretta di `x = x + F(x)`.
- **Logit lens.** Negli strati iniziali la predizione è quasi casuale; verso il 60–70% della profondità la risposta corretta emerge e poi si consolida. Visualizza il "pensiero" che prende forma.

---

### 6.2.5 Implementazione didattica di FlashAttention

L'algoritmo di online softmax a blocchi derivato in §5.2 (i tre accumulatori `m`, `l`, `O` aggiornati blocco per blocco, con il fattore di correzione `α`) si può scrivere per intero in poche righe di PyTorch puro. **Non è l'implementazione reale** (quella vive in un kernel CUDA che tiene i blocchi in SRAM — è quello a dare il guadagno di velocità): questa versione usa tensori PyTorch normali, quindi non è più veloce dell'attention standard. Serve solo a rendere eseguibile, e verificabile, l'algoritmo esatto:

```python
import torch

def flash_attention_blockwise(Q, K, V, block_size, causal=True):
    """Online softmax a blocchi (§5.2): stesso risultato dell'attention
    standard, calcolato processando block_size chiavi/value alla volta
    invece di materializzare l'intera matrice [T,T] in un colpo solo."""
    T, d = Q.shape
    scale = d ** -0.5
    O = torch.zeros(T, V.shape[1])
    l = torch.zeros(T, 1)
    m = torch.full((T, 1), float('-inf'))

    for start in range(0, T, block_size):
        end = min(start + block_size, T)
        Kb, Vb = K[start:end], V[start:end]
        scores = Q @ Kb.T * scale  # [T, block]

        if causal:
            idx_q = torch.arange(T).unsqueeze(1)
            idx_k = torch.arange(start, end).unsqueeze(0)
            scores = scores.masked_fill(idx_k > idx_q, float('-inf'))

        m_block = scores.max(dim=1, keepdim=True).values
        m_new = torch.maximum(m, m_block)
        alpha = torch.nan_to_num(torch.exp(m - m_new), nan=0.0)  # blocchi iniziali: m=-inf
        p = torch.nan_to_num(torch.exp(scores - m_new), nan=0.0)  # righe ancora del tutto mascherate

        l = alpha * l + p.sum(dim=1, keepdim=True)
        O = alpha * O + p @ Vb
        m = m_new

    return O / l


def standard_causal_attention(Q, K, V):
    """La stessa attention, calcolata nel modo 'ingenuo' (§2.6): tutta
    la matrice [T,T] in un colpo solo. Riferimento per la verifica."""
    T, d = Q.shape
    scores = Q @ K.T * (d ** -0.5)
    mask = torch.triu(torch.ones(T, T, dtype=torch.bool), diagonal=1)
    scores = scores.masked_fill(mask, float('-inf'))
    return torch.softmax(scores, dim=-1) @ V
```

**▸ Verifica.** Sullo stesso principio della verifica manuale a due blocchi in §5.2 (dove i pesi finali risultavano identici cifra per cifra), eseguendo l'algoritmo su tensori casuali `Q, K, V` (`T=7`, `d=4`) e confrontando con `standard_causal_attention` per diversi valori di `block_size` (1, 2, 3, e l'intera sequenza in un solo blocco):

| `block_size` | differenza massima da standard | coincide |
| --- | ---: | :---: |
| 1 | `2,2 × 10⁻¹⁶` | ✅ |
| 2 | `2,2 × 10⁻¹⁶` | ✅ |
| 3 | `2,2 × 10⁻¹⁶` | ✅ |
| 7 (un solo blocco) | `2,2 × 10⁻¹⁶` | ✅ |

La differenza residua (`~10⁻¹⁶`) è il rumore di arrotondamento in virgola mobile, non un errore dell'algoritmo: qualunque scelta di `block_size` produce lo stesso risultato di `standard_causal_attention`, l'unica cosa che cambia è quanta memoria serve in un dato istante — la chiusura pratica del cerchio teoria→codice per l'algoritmo derivato in §5.2.

---
