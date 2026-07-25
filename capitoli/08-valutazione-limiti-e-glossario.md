[← Indice](../README.md)

---

# Parte 6 — Valutazione, limiti e glossario

Come si valuta un modello, cosa un LLM non può fare, il glossario, e il quadro riassuntivo finale.

**In questo file:**

- [6.3 Valutare un modello: cosa si misura e cosa sfugge](#63-valutare-un-modello-cosa-si-misura-e-cosa-sfugge)
- [6.4 Cosa un LLM non può fare (e perché)](#64-cosa-un-llm-non-può-fare-e-perché)
- [6.5 Glossario](#65-glossario)
- [Il quadro in una pagina](#il-quadro-in-una-pagina)

---

## 6.3 Valutare un modello: cosa si misura e cosa sfugge

### 6.3.1 Le metriche intrinseche

**Perplexity.** `PPL = e^L`, con L la cross-entropy media per token. Si interpreta come il numero di alternative equiprobabili fra cui il modello sta effettivamente scegliendo.

Attenzione a due trappole:
- **Non è confrontabile fra tokenizer diversi.** Un modello con vocabolario più grande ha token più informativi e quindi PPL più alta a parità di qualità. Per confrontare, si normalizza per byte o per carattere: `bits-per-byte`.
- **Correla con la qualità solo dentro una famiglia.** Fra architetture o dataset diversi, PPL più bassa non implica modello migliore su compiti reali.

**Bits per byte.** `BPB = L / (ln2 × byte per token)`. È la metrica corretta per confronti cross-tokenizer, e ha un'interpretazione diretta: quanti bit servono per comprimere il testo con questo modello.

---

### 6.3.2 I benchmark e i loro difetti

| Benchmark | Cosa misura | Difetto principale |
|---|---|---|
| MMLU | conoscenza multi-dominio, scelta multipla | contaminazione diffusa; sensibile all'ordine delle opzioni |
| HumanEval / MBPP | generazione di codice | pochi problemi, stile molto specifico |
| GSM8K / MATH | ragionamento matematico | contaminazione; premia il formato |
| HellaSwag, ARC | senso comune | quasi saturi sui modelli recenti |
| Chatbot Arena | preferenza umana testa a testa | premia lunghezza e formattazione |
| Long-context (needle-in-haystack) | recupero su contesti lunghi | testa il recupero, non il ragionamento sul contesto |

#### La contaminazione

Il problema strutturale della valutazione: i benchmark sono pubblici, il web è nei dati di addestramento. Un modello che ha visto il test set non sta generalizzando, sta ricordando.

Tecniche di rilevamento:
- **Confronto n-gram** fra dati di training e test set (richiede accesso ai dati, raramente disponibile)
- **Test di ordinamento canonico** — se il modello riproduce gli esempi nell'ordine esatto del dataset originale, li ha visti
- **Benchmark privati o generati dopo il cutoff** — l'unica difesa robusta

#### Il problema della sensibilità al formato

Le prestazioni su scelta multipla variano di diversi punti percentuali cambiando solo:
- l'ordine delle opzioni
- le etichette (A/B/C/D vs 1/2/3/4)
- se si misura la probabilità della lettera o del testo dell'opzione
- la presenza di uno spazio finale nel prompt

Un benchmark riportato senza specificare il protocollo esatto non è riproducibile.

---

### 6.3.3 Valutazione con LLM giudice

Usare un modello forte per giudicare le risposte di altri modelli è diventata pratica standard, perché scala. Ma ha bias documentati e sistematici:

- **Position bias** — a parità di qualità, la prima risposta presentata viene preferita. Si mitiga valutando entrambi gli ordini e mediando.
- **Verbosity bias** — le risposte lunghe ricevono punteggi più alti indipendentemente dal contenuto.
- **Self-preference** — un modello tende a preferire il proprio stile di output.
- **Sycophancy** — se il prompt del giudizio suggerisce una risposta attesa, il giudice tende a confermarla.

Mitigazioni: rubriche esplicite invece di giudizi liberi, confronto a coppie invece di punteggi assoluti, giudici multipli, calibrazione su un set annotato da umani.

---

### 6.3.4 Interpretabilità meccanicistica

Il tentativo di capire *quali circuiti* implementano quali comportamenti. Alcuni risultati consolidati:

**Induction heads** (discusse nella §5.3). Circuito a due teste che implementa il completamento di pattern. La loro formazione è visibile come una discontinuità nella curva di loss.

**Il problema della sovrapposizione.** Un modello rappresenta molte più feature di quante dimensioni abbia. Le impacchetta in direzioni **quasi ortogonali** — possibile perché in alta dimensione esistono esponenzialmente molte direzioni quasi ortogonali (lemma di Johnson-Lindenstrauss). Conseguenza: i singoli neuroni sono **polisemantici**, rispondono a concetti scorrelati fra loro.

**Sparse autoencoder.** La tecnica attuale per districare la sovrapposizione: si addestra un autoencoder con vincolo di sparsità a ricostruire le attivazioni usando un dizionario molto più ampio della dimensione originale. Le feature apprese risultano molto più interpretabili dei neuroni grezzi — si trovano direzioni che corrispondono a concetti riconoscibili.

$$\min_{\text{enc},\text{dec}} \; \|x - \text{dec}(\text{enc}(x))\|^2 + \lambda \|\text{enc}(x)\|_1$$

**Activation patching.** Metodo causale per localizzare la computazione: si esegue il modello su un input pulito e uno corrotto, poi si sostituisce l'attivazione di un componente specifico dal run pulito a quello corrotto. Se la risposta corretta si ripristina, quel componente è causalmente coinvolto. È il modo per passare da correlazione a causalità nell'analisi dei circuiti.

**Logit lens.** Applicare la testa di unembedding alle attivazioni intermedie per vedere "cosa predirebbe il modello se si fermasse qui". Mostra come la predizione si forma progressivamente lungo la pila.

---

### 6.3.5 Sicurezza: i vettori di attacco

**Jailbreak.** Aggirare le restrizioni comportamentali. Categorie principali:
- *Role-play* — chiedere al modello di impersonare un'entità senza restrizioni
- *Ottimizzazione avversariale* (GCG) — cercare con gradient descent suffissi che massimizzano la probabilità di una risposta compiacente. Trasferiscono spesso fra modelli diversi.
- *Cambio di distribuzione* — codificare la richiesta in modo insolito (base64, lingua rara, ASCII art) per uscire dalla regione dove l'allineamento è stato addestrato
- *Many-shot* — riempire un contesto lungo di esempi di comportamento non allineato, sfruttando l'in-context learning contro l'allineamento

**Prompt injection.** Distinta dal jailbreak: l'attaccante non è l'utente ma un **terzo**, che inserisce istruzioni in contenuto che il modello elaborerà (una pagina web, un'email, un documento). Il modello non ha un meccanismo architetturale per distinguere istruzioni fidate da dati non fidati — è tutto testo nello stesso contesto.

È il problema di sicurezza più serio nei sistemi agentici, e non ha soluzione completa: le mitigazioni (delimitatori, istruzioni di sistema privilegiate, classificatori sull'input, sandboxing dei permessi) riducono il rischio ma non lo eliminano, perché il modello resta fondamentalmente un processore di testo indifferenziato.

**Estrazione di dati.** I modelli possono rigurgitare sequenze memorizzate dai dati di addestramento, in particolare testo duplicato molte volte. La deduplicazione riduce il fenomeno; la privacy differenziale lo limita formalmente ma con costo in qualità.

**Model inversion / membership inference.** Determinare se un dato specifico era nel training set osservando la confidenza del modello. La perplexity anomalmente bassa su un testo è un segnale.

---

---

## 6.4 Cosa un LLM non può fare (e perché)

Chiudere con i limiti strutturali — quelli che non si risolvono con più scala.

**Non ha stato persistente fra sessioni.** Ogni conversazione parte dai pesi congelati. Ciò che sembra memoria è contesto reinserito o retrieval esterno.

**Non può eseguire computazioni illimitate in un forward pass.** L a strati fissi = profondità di circuito fissa. Problemi intrinsecamente sequenziali richiedono chain-of-thought o strumenti esterni.

**Non distingue architetturalmente istruzioni da dati.** Alla base della prompt injection. Non è una svista implementativa: nel contesto è tutto la stessa sequenza di token.

**Non sa cosa non sa in modo affidabile.** Esiste un segnale di incertezza nella distribuzione, ma l'RLHF lo degrada, e il modello non ha accesso introspettivo ai propri pesi per verificare se "conosce" un fatto.

**Non aggiorna le proprie credenze.** Un'informazione corretta dall'utente vale per la sessione corrente e sparisce. Non c'è meccanismo di revisione.

**Non ha grounding percettivo diretto** (nei modelli puramente testuali). La conoscenza del mondo fisico è mediata da descrizioni testuali di esso.

**Non è deterministico in produzione.** Come discusso nella §6.1, l'ordine delle riduzioni floating point dipende dalla dimensione del batch.

---

### La sintesi onesta

Un LLM è un **approssimatore della distribuzione condizionale del token successivo**, addestrato su un corpus vastissimo, la cui architettura è stata scelta per massimizzare il throughput su hardware parallelo, e il cui comportamento superficiale è stato modellato da una fase di allineamento.

Da questa descrizione — deliberatamente sobria — discendono sia le capacità sorprendenti (per predire bene il testo umano bisogna modellare molto di ciò che gli umani sanno) sia i limiti caratteristici (allucinazioni, fragilità al formato, assenza di verifica).

Tenere insieme le due cose senza esagerare in nessuna delle due direzioni è, probabilmente, la cosa più difficile e più utile da capire su questi sistemi.


---

---

## 6.5 Glossario

| Termine | Significato |
|---|---|
| **Token** | Unità minima di testo processata; tipicamente un pezzo di parola |
| **Embedding** | Vettore denso che rappresenta un token |
| **d_model / hidden size** | Dimensione dei vettori interni al modello |
| **Logit** | Punteggio grezzo pre-softmax, uno per token del vocabolario |
| **Softmax** | Trasforma punteggi in probabilità che sommano a 1 |
| **Attention** | Meccanismo con cui i token si scambiano informazione pesata |
| **Head** | Un canale di attention indipendente |
| **Maschera causale** | Impedisce a un token di vedere quelli successivi |
| **FFN / MLP** | Rete densa che elabora ogni token individualmente |
| **Flusso residuo** | Il vettore che attraversa la rete, arricchito a ogni blocco |
| **Contesto** | Numero massimo di token che il modello può considerare |
| **KV cache** | Memoria delle Key/Value già calcolate, per accelerare la generazione |
| **Temperature** | Parametro che regola la casualità del campionamento |
| **Perplexity** | `e^loss` — misura di incertezza del modello |
| **Pre-training** | Addestramento iniziale sulla predizione del token successivo |
| **SFT** | Fine-tuning su coppie istruzione-risposta curate |
| **RLHF / DPO** | Tecniche di allineamento alle preferenze umane |
| **Quantizzazione** | Riduzione della precisione numerica dei pesi |
| **Emergenza** | Capacità che compaiono oltre una certa scala, non presenti prima |
| **Prefill** | Fase in cui il prompt viene elaborato tutto in parallelo |
| **Decode** | Fase di generazione, un token alla volta, sequenziale |
| **TTFT** | *Time to first token* — latenza del prefill |
| **TPOT** | *Time per output token* — velocità del decode |
| **Compute-bound** | Limitato dalla potenza di calcolo disponibile |
| **Memory-bound** | Limitato dalla velocità di lettura dalla memoria |
| **Decoder-only** | Architettura con sola attention causale; standard degli LLM |
| **Encoder-only** | Architettura bidirezionale (BERT); comprende, non genera |
| **Cross-attention** | Attention con Query dal decoder e Key/Value dall'encoder |
| **MoE** | *Mixture of Experts* — molti FFN, pochi attivi per token |
| **Router** | Rete che sceglie quali esperti attivare in un MoE |
| **Parametri attivi** | Quanti parametri partecipano davvero a un singolo token |
| **GQA / MQA** | Varianti di attention che condividono K/V per ridurre la cache |
| **SSM** | *State Space Model* (Mamba) — alternativa ricorrente all'attention |
| **Batching** | Servire più richieste insieme per ammortizzare la lettura dei pesi |
| **Test-time compute** | Calcolo speso in inferenza anziché in addestramento |
| **CoT** | *Chain-of-Thought* — ragionamento esplicito prima della risposta |
| **ORM / PRM** | Verificatori del risultato / del processo di ragionamento |
| **GRPO** | Variante di PPO che usa la media del gruppo come baseline |
| **Self-consistency** | Generare N risposte e prendere la maggioranza |
| **Distillazione** | Trasferire il comportamento da un modello grande a uno piccolo |
| **Soft target** | La distribuzione completa del teacher, non solo il token scelto |
| **Attention sink** | Il primo token che raccoglie attenzione residua |
| **Glitch token** | Token nel vocabolario quasi assente nei dati, con embedding casuale |
| **Sovrapposizione** | Più feature che condividono le stesse dimensioni |
| **Logit lens** | Applicare l'unembedding alle attivazioni intermedie |
| **Prompt injection** | Istruzioni ostili inserite in contenuto che il modello elabora |

---

---

## Il quadro in una pagina

![Il percorso completo, dall'inizio alla fine e ritorno.](../assets/diagrams/flusso-completo.svg)

*Il percorso completo, dall'inizio alla fine e ritorno.*

Sei idee da portare via:

1. **Il compito è uno solo** — predire il token successivo. Tutto il resto è conseguenza.
2. **Due operazioni alternate** — l'attention mescola informazione fra token, il feed-forward la elabora per ciascun token. Ripetute decine di volte.
3. **Il flusso residuo è un canale condiviso** — i blocchi non si passano il testimone, scrivono per addizione su una lavagna comune. È la chiave per capire perché la pila funziona ed è così robusta.
4. **L'architettura ha vinto per ragioni pratiche, non teoriche** — decoder-only perché produce più segnale per unità di calcolo; Transformer perché si riduce a moltiplicazioni matriciali, cioè a ciò che le GPU fanno meglio.
5. **Prefill e decode sono mondi diversi** — il primo è limitato dal calcolo, il secondo dalla banda di memoria. Quasi ogni scelta di ottimizzazione, prezzo e latenza discende da questa asimmetria.
6. **Il calcolo si può spendere in due momenti** — in addestramento (una volta, ammortizzato per sempre) o in inferenza (ogni richiesta, ma senza ri-addestrare). I reasoning model sono la scoperta che il secondo asse funziona quanto il primo.
