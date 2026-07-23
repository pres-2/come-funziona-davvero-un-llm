[← Indice](../README.md)

---

## 23. Valutare un modello: cosa si misura e cosa sfugge

### 23.1 Le metriche intrinseche

**Perplexity.** `PPL = e^L`, con L la cross-entropy media per token. Si interpreta come il numero di alternative equiprobabili fra cui il modello sta effettivamente scegliendo.

Attenzione a due trappole:
- **Non è confrontabile fra tokenizer diversi.** Un modello con vocabolario più grande ha token più informativi e quindi PPL più alta a parità di qualità. Per confrontare, si normalizza per byte o per carattere: `bits-per-byte`.
- **Correla con la qualità solo dentro una famiglia.** Fra architetture o dataset diversi, PPL più bassa non implica modello migliore su compiti reali.

**Bits per byte.** `BPB = L / (ln2 × byte per token)`. È la metrica corretta per confronti cross-tokenizer, e ha un'interpretazione diretta: quanti bit servono per comprimere il testo con questo modello.

---

### 23.2 I benchmark e i loro difetti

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

### 23.3 Valutazione con LLM giudice

Usare un modello forte per giudicare le risposte di altri modelli è diventata pratica standard, perché scala. Ma ha bias documentati e sistematici:

- **Position bias** — a parità di qualità, la prima risposta presentata viene preferita. Si mitiga valutando entrambi gli ordini e mediando.
- **Verbosity bias** — le risposte lunghe ricevono punteggi più alti indipendentemente dal contenuto.
- **Self-preference** — un modello tende a preferire il proprio stile di output.
- **Sycophancy** — se il prompt del giudizio suggerisce una risposta attesa, il giudice tende a confermarla.

Mitigazioni: rubriche esplicite invece di giudizi liberi, confronto a coppie invece di punteggi assoluti, giudici multipli, calibrazione su un set annotato da umani.

---

### 23.4 Interpretabilità meccanicistica

Il tentativo di capire *quali circuiti* implementano quali comportamenti. Alcuni risultati consolidati:

**Induction heads** (discusse nella §20). Circuito a due teste che implementa il completamento di pattern. La loro formazione è visibile come una discontinuità nella curva di loss.

**Il problema della sovrapposizione.** Un modello rappresenta molte più feature di quante dimensioni abbia. Le impacchetta in direzioni **quasi ortogonali** — possibile perché in alta dimensione esistono esponenzialmente molte direzioni quasi ortogonali (lemma di Johnson-Lindenstrauss). Conseguenza: i singoli neuroni sono **polisemantici**, rispondono a concetti scorrelati fra loro.

**Sparse autoencoder.** La tecnica attuale per districare la sovrapposizione: si addestra un autoencoder con vincolo di sparsità a ricostruire le attivazioni usando un dizionario molto più ampio della dimensione originale. Le feature apprese risultano molto più interpretabili dei neuroni grezzi — si trovano direzioni che corrispondono a concetti riconoscibili.

$$\min_{\text{enc},\text{dec}} \; \|x - \text{dec}(\text{enc}(x))\|^2 + \lambda \|\text{enc}(x)\|_1$$

**Activation patching.** Metodo causale per localizzare la computazione: si esegue il modello su un input pulito e uno corrotto, poi si sostituisce l'attivazione di un componente specifico dal run pulito a quello corrotto. Se la risposta corretta si ripristina, quel componente è causalmente coinvolto. È il modo per passare da correlazione a causalità nell'analisi dei circuiti.

**Logit lens.** Applicare la testa di unembedding alle attivazioni intermedie per vedere "cosa predirebbe il modello se si fermasse qui". Mostra come la predizione si forma progressivamente lungo la pila.

---

### 23.5 Sicurezza: i vettori di attacco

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
