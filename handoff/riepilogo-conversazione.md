# Export della conversazione di origine

Questo documento riassume la conversazione su claude.ai che ha prodotto questo repository. Non è una trascrizione verbatim (sarebbe enorme e in gran parte fatta di dettagli di debug non riutilizzabili): è una cronologia strutturata di **cosa è stato chiesto, cosa è stato consegnato, e perché sono state prese certe decisioni** — pensata per essere letta da un agente (Claude Code) o da una persona che riprende il lavoro senza aver visto la conversazione originale.

Se stai leggendo questo per continuare il lavoro, vedi anche:
- [`../mappa-contenuti-llm.md`](../mappa-contenuti-llm.md) — cosa manca ancora, con priorità
- [`convenzioni-e-pipeline.md`](convenzioni-e-pipeline.md) — come sono fatti i diagrammi e i blocchi, e gli script che li generano
- [`build-tools/`](build-tools/) — gli script Python usati per generare contenuto (riferimento, non obbligatori da rieseguire)

---

## Cronologia

### 1. Richiesta iniziale — guida completa sugli LLM

Richiesta: una guida passo-passo su come funziona un LLM, "da zero", con spiegazioni matematiche e tecniche accessibili anche a chi non è del settore, dall'addestramento all'inferenza inclusi i vari livelli della rete neurale.

Consegnato: un documento Markdown (~5.000 parole) con la struttura base: tokenizzazione, embedding, blocco Transformer (attention, feed-forward, normalizzazione), uscita, addestramento, inferenza, un'implementazione PyTorch minima (GPT-2-like), glossario.

### 2. Ampliamento — "molto più completo, molto più pratico"

Richiesta: rendere la guida molto più completa e pratica, come un libro, capace di rispondere a domande tecniche difficili (matematiche, infrastrutturali).

Consegnato: espansione a ~18.000 parole. Aggiunti: conteggio esatto di parametri/FLOP/memoria (§14 attuale), derivazione matematica completa di backpropagation/AdamW/stabilità numerica (§15 attuale), infrastruttura e calcolo distribuito (§20 attuale — parallelismi, ZeRO/FSDP, quantizzazione), una sezione "domande difficili" con ~25 Q&A tecniche (§21 attuale), codice esteso (modello moderno con RoPE/GQA/SwiGLU, calcolatore di budget, strumenti di introspezione — §22 attuale), valutazione di un modello (§23 attuale).

### 3. Ispirazione da fonti esterne (Illustrated Transformer, Visual Guide to Reasoning LLMs)

Richiesta: prendere spunto da contenuti come *The Illustrated Transformer* (Jay Alammar) e *A Visual Guide to Reasoning LLMs* (Maarten Grootendorst) — spiegazioni dettagliate ma accessibili, con numeri concreti tracciati passo-passo.

Consegnato: due aggiunte principali —
- un **capitolo 0** (poi rifuso in seguito, vedi punto 5) con un LLM giocattolo seguito numero per numero dall'input alla loss
- un **capitolo sui reasoning model** (l'attuale §17): test-time compute, ORM/PRM, majority voting → Best-of-N → beam search → MCTS, STaR, DeepSeek-R1 per esteso (R1-Zero, GRPO derivato, pipeline in 5 fasi, distillazione)

Durante questo passaggio è stato anche trovato e corretto un errore nel capitolo 0 originale (la tokenizzazione usava parole intere invece di sotto-parole).

### 4. Correzione — tokenizzazione realistica e componenti spiegati ovunque

Richiesta: il capitolo 0 doveva usare token sub-word veri (non parole intere), spiegare perché si usano i token, e ogni capitolo doveva spiegare i suoi componenti tecnici. Aggiungere anche MoE e la spiegazione dell'architettura.

Consegnato: riscrittura completa del capitolo 0 con un vocabolario BPE giocattolo di 12 token (radici + desinenze italiane: `␣gatt`, `o`, `␣bev`, `e`, ecc.), e un nuovo capitolo sulle scelte architetturali (encoder/decoder, MoE, alternative come Mamba/SSM).

### 5. Diagrammi in HTML

Richiesta: sostituire tutti i diagrammi ASCII/Mermaid con HTML renderizzato direttamente nel file, per migliorare la leggibilità.

Consegnato: una libreria di componenti HTML riutilizzabili (`components.py`: pannelli, tabelle di vettori, barre, flow-chart, matrici) più diagrammi SVG veri per le figure strutturali (`figures.py`), assemblati in un unico file `guida-llm.html` autonomo (senza dipendenze esterne, con dark mode via CSS). Il file markdown sorgente restava la fonte di verità, con marcatori `@@BLK:...@@` e `@@FIG:...@@` risolti da uno script di build (`build.py`).

A questo punto è stato chiarito che **la fonte di verità doveva restare il Markdown**, e l'HTML sarebbe stato generato solo su richiesta esplicita — questo vincolo è rimasto per tutte le fasi successive.

### 6. Prerequisiti matematici e correzione capitolo 0

Richiesta: mantenere tutte le informazioni matematiche ma spiegare tutto da zero in modo semplice e intuitivo, con esempi e visualizzazioni.

Prima di questo, è stata anche prodotta un'**analisi dei contenuti mancanti** (l'attuale `mappa-contenuti-llm.md`): un'analisi capitolo-per-capitolo di cosa aggiungere per una comprensione matematica completa, con priorità 🔴/🟡/⚪, inclusi capitoli interi non ancora esistenti (RAG, PEFT/LoRA, multimodalità, agenti, model merging).

Consegnato: un nuovo **capitolo 0 "Prerequisiti matematici"** (vettori e prodotto scalare, derivate/gradiente/regola della catena/Jacobiana, probabilità/entropia/cross-entropy/KL divergence), ciascun concetto introdotto con un esempio numerico piccolo e verificato a mano, più due nuove figure SVG (vettori 2D come frecce, discesa del gradiente come una valle). Durante la verifica numerica è stato trovato e corretto un errore aritmetico pre-esistente nel capitolo sull'addestramento (`-log(0.159)` era stato calcolato come 2.389 invece di 1.839).

### 7. Il capitolo 0 "giocattolo" era ridondante — fusione con la progressione

Richiesta: invece di un capitolo 0 con un LLM giocattolo separato, integrare l'esempio numerico direttamente in ogni capitolo tematico (tokenizzazione, embedding, ecc.), in ordine, con la teoria seguita sempre da un esempio.

Consegnato: riorganizzazione completa. Il vecchio capitolo 0 "esempio" è stato smontato e ogni sua parte è stata inserita nel capitolo tematico corrispondente, sotto una sezione **`### ▸ Il nostro modello`**. Struttura finale a 25 capitoli in 5 parti (poi diventato capitolo 0 = prerequisiti + capitoli 1-25). Il capitolo sull'architettura è stato ripulito dai contenuti duplicati (MoE, blocchi identici, flusso residuo) ora spostati nei capitoli dedicati.

### 8. Diagrammi HTML → Markdown puro per GitHub

Richiesta: sostituire tutti i diagrammi/blocchi HTML con Markdown puro renderizzato direttamente nel file (GitHub non carica CSS esterni).

Consegnato: una nuova libreria `components_md.py` con le stesse firme di funzione di `components.py` ma output in Markdown puro (tabelle GFM, barre di testo con caratteri Unicode █░, blockquote per le didascalie). I ~62 blocchi HTML esistenti sono stati riconvertiti automaticamente dove possibile, con ~15 blocchi dal layout troppo custom riscritti a mano (`overrides_md.py`). Durante la conversione sono stati trovati e corretti diversi bug: entità HTML tipo `&lt;bos&gt;` scambiate per tag HTML veri e cancellate dalla pulizia finale, backtick che disattivavano il grassetto Markdown, tag con attributi (`<b class="...">`) non riconosciuti dai regex.

Le 14 figure strutturali sono state esportate come file SVG standalone (colori concreti invece di CSS variable, entità HTML decodificate in Unicode per XML valido — 2 file inizialmente non validi sono stati trovati e corretti).

### 9. Divisione in file per capitolo, poi consolidamento

Richiesta: dividere la guida in un file Markdown per capitolo, con le immagini.

Consegnato: 27 file (1 per capitolo + indice). Il repository è stato inizializzato con git (`git init`, primo commit).

Richiesta successiva: 27 file erano troppi — raggruppare in una gerarchia a pochi macro-capitoli, non più di 15 file.

Consegnato: consolidamento a **8 file**, raggruppati per "Parte" (con la Parte I e la Parte V, le più grandi, divise ciascuna in due). Durante questo passaggio sono state trovate 6 figure SVG orfane (mai referenziate nel testo, residuo di una fase precedente della pipeline in cui venivano inserite solo a tempo di build HTML) e reinserite ai punti giusti, sostituendo gli ultimi blocchi ASCII rimasti. Secondo commit git.

### 10. Questo documento

Richiesta: esportare la conversazione e aggiungerla al repository in una cartella dedicata, più preparare un messaggio per continuare il lavoro con Claude Code.

---

## Numeri di riferimento del modello giocattolo

Per evitare di ricalcolarli, questi sono i valori usati ovunque nella guida per l'esempio `"il gatto beve"`:

- Vocabolario: 12 token (`<bos>`, `il`, `␣gatt`, `o`, `␣bev`, `e`, `␣latt`, `␣pan`, `␣cagn`, `a`, `ino`, `<eos>`)
- `d_model = 4`, 2 teste di attention (`d_head = 2`), 4 esperti MoE (top-2 attivi)
- Sequenza processata: `<bos> il ␣gatt o ␣bev` (5 token)
- Router MoE: seleziona gli esperti "cibo" (0.513) e "animali" (0.226) per il contesto dato
- Token target per la loss: `␣latt`, con `P = 0.1589`, loss `= 1.839`, perplexity `= 6.29`
- Tutti i calcoli sono stati verificati eseguendo Python, non stimati a mano

## Decisioni di stile che vale la pena conoscere

- **Markdown puro come fonte di verità**, mai HTML a mano. Le formule usano LaTeX nativo di GitHub (`$$...$$`).
- Ogni capitolo tematico (1-12) alterna **teoria generale** e sezione **`### ▸ Il nostro modello`** con l'esempio numerico.
- I diagrammi strutturali (blocco Transformer, MoE, encoder-decoder, ecc.) sono **SVG standalone** in `assets/diagrams/`, non generati al volo.
- Le tabelle/calcoli/barre inline sono Markdown GFM puro, mai HTML con classi CSS (GitHub non le renderizzerebbe).
- Priorità dichiarata dall'utente: **completezza matematica** unita a **spiegazioni intuitive da zero**, sempre con esempi concreti prima delle formule astratte.
