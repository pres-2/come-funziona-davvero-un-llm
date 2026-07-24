# Istruzioni per Claude Code

Questo repository contiene **"Come funziona davvero un LLM"**, una guida in italiano al funzionamento dei modelli linguistici, spiegata da zero (anche matematicamente) e con un modello giocattolo tracciato a mano capitolo per capitolo.

**Prima di fare qualunque cosa, leggi in quest'ordine:**

1. [`README.md`](README.md) — struttura del repository, indice, come è organizzato
2. [`handoff/riepilogo-conversazione.md`](handoff/riepilogo-conversazione.md) — cronologia di come si è arrivati allo stato attuale, decisioni prese e perché
3. [`mappa-contenuti-llm.md`](mappa-contenuti-llm.md) — analisi di cosa manca ancora, con priorità 🔴 (essenziale) / 🟡 (utile) / ⚪ (avanzato), inclusi capitoli interi non ancora scritti (RAG, PEFT/LoRA, multimodalità, agenti, model merging)
4. [`handoff/convenzioni-e-pipeline.md`](handoff/convenzioni-e-pipeline.md) — **leggi questo prima di scrivere qualunque contenuto nuovo**: spiega come sono fatte le tabelle, le barre, i diagrammi SVG, la palette colori, e i bug già trovati e corretti (per non ripeterli)

## Regole ferme da rispettare

- **Markdown puro come fonte di verità.** Mai HTML con classi CSS nei file di `capitoli/` — GitHub non carica fogli di stile esterni, quindi renderizzerebbe come testo grezzo non stilizzato. Solo Markdown GFM (tabelle, blockquote, code fence) più LaTeX nativo (`$$...$$`).
- **Diagrammi strutturali = SVG standalone** in `assets/diagrams/`, con colori hex fissi (mai `var(--xxx)`: un SVG standalone non ha un foglio di stile esterno a cui appoggiarsi). Palette in `handoff/convenzioni-e-pipeline.md`.
- **Ogni capitolo tematico segue lo schema:** teoria generale (valida per qualunque LLM) → sezione `### ▸ Il nostro modello` con l'esempio numerico applicato al modello giocattolo (vocabolario 12 token, `d_model=4`, 2 teste, 4 esperti MoE — i valori di riferimento sono in `handoff/riepilogo-conversazione.md`).
- **Ogni numero deve essere calcolato, non stimato.** Se aggiungi un esempio numerico, verificalo eseguendo Python (vedi `handoff/build-tools/ref_model.py` per lo stile) prima di scriverlo in prosa.
- **8 file in `capitoli/`, non uno per capitolo.** Se un nuovo capitolo è piccolo, aggiungilo come sezione `##` dentro il file della Parte a cui appartiene tematicamente, con relativa voce nella mini-TOC in cima al file; non creare un file nuovo a meno che l'argomento non meriti una Parte propria.

## Primo compito suggerito

Apri `mappa-contenuti-llm.md`, guarda la sezione "Priorità — cosa aggiungere per primo", e proponi un piano concreto prima di scrivere codice o testo. I candidati più forti già identificati: ALiBi ed estensione del contesto (dentro il file `capitoli/01-dai-token-allattention.md`, capitolo 5), beam search come strategia di campionamento di base (capitolo 11, nel file `02-dal-residuo-alladdestramento.md`), la derivazione formale di vanishing/exploding gradient (capitolo 15, file `03-perche-e-fatto-cosi.md`), l'algoritmo di FlashAttention con online softmax (capitolo 19, file `05-far-girare-il-modello.md`), e i due capitoli interi mancanti RAG e PEFT/LoRA.
