# Come funziona davvero un LLM

**Guida passo passo, dalla costruzione all'inferenza — spiegata da zero, matematicamente completa, con un modello giocattolo tracciato a mano dall'inizio alla fine.**

Il testo è diviso in **10 file**, uno per ciascuna macro-parte; ogni file raccoglie più capitoli numerati (visibili come sezioni `##` con la propria mini-TOC in cima al file).

---

## Il modello giocattolo

Ogni capitolo alterna due registri: la **teoria** (valida per qualunque modello linguistico, in qualunque sezione di prosa) e le sezioni **`▸ Il nostro modello`**, dove lo stesso concetto viene applicato a un piccolo LLM giocattolo, seguito passo passo dall'input fino alla loss.

Non è una semplificazione concettuale: il modello giocattolo esegue **esattamente** gli stessi calcoli di un modello reale — cambiano solo le dimensioni.

| | modello giocattolo | modello reale (7B) |
|---|---|---|
| vocabolario `V` | 12 token | 128.000 |
| dimensione `d` | 4 | 4096 |
| teste `h` | 2 | 32 |
| strati `L` | 1 | 32 |
| esperti MoE | 4 (top-2) | 64 (top-2) |

Il compito che il modello giocattolo segue dall'inizio alla fine, capitolo dopo capitolo, è completare la frase **"il gatto beve"**. Ogni numero che incontrerai nelle sezioni `▸ Il nostro modello` è stato calcolato eseguendo Python, non stimato a occhio: se rifai i conti a mano, tornano.

## Convenzioni di scrittura

- **Teoria prima, poi il nostro modello.** Ogni sezione tematica introduce prima l'intuizione a parole e la formula generale, poi la applica al modello giocattolo — mai una formula nuda senza aver spiegato a parole cosa fa e perché esiste.
- **Nessuna scorciatoia sulla matematica.** Se un risultato ha una derivazione, la guida la mostra per intero invece di limitarsi a citarne la conclusione.
- **Formule e diagrammi.** Le formule usano LaTeX nativo (`$$...$$` per display, `` $...$ `` inline), reso nativamente da GitHub. Tabelle e calcoli passo-passo sono Markdown GFM puro; i diagrammi con una vera struttura grafica (il blocco Transformer, il routing MoE, il flusso prefill/decode...) sono file SVG standalone in `assets/diagrams/`, non generati al volo.
- **Rimandi incrociati.** In prosa si usa sempre `§Parte.Capitolo` (es. `§2.6`) o "capitolo X.Y", mai un numero nudo — permette di seguire una derivazione attraverso più capitoli senza perdere il filo, ed è ciò che rende la guida navigabile anche leggendola fuori ordine.

---

## Come leggerla

- **Parti davvero da zero, anche matematicamente:** comincia da [00 — Prerequisiti matematici](capitoli/00-prerequisiti-matematici.md) — prodotto scalare, gradiente, entropia, con esempi piccoli e verificabili a mano. Poi [01 — Le basi delle reti neurali](capitoli/01-basi-delle-reti-neurali.md), poi 02 e 03 in ordine, con carta e penna sulle sezioni ▸.
- **Sai già come funziona una rete neurale generica:** salta i file 00 e 01, parti da [02 — Dai token all'attention](capitoli/02-dai-token-allattention.md).
- **Conosci già le basi del funzionamento di un LLM:** leggi solo la teoria (salta le sezioni ▸), poi vai a [04](capitoli/04-perche-e-fatto-cosi.md) e [07](capitoli/07-domande-difficili-e-codice.md).
- **Lavori su sistemi/infrastruttura:** [04](capitoli/04-perche-e-fatto-cosi.md) → [06](capitoli/06-far-girare-il-modello.md). L'intensità aritmetica (§4.2.5, dentro il file 04) è il concetto che spiega quasi tutto il resto.
- **Ti interessano i modelli di ragionamento:** il capitolo 5.2, dentro [05 — Dal modello all'assistente](capitoli/05-dal-modello-allassistente.md), è autoconsistente ma segue naturalmente dal capitolo 5.1 nello stesso file.
- **Devi rispondere a domande difficili:** il capitolo 7.1, in cima a [07](capitoli/07-domande-difficili-e-codice.md), è scritto esattamente per quello.

---

## Indice

| File | Contenuto | Capitoli |
|---|---|---|
| [`00-prerequisiti-matematici.md`](capitoli/00-prerequisiti-matematici.md) | **Parte 0 — Prerequisiti matematici.** Vettori e prodotto scalare · gradiente e discesa del gradiente · regola della catena · Jacobiana · entropia e cross-entropy | 0 |
| [`01-basi-delle-reti-neurali.md`](capitoli/01-basi-delle-reti-neurali.md) | **Parte 1 — Le basi delle reti neurali.** Il neurone artificiale, una rete a strati, funzioni di attivazione, discesa del gradiente e backpropagation su una rete minuscola generica, cos'è e perché serve il fine-tuning (LoRA/PEFT) | 1.1–1.6 |
| [`02-dai-token-allattention.md`](capitoli/02-dai-token-allattention.md) | **Parte 2 — Dai token all'attention.** Come un testo diventa numeri e come i token comunicano fra loro: tokenizzazione (BPE), embedding, posizione (RoPE), self-attention | 2.1–2.6 |
| [`03-dal-residuo-alladdestramento.md`](capitoli/03-dal-residuo-alladdestramento.md) | **Parte 2 (continua) — Dal residuo all'addestramento.** Residui e normalizzazione, feed-forward e **MoE**, il blocco Transformer completo, l'uscita, il campionamento, l'addestramento | 2.7–2.12 |
| [`04-perche-e-fatto-cosi.md`](capitoli/04-perche-e-fatto-cosi.md) | **Parte 3 — Perché è fatto così.** Scelte architetturali e alternative (SSM, Mamba...) · il conto esatto di parametri e FLOP · la matematica dell'addestramento per esteso | 3.1–3.3 |
| [`05-dal-modello-allassistente.md`](capitoli/05-dal-modello-allassistente.md) | **Parte 4 — Dal modello all'assistente.** SFT e RLHF (Bradley-Terry, PPO, DPO) · i reasoning model (test-time compute, DeepSeek-R1, GRPO) | 4.1–4.2 |
| [`06-far-girare-il-modello.md`](capitoli/06-far-girare-il-modello.md) | **Parte 5 — Far girare il modello.** Inferenza (prefill vs decode) · ottimizzazioni (KV cache, FlashAttention, speculative decoding) · infrastruttura (parallelismi, serving, quantizzazione) | 5.1–5.3 |
| [`07-domande-difficili-e-codice.md`](capitoli/07-domande-difficili-e-codice.md) | **Parte 6 — Domande difficili e codice.** ~25 domande tecniche · implementazione da GPT-2 minimo al modello moderno (RoPE/GQA/SwiGLU) | 6.1–6.2 |
| [`08-valutazione-limiti-e-glossario.md`](capitoli/08-valutazione-limiti-e-glossario.md) | **Parte 6 (continua) — Valutazione, limiti e glossario.** Metriche e contaminazione · cosa un LLM non può fare · glossario · quadro riassuntivo finale | 6.3–6.5 |
| [`09-rag-e-peft.md`](capitoli/09-rag-e-peft.md) | **Parte 7 — Oltre il modello di base.** RAG (embedding di ricerca, ANN/HNSW, chunking) · il resto del fine-tuning efficiente (adapter, prefix/prompt tuning) · multimodalità (ViT, audio) · agenti e tool use (ReAct) · model editing e merging (task vector, EWC) | 7.1–7.5 |

Ogni file inizia con una mini-TOC che linka direttamente ai capitoli che contiene.

---

## Struttura del repository

```
.
├── README.md                    questo file
├── LICENSE
├── capitoli/                    10 file markdown, un file per macro-parte
│   ├── 00-prerequisiti-matematici.md
│   ├── 01-basi-delle-reti-neurali.md
│   ├── 02-dai-token-allattention.md
│   ├── 03-dal-residuo-alladdestramento.md
│   ├── 04-perche-e-fatto-cosi.md
│   ├── 05-dal-modello-allassistente.md
│   ├── 06-far-girare-il-modello.md
│   ├── 07-domande-difficili-e-codice.md
│   ├── 08-valutazione-limiti-e-glossario.md
│   └── 09-rag-e-peft.md
└── assets/
    └── diagrams/                19 diagrammi SVG standalone, colori fissi
        ├── scatola-nera.svg
        ├── blocco-transformer.svg
        └── ...
```

## Licenza

Il contenuto è distribuito con licenza [CC BY-SA 4.0](https://creativecommons.org/licenses/by-sa/4.0/deed.it): puoi condividerlo e adattarlo liberamente, anche per usi commerciali, a condizione di attribuire la fonte e di distribuire eventuali opere derivate con la stessa licenza.
