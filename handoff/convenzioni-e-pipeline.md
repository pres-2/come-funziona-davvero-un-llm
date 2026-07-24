# Convenzioni e pipeline di generazione

Questo file documenta **come** sono fatti i contenuti visivi della guida, per chi vuole aggiungerne di nuovi mantenendo lo stesso stile. Gli script citati sono in [`build-tools/`](build-tools/), come riferimento — non è necessario rieseguirli: per aggiungere un capitolo nuovo è del tutto sufficiente scrivere Markdown seguendo le stesse convenzioni a mano.

## Le due famiglie di elementi visivi

### 1. Tabelle e blocchi inline → Markdown puro (GFM)

Tutto ciò che è tabellare (vettori, matrici, calcoli passo-passo, confronti) è **Markdown GitHub-flavored puro**: tabelle `| ... |`, blockquote per le didascalie, backtick per il codice. Nessun HTML, nessuna classe CSS — GitHub non carica fogli di stile esterni, quindi qualunque `<div class="...">` renderizzerebbe come testo non stilizzato.

Pattern usati più spesso:

**Tabella di vettori/numeri:**
```markdown
| token | dim0 | dim1 | dim2 | dim3 |
| --- | ---: | ---: | ---: | ---: |
| ␣gatt | 0.9 | -0.1 | 0.0 | 0.1 |
```

**Barra proporzionale con caratteri Unicode** (non esistono progress bar native in Markdown):
```markdown
| esperto | valore | |
| --- | ---: | :--- |
| E₂ cibo | `0.513` | `█████████████░` |
```
Il numero di blocchi pieni (`█`) su un totale fisso (qui 14 caratteri) è proporzionale al valore. Vedi la funzione `_bar_str()` in `build-tools/components_md.py`.

**Calcolo passo-passo:**
```markdown
| | |
| --- | ---: |
| a · b = (2)(0) + (0)(3) | `0` |
```

**Catena di passi (flow verticale):** blockquote con `↓` fra un passo e l'altro:
```markdown
> **passo 1**
>
> ↓
>
> **passo 2**
```

**Diagrammi piccoli e lineari** (pipeline GPU, split di matrici): ASCII art dentro un fence ` ```...``` `, monospace — più leggibile di un SVG per questo tipo di contenuto e non richiede di generare un'immagine.

### 2. Diagrammi strutturali → SVG standalone

I diagrammi con vera struttura grafica (il blocco Transformer con il flusso residuo, il routing MoE, encoder-decoder, i vettori come frecce nel piano, la discesa del gradiente) sono file `.svg` in `assets/diagrams/`, referenziati con la sintassi immagine standard:

```markdown
![didascalia breve](../assets/diagrams/nome-file.svg)

*Didascalia estesa sotto l'immagine, in corsivo.*
```

**Palette colori fissa** (hex, non CSS variable — un SVG standalone non ha accesso a un foglio di stile esterno):

| Ruolo | Colore | Hex |
|---|---|---|
| Sfondo pagina | crema chiaro | `#faf9f7` |
| Testo principale | quasi nero | `#1c1b19` |
| Testo secondario/didascalie | grigio | `#6b6862` |
| Bordi/linee | grigio chiaro | `#e0ddd6` |
| Accento primario (verde) | usato per attention, elementi "attivi" | `#2f6f5e` / sfondo `#e4efea` |
| Accento caldo (ambra) | usato per FFN, warning, elementi "scelti" | `#a8622a` / sfondo `#f7ebe0` |
| Accento freddo (blu-viola) | usato per normalizzazione, elementi "neutri" | `#4a5b7a` / sfondo `#e8ecf3` |
| Neutro/spento | elementi disattivati, esperti non scelti | `#efece7` |

**Attenzione se generi SVG via script**: un file `.svg` è XML rigoroso. Le entità HTML come `&rsquo;`, `&mdash;`, `&deg;` **non sono valide in XML** (a differenza di `&amp;`, `&lt;`, `&gt;`, `&quot;`, `&apos;` che sono le uniche predefinite) e causano un file non parsabile. Vanno decodificate nel carattere Unicode reale prima di scrivere il file (`html.unescape()` in Python), non lasciate come entità nominate.

## Bug incontrati nella conversione HTML → Markdown (per non ripeterli)

Se in futuro si genera contenuto via script invece che a mano, questi sono i tre bug reali trovati durante la conversione dei blocchi HTML esistenti in Markdown:

1. **Ordine di sostituzione delle entità.** Se si decodifica `&lt;bos&gt;` in `<bos>` troppo presto, un secondo passaggio di pulizia che rimuove "tag HTML residui" (`re.sub(r'<[^>]+>', '', t)`) lo scambia per un tag vero e lo cancella. Soluzione adottata: rappresentare i token speciali come `` `⟨bos⟩` `` (parentesi angolari Unicode, U+27E8/27E9, non ASCII) invece di `<bos>`, così non collidono mai con un regex che cerca tag HTML.
2. **Backtick attorno a testo già in grassetto.** `` `**testo**` `` in Markdown mostra gli asterischi letterali invece di renderizzare il grassetto — i backtick disattivano l'interpretazione Markdown al loro interno. Nei blocchi "calcolo", non avvolgere in backtick un risultato che contiene già `**`.
3. **Regex dei tag senza attributi.** Un pattern tipo `r'<b>(.*?)</b>'` non cattura `<b class="qualcosa">testo</b>`. Se si processa HTML scritto a mano, usare `r'<b[^>]*>(.*?)</b>'`.

## File nella cartella `build-tools/`

Sono gli script Python effettivamente usati per generare l'ultima versione del repository, inclusi come riferimento:

| File | Cosa fa |
|---|---|
| `components_md.py` | Libreria di funzioni (`panel`, `vectable`, `bars`, `flow`, `steps`, `matrix`, `kv`, `calc`, `stack`, `legend`) che generano Markdown GFM. È la libreria "attiva": qualunque nuovo blocco tabellare dovrebbe idealmente seguire questi stessi pattern (anche solo copiandoli a mano). |
| `figures.py` | Genera i 14 diagrammi SVG strutturali come stringhe Python (usa CSS variable, pensate per il contesto HTML — per uso standalone vanno "compilate" ai colori hex fissi, vedi sopra). |
| `blocks.py` | Le ~62 definizioni di blocco originali (in HTML, con classi CSS) — utile solo come riferimento storico di *quali* contenuti numerici esistono, non va eseguito direttamente per generare Markdown. |
| `overrides_md.py` | I ~15 blocchi che non si convertivano bene automaticamente da HTML a Markdown, riscritti a mano (tabelle pulite, ASCII art per i diagrammi piccoli). |
| `components.py` | La libreria HTML originale (pre-conversione) — legacy, utile solo se si vuole rigenerare la versione `guida-llm.html` autonoma. |
| `build.py` | Lo script che assembla `guida-llm.html` (versione HTML standalone, **non più la fonte di verità del progetto** — vedi `riepilogo-conversazione.md` punto 5). |
| `split_chapters.py` | Divide un unico file Markdown in un file per capitolo (usato nella fase a 27 file). |
| `merge_parts.py` | Fonde più capitoli in un file per "Parte" (usato per arrivare agli attuali 8 file in `capitoli/`). |
| `ref_model.py` | Il modello di riferimento eseguibile in Python puro (nessuna dipendenza) che calcola **tutti** i numeri usati nelle sezioni "▸ Il nostro modello" — tokenizzazione, embedding, RoPE, attention, MoE, softmax, loss. Se aggiungi un nuovo esempio numerico alla guida, parti da qui invece di calcolare a mano. |

Nessuno di questi script è necessario per leggere o estendere la guida a mano — sono utili solo se si vuole automatizzare la generazione di nuovi contenuti nello stesso stile.
