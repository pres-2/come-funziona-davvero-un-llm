[← Indice](../README.md)

---

# Parte 2 — Dai token all'attention

Tokenizzazione, embedding, posizione e self-attention: come un testo diventa numeri e come i token comunicano fra loro.

**In questo file:**

- [2.1 L'idea di fondo](#21-lidea-di-fondo)
- [2.2 I dati: cosa serve e in che proporzioni](#22-i-dati-cosa-serve-e-in-che-proporzioni)
- [2.3 Tokenizzazione: dal testo ai numeri](#23-tokenizzazione-dal-testo-ai-numeri)
- [2.4 Embedding: dai numeri allo spazio semantico](#24-embedding-dai-numeri-allo-spazio-semantico)
- [2.5 Posizione: dire al modello dove si trova ogni parola](#25-posizione-dire-al-modello-dove-si-trova-ogni-parola)
- [2.6 Self-attention: far comunicare i token](#26-self-attention-far-comunicare-i-token)

---

## 2.1 L'idea di fondo

Un LLM (*Large Language Model*) fa **una cosa sola**: dato un testo, predice quale sia il pezzo di testo successivo più probabile.

Tutto il resto — ragionare, tradurre, scrivere codice — emerge da questa singola capacità, applicata ripetutamente su una rete abbastanza grande addestrata su abbastanza testo.


![Dall'esterno un LLM fa una cosa sola: dato del testo, produce un token. Tutto il resto è questo ciclo ripetuto.](../assets/diagrams/scatola-nera.svg)

*Dall'esterno un LLM fa una cosa sola: dato del testo, produce un token. Tutto il resto è questo ciclo ripetuto.*


Formalmente, il modello stima la probabilità:

$$P(x_t \mid x_1, x_2, \dots, x_{t-1})$$

*"Data la sequenza di token vista finora, quanto è probabile ciascun possibile token successivo?"*

La probabilità di un'intera frase si scompone come prodotto (regola della catena):

$$P(x_1, \dots, x_T) = \prod_{t=1}^{T} P(x_t \mid x_{<t})$$

Questo si chiama **modello autoregressivo**: ogni token generato rientra nell'input per generare il successivo.

> **Perché funziona così bene?** Per predire bene la parola dopo "La capitale della Francia è ___" devi *sapere* la geografia. Per predire il token dopo `def fibonacci(n):` devi *capire* la ricorsione. La predizione del token successivo è un compito che, per essere risolto bene, costringe il modello a costruire rappresentazioni del mondo.

---

### Il modello che seguiremo per tutta la guida

Da qui in avanti, ogni componente viene presentato in due tempi:

1. **Perché esiste** e come funziona in generale — la teoria, valida per qualunque modello
2. **Cosa fa sui nostri numeri** — un modello giocattolo completo, che seguiamo dall'inizio alla fine

Il modello giocattolo non è una semplificazione concettuale: esegue **esattamente** gli stessi passaggi di un modello da 70 miliardi di parametri. Cambiano solo le dimensioni.

| | modello giocattolo | modello reale (7B) |
|---|---|---|
| vocabolario `V` | 12 token | 128.000 |
| dimensione `d` | 4 | 4096 |
| teste `h` | 2 | 32 |
| strati `L` | 1 | 32 |
| esperti MoE | 4 (top-2) | 64 (top-2) |

**Il compito:** completare la frase `"il gatto beve"`.

Ogni numero che leggerai è stato calcolato, non inventato. Se rifai i conti a mano, tornano.

---

---

## 2.2 I dati: cosa serve e in che proporzioni

I modelli moderni vengono addestrati su **10¹²–10¹³ token** (migliaia di miliardi): web, libri, codice sorgente, articoli scientifici, documentazione.

La composizione della miscela non è neutra — **determina le competenze del modello**. Due osservazioni empiriche importanti:

- Aggiungere **codice** migliora il ragionamento anche su compiti non di programmazione. L'ipotesi è che il codice sia testo con struttura logica esplicita e verificabile, e che il modello ne assorba i pattern di composizione.
- Il **testo duplicato** viene memorizzato anziché generalizzato: la deduplicazione è una delle leve di qualità più efficaci a parità di volume.

### La legge di scala

Una scoperta empirica importante (Hoffmann et al., 2022 — i cosiddetti "risultati Chinchilla"): per un dato budget di calcolo, esiste un rapporto ottimale fra **parametri del modello** e **token di addestramento**. La regola pratica emersa era circa **20 token per parametro**.

Un modello troppo grande addestrato su pochi dati spreca capacità; un modello piccolo con troppi dati satura. In pratica oggi si addestra ben oltre quel rapporto, perché conta anche il costo dell'inferenza — un modello più piccolo e ben addestrato è più economico da servire per anni.

---

---

## 2.3 Tokenizzazione: dal testo ai numeri

### Il problema

Una rete neurale manipola numeri, non caratteri. Serve un dizionario testo → interi. Ma quale unità scegliere?

| Unità | Problema fatale |
|---|---|
| **Parole intere** | Vocabolario infinito. "gattino", "gattini", "gattone" sarebbero token separati e scorrelati. Ogni refuso o nome proprio diventa `<UNK>`, informazione persa. |
| **Caratteri singoli** | Sequenze lunghissime. L'attention costa `O(T²)`: quadruplicare T significa 16× il calcolo. |

### La soluzione: sotto-parole

Le parole frequenti restano intere, quelle rare si spezzano in pezzi **riutilizzabili**.

L'algoritmo standard è **BPE** (*Byte Pair Encoding*): si parte dai singoli byte e si fonde ripetutamente la coppia adiacente più frequente nel corpus, fino a raggiungere la dimensione di vocabolario voluta (tipicamente 32k–256k).


> **l o w   l o w e r   l o w e s t** — corpus iniziale: singoli caratteri
> ↓
> **lo w   lo w e r   lo w e s t** — fondi "l"+"o" → **lo**
> ↓
> **low   low e r   low e s t** — fondi "lo"+"w" → **low**
> ↓
> **… e così via, fino alla dimensione voluta**

> 💡 BPE fonde ripetutamente la coppia adiacente più frequente. Le parole comuni finiscono per essere un solo token, quelle rare restano scomposte in pezzi riutilizzabili.



**Byte-level BPE** (usato da GPT-2 in poi) opera sui **byte UTF-8** anziché sui caratteri Unicode. Vantaggio decisivo: il vocabolario di base ha esattamente 256 simboli e **nessun testo è mai fuori vocabolario**. Non esiste il token `<UNK>`.

### Le tre famiglie di algoritmi

| Algoritmo | Criterio di fusione | Usato da |
|---|---|---|
| **BPE** | la coppia più **frequente** | GPT, Llama, la maggioranza |
| **WordPiece** | la coppia che massimizza la **verosimiglianza** del corpus | BERT |
| **Unigram** | parte da un vocabolario grande e **rimuove** i token meno utili | T5, SentencePiece |

WordPiece sceglie la coppia che massimizza `P(ab)/(P(a)·P(b))` — quella la cui unione è più *informativa*, non semplicemente la più comune. Unigram lavora al contrario: stima un modello probabilistico sui token e pota iterativamente quelli il cui rimuovere costa meno.

### La tokenizzazione è greedy, e questo causa problemi

L'encoding applica le regole di fusione **nell'ordine in cui sono state apprese**, non cercando la segmentazione ottimale. Conseguenza: la tokenizzazione **non è composizionale**.


"unbelievable"→`["un", "bel", "ievable"]`"␣unbelievable"→`["unbeliev", "able"]`

> 💡 Un solo spazio iniziale cambia tutta la scomposizione, quindi i vettori che il modello riceve, quindi la risposta. La tokenizzazione **non è composizionale**.



Un semplice spazio iniziale cambia tutta la scomposizione, quindi i vettori che il modello riceve, quindi può cambiare la risposta. È la causa profonda di una classe di fenomeni fastidiosi:

- **Sensibilità alla spaziatura del prompt.** Uno spazio finale può degradare le prestazioni: il modello si aspetta di generare un token che *inizia* con lo spazio, ma quello spazio è già stato consumato.
- **Numeri.** `"1234"` può diventare `["123","4"]` o `["1","234"]` secondo il contesto. L'aritmetica ne soffre direttamente. Alcuni tokenizer moderni forzano le cifre a token singoli proprio per questo.
- **Glitch token.** Token presenti nel vocabolario ma quasi assenti nei dati (avanzi di deduplicazione, artefatti di scraping). Il loro embedding resta sostanzialmente casuale, e il modello si comporta in modo imprevedibile quando li incontra. Il caso famoso è `SolidGoldMagikarp` in GPT-2/3.

### Scegliere la dimensione del vocabolario

| V piccolo (32k) | V grande (256k) |
|---|---|
| Meno parametri di embedding | Più parametri (`V × d`) |
| Sequenze più lunghe → attention più costosa | Sequenze più corte → contesto effettivo maggiore |
| Softmax finale economica | Softmax finale costosa |
| Multilinguismo penalizzato | Multilinguismo migliore |

La tendenza recente è verso vocabolari grandi: con contesti lunghi, accorciare le sequenze vale più di quanto costino i parametri di embedding. Un vocabolario multilingue mal dimensionato penalizza pesantemente le lingue sottorappresentate — lo stesso contenuto può costare 2–3× più token in una lingua non latina.

---

### ▸ Il nostro modello — tokenizzazione

Immaginiamo che BPE, girato su un corpus italiano, abbia prodotto questi 12 token:

| ID | token | note |
|---|---|---|
| 0 | `<bos>` | inizio sequenza |
| 1 | `il` | articolo frequente → token intero |
| 2 | `␣gatt` | **radice**, senza desinenza |
| 3 | `o` | desinenza maschile singolare |
| 4 | `␣bev` | **radice** verbale |
| 5 | `e` | desinenza 3ª persona |
| 6 | `␣latt` | radice |
| 7 | `␣pan` | radice |
| 8 | `␣cagn` | radice |
| 9 | `a` | desinenza femminile |
| 10 | `ino` | suffisso diminutivo |
| 11 | `<eos>` | fine sequenza |

`␣` indica uno spazio iniziale. **Lo spazio fa parte del token**: `␣gatt` e `gatt` sarebbero token *diversi*, con ID e vettori diversi.

**Perché questo vocabolario è efficiente.** Con 8 radici e 4 desinenze si compongono decine di parole:


![Perché i sotto-token: la morfologia diventa composizionale. Il modello non impara “gattino” da zero — conosce già la radice e sa cosa fa il suffisso.](../assets/diagrams/bpe-composizionale.svg)

*Perché i sotto-token: la morfologia diventa composizionale. Il modello non impara “gattino” da zero — conosce già la radice e sa cosa fa il suffisso.*



| composizione | risultato |
| --- | --- |
| `␣gatt` + `o` | **␣gatto** |
| `␣gatt` + `a` | **␣gatta** |
| `␣gatt` + `ino` | **␣gattino** |
| `␣cagn` + `o` | **␣cagno** |
| `␣bev` + `e` | **␣beve** |
| `␣latt` + `e` | **␣latte** |

> 💡 Il modello non impara «gattino» da zero: conosce già la radice e sa cosa fa il suffisso.



Il modello non deve imparare "gattino" da zero: sa già cos'è `␣gatt`, sa già cosa fa `ino`. **La struttura morfologica della lingua diventa composizionale.** È questo che rende BPE potente, non solo la compressione.

Tokenizziamo la nostra frase:


**`⟨bos⟩`** _id 0_ → **il** _id 1_ → **␣gatt** _id 2_ → **o** _id 3_ → **␣bev** _id 4_

**T = 5 token** per 3 parole e 13 caratteri — in italiano il rapporto è peggiore che in inglese

> 💡 Le radici (verde) portano il significato, le desinenze (ambra) la morfologia.



Nota: `"il gatto beve"` è 3 parole ma **5 token**. In italiano il rapporto token/parola è peggiore che in inglese, perché i tokenizer sono ottimizzati sui corpora anglofoni: lo stesso testo costa di più.

> **Il costo nascosto della tokenizzazione.** Il modello da qui in avanti non vedrà mai più le lettere. Chiedergli "quante 'a' in *gatta*?" è come chiedere a qualcuno quante curve ha un logo che riconosce a colpo d'occhio: l'informazione è stata compressa via. Vedi §6.1 per le conseguenze.

---

---

## 2.4 Embedding: dai numeri allo spazio semantico

### Il problema

L'ID `2` per `␣gatt` è arbitrario. Non è "il doppio" dell'ID 1, non è "vicino" all'ID 3. Un numero d'ordine non porta significato.

### La matrice di embedding

Una tabella `E` di dimensione `[V, d]`:
- `V` = dimensione del vocabolario
- `d` = dimensione del modello, o *hidden size*

Ogni riga è il vettore associato a un token. La conversione è semplicemente una lettura di riga:

$$\mathbf{e}_t = E[x_t] \in \mathbb{R}^d$$

Questi vettori **non sono fissati a mano**: sono parametri appresi durante l'addestramento. Il modello, allenandosi a predire, li dispone da solo in modo utile.

### Cosa significa "spazio semantico"

Dopo l'addestramento, la posizione dei vettori codifica relazioni. La distanza si misura tipicamente con la **similarità coseno**, che ignora la lunghezza e guarda solo la direzione:

$$\text{sim}(\mathbf{a}, \mathbf{b}) = \frac{\mathbf{a} \cdot \mathbf{b}}{\|\mathbf{a}\| \, \|\mathbf{b}\|} \in [-1, 1]$$

Vale 1 se i vettori puntano nella stessa direzione, 0 se sono ortogonali, −1 se opposti. Token semanticamente vicini finiscono in regioni vicine dello spazio.

> **Sovrapposizione.** In un modello reale con d=4096 le feature rappresentate sono molte di più delle dimensioni disponibili. Il modello le impacchetta in direzioni **quasi ortogonali** — possibile perché in alta dimensione ne esistono esponenzialmente tante (lemma di Johnson-Lindenstrauss). Conseguenza: i singoli neuroni sono *polisemantici*, rispondono a concetti scorrelati. Il §6.3 spiega come si districa questo con gli sparse autoencoder.

---

### ▸ Il nostro modello — embedding

Scriviamo la matrice come se il training fosse già finito. Per leggibilità immaginiamo che le 4 dimensioni si siano specializzate così:


| dim0 | dim1 | dim2 | dim3 |
| :---: | :---: | :---: | :---: |
| animale | azione | cibo | morfologia |

> 💡 Per leggibilità immaginiamo che le 4 dimensioni si siano specializzate così. In un modello reale non è mai così pulito.




| token | dim0 | dim1 | dim2 | dim3 |  |
| --- | ---: | ---: | ---: | ---: | ---: |
| `⟨bos⟩` | 0.0 | 0.0 | 0.0 | 0.0 |  |
| il | 0.2 | 0.1 | 0.0 | 0.6 |  |
| **␣gatt** | 0.9 | -0.1 | 0.0 | 0.1 | animale |
| o | 0.0 | 0.0 | 0.0 | 0.9 | pura morfologia |
| **␣bev** | -0.2 | 0.9 | 0.3 | -0.1 | azione, un po' di cibo |
| e | 0.0 | 0.0 | 0.0 | 0.8 |  |
| **␣latt** | 0.1 | 0.0 | 0.9 | 0.2 | cibo |
| ␣pan | 0.0 | 0.0 | 0.8 | 0.3 | cibo |
| ␣cagn | 0.8 | -0.2 | 0.0 | 0.1 | animale |
| a | 0.0 | 0.0 | 0.0 | 0.7 |  |
| ino | 0.1 | 0.0 | 0.0 | 0.5 |  |
| `⟨eos⟩` | 0.0 | 0.0 | 0.0 | 0.0 |  |

dim0 = *animale* · dim1 = *azione* · dim2 = *cibo* · dim3 = *morfologia*

> 💡 In un modello reale le dimensioni **non** hanno significati puliti come questi: le feature sono sovrapposte su direzioni quasi ortogonali.



#### Verifichiamo che la geometria abbia senso


| | valore | |
| --- | ---: | :--- |
| ␣gatt · ␣cagn | `0.991` | `██████████████` due animali |
| ␣latt · ␣pan | `0.984` | `██████████████` due cibi |
| o · e | `1.000` | `██████████████` due desinenze |
| ␣gatt · ␣latt | `0.130` | `██░░░░░░░░░░░░` animale vs cibo |
| o · ␣bev | `-0.103` | `░░░░░░░░░░░░░░` scorrelati |

> 💡 Similarità coseno. Nessuno ha etichettato le dimensioni: la struttura emerge perché token in contesti simili ricevono gradienti simili.



**Questo è ciò che si intende con "spazio semantico".** Nessuno ha etichettato le dimensioni: la struttura emerge perché token che compaiono in contesti simili ricevono gradienti simili, e finiscono vicini.

Dopo il lookup delle righe 0, 1, 2, 3, 4:


| token | dim0 | dim1 | dim2 | dim3 |  |
| --- | ---: | ---: | ---: | ---: | ---: |
| `⟨bos⟩` | 0.0 | 0.0 | 0.0 | 0.0 | pos 0 |
| il | 0.2 | 0.1 | 0.0 | 0.6 | pos 1 |
| ␣gatt | 0.9 | -0.1 | 0.0 | 0.1 | pos 2 |
| o | 0.0 | 0.0 | 0.0 | 0.9 | pos 3 |
| ␣bev | -0.2 | 0.9 | 0.3 | -0.1 | pos 4 |

> 💡 La matrice **X**, di forma [T=5, d=4]. Da qui in poi è tutta algebra lineare.



Da qui in poi è tutta algebra lineare.

---

---

## 2.5 Posizione: dire al modello dove si trova ogni parola

### Il problema

Il meccanismo di attention (§2.6) è **permutazione-invariante**: calcola prodotti scalari fra vettori e li somma, e la somma non ha ordine. Di suo tratterebbe `"il cane morde l'uomo"` e `"l'uomo morde il cane"` come identici. Serve iniettare l'informazione posizionale.

### Approccio classico: encoding sinusoidale

Il paper originale *Attention Is All You Need* (2017) **somma** all'embedding un vettore costruito con seni e coseni a frequenze diverse:

$$PE_{(pos, 2i)} = \sin\!\left(\frac{pos}{10000^{2i/d}}\right), \qquad PE_{(pos, 2i+1)} = \cos\!\left(\frac{pos}{10000^{2i/d}}\right)$$

Ogni posizione riceve una "firma" unica; dimensioni diverse oscillano a frequenze diverse, come le lancette di un orologio (secondi, minuti, ore) che insieme identificano un istante preciso.

**Il limite:** codifica la posizione *assoluta*. Ma le relazioni linguistiche sono relative — un aggettivo si riferisce al nome vicino, non al nome in posizione 47.

### Approccio moderno: RoPE

Quasi tutti i modelli recenti usano **RoPE** (*Rotary Position Embedding*). Invece di *sommare* un vettore, **ruota** le coppie di dimensioni dei vettori query e key di un angolo proporzionale alla posizione:

$$\theta_{\text{pos},i} = \text{pos} \cdot \text{base}^{-2i/d}$$

La rotazione 2D standard applicata a ogni coppia:

$$\begin{pmatrix} x' \\ y' \end{pmatrix} = \begin{pmatrix} \cos\theta & -\sin\theta \\ \sin\theta & \cos\theta \end{pmatrix}\begin{pmatrix} x \\ y \end{pmatrix}$$

**La proprietà che lo rende speciale.** Dopo la rotazione, il prodotto scalare fra una query in posizione `m` e una key in posizione `n` dipende **solo dalla differenza `m − n`**. Il modello codifica quindi la distanza *relativa*, il che generalizza molto meglio a sequenze più lunghe di quelle viste in addestramento.

**Dettaglio che conta:** RoPE si applica a **Q e K, non a V**. Le rotazioni servono a far dipendere i *punteggi* dalla distanza; i Value trasportano contenuto, che non va ruotato.

### ALiBi: un'alternativa a RoPE

**ALiBi** (*Attention with Linear Biases*) risolve lo stesso problema di RoPE — far dipendere l'attention dalla distanza fra i token — in un modo radicalmente più semplice: invece di ruotare Q e K, **non tocca affatto gli embedding**. Aggiunge invece una penalità, proporzionale alla distanza, direttamente ai punteggi di attention, **prima della softmax**:

$$\text{score}_{ij} = \frac{q_i \cdot k_j}{\sqrt{d_k}} - m \cdot |i - j|$$

dove `m` è una pendenza (*slope*) fissa, diversa per ogni testa. Più due token sono lontani, più il punteggio viene penalizzato — la stessa idea intuitiva di RoPE ("preferisci il contesto vicino"), ma implementata come una sottrazione lineare invece che come una rotazione geometrica.

**Le pendenze per testa.** In un modello con `h` teste, la pendenza della testa `k` è tipicamente `m_k = 2^{-8k/h}`: una progressione geometrica che assegna teste con penalità di distanza molto diverse fra loro — alcune quasi "cieche" al contesto lontano (slope alta), altre quasi indifferenti alla distanza (slope vicina a zero, che lascia parlare quasi solo il contenuto). Le pendenze sono **fisse**, decise prima dell'addestramento, non apprese.

**Confronto diretto con RoPE:**

| | RoPE | ALiBi |
| --- | --- | --- |
| Cosa modifica | Q e K (rotazione) | i punteggi di attention (sottrazione) |
| Costo | trigonometria per ogni coppia Q/K | una sottrazione per punteggio |
| Estrapolazione a contesti più lunghi | degrada (vedi sotto) | **molto più robusta**: la penalità lineare resta sensata anche a distanze mai viste in training |
| Adozione | maggioritaria nei modelli recenti | usata in alcuni modelli (es. BLOOM) proprio per la migliore estrapolazione |

---

### ▸ Il nostro modello — RoPE

Con `d=4` abbiamo 2 coppie: `(dim0,dim1)` e `(dim2,dim3)`. Usiamo base = 100 (nei modelli reali è 10000):


| | |
| --- | ---: |
| coppia 0  (dim0, dim1) | freq = 100^0 = 1.0  →  angolo = pos × 1.0 |
| coppia 1  (dim2, dim3) | freq = 100^-0.5 = 0.1  →  angolo = pos × 0.1 |

> 💡 Come le lancette di un orologio: alta frequenza per il dettaglio locale, bassa per la struttura globale.



Applicandola a ogni token nella sua posizione:


| pos  token | prima |  | dopo RoPE |
| --- | ---: | ---: | ---: |
| 0  `⟨bos⟩` | [0.000, 0.000, 0.000, 0.000] | → | [0.000, 0.000, 0.000, 0.000] |
| 1  il | [0.200, 0.100, 0.000, 0.600] | → | [0.024, 0.222, -0.060, 0.597] |
| 2  ␣gatt | [0.900, -0.100, 0.000, 0.100] | → | [-0.284, 0.860, -0.020, 0.098] |
| 3  o | [0.000, 0.000, 0.000, 0.900] | → | [0.000, 0.000, -0.266, 0.860] |
| **4  ␣bev** | [-0.200, 0.900, 0.300, -0.100] | → | [0.812, -0.437, 0.315, 0.025] |

> 💡 La rotazione dipende dalla posizione: lo stesso token in posizioni diverse esce ruotato diversamente.



#### Verifichiamo la proprietà relativa

Prendiamo due vettori fissi `u` e `w` e calcoliamo il loro prodotto scalare dopo averli ruotati a distanze uguali ma posizioni diverse:


| | |
| --- | ---: |
| ⟨RoPE(u, **1**), RoPE(w, **3**)⟩ | `−0.609826` |
| ⟨RoPE(u, **2**), RoPE(w, **4**)⟩ | `−0.609826` |
| ⟨RoPE(u, **5**), RoPE(w, **7**)⟩ | `−0.609826` |
| _in tutti e tre i casi la distanza è m − n = −2: identici alla sesta cifra_ | |

> 💡 La proprietà che rende RoPE speciale: il prodotto scalare dipende **solo dalla distanza**, non dalle posizioni assolute.



**Perché conta.** Il modello codifica *"il token che sto guardando è 2 posizioni indietro"* invece di *"è alla posizione 3 mentre io sono alla 5"*.

**Perché frequenze diverse.** Le dimensioni ad alta frequenza distinguono posizioni vicine (dettaglio locale), quelle a bassa frequenza distinguono regioni lontane (struttura globale). Insieme identificano una posizione senza ambiguità. Estendere il contesto (sotto, e §6.1) significa manipolare proprio queste frequenze.

---

### ▸ Il nostro modello — ALiBi

Con `h=2` teste, le pendenze standard sono `m_k = 2^{-8k/h}`: `m_1 = 2^{-4} = 0,0625` per la testa 0, `m_2 = 2^{-8} = 0,0039` per la testa 1 — una differenza di 16×. Applichiamo il bias lineare ai punteggi grezzi (senza RoPE: con ALiBi gli embedding non si ruotano) dell'ultima posizione (`␣bev`, indice 4) verso tutte le posizioni precedenti:

**Testa 0 (slope alta, m=0,0625) — penalizza forte la distanza:**

| j | token | punteggio grezzo | bias `-m·(4-j)` | punteggio finale | peso |
| --- | --- | ---: | ---: | ---: | ---: |
| 0 | `⟨bos⟩` | +0,000 | -0,250 | -0,250 | 0,1518 |
| 1 | il | +0,035 | -0,188 | -0,152 | 0,1674 |
| 2 | ␣gatt | -0,191 | -0,125 | -0,316 | 0,1421 |
| 3 | o | +0,000 | -0,062 | -0,062 | 0,1831 |
| 4 | ␣bev | +0,601 | -0,000 | +0,601 | **0,3555** |

**Testa 1 (slope bassa, m=0,0039) — quasi indifferente alla distanza:**

| j | token | punteggio grezzo | bias `-m·(4-j)` | punteggio finale | peso |
| --- | --- | ---: | ---: | ---: | ---: |
| 0 | `⟨bos⟩` | +0,000 | -0,016 | -0,016 | 0,1999 |
| 1 | il | -0,042 | -0,012 | -0,054 | 0,1923 |
| 2 | ␣gatt | -0,007 | -0,008 | -0,015 | 0,2000 |
| 3 | o | -0,064 | -0,004 | -0,068 | 0,1898 |
| 4 | ␣bev | +0,071 | -0,000 | +0,071 | 0,2179 |

> 💡 Con la slope alta (testa 0) la penalità di distanza domina: i pesi sono quasi ordinati per vicinanza (`␣bev` sé stesso vince, ma `il` batte `␣gatt` pur avendo contenuto meno rilevante, solo perché è più vicino). Con la slope bassa (testa 1) il bias è quasi trascurabile: la distribuzione resta vicina a quella che darebbe il solo contenuto, senza RoPE. Questo è esattamente il meccanismo con cui ALiBi dà a teste diverse "raggi d'azione" diversi — senza mai toccare gli embedding.

### Estensione del contesto: quando la sequenza supera l'addestramento

RoPE generalizza bene a piccole variazioni di lunghezza, ma degrada quando l'inferenza usa un contesto **molto più lungo** di quello visto in addestramento (es. un modello allenato a 4k token usato con un prompt da 32k): le frequenze di rotazione producono angoli mai osservati durante il training, il prodotto scalare Q·K cade fuori dalla distribuzione appresa, e l'attention diventa rumorosa. Tre tecniche affrontano il problema modificando **come si calcolano gli angoli di RoPE**, senza toccare i pesi del modello (o con un fine-tuning breve):

**Position Interpolation (PI).** L'idea più semplice: invece di usare la posizione reale `pos`, si comprime linearmente nel range visto in training.

$$\theta_{\text{pos}} = \left(\text{pos} \cdot \frac{L_{\text{train}}}{L_{\text{nuovo}}}\right) \cdot \text{base}^{-2i/d}$$

Con `L_train=4096` e `L_nuovo=8192`, la posizione 8000 viene trattata come se fosse la posizione `8000 × 4096/8192 = 4000` — dentro il range familiare. Il costo: **tutte** le frequenze vengono compresse allo stesso modo, incluse quelle alte che codificano il dettaglio locale (distanza fra token adiacenti), che si degrada leggermente. Richiede tipicamente un breve fine-tuning per adattarsi.

**NTK-aware scaling.** Invece di scalare uniformemente le posizioni, si modifica la **base** di RoPE (da 10000 a un valore più alto):

$$\text{base}_{\text{nuova}} = \text{base} \cdot \left(\frac{L_{\text{nuovo}}}{L_{\text{train}}}\right)^{d/(d-2)}$$

L'effetto è disomogeneo *per disegno*: le frequenze alte (dettaglio locale, distanze piccole) restano quasi invariate, mentre le frequenze basse (struttura globale, distanze grandi) si comprimono di più. Il ragionamento: la precisione sul dettaglio locale conta più della precisione sulle relazioni a lunghissima distanza, che sono comunque più "sfumate". Spesso funziona ragionevolmente **senza fine-tuning**.

**YaRN (Yet another RoPE extensioN).** Combina l'interpolazione per-frequenza di NTK-aware scaling con una correzione della **temperatura dell'attention** (un fattore di scala sui punteggi softmax, per compensare che con più token in gioco l'entropia della distribuzione di attention tende a crescere). Ad oggi è la tecnica con il miglior compromesso qualità/robustezza fra quelle senza fine-tuning esteso.

| Tecnica | Cosa modifica | Serve fine-tuning? |
| --- | --- | --- |
| Position Interpolation | tutte le posizioni, uniformemente | sì, breve |
| NTK-aware scaling | la base di RoPE (frequenze non uniformi) | spesso no |
| YaRN | frequenze (come NTK) + temperatura attention | no, o minimo |

---

---

## 2.6 Self-attention: far comunicare i token

### Il problema che risolve

Nella frase *"Il gatto non è saltato sul tavolo perché **era** troppo alto"*, a cosa si riferisce "era"? Al tavolo. In *"...perché **era** troppo stanco"*, si riferisce al gatto.

Per capirlo serve che il token "era" possa **guardare indietro e pesare selettivamente** i token precedenti. L'attention fa esattamente questo.

### Query, Key, Value

Ogni vettore token viene proiettato in tre ruoli distinti, tramite tre matrici di pesi apprese:

$$Q = X W_Q, \qquad K = X W_K, \qquad V = X W_V$$

L'analogia della **ricerca in biblioteca**:

| Componente | Ruolo | Analogia |
|---|---|---|
| **Query** (Q) | cosa questo token sta cercando | la tua domanda al bibliotecario |
| **Key** (K) | cosa questo token offre | l'etichetta sul dorso di ogni libro |
| **Value** (V) | l'informazione effettiva da trasferire | il contenuto del libro |

Il token confronta la propria Query con tutte le Key disponibili, e in base alla corrispondenza raccoglie i Value.

### La formula

$$\text{Attention}(Q, K, V) = \text{softmax}\!\left(\frac{QK^\top}{\sqrt{d_k}} + M\right) V$$

Smontiamola pezzo per pezzo.

#### 1. `QKᵀ` — i punteggi di rilevanza

Prodotto scalare fra ogni query e ogni key. Si ottiene una matrice `[T, T]` dove l'elemento `(i, j)` dice: *quanto il token i è interessato al token j*.

#### 2. `/ √d_k` — la normalizzazione di scala

I componenti di q e k sono all'incirca indipendenti con varianza ~1, quindi il prodotto scalare su `d_k` dimensioni ha varianza `d_k` e deviazione standard `√d_k`. Con `d_k = 128` i punteggi arriverebbero a ±30.

Su valori così grandi la softmax **satura**: un peso ≈1, tutti gli altri ≈0. E poiché la derivata della softmax contiene il fattore `p(1−p)`, il gradiente si annulla — l'attention smette di imparare. La divisione riporta la varianza a 1. Derivazione completa in §3.3.2.

#### 3. `+ M` — la maschera causale

Un LLM generativo non deve poter "sbirciare il futuro": mentre predice il token 5 non può vedere il token 6. Si aggiunge una matrice triangolare con `−∞` sopra la diagonale:


| | the | cat | sat | on |
| --- | :---: | :---: | :---: | :---: |
| **the** | 0 | −∞ | −∞ | −∞ |
| **cat** | 0 | 0 | −∞ | −∞ |
| **sat** | 0 | 0 | 0 | −∞ |
| **on** | 0 | 0 | 0 | 0 |
`visibile` · `mascherato`



Dopo la softmax, `−∞` diventa peso esattamente 0.

**Perché è geniale.** Permette di calcolare **tutte le posizioni in parallelo** in un unico passaggio, mantenendo il compito onesto: la posizione 1 predice il token 2, la 2 predice il 3, e così via — T esempi di addestramento da una sola sequenza. È la ragione principale per cui i Transformer si addestrano ordini di grandezza più in fretta delle RNN, che devono procedere un passo alla volta.

#### 4. `softmax(...)` — da punteggi a pesi

$$\text{softmax}(z_i) = \frac{e^{z_i}}{\sum_j e^{z_j}}$$

Trasforma i punteggi in una distribuzione di probabilità. Tre proprietà che servono tutte:

1. **Non negatività + somma 1** → l'output è una combinazione *convessa* dei Value, quindi resta nella stessa scala
2. **Differenziabile ovunque**, a differenza di un max secco
3. **Invarianza per traslazione**: `softmax(z + c) = softmax(z)`. È ciò che permette il trucco di stabilità numerica — si sottrae il massimo prima di esponenziare, così non c'è mai overflow

#### 5. `... V` — la raccolta

Media pesata dei Value usando quei pesi. Il risultato è il nuovo vettore del token, arricchito con l'informazione dei token rilevanti.

> **In sintesi:** ogni token chiede "cosa mi serve sapere?", confronta la domanda con quello che ogni altro token offre, e mescola le informazioni in proporzione alla rilevanza.

### Multi-head attention

Un solo meccanismo di attention cattura un tipo di relazione. Ma una frase ha relazioni simultanee su piani diversi: sintattica, di coreferenza, semantica, morfologica.

Soluzione: eseguire **h attention in parallelo** (le *teste*), ciascuna con proprie matrici e dimensione ridotta `d_k = d/h`. Poi concatenare e proiettare:

$$\text{MHA}(X) = \text{Concat}(\text{head}_1, \dots, \text{head}_h) \, W_O$$

Il costo computazionale totale resta simile a una singola testa a piena dimensione, ma il modello guadagna **più prospettive indipendenti** sulla stessa sequenza.

Studi di interpretabilità hanno trovato teste con ruoli sorprendentemente specifici: una segue le dipendenze soggetto-verbo, un'altra collega i pronomi ai referenti, un'altra ancora ("induction head") riconosce pattern ripetuti e li completa — meccanismo ritenuto centrale per l'apprendimento in-contesto.

#### Varianti moderne: MQA e GQA

Durante la generazione, le Key e i Value dei token già processati vengono conservati in memoria (la **KV cache**, §5.2). Con molte teste, questa cache diventa il collo di bottiglia.

- **MQA** (*Multi-Query Attention*): tutte le teste condividono un'unica coppia K/V. Cache minima, ma qualche perdita di qualità.
- **GQA** (*Grouped-Query Attention*): compromesso — gruppi di teste condividono K/V. È la scelta standard nei modelli recenti.

**Perché GQA funziona** senza perdere quasi nulla: le teste dello stesso strato imparano pattern di rilevanza *correlati*, e il rango effettivo delle matrici K/V è molto inferiore al numero di teste. Condividerle rimuove ridondanza più che informazione. Le Query restano invece tutte distinte, ed è lì che sta la specializzazione: la domanda è diversa, la biblioteca consultata è la stessa.

---

### ▸ Il nostro modello — self-attention

Con `d=4` e `h=2`, ogni testa lavora su `d_head = 2` dimensioni:


| | testa 0 | testa 1 |
| --- | :---: | :---: |
| dimensioni | [0, 1] | [2, 3] |
| cattura | animale · azione | cibo · morfologia |
| tipo di domanda | «chi fa cosa» | «di cosa si parla» |

> 💡 Con d=4 e h=2, ogni testa lavora su d_head = 2 dimensioni. Il costo totale è lo stesso di una testa piena, ma il modello guadagna prospettive indipendenti.



Nel modello giocattolo `W_Q = W_K = W_V = I` (identità) per tenere i conti leggibili. In un modello vero sono matrici dense apprese, ed è proprio lì che sta l'intelligenza del meccanismo: decidono *cosa* ciascun token cerca e offre.

#### I punteggi

Calcoliamo la riga di **`␣bev`** (posizione 4), quella che deve predire il token successivo. Testa 0, dimensioni 0-1:


| | |
| --- | ---: |
| _q(␣bev) = [0.812, −0.437]  —  prodotti scalari contro ogni key_ | |
| contro `⟨bos⟩`  [0.000, 0.000] | `0.000` |
| contro il     [0.024, 0.222] | `−0.078` |
| contro ␣gatt  [−0.284, 0.860] | `−0.606` |
| contro o      [0.000, 0.000] | `0.000` |
| contro ␣bev   [0.812, −0.437] | `0.850` |
| _divisi per √d_k = √2 = 1.414_ | |
| [0.000, −0.055, −0.428, 0.000, 0.601] |  |



#### La maschera

`␣bev` è in posizione 4, quindi vede tutto ciò che lo precede. Ma `<bos>` in posizione 0 non deve vedere nulla dopo di sé:


| | `⟨bos⟩` | il | ␣gatt | o | ␣bev |
| --- | :---: | :---: | :---: | :---: | :---: |
| **`⟨bos⟩`** | 0.000 | −∞ | −∞ | −∞ | −∞ |
| **il** | · | · | −∞ | −∞ | −∞ |
| **␣gatt** | · | · | · | −∞ | −∞ |
| **o** | · | · | · | · | −∞ |
| **␣bev** | 0.000 | -0.055 | -0.428 | 0.000 | 0.601 |

_ogni riga vede solo sé stessa e ciò che la precede_
`visibile` · `mascherato (−∞)`

> 💡 La maschera causale permette di calcolare **tutte** le posizioni in parallelo mantenendo il compito onesto: 5 esempi di addestramento da una sola sequenza.



#### Softmax


| | |
| --- | ---: |
| e^0.000 | `1.000` |
| e^−0.055 | `0.947` |
| e^−0.428 | `0.651` |
| e^0.000 | `1.000` |
| e^0.601 | `1.824` |
| **somma** | **5.422** |
| | valore | |
| --- | ---: | :--- |
| `⟨bos⟩` | `0.184` | `██████░░░░░░░░`  |
| il | `0.175` | `██████░░░░░░░░`  |
| ␣gatt | `0.120` | `████░░░░░░░░░░`  |
| o | `0.184` | `██████░░░░░░░░`  |
| ␣bev | `0.336` | `████████████░░`  |

somma dei pesi = 1.000 ✓




![Il token 'beve' distribuisce la sua attenzione: quasi metà su sé stesso, il resto sul soggetto e sull'articolo.](../assets/diagrams/pesi-attention.svg)

*Il token "beve" distribuisce la sua attenzione: quasi metà su sé stesso, il resto sul soggetto e sull'articolo.*


**Testa 1** (dim 2-3, "cibo e morfologia"), stessa procedura:


| | valore | |
| --- | ---: | :--- |
| `⟨bos⟩` | `0.199` | `███████░░░░░░░`  |
| il | `0.198` | `███████░░░░░░░`  |
| ␣gatt | `0.198` | `███████░░░░░░░`  |
| o | `0.190` | `███████░░░░░░░`  |
| ␣bev | `0.214` | `███████░░░░░░░`  |

> 💡 **Testa 1**: distribuzione quasi uniforme. Su queste dimensioni ␣bev non trova nulla di rilevante. Le due teste si comportano diversamente sullo stesso input — esattamente il loro scopo.



Distribuzione quasi **uniforme**: su queste dimensioni `␣bev` non trova nulla di particolarmente rilevante. Le due teste si comportano in modo diverso sullo stesso input — esattamente il loro scopo.

> **Attention sink.** Nota che `<bos>` riceve peso non trascurabile (0.184 e 0.199) pur avendo vettore nullo. Non è un caso: la softmax **deve** distribuire massa totale 1, e quando una testa non trova nulla di rilevante deve scaricare quel peso da qualche parte. Nei modelli reali il primo token diventa una "discarica" di attenzione, con conseguenze pratiche sullo streaming (§6.1).

#### La raccolta dei Value


| | |
| --- | ---: |
| _media pesata dei Value, testa 0 (dimensioni 0-1)_ | |
| 0.184·v[`⟨bos⟩`] + 0.175·v[il] + 0.120·v[␣gatt] + 0.184·v[o] + 0.336·v[␣bev] |  |
| dim0 = 0.184(0.0) + 0.175(0.2) + 0.120(0.9) + 0.184(0.0) + 0.336(−0.2) | `0.076` |
| dim1 = 0.184(0.0) + 0.175(0.1) + 0.120(−0.1) + 0.184(0.0) + 0.336(0.9) | `0.308` |



Concatenando le due teste:


```
attn_out[␣bev] = [0.076, 0.308 | 0.064, 0.289]
                  └─ testa 0 ─┘ └─ testa 1 ─┘
```

> 💡 Le uscite delle due teste vengono concatenate per riformare un vettore di dimensione d = 4.



#### Il momento chiave


|  | dim0 | dim1 | dim2 | dim3 |
| --- | ---: | ---: | ---: | ---: |
| prima (post-RoPE) | 0.812 | -0.437 | 0.315 | 0.025 |
| **contributo attn** | 0.076 | 0.308 | 0.064 | 0.289 |

> 💡 Il contributo dell'attention porta un pezzo di **␣gatt** e di **il** dentro la rappresentazione di **␣bev**. L'informazione ha attraversato le posizioni.



Il contributo dell'attention porta un pezzo di `␣gatt` e di `il` dentro la rappresentazione di `␣bev`. **L'informazione ha attraversato le posizioni.** Il vettore non rappresenta più il verbo in astratto, ma *"radice di bere, con un soggetto animale davanti"*.

---
