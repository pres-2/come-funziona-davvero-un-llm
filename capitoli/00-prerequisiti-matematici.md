[← Indice](../README.md)

---

# Parte 0 — Prerequisiti matematici

## 0. Prerequisiti matematici

Il resto della guida usa vettori, derivate e probabilità come strumenti quotidiani. Se questi concetti ti sono già familiari, salta pure alla sezione 1. Se invece vuoi partire davvero da zero, questi tre blocchi bastano per seguire ogni formula del resto del testo — non serve altro.

Non c'è nulla da "credere sulla fiducia": ogni idea qui sotto viene mostrata con un esempio numerico piccolo, verificabile a mano. Chiude la Parte una tabella di consultazione rapida (§0.4) con tutti i simboli che ricorrono nella guida.

---

### 0.1 Vettori e matrici

#### Un vettore è solo una lista di numeri

Quando nel capitolo 2.4 scriviamo che il token `␣gatt` ha embedding `[0.9, -0.1, 0.0, 0.1]`, stiamo semplicemente dicendo: *"associamo a questo token quattro numeri, in un ordine fissato"*. Questo è un vettore.

Due modi di vederlo, entrambi utili:

- **come lista** — comodo per fare calcoli
- **come freccia** nello spazio, dall'origine fino al punto indicato dalle coordinate — comodo per l'intuizione geometrica

Con 4 numeri non possiamo disegnare la freccia (servirebbe un foglio a 4 dimensioni), ma con 2 sì, e l'intuizione che costruiamo qui si trasferisce identica a qualunque numero di dimensioni.

#### Sommare due vettori

Si sommano le componenti una per una:


| | |
| --- | ---: |
| a = (2, 1) |  |
| b = (1, 3) |  |
| a + b = (2+1, 1+3) | **(3, 4)** |

> 💡 Sommare due vettori: si sommano le componenti una per una. Geometricamente: metti la coda di b sulla punta di a, il risultato va dall'origine alla nuova punta.



Geometricamente: metti la coda della seconda freccia sulla punta della prima; il risultato va dall'origine alla nuova punta. È esattamente l'operazione che useremo per **sommare due embedding**, o per il **residuo** del capitolo 2.7 (`x + F(x)`).

#### Il prodotto scalare

L'operazione più importante di tutta la guida. Dati due vettori della stessa lunghezza, si moltiplicano le componenti corrispondenti e si sommano i risultati:

$$\mathbf{a} \cdot \mathbf{b} = \sum_i a_i b_i$$

Due casi che ne rivelano il significato geometrico:


| | |
| --- | ---: |
| a = (2, 0),   b = (0, 3) |  |
| a · b = (2)(0) + (0)(3) | **0** |
| _prodotto scalare zero  ⇔  vettori **ortogonali** (ad angolo retto)_ | |




| | |
| --- | ---: |
| a = (4, 3),   b = (1, 0)   (b lungo 1, sull'asse x) |  |
| a · b = (4)(1) + (3)(0) | **4** |
| _e 4 è esattamente la componente x di a: il prodotto scalare con un vettore di lunghezza 1 «legge» quanto a punta in quella direzione_ | |
| | |
| --- | ---: |
| cos(angolo) = a·b / (\|a\|\|b\|) | 4 / (5 × 1) = 0.8 |
| angolo | ≈ 36.9° |

> 💡 Il prodotto scalare misura quanto due vettori puntano nella stessa direzione: massimo se paralleli, zero se ortogonali, negativo se opposti. È esattamente la similarità coseno usata nel capitolo 2.4.




![Il vettore a = (4, 3) come freccia dall’origine. Il prodotto scalare a·b misura quanto a si proietta lungo la direzione di b — qui b ha lunghezza 1, quindi la proiezione (tratteggiata) si legge dirett](../assets/diagrams/vettori-2d.svg)

*Il vettore a = (4, 3) come freccia dall’origine. Il prodotto scalare a·b misura quanto a si proietta lungo la direzione di b — qui b ha lunghezza 1, quindi la proiezione (tratteggiata) si legge direttamente: 4.*


> **Perché conta così tanto.** Il prodotto scalare è un modo per chiedere *"quanto questi due vettori puntano nella stessa direzione?"*. È esattamente la domanda che l'attention pone in continuazione (§2.6: *"quanto la mia query assomiglia a questa key?"*), ed è alla base della similarità coseno con cui misuriamo la vicinanza semantica fra token (§2.4).

#### La norma

La lunghezza di un vettore — quanto è "grande":

$$\|\mathbf{a}\| = \sqrt{\mathbf{a} \cdot \mathbf{a}} = \sqrt{\sum_i a_i^2}$$


| | |
| --- | ---: |
| a = (3, 4) |  |
| a · a = 3² + 4² | `25` |
| \|a\| = √25 | **5** |

> 💡 La norma è la lunghezza del vettore: la radice quadrata della somma dei quadrati delle componenti. È il building block di RMSNorm (§2.7).



Questa è la stessa radice quadrata che compare in RMSNorm (§2.7): normalizzare un vettore significa dividerlo per una misura della sua lunghezza.

#### Le matrici: tabelle di numeri che trasformano vettori

Una matrice è una griglia di numeri. Ma il modo più utile di pensarla, per questa guida, è come **una macchina che trasforma vettori in altri vettori**.


```
M = [ 2  0 ]      v = (1, 1)      M·v = (2, 3)
    [ 0  3 ]
```

| componente | calcolo | risultato |
| --- | --- | ---: |
| 0 | (2)(1) + (0)(1) | `2` |
| 1 | (0)(1) + (3)(1) | `3` |

> 💡 Ogni componente del risultato è il prodotto scalare fra una riga di M e il vettore. Questa matrice M «allunga» lo spazio: raddoppia la prima direzione, la triplica sulla seconda — è una trasformazione.



Ogni componente del risultato è un prodotto scalare fra una riga della matrice e il vettore. Nell'esempio sopra, la matrice `M` allunga lo spazio: raddoppia la prima direzione e la triplica sulla seconda.

**Perché questo è il cuore dei Transformer.** Quando nel capitolo 2.6 scriviamo `Q = X W_Q`, stiamo dicendo: *"applica questa trasformazione a ogni riga (ogni token) della matrice X"*. Moltiplicare una matrice per un'altra significa applicare la stessa trasformazione a tutte le righe insieme, in un colpo solo:


**X** _[T, d]_ → **× W_Q** → **Q** _[T, d]_

> 💡 Nel capitolo 2.6, `Q = X W_Q` è esattamente questo: ogni riga (token) di X viene trasformata dalla stessa matrice W_Q. Moltiplicare una matrice per un'altra applica la trasformazione a **ogni riga insieme**.



Tenendo a mente questa immagine — una matrice come "macchina che trasforma frecce" — ogni formula della guida che coinvolge `W_Q`, `W_K`, `W_V`, `W_up`, `W_down` diventa leggibile: sono tutte trasformazioni apprese, applicate agli stessi vettori che abbiamo appena imparato a sommare e confrontare.

---

### 0.2 Derivate, gradiente, regola della catena

#### La derivata: quanto cambia l'output se muovo un po' l'input

Immagina di misurare quanto cambia una funzione quando sposti di pochissimo il suo input. Questo rapporto — *variazione dell'output diviso variazione dell'input*, quando lo spostamento è piccolissimo — è la **derivata**.


| | |
| --- | ---: |
| f(x) = x²,   punto x = 3 |  |
| f(3) | `9` |
| f(3.001)  (x spostato di poco) | `9.006001` |
| variazione / spostamento  =  (9.006001 − 9) / 0.001 | `≈ 6.001` |
| formula esatta: f'(x) = 2x  →  f'(3) | **6** |

> 💡 La derivata è la pendenza della funzione in un punto: di quanto cambia l'output per un cambiamento infinitesimo dell'input. Muovendo x di poco, f cambia di circa 6 volte tanto.



**Perché serve nel machine learning.** Un modello ha milioni di pesi. La derivata della loss rispetto a un peso dice: *"se aumento leggermente questo peso, la loss sale o scende, e di quanto?"*. È la bussola che guida ogni aggiornamento durante l'addestramento (§2.12).

#### Il gradiente: la derivata quando ci sono più input

Quando una funzione dipende da più numeri contemporaneamente (come la loss, che dipende da milioni di pesi), non c'è più *una* derivata: ce n'è una per ciascun input, tenendo tutti gli altri fissi. L'insieme di tutte queste derivate parziali, messe in un vettore, è il **gradiente**.

$$\nabla L = \left(\frac{\partial L}{\partial w_1}, \frac{\partial L}{\partial w_2}, \dots, \frac{\partial L}{\partial w_n}\right)$$

Il gradiente ha una proprietà fondamentale: **punta nella direzione in cui la funzione cresce più velocemente**. Per minimizzare la loss, quindi, ci si muove nella direzione **opposta** al gradiente.


![La discesa del gradiente: a ogni passo ci si muove nella direzione opposta al gradiente (che punta in salita), verso il minimo della loss. Ogni pallino è un aggiornamento dei pesi.](../assets/diagrams/discesa-gradiente.svg)

*La discesa del gradiente: a ogni passo ci si muove nella direzione opposta al gradiente (che punta in salita), verso il minimo della loss. Ogni pallino è un aggiornamento dei pesi.*


Questa è, letteralmente, la discesa del gradiente (*gradient descent*): calcola il gradiente, fai un piccolo passo nella direzione opposta, ripeti. AdamW (§2.12, §3.3.4) è una versione più sofisticata di questa stessa idea.

#### La regola della catena: come si deriva una funzione composta

Cosa succede se una funzione è la composizione di due funzioni più semplici? Ad esempio, prima applichi `f`, poi applichi `g` al risultato.


**x** → **f(x) = x²** _f'(x) = 2x_ → **g(y) = y + 1** _g'(y) = 1_ → **h(x)**
| | |
| --- | ---: |
| _h(x) = g(f(x)) = x² + 1  —  la composizione delle due funzioni_ | |
| regola della catena: h'(x) = g'(f(x)) · f'(x) = 1 · 2x | `2x` |
| a x = 3: h'(3) = 2 × 3 | **6** |
| _verifica diretta: h(3)=10, h(3.001)=10.006001 → pendenza ≈ 6 ✓_ | |

> 💡 La derivata di una catena di funzioni è il **prodotto** delle derivate di ogni anello. Questa singola regola, applicata a centinaia di strati, è tutta la backpropagation (§3.3).



**La regola:** la derivata della composizione è il **prodotto** delle derivate dei singoli pezzi.

$$\frac{d}{dx}\,g(f(x)) = g'(f(x)) \cdot f'(x)$$

Questa è, da sola, l'intera idea dietro la **backpropagation**. Un LLM è una catena molto lunga di funzioni — embedding, poi attention, poi FFN, poi il blocco successivo, e così via per decine di strati. Per sapere come un peso nel primo strato influenza la loss finale, si applica la regola della catena ripetutamente, un anello alla volta, moltiplicando le derivate lungo tutto il percorso. Il capitolo 3.3 fa esattamente questo, esplicitamente, per ogni componente del Transformer.

#### La Jacobiana: quando anche l'output ha più componenti

Un caso in più, che serve per capire la softmax (§2.6, §3.3.1): cosa succede se la funzione prende più input **e** produce più output? Ad esempio la softmax prende un vettore di punteggi e restituisce un vettore di probabilità — non un singolo numero.

In questo caso la "derivata" diventa una **matrice**: una riga per ogni output, una colonna per ogni input. Si chiama **Jacobiana**, ed è semplicemente la tabella di tutte le derivate parziali possibili — quanto ciascun output cambia rispetto a ciascun input.


softmax su 2 soli input, entrambi 0: z = (0, 0) → p = (0.5, 0.5)
| | ∂z₁ | ∂z₂ |
| --- | :---: | :---: |
| **∂p₁** | 0.25 | −0.25 |
| **∂p₂** | −0.25 | 0.25 |

_formula: ∂p_i/∂z_j = p_i(δ_ij − p_j)_

> 💡 Quando una funzione ha **più input e più output**, la derivata diventa una matrice di tutte le derivate parziali: la Jacobiana. Qui l'elemento (i,j) dice quanto p_i cambia se muovo z_j.



Non serve altro per seguire le derivate del capitolo 3.3: sono tutte applicazioni di questi tre concetti — derivata, gradiente, regola della catena — con la Jacobiana che entra in gioco ogni volta che una trasformazione ha più output (softmax, attention, LayerNorm).

---

### 0.3 Probabilità e teoria dell'informazione

#### Una distribuzione di probabilità

Un LLM, alla fine di ogni passo, produce una distribuzione di probabilità sul vocabolario (§2.10): un numero per ciascun token possibile, tutti non-negativi, che sommano a 1. Non c'è altro da sapere per definirla: è un modo di assegnare "peso di credenza" a ciascun esito possibile.

#### La sorpresa di un evento

Un'idea semplice ma potente: un evento **atteso** (probabile) ci sorprende poco quando accade; un evento **raro** ci sorprende molto. Si formalizza così:

$$\text{sorpresa}(x) = -\log P(x)$$


| | |
| --- | ---: |
| evento quasi certo, p = 0.99 | −log₂(0.99) = 0.014 bit  poca sorpresa |
| evento raro, p = 0.01 | −log₂(0.01) = 6.644 bit  molta sorpresa |

> 💡 La «sorpresa» di un evento è −log(p): rara la sorpresa se l'evento era già atteso, grande se era improbabile. L'entropia è la sorpresa **media**, pesata dalla probabilità di ciascun esito.



Perché il logaritmo? Perché ha una proprietà comoda: la sorpresa di due eventi indipendenti che accadono insieme è la **somma** delle sorprese individuali (visto che la probabilità dei due eventi insieme è il *prodotto* delle probabilità, e il logaritmo trasforma prodotti in somme).

#### L'entropia: la sorpresa media

Se calcoli la sorpresa attesa di una distribuzione — la sorpresa di ogni esito, pesata per quanto è probabile che accada — ottieni l'**entropia**:

$$H(p) = -\sum_i p_i \log p_i$$


| distribuzione | H (bit) | |
| --- | ---: | --- |
| moneta equa [0.5, 0.5] | 1.00 | _1 bit: basta una domanda sì/no_ |
| dado a 6 facce [1/6, …] | 2.58 | _più esiti possibili → più incertezza_ |
| **quasi certa** [0.97, 0.01, 0.01, 0.01] | 0.24 | _un esito domina → poca sorpresa attesa_ |
| uniforme su 4 esiti [0.25×4] | 2.00 | _massima incertezza possibile su 4 esiti_ |

> 💡 L'entropia misura l'incertezza media di una distribuzione. Più è concentrata su pochi esiti, più è bassa; è massima quando tutti gli esiti sono equiprobabili.



**L'intuizione:** l'entropia misura quanto è "incerta" o "spalmata" una distribuzione. Una distribuzione concentrata su un solo esito ha entropia quasi zero (non c'è quasi incertezza). Una distribuzione uniforme su N esiti ha l'entropia massima possibile per quel numero di esiti.

Questa è esattamente l'idea dietro la **perplexity** del capitolo 2.12: `PPL = e^L` misura, in un certo senso, "fra quante opzioni equiprobabili il modello sta scegliendo in media".

#### Cross-entropy: la sorpresa secondo un modello che potrebbe sbagliare

L'entropia misura la sorpresa media usando le probabilità **vere**. Ma nel training, non abbiamo le probabilità vere: abbiamo un modello che le sta *stimando*, e vogliamo misurare quanto si sbaglia.

La **cross-entropy** fa esattamente questo: misura la sorpresa media usando le probabilità *vere* per pesare, ma le probabilità *stimate dal modello* per calcolare la sorpresa:

$$H(p, q) = -\sum_i p_i \log q_i$$

dove `p` è la distribuzione vera (nel training, tipicamente un "one-hot": il token corretto ha probabilità 1, tutti gli altri 0) e `q` è quella predetta dal modello.


| | |
| --- | ---: |
| _target vero: one-hot su «A»    p = [1, 0, 0]_ | |
| _il modello predice:    q = [0.7, 0.2, 0.1]_ | |
| cross-entropy = −log(0.7) | `0.357` |
| _poiché il target è certo (H(p)=0), qui cross-entropy e KL divergence coincidono_ | |

caso generale, due distribuzioni non degeneri (rilevante per RLHF, §4.1):
| | |
| --- | ---: |
| _p (riferimento) = [0.5, 0.3, 0.2]    q (policy nuova) = [0.7, 0.2, 0.1]_ | |
| KL(p ‖ q) = Σ p·log(p/q) | `0.092` |
| KL(q ‖ p) = Σ q·log(q/p) | `0.085` |
| _**non sono uguali**: la KL divergence non è simmetrica, misura quanto è «sorprendente» q partendo da p, non il contrario_ | |

> 💡 Cross-entropy = entropia del target + KL divergence fra target e predizione. Quando il target è una certezza (come nella nostra loss di training), l'entropia è zero e i due coincidono: è per questo che nel resto della guida si parla sempre e solo di cross-entropy.



#### KL divergence: quanto due distribuzioni sono diverse

Un'ultima quantità, che tornerà nel capitolo 4.1 (RLHF): la **KL divergence** misura quanto una distribuzione `q` si discosta da un'altra `p`:

$$D_{KL}(p \| q) = \sum_i p_i \log \frac{p_i}{q_i} = H(p, q) - H(p)$$

In parole: *cross-entropy meno entropia*. Se `p` è già certa (come il nostro target one-hot), `H(p) = 0`, e cross-entropy e KL divergence coincidono — motivo per cui nel training di un LLM si parla sempre di "cross-entropy loss" e mai esplicitamente di KL.

Ma quando **entrambe** le distribuzioni sono incerte — per esempio, la policy di un modello durante l'allineamento (§4.1) confrontata con la sua versione di riferimento — la KL divergence diventa lo strumento giusto: misura quanto ci si è allontanati dal punto di partenza, ed è **asimmetrica** (allontanarsi in un verso non "costa" come allontanarsi nell'altro), come mostra l'esempio sopra.

---

### 0.4 Notazione usata nella guida

I tre blocchi precedenti bastano per seguire ogni formula della guida; questa sezione è solo un punto di consultazione rapida per ritrovare un simbolo incontrato capitoli fa, senza dover risalire alla sua definizione originale.

**Dimensioni e conteggi**

| Simbolo | Significato | Prima comparsa |
| --- | --- | --- |
| `d_model` (o `d`) | dimensione del vettore che rappresenta ogni token lungo tutto il modello | §2.4 |
| `d_k`, `d_head` | dimensione dei vettori Query/Key/Value dentro una singola testa di attention | §2.6 |
| `T` | lunghezza della sequenza (numero di token processati insieme) | §2.6 |
| `V` | dimensione del vocabolario (numero di token possibili) | §2.3 |
| `L` | numero di strati (blocchi Transformer) impilati | §2.9 |
| `N` | numero di parametri del modello | §2.2 |
| `D` | numero di token nel dataset di addestramento | §2.2 |
| `C` | calcolo totale di addestramento, in FLOP (`C ≈ 6ND`) | §3.2 |
| `r` | rango di una correzione a basso rango (LoRA e varianti) | §1.6 |

**Operazioni**

| Simbolo | Significato | Prima comparsa |
| --- | --- | --- |
| `a · b` | prodotto scalare fra due vettori | §0.1 |
| `‖a‖` | norma (lunghezza) di un vettore | §0.1 |
| `⊙` | prodotto elemento-per-elemento (Hadamard) fra due vettori/matrici della stessa forma | §2.8 |
| `∇L` | gradiente della loss rispetto ai suoi parametri | §0.2 |
| `∂y/∂x` | derivata parziale (o Jacobiana, se `y` ha più componenti) | §0.2 |
| `ρ(J)` | raggio spettrale di una matrice Jacobiana (il modulo del suo autovalore più grande) | §3.3.3 |

**Probabilità e training**

| Simbolo | Significato | Prima comparsa |
| --- | --- | --- |
| `P(x)`, `p`, `q` | distribuzioni di probabilità (vera/target, o predetta dal modello) | §0.3 |
| `H(p)` | entropia di una distribuzione | §0.3 |
| `H(p,q)` | cross-entropy fra due distribuzioni (la loss di training) | §0.3, §2.12 |
| `D_KL(p‖q)` | KL divergence, quanto `q` si discosta da `p` | §0.3, §4.1 |
| `θ` | l'insieme di tutti i pesi allenabili del modello | §2.12 |
| `τ` | temperatura (softmax/campionamento, o loss contrastiva InfoNCE) | §2.11, §7.1.1 |
| `E[·]` | valore atteso (media pesata per la probabilità) | §0.3 |

> 💡 La colonna "Prima comparsa" indica dove il simbolo è introdotto per esteso con la sua motivazione — questa tabella serve solo a ritrovarlo rapidamente, non a sostituire quella spiegazione.

---

Con questi quattro blocchi — vettori e matrici, derivate e gradiente, probabilità ed entropia, e la notazione di riferimento — hai tutto lo strumentario per seguire ogni formula della guida, comprese le derivazioni più dense del capitolo 3.3. Da qui si parte con il primo pezzo vero e proprio di un LLM: come si trasforma il testo in numeri.

---
