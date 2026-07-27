[← Indice](../README.md)

---

# Parte 1 — Le basi delle reti neurali

Prima di entrare nel Transformer vero e proprio, questa Parte copre le basi di **qualunque** rete neurale: cos'è un neurone artificiale, come si mettono in strati, perché serve una non-linearità, come si allenano (discesa del gradiente e backpropagation), e cos'è il fine-tuning. Sono le fondamenta su cui poggia tutto il resto della guida — il Transformer (Parte 2 in poi) è "solo" un'architettura particolare di rete neurale, con scelte specifiche su come collegare i neuroni fra loro.

A differenza del resto della guida, qui non usiamo ancora il modello giocattolo a 12 token (che richiede prima tokenizzazione ed embedding, introdotti in Parte 2): gli esempi di questa Parte sono reti minuscole autosufficienti, con 1-2 neuroni, scelte apposta per essere seguibili a mano.

**Come leggere §1.1-§1.3.** Non sono tre argomenti isolati: sono la stessa sfida — un piccolo compito che un neurone da solo non sa risolvere — affrontata un pezzo alla volta. Ogni volta che il pezzo attuale si scontra con un limite, il capitolo introduce esattamente il building block che serve a superarlo, e solo quello: prima un neurone singolo (e il muro contro cui sbatte), poi più neuroni in uno strato (perché un muro si supera con più rette), poi l'attivazione non lineare (perché senza, anche più strati non bastano). §1.4-§1.6 spiegano invece *come si trovano* pesi così, invece di scriverli a mano.

**In questo file:**

- [1.1 Il neurone artificiale](#11-il-neurone-artificiale)
- [1.2 Una rete a strati: il forward pass](#12-una-rete-a-strati-il-forward-pass)
- [1.3 Funzioni di attivazione](#13-funzioni-di-attivazione)
- [1.4 Discesa del gradiente su un esempio minimo](#14-discesa-del-gradiente-su-un-esempio-minimo)
- [1.5 Backpropagation, la derivazione generale](#15-backpropagation-la-derivazione-generale)
- [1.6 Fine-tuning: cos'è e perché serve (LoRA/PEFT)](#16-fine-tuning-cosè-e-perché-serve-lorapeft)

---

## 1.1 Il neurone artificiale

Un neurone artificiale fa tre cose, in ordine:

1. **Pesa** ogni input secondo quanto conta (un prodotto scalare — vedi §0.1)
2. **Somma** un termine costante, il *bias*
3. **Passa** il risultato attraverso una funzione non lineare, l'*attivazione*

$$y = f(\mathbf{w} \cdot \mathbf{x} + b)$$

dove `x` è il vettore di input, `w` il vettore di pesi (uno per ogni input), `b` il bias, `f` l'attivazione. Il prodotto scalare `w · x` è esattamente l'operazione introdotta in §0.1: misura quanto l'input assomiglia al pattern che il neurone ha imparato a riconoscere nei suoi pesi.

**Perché questa forma e non un'altra.** Il neurone deve poter dare più importanza ad alcuni input che ad altri (da qui i pesi, appresi durante l'addestramento), deve poter "spostare" la soglia di attivazione indipendentemente dagli input (da qui il bias), e deve introdurre non-linearità — il motivo è in §1.3.

### ▸ Esempio minimo

Un neurone con due input, pesi `w = (0.5, -0.2)`, bias `b = 0.1`, attivazione sigmoide (`σ(z) = 1/(1+e^{-z})`):

| | |
| --- | ---: |
| x = (2.0, 3.0) | |
| z = w·x + b = (0.5)(2.0) + (-0.2)(3.0) + 0.1 | `0.500` |
| y = σ(z) = 1/(1+e^-0.5) | **0.6225** |

> 💡 Il neurone ha "letto" l'input, gli ha assegnato un punteggio (`z = 0.5`) pesando la prima componente positivamente e la seconda negativamente, poi ha schiacciato il punteggio in `(0,1)` con la sigmoide: `0.6225`, un valore che si può interpretare come un grado di attivazione.

Questo è **esattamente** il conto che rifaremo, su scala enormemente più grande, in ogni proiezione lineare del Transformer (`Q = X W_Q`, il feed-forward in §2.8, il router MoE): la matematica di fondo non cambia, cambiano solo le dimensioni e cosa il neurone impara a riconoscere.


![Un neurone artificiale: pesa gli input, li somma con un bias, schiaccia il risultato con un'attivazione non lineare.](../assets/diagrams/neurone-singolo.svg)

*Le tre operazioni in sequenza, con i numeri dell'esempio sopra: `z = 0.5` dopo pesatura e somma, `y = 0.6225` dopo la sigmoide.*


### La sfida che useremo in questo capitolo: XOR

Un compito minuscolo, con due input binari (0 o 1) e un output binario:

| x₁ | x₂ | output voluto |
| :---: | :---: | :---: |
| 0 | 0 | 0 |
| 1 | 0 | 1 |
| 0 | 1 | 1 |
| 1 | 1 | 0 |

In parole: *"1 se i due input sono diversi, 0 se sono uguali"* — la funzione logica **XOR** (or-esclusivo). È il più piccolo esempio possibile di un compito che, come vedremo fra un attimo, un singolo neurone **non può risolvere**, qualunque siano i suoi pesi. Lo useremo come banco di prova per il resto del capitolo: ogni volta che un pezzo si rivelerà insufficiente, il pezzo successivo esisterà per superare esattamente quel limite.

### Un neurone singolo non basta

Un neurone traccia un confine fra due regioni tramite l'equazione `z = w₁x₁ + w₂x₂ + b = 0`: una **retta** nel piano `(x₁,x₂)` (l'attivazione non cambia questo fatto, perché è monotona — schiaccia i valori ma non cambia da che parte della retta cade un punto). La domanda è: esiste una retta che lascia `(0,0)` e `(1,1)` da un lato, e `(1,0)` e `(0,1)` dall'altro?

**No — e si può dimostrare, non solo constatare.** Supponiamo che pesi `w₁, w₂, b` esistano tali che `z<0` classifichi come `0` e `z>0` come `1`. Dai quattro casi:

$$b < 0 \quad\text{(da } (0,0)\to 0\text{)}, \qquad w_1+b > 0, \quad w_2+b > 0 \quad\text{(da } (1,0),(0,1)\to 1\text{)}$$

Sommando le ultime due: `w₁+w₂+2b > 0`, cioè `w₁+w₂ > -2b`. Ma dal quarto caso (`(1,1)→0`): `w₁+w₂+b < 0`, cioè `w₁+w₂ < -b`. Le due condizioni insieme richiedono `-2b < w₁+w₂ < -b`, il che è possibile solo se `-2b < -b`, cioè solo se `b > 0` — in contraddizione diretta con `b < 0` del primo caso. **Nessun valore di `w₁, w₂, b` soddisfa tutti e quattro i vincoli contemporaneamente.**

**▸ Verifica con un tentativo concreto.** Pesi "ragionevoli" `w = (0.6, 0.6)`, `b = -0.3` (che assomiglia a un OR: si attiva se almeno un input è 1):

| x₁ | x₂ | z | y = σ(z) | target | |
| :---: | :---: | ---: | ---: | :---: | --- |
| 0 | 0 | -0.30 | 0.4256 | 0 | ✓ (y<0.5) |
| 1 | 0 | +0.30 | 0.5744 | 1 | ✓ |
| 0 | 1 | +0.30 | 0.5744 | 1 | ✓ |
| 1 | 1 | +0.90 | 0.7109 | 0 | **✗ dovrebbe essere <0.5** |

Il neurone prende 3 casi su 4 — ma sbaglia sempre l'ultimo, qualunque aggiustamento si provi a fare ai pesi (è esattamente ciò che la dimostrazione sopra esclude in generale). **Serve qualcosa in più.**

---

## 1.2 Una rete a strati: il forward pass

Il muro di §1.1: un singolo neurone traccia **una sola retta**, e XOR ne richiede almeno due (una per isolare ciascuna coppia di punti). La soluzione è meccanica: si mettono **più neuroni in parallelo** (uno *strato*), ciascuno libero di imparare una propria retta, e poi si combinano i loro risultati con un neurone successivo — eventualmente impilando **più strati in sequenza**, dove l'output di uno strato diventa l'input del successivo.

$$\mathbf{h} = f(W_1 \mathbf{x} + \mathbf{b}_1), \qquad y = f(\mathbf{w}_2 \cdot \mathbf{h} + b_2)$$

`W_1` è ora una **matrice** (una riga di pesi per ogni neurone dello strato nascosto): applicarla a `x` è la trasformazione "matrice come macchina che agisce su vettori" vista in §0.1. Calcolare l'output data una rete e un input si chiama **forward pass**.

### ▸ Esempio: 2 input → 2 neuroni nascosti → 1 output


![Rete a due strati: due input si collegano a due neuroni nascosti (sigmoide), che si combinano in un unico output (sigmoide). Ogni arco è pesato; ogni neurone ha un proprio bias.](../assets/diagrams/rete-2-2-1.svg)

*La stessa rete, con pesi e bias dell'esempio numerico sotto: 4 pesi fra input e strato nascosto, 2 pesi fra strato nascosto e uscita, un bias per ciascuno dei tre neuroni computanti.*


Pesi e bias:

| | w (input→h1) | w (input→h2) | b |
| --- | --- | --- | ---: |
| h1 | 0.5, -0.2 | | 0.1 |
| h2 | 0.3, 0.8 | | -0.1 |
| o (da h1,h2) | 0.6, -0.4 | | 0.2 |

Con input `x = (2.0, 3.0)`:

| | calcolo | risultato |
| --- | --- | ---: |
| h1_pre = (0.5)(2.0) + (-0.2)(3.0) + 0.1 | | `0.500` |
| h1 = σ(h1_pre) | | **0.6225** |
| h2_pre = (0.3)(2.0) + (0.8)(3.0) + (-0.1) | | `2.900` |
| h2 = σ(h2_pre) | | **0.9478** |
| o_pre = (0.6)(0.6225) + (-0.4)(0.9478) + 0.2 | | `0.194` |
| o = σ(o_pre) | | **0.5484** |

> 💡 Il forward pass è solo una catena di "pesa, somma, schiaccia" ripetuta strato per strato. Uno strato di un Transformer moderno fa la stessa cosa con migliaia di neuroni per strato e decine di strati — la meccanica di base è identica.

Questa è la stessa struttura del blocco Transformer completo (§2.9): input → trasformazioni successive → output, ciascuna trasformazione fatta di pesi appresi. Lì gli "strati" si chiamano attention e feed-forward invece di semplici strati densi, ma il principio — comporre trasformazioni semplici per costruirne una complessa — è lo stesso.

### ▸ La sfida XOR, risolta

Due neuroni nascosti, ciascuno con la propria retta: `h₁` riconosce "almeno un input è 1" (un OR), `h₂` riconosce "non sono entrambi 1" (un NAND). Il neurone di uscita riconosce "sia `h₁` sia `h₂` sono veri" (un AND fra i due) — e la combinazione **AND(OR, NAND)** è, punto per punto, esattamente XOR:

| | `w` (input→h1) | `w` (input→h2) | `b` |
| --- | --- | --- | ---: |
| h1 (OR) | 10, 10 | | -5 |
| h2 (NAND) | | -10, -10 | 15 |
| o (AND di h1,h2) | 10, 10 (pesi da h1,h2) | | -15 |

| x₁ | x₂ | h1 = σ(10x₁+10x₂-5) | h2 = σ(-10x₁-10x₂+15) | o = σ(10h1+10h2-15) | target |
| :---: | :---: | ---: | ---: | ---: | :---: |
| 0 | 0 | 0.0067 | 1.0000 | 0.0072 | 0 ✓ |
| 1 | 0 | 0.9933 | 0.9933 | 0.9924 | 1 ✓ |
| 0 | 1 | 0.9933 | 0.9933 | 0.9924 | 1 ✓ |
| 1 | 1 | 1.0000 | 0.0067 | 0.0072 | 0 ✓ |

Tutti e quattro corretti, con margine netto (`y` sempre sotto 0.01 o sopra 0.99). Questi pesi non vengono da un training: sono stati **scelti a mano** sfruttando la struttura logica del problema (OR/NAND/AND) — §1.4-§1.5 mostrano come li si troverebbe automaticamente, per un problema dove l'intuizione umana non basta a indovinarli.


![Perché serve più di una retta: a sinistra nessuna retta separa i punti XOR; a destra due rette (una per neurone nascosto) creano una banda che isola esattamente i due casi "diversi".](../assets/diagrams/xor-rette.svg)

*A sinistra, il tentativo a neurone singolo di §1.1: qualunque retta lascia sempre un punto dalla parte sbagliata. A destra, le due rette di `h1` e `h2`: la banda fra loro contiene esattamente `(1,0)` e `(0,1)`.*


---

## 1.3 Funzioni di attivazione

### Perché servono

Senza attivazione (o con un'attivazione lineare `f(z)=z`), impilare strati non serve a nulla: la composizione di trasformazioni lineari è ancora una trasformazione lineare.

$$y = W_2(W_1 x) = (W_2 W_1) x = W' x$$

Due strati lineari collassano in un unico strato equivalente `W' = W_2 W_1`: una rete profonda "lineare" ha la stessa capacità espressiva di una a un solo strato, qualunque sia la sua profondità. La non-linearità è ciò che rende ogni strato aggiuntivo effettivamente più espressivo del precedente.

**▸ Verifica sulla nostra rete XOR.** Prendiamo esattamente i pesi che in §1.2 risolvevano XOR, ma **togliamo la sigmoide** dallo strato nascosto (`h = W_1 x + b_1`, lineare, invece di `h = σ(W_1 x + b_1)`):

| x₁ | x₂ | o (con σ, da §1.2) | o (senza σ, lineare) | target |
| :---: | :---: | ---: | ---: | :---: |
| 0 | 0 | 0.0072 | 85.00 | 0 |
| 1 | 0 | 0.9924 | 85.00 | 1 |
| 0 | 1 | 0.9924 | 85.00 | 1 |
| 1 | 1 | 0.0072 | 85.00 | 0 |

Senza attivazione, l'uscita è **identica per tutti e quattro gli input** — la rete non riesce nemmeno a distinguerli, figuriamoci a classificarli. Il motivo è esattamente `W' = W_2 W_1` di sopra: moltiplicando le matrici (`W_2 = [10, 10]`, `W_1` con righe `[10,10]` e `[-10,-10]`), il peso effettivo su `x` diventa `10·10 + 10·(-10) = 0` su entrambe le componenti — le due righe di `W_1`, opposte l'una all'altra, si **cancellano esattamente** una volta ricombinate linearmente. Con la sigmoide di mezzo questa cancellazione non può succedere, perché `σ` non è lineare: è esattamente il pezzo che rompe la collassabilità e rende utile avere due neuroni invece di uno.

### Le funzioni più comuni

| Funzione | Formula | Range | Nota |
| --- | --- | --- | --- |
| Sigmoide | `σ(z) = 1/(1+e^-z)` | (0, 1) | storica, usata per probabilità/gate; satura ai due estremi (§3.3.3 mostra perché la saturazione è un problema per il gradiente) |
| Tanh | `tanh(z)` | (-1, 1) | come la sigmoide ma centrata in 0 |
| ReLU | `max(0, z)` | [0, ∞) | non satura per z>0, economica da calcolare; oggi la base delle varianti usate nei Transformer (SwiGLU, §2.8, è un'evoluzione di ReLU con un meccanismo di gate) |

### ▸ Confronto numerico

| z | σ(z) | tanh(z) | ReLU(z) |
| --- | ---: | ---: | ---: |
| -2 | 0.1192 | -0.9640 | 0.0000 |
| -1 | 0.2689 | -0.7616 | 0.0000 |
| 0 | 0.5000 | 0.0000 | 0.0000 |
| 1 | 0.7311 | 0.7616 | 1.0000 |
| 2 | 0.8808 | 0.9640 | 2.0000 |

> 💡 Sigmoide e tanh "schiacciano" ogni input in un range fisso e diventano quasi piatte per `|z|` grande (saturazione). ReLU non ha questo problema per z positivo: è una delle ragioni per cui le reti profonde moderne la preferiscono (o le sue varianti, come SwiGLU nel feed-forward del Transformer).

### Oltre un solo strato nascosto: perché aggiungere ancora più strati

XOR si risolve con **un solo** strato nascosto perché basta combinare due rette. Un compito reale (riconoscere un volto, capire una frase) non si lascia descrivere da due rette: servono molte più "regioni" di decisione, composte gerarchicamente — esattamente come uno strato via l'altro di un Transformer costruisce rappresentazioni via via più astratte (dai singoli token alla sintassi al significato, §2.9). Ogni strato nascosto aggiuntivo non fa altro che ripetere lo stesso schema di questo capitolo — pesa, somma, schiaccia — su ciò che lo strato precedente ha già costruito, permettendo alla rete di rappresentare funzioni via via più articolate. Quanti strati aggiungere e quanto larghi farli è una scelta pratica, discussa con le sue formule in §3.1.2.

### Più di due categorie: dal sigmoide al softmax

Il nostro output era **binario** (0 o 1, un solo numero schiacciato dalla sigmoide). Ma se le categorie possibili fossero più di due — non "sono diversi?" ma "quale fra V parole viene dopo?" (esattamente il compito di un LLM, §2.10) — un solo numero non basta più: serve un numero **per ciascuna categoria**, e questi numeri devono formare una distribuzione di probabilità valida (non negativi, somma 1). La **softmax** è esattamente la generalizzazione della sigmoide a più di due classi:

$$\text{softmax}(\mathbf{z})_i = \frac{e^{z_i}}{\sum_j e^{z_j}}$$

Con solo due classi (`z_1, z_2`), si può dimostrare che `softmax` si riduce esattamente alla sigmoide applicata alla differenza `z_1-z_2` — non è un meccanismo nuovo, è lo stesso "schiaccia in una distribuzione valida" della sigmoide, esteso da 2 a V possibilità. La derivazione completa e l'esempio numerico sul vocabolario della nostra guida sono in §2.10; qui basta sapere *perché* serve: è l'ultimo building block che manca per passare da "sì/no" a "quale, fra tante possibilità".

---

## 1.4 Discesa del gradiente su un esempio minimo

Allenare una rete significa trovare i pesi che minimizzano una funzione di perdita (*loss*). Il metodo standard è la **discesa del gradiente** (già introdotta in §0.2): calcola il gradiente della loss rispetto ai pesi, muoviti nella direzione opposta.

### ▸ Il caso più semplice possibile: un solo peso

Un neurone senza bias né attivazione, `y = w·x`, con un solo dato di training `(x, target)` e loss quadratica:

$$L(w) = \tfrac{1}{2}(y - \text{target})^2, \qquad \frac{\partial L}{\partial w} = (y - \text{target}) \cdot x$$

Con `x = 2`, `target = 10`, `w` iniziale `= 1`, learning rate `η = 0.1` (soluzione esatta: `w* = target/x = 5`):

| step | w | y = w·x | loss | ∂L/∂w |
| --- | ---: | ---: | ---: | ---: |
| 0 | 1.0000 | 2.0000 | 32.0000 | -16.0000 |
| 1 | 2.6000 | 5.2000 | 11.5200 | -9.6000 |
| 2 | 3.5600 | 7.1200 | 4.1472 | -5.7600 |
| 3 | 4.1360 | 8.2720 | 1.4930 | -3.4560 |
| 4 | 4.4816 | 8.9632 | 0.5375 | -2.0736 |
| 5 | 4.6890 | 9.3779 | 0.1935 | -1.2442 |
| **6** | **4.8134** | | | |

> 💡 A ogni passo `w` si avvicina a 5 (la soluzione esatta), e il passo diventa via via più piccolo perché il gradiente si riduce man mano che l'errore si riduce. Questo è, in miniatura, esattamente ciò che succede durante l'addestramento di un LLM: milioni di pesi, stesso principio, un passo alla volta (§2.12).

**Cosa fa il learning rate.** `η` troppo piccolo rende la discesa lentissima; `η` troppo grande fa "saltare" oltre il minimo e può divergere. Con questo stesso esempio, `η = 1.0` produrrebbe oscillazioni; `η = 0.01` convergerebbe molto più lentamente. La scelta del learning rate (e il suo scheduling) è uno dei dettagli pratici più delicati dell'addestramento — approfondito in §2.12 e §3.3.4 (AdamW).

---

## 1.5 Backpropagation, la derivazione generale

Con più di uno strato, serve la **regola della catena** (§0.2) applicata a ritroso: prima si calcola quanto la loss dipende dall'output, poi — anello per anello, andando "all'indietro" verso l'input — quanto dipende da ogni strato intermedio. Da qui il nome *backpropagation*: la derivata "si propaga all'indietro" attraverso la rete.

### ▸ Backprop sulla rete di §1.2

Riprendiamo la rete a 2→2→1 di §1.2 (`o = 0.5484` con l'input `x=(2.0,3.0)`), con un target `= 1.0`:

$$L = \tfrac12(o - \text{target})^2 = 0.1020$$

**Passo 1 — dallo strato di uscita:**

| quantità | formula | valore |
| --- | --- | ---: |
| ∂L/∂o | (o − target) | -0.4516 |
| ∂o/∂o_pre | o(1−o) *(derivata della sigmoide)* | 0.2477 |
| ∂L/∂o_pre | ∂L/∂o · ∂o/∂o_pre | -0.1118 |

**Passo 2 — pesi dello strato di uscita** (ricetta: *derivata rispetto all'input di quello strato*):

| | ∂L/∂W2 = ∂L/∂o_pre · h | ∂L/∂b2 = ∂L/∂o_pre |
| --- | ---: | ---: |
| valori | (-0.0696, -0.1060) | -0.1118 |

**Passo 3 — indietro fino allo strato nascosto** (la parte che dà il nome all'algoritmo: l'errore "torna indietro" attraverso i pesi `W2`):

| quantità | formula | h1 | h2 |
| --- | --- | ---: | ---: |
| ∂L/∂h | ∂L/∂o_pre · W2 | -0.0671 | 0.0447 |
| ∂h/∂h_pre | h(1−h) | 0.2353 | 0.0494 |
| ∂L/∂h_pre | ∂L/∂h · ∂h/∂h_pre | -0.0158 | 0.0022 |

**Passo 4 — pesi dello strato nascosto** (stessa ricetta del passo 2, un livello più indietro):

$$\frac{\partial L}{\partial W_1} = \begin{pmatrix} -0.0315 & -0.0473 \\ 0.0044 & 0.0066 \end{pmatrix}, \qquad \frac{\partial L}{\partial b_1} = (-0.0158,\ 0.0022)$$

> 💡 Nota il pattern che si ripete a ogni passo: *(errore che arriva da dopo) × (derivata dell'attivazione) × (input di quello strato)*. È l'unica regola, applicata ripetutamente strato per strato — la stessa idea del capitolo 0.2, solo con più anelli nella catena.

**Verifica indipendente.** Per essere sicuri che la formula analitica sia corretta, si può ricalcolare lo stesso gradiente per differenze finite (perturbare un peso di una quantità piccolissima e vedere quanto cambia la loss):

| | analitico | numerico (differenze finite) |
| --- | ---: | ---: |
| ∂L/∂W1[0][0] | -0.031537 | -0.031537 |

I due metodi coincidono: è il modo standard per controllare un'implementazione di backpropagation (in un framework vero, `torch.autograd.gradcheck` fa esattamente questo confronto).

Questa stessa tecnica, applicata a ogni componente del Transformer (attention, softmax, LayerNorm) invece che a un semplice strato denso, è ciò che vedremo esplicitamente in §3.3.1.

---

## 1.6 Fine-tuning: cos'è e perché serve (LoRA/PEFT)

### Il problema

Un modello pre-addestrato ha imparato pattern generali dal suo corpus. Per specializzarlo su un compito specifico (rispondere in un certo stile, seguire istruzioni, un dominio tecnico) serve continuare l'addestramento su dati mirati: questo è il **fine-tuning**.

Il fine-tuning **completo** (*full fine-tuning*) aggiorna *tutti* i pesi del modello con la stessa procedura vista in §1.4-§1.5, solo continuando da un checkpoint pre-addestrato invece che da pesi casuali. Il problema è il costo: per ogni parametro allenabile servono, oltre al peso stesso, il gradiente e lo stato dell'ottimizzatore (per AdamW, due ulteriori numeri per parametro — §3.3.4). Su un modello da miliardi di parametri, questo significa miliardi di parametri da tenere in memoria e aggiornare, anche se il compito specifico da imparare è molto più semplice del linguaggio generale appreso in pre-training.

### L'idea di LoRA (Low-Rank Adaptation)

Invece di aggiornare la matrice di pesi originale `W` (dimensione `d×d`, enorme), si congela `W` e si apprende solo una **correzione** a basso rango:

$$W' = W + \Delta W, \qquad \Delta W = BA$$

dove `B` è `[d, r]`, `A` è `[r, d]`, e `r ≪ d` (tipicamente `r` fra 4 e 64, contro `d` nell'ordine delle migliaia). L'intuizione: l'aggiornamento necessario per specializzare un modello su un compito ha spesso **rango intrinseco basso** — non serve modificare la matrice in tutte le direzioni possibili, bastano poche direzioni ben scelte. Solo `A` e `B` vengono allenati; `W` resta congelata.

**Il risparmio di parametri:**

| | parametri allenabili |
| --- | ---: |
| Full fine-tuning di `W` (`d×d`) | `d²` |
| LoRA (`B: [d,r]` + `A: [r,d]`) | `2dr` |

### ▸ Esempio numerico

Con `d = 4096` (una dimensione tipica di un modello reale) e diversi valori di `r`:

| r | full fine-tuning | LoRA (2dr) | LoRA / full |
| --- | ---: | ---: | ---: |
| 4 | 16.777.216 | 32.768 | `0.195%` |
| 8 | 16.777.216 | 65.536 | `0.391%` |
| 16 | 16.777.216 | 131.072 | `0.781%` |

> 💡 Con `r=8`, LoRA allena circa **1 parametro ogni 256** rispetto al full fine-tuning di quella matrice — una riduzione di oltre due ordini di grandezza, mantenendo comunque una qualità competitiva sulla maggior parte dei compiti di specializzazione.

**Perché conviene, in pratica:** meno parametri allenabili significa meno memoria per gradienti e stato dell'ottimizzatore, e checkpoint di fine-tuning piccoli (basta salvare `A` e `B`, non l'intero modello). Il costo è che, per compiti che richiedono un cambiamento davvero esteso rispetto al pre-training, un rango troppo basso può non bastare.

### QLoRA: LoRA su pesi quantizzati

LoRA da sola riduce i parametri **allenabili**, ma per fare il forward e il backward pass servono comunque in memoria tutti i pesi `W` del modello, alla precisione con cui sono stati salvati (fp16 = 2 byte/parametro). Su un modello da decine di miliardi di parametri, questo da solo può non stare su una singola GPU.

**L'idea di QLoRA:** quantizzare `W` (§5.3.7 spiega la quantizzazione in dettaglio) a **4 bit** e tenerla congelata così, mentre le matrici LoRA `A` e `B` restano a piena precisione (bf16) e sono le uniche ad accumulare gradienti:

$$y = \underbrace{\text{dequantizza}(W_{4\text{bit}}) \cdot x}_{\text{congelato, nessun gradiente}} + \underbrace{B(Ax)}_{\text{allenato}}$$

A ogni forward pass, `W` viene **de-quantizzata al volo** (tornando temporaneamente a bf16 solo per la moltiplicazione, poi scartata) — il risparmio di memoria è reale perché `W` **resta salvata in memoria a 4 bit**; solo il calcolo la usa per un istante a precisione piena. Il gradiente non deve mai attraversare `W` (che è congelata): scorre solo attraverso `A` e `B`, esattamente come nella LoRA normale.

Tre accorgimenti aggiuntivi rendono la qualità competitiva col fine-tuning a piena precisione nonostante la quantizzazione aggressiva:

- **NF4** (*4-bit NormalFloat*), un tipo di dato a 4 bit i cui livelli non sono equispaziati ma calibrati sulla distribuzione tipica dei pesi di una rete neurale (che segue circa una gaussiana) — a parità di bit, un errore di quantizzazione minore rispetto a un int4 con livelli equispaziati.
- **Double quantization**: anche le **costanti di quantizzazione** (i fattori di scala `s` della §5.3.7, uno per gruppo di pesi) occupano memoria se ce ne sono migliaia; si quantizzano a loro volta, con un risparmio ulteriore piccolo ma non trascurabile su modelli enormi.
- **Paged optimizers**: lo stato dell'ottimizzatore (che per `A`/`B` è comunque piccolo, essendo LoRA) viene spostato automaticamente fra GPU e CPU quando la memoria GPU rischia di esaurirsi durante un picco, invece di andare in errore.

> 💡 Il punto concettuale centrale di QLoRA: la perdita di precisione sta tutta nei pesi **congelati** (che comunque non vengono aggiornati, quindi un piccolo errore sistematico pesa meno), mentre l'apprendimento vero e proprio avviene interamente nelle matrici `A`/`B` a piena precisione. È per questo che funziona molto meglio di un ingenuo "quantizza tutto e fai fine-tuning su tutto quantizzato".

Questo è solo un primo assaggio: le altre tecniche di *parameter-efficient fine-tuning* (adapter, prefix tuning, prompt tuning) e RAG hanno una trattazione dedicata più avanti nella guida.

---
