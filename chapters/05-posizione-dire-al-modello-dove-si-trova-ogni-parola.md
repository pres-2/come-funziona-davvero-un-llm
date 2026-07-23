[← Indice](../README.md)

---

## 5. Posizione: dire al modello dove si trova ogni parola

### Il problema

Il meccanismo di attention (§6) è **permutazione-invariante**: calcola prodotti scalari fra vettori e li somma, e la somma non ha ordine. Di suo tratterebbe `"il cane morde l'uomo"` e `"l'uomo morde il cane"` come identici. Serve iniettare l'informazione posizionale.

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

**Perché frequenze diverse.** Le dimensioni ad alta frequenza distinguono posizioni vicine (dettaglio locale), quelle a bassa frequenza distinguono regioni lontane (struttura globale). Insieme identificano una posizione senza ambiguità. Estendere il contesto (§21) significa manipolare proprio queste frequenze.

---
