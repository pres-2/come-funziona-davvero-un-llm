[← Indice](../README.md)

---

## 4. Embedding: dai numeri allo spazio semantico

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

> **Sovrapposizione.** In un modello reale con d=4096 le feature rappresentate sono molte di più delle dimensioni disponibili. Il modello le impacchetta in direzioni **quasi ortogonali** — possibile perché in alta dimensione ne esistono esponenzialmente tante (lemma di Johnson-Lindenstrauss). Conseguenza: i singoli neuroni sono *polisemantici*, rispondono a concetti scorrelati. Il §23 spiega come si districa questo con gli sparse autoencoder.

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
