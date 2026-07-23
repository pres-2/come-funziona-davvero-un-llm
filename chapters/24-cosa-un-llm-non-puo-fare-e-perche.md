[← Indice](../README.md)

---

## 24. Cosa un LLM non può fare (e perché)

Chiudere con i limiti strutturali — quelli che non si risolvono con più scala.

**Non ha stato persistente fra sessioni.** Ogni conversazione parte dai pesi congelati. Ciò che sembra memoria è contesto reinserito o retrieval esterno.

**Non può eseguire computazioni illimitate in un forward pass.** L a strati fissi = profondità di circuito fissa. Problemi intrinsecamente sequenziali richiedono chain-of-thought o strumenti esterni.

**Non distingue architetturalmente istruzioni da dati.** Alla base della prompt injection. Non è una svista implementativa: nel contesto è tutto la stessa sequenza di token.

**Non sa cosa non sa in modo affidabile.** Esiste un segnale di incertezza nella distribuzione, ma l'RLHF lo degrada, e il modello non ha accesso introspettivo ai propri pesi per verificare se "conosce" un fatto.

**Non aggiorna le proprie credenze.** Un'informazione corretta dall'utente vale per la sessione corrente e sparisce. Non c'è meccanismo di revisione.

**Non ha grounding percettivo diretto** (nei modelli puramente testuali). La conoscenza del mondo fisico è mediata da descrizioni testuali di esso.

**Non è deterministico in produzione.** Come discusso nella §21, l'ordine delle riduzioni floating point dipende dalla dimensione del batch.

---

### La sintesi onesta

Un LLM è un **approssimatore della distribuzione condizionale del token successivo**, addestrato su un corpus vastissimo, la cui architettura è stata scelta per massimizzare il throughput su hardware parallelo, e il cui comportamento superficiale è stato modellato da una fase di allineamento.

Da questa descrizione — deliberatamente sobria — discendono sia le capacità sorprendenti (per predire bene il testo umano bisogna modellare molto di ciò che gli umani sanno) sia i limiti caratteristici (allucinazioni, fragilità al formato, assenza di verifica).

Tenere insieme le due cose senza esagerare in nessuna delle due direzioni è, probabilmente, la cosa più difficile e più utile da capire su questi sistemi.


---
