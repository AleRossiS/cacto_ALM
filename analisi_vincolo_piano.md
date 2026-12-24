# Analisi del vincolo di piano nell'actor (UlixArm)

> **Validità dei risultati.** Analisi fatta a posteriori sugli actor salvati delle vecchie run, senza nuovi training. Gli stati delle TO sono ricreati (50 TO risolte partendo dall'actor finale della run 11, 5000 stati), non sono quelli del buffer originale. Critic e buffer non erano salvati. Tutte le run hanno un solo seed (0). Le conclusioni causali vanno confermate con run dedicate.

**Notazione**
- $h = 10^3\,(z_{ee} - z_0)$ [mm]: errore di quota dell'EE.
- $\Delta h$: variazione di $h$ in un passo dell'actor (100 passi, $dt = 0.05$ s).
- Drift: $|h|$ accumulato lungo il rollout dell'actor, senza TO.

## 1. Uguaglianza: perché μ resta a zero

L'aggiornamento è $\mu \leftarrow \mu + \eta\,\rho\,\bar h$, dove $\bar h$ è la media **con segno** sul batch. L'errore si cancella in due modi:
- **tra gli stati** dello stesso batch: alcuni sono sopra il piano, altri sotto;
- **nel tempo**: in un certo update quasi tutti gli stati sono sopra, più avanti quasi tutti sotto.

| Run | Media di $\lvert h\rvert$ [mm] | $\lvert\bar h\rvert$ nel singolo checkpoint [mm] | Rapporto |
|---|---|---|---|
| 1 | 0.098 | 0.037 | 38% |
| 11 | 0.062 | 0.030 | 48% |
| 12 | 0.107 | 0.038 | 35% |

*Medie su 16 checkpoint, da 25k a 100k update.*

- La compensazione tra stati è solo parziale. Il resto lo cancella il tempo: nei log $|\mu| < 0.005$ a fine di ogni episodio, che nella run 11 implica $|\bar h|$ medio sotto circa 0.001 mm su un episodio da 15k update.
- Senza compensazione μ sarebbe cresciuto di circa 4-7 (stima con $|h|$, η = 0.05, ρ = 0.016).
- Il segno non è stabile stato per stato: solo il 3-5% degli stati lo mantiene in almeno 11 checkpoint su 13. Un moltiplicatore $\mu(s)$ aiuterebbe quindi solo in parte.
- Con $\mu \approx 0$ resta attivo il termine quadratico $\tfrac12\rho h^2$, e non è trascurabile: lungo $z$ la rigidezza $\rho = 0.016$ mm⁻² è circa $10^4$ volte quella del costo del controllo ($2\cdot10^{-6}$ mm⁻²). L'uguaglianza ha quindi lavorato come una **penalità quadratica**, non come un ALM.

**Stato:** che μ resti a zero per compensazione è confermato. Che questo causi il drift **non** è dimostrato.

## 2. Disuguaglianze (banda): da dove viene il drift

### 2.a Cosa non è
- **Non è la discretizzazione.** La parte del secondo ordine di $\Delta h$ vale circa 0.013 mm a passo. Togliendo dall'azione la componente lungo $J_z$, il drift mediano scende a 0.5-0.8 mm.
- **Non è rumore casuale.** Nelle run con banda il 70-78% del movimento in quota va nello stesso verso lungo la traiettoria, e circa l'80% delle traiettorie deriva dallo stesso lato.
- **Non è (solo) la crescita di λ.** Nella run 30 λ resta sotto 0.97 e il drift c'è ancora.

### 2.b Quando nasce

| Run | ε [mm] | Passi 0-20 | Passi 20-40 | Passi 40-100 | Drift finale |
|---|---|---|---|---|---|
| 11 (uguaglianza) | – | 2.4 | 1.2 | 2.9 | 4.3 |
| 24 | 1 | 5.5 | 4.8 | 12.7 | 17.4 |
| 28 | 0.1 | 1.8 | 1.3 | 9.5 | 10.5 |
| 29 (seconda versione) | 0.2 | 2.1 | 1.8 | 8.6 | 10.2 |
| 30 | 0.1 | 1.8 | 1.7 | 7.7 | 9.1 |

*Drift medio [mm] sugli ultimi 10 checkpoint, 100 stati iniziali. Le fasi non si sommano perché possono avere segno opposto.*

Con la banda la parte maggiore nasce **dopo il passo 40**. A quel punto la TO è già ferma sul target (distanza mediana 1 mm al passo 20, zero al passo 40).

### 2.c Causa 1: ε troppo largo (run 24)
La banda vale a ogni passo, il drift si somma su 100 passi. Con ε = 1 mm un errore di 0.2 mm a passo ha violazione e gradiente nulli, ma produce fino a 20 mm. Nella 24 l'errore è grande già sugli stati delle TO (0.26 mm a passo). Con ε = 0.1 scende a 0.04.

### 2.d Causa 2: l'actor non resta fermo sul target (run 28 e 30)

| Run | $\lvert\Delta h\rvert$ su stati TO [mm] | $\lvert\Delta h\rvert$ sul proprio rollout [mm] | Distanza dal target: passo 40 → 100 [mm] |
|---|---|---|---|
| 11 | 0.06 | 0.08 | 3 → 35 |
| 24 | 0.26 | 0.26 | 10 → 68 |
| 28 | 0.04 | 0.14 | 22 → 162 |
| 30 | 0.04 | 0.14 | 9 → 158 |

1. L'actor arriva vicino al target, poi **se ne allontana**. Succede anche ripartendo da uno stato perfetto della TO al passo 40: nella 30 finisce a 162 mm dal target.
2. Allontanandosi visita stati che le TO non contengono. Lì l'errore in quota cresce: nella 30 passa da 0.03 mm a passo vicino agli stati TO a 0.36 mm lontano.
3. **Non rientra.** Spostato di ±5 mm dal piano, recupera circa lo 0.1% dell'errore a passo: gli errori si sommano e basta.

Nella 30 questo accompagna il crollo a fine training: a 110k la distanza finale dal target è 22 mm e il drift nella fase finale 2.7 mm; a 125k sono 179 mm e 17.2 mm.

**Limite:** tra i checkpoint della 28 e della 30 il legame tra distanza finale e drift c'è ma è moderato (correlazione di rango 0.47). Non è quindi l'unica causa.

### 2.e Perché l'actor lascia il target
Non ancora noto. Ipotesi da verificare: gradiente del critic sbagliato vicino al target nei tempi finali. Serve una run che salvi anche il critic.

### 2.f Perché la run 11 (uguaglianza, μ ≈ 0) va meglio
Conf e codice delle run 11 e 30 differiscono solo per il termine sul piano, il suo aggiornamento e il numero di update (100k contro 125k). Cambia la **forma** della penalità:

| | Dentro ε | Fuori da ε |
|---|---|---|
| Uguaglianza, $\tfrac12\rho h^2$ | – | spinta $\rho h$: sempre attiva, proporzionale all'errore |
| Banda | spinta nulla | spinta $\lambda + \rho(\lvert h\rvert-\varepsilon) \ge 0.8$: salto brusco |

Norma del gradiente sui parametri, **stesso actor** (run 11, media su 10 checkpoint, $\lambda = 0.8$):

| Quadratico | Banda ε = 1 | Banda ε = 0.1 | Costo | Altri vincoli |
|---|---|---|---|---|
| 0.038 | 0.080 | **5.2** | 0.051 | 0.023 |

- **ε = 1: troppo debole.** L'errore riempie la zona morta: nella 24 il 78% degli stati ha $0.1 < \lvert h\rvert < 1$ mm, dove la spinta è nulla (14% nella 11).
- **ε = 0.1: troppo forte.** La spinta è circa 140 volte quella quadratica e 100 volte quella del costo. Il piano migliora (94% degli stati entro 0.1 mm nella 30, 86% nella 11), ma il compito peggiora: meno arrivi, più ostacoli violati, target abbandonato più spesso.
- **Quadratico: equilibrato** con costo e altri vincoli.

*Limiti:* il gradiente del critic non è incluso (non salvato). Che lo squilibrio causi il peggioramento del compito è l'interpretazione più coerente con i dati, non una prova.

### 2.g Perché il drift c'è anche nella run 11
Il termine quadratico rende piccolo l'errore a passo (0.06 mm), non nullo, e non insegna a rientrare: la loss vede solo stati già sul piano. L'errore, in gran parte dello stesso segno, si somma per 100 passi.

## 3. Qualità dei warm start: confronto tra le run

Rollout dell'actor da 188 stati iniziali uguali per tutti. *Fino al target*: dal passo 0 al primo passo entro 20 mm dal target. *Tutto OK*: arriva al target con ogni vincolo violato al più di 2 mm.

| Run | Arriva al target | Tutto OK fino al target | Drift mediano fino al target | Ostacoli > 2 mm | Distanza finale dal target | Tutto OK e fermo sul target al passo 100 |
|---|---|---|---|---|---|---|
| 1 (uguaglianza) | 97% | 43% | 2.4 mm | 7% | 158 mm | 0% |
| 10 (uguaglianza) | 100% | 50% | 2.0 mm | 3% | 5 mm | 27% |
| **11 (uguaglianza)** | **100%** | 53% | 1.8 mm | **2%** | **7 mm** | 20% |
| 12 (uguaglianza) | 98% | 35% | 3.2 mm | 19% | 17 mm | 0% |
| 20-27 (ε = 1) | 89-100% | 12-18% | 5.1-5.9 mm | 2-14% | 11-78 mm | 0% |
| 28 (ε = 0.1) | 73% | 60% | 1.3 mm | 20% | 141 mm | 0% |
| 29 (ε = 0.2) | 93% | 55% | 1.7 mm | 12% | 31 mm | 2% |
| **30 (ε = 0.1)** | 87% | **62%** | **1.2 mm** | 11% | 195 mm | 0% |

*Mediana sui checkpoint da 60k in poi.*

- **Miglior warm start completo: run 11, actor a 95k.** Arriva sempre; drift 1.7 mm e distanza finale 4 mm (mediane); 56% dei rollout tutto OK fino al passo 100.
- **Migliore sul piano fino al target: run 30**, ma il 13% non arriva e l'11% viola gli ostacoli.
- Tra 10 e 11 la differenza è dentro la variabilità tra checkpoint. Il checkpoint migliore è scelto sugli stessi stati iniziali su cui è valutato.
- **Restare sul target dipende da run e checkpoint.** Nella 11, distanza finale mediana a 85k / 90k / 95k / 100k: 7 / 17 / 4 / 173 mm. A 95k nessun rollout finisce oltre 30 mm, a 100k tutti: bastano 5000 update per invertire il comportamento. Entrambi arrivano al target (3 mm o meno al passo 40); quello a 100k se ne va dopo. Confermato anche in `3d_eval.py`, che senza `--update` carica l'ultimo actor (100k). Le run con ε = 0.1 lo fanno peggio.
- Il comportamento è stato osservato anche con altri sistemi (riferito dalla dottoranda autrice del codice). Ipotesi: limite dell'implementazione, **da verificare**.

**Solo disuguaglianze, migliori checkpoint** (stessi 188 stati iniziali)

| Actor | Arriva | Tutto OK fino al target | Ostacoli > 2 mm (rollout intero) | Drift, rollout intero | Distanza finale | Tutto OK e fermo al passo 100 |
|---|---|---|---|---|---|---|
| **29, 110k** (ε = 0.2) | 96% | 54% | 9% | 2.9 mm | 8 mm | 28% |
| 30, 65k (ε = 0.1) | 81% | **69%** | 22% | **1.7 mm** | 16 mm | **46%** |
| 30, 115k (ε = 0.1) | 90% | **69%** | 12% | 11.8 mm | 199 mm | 0% |
| *11, 95k (uguaglianza)* | *100%* | *64%* | *2%* | *1.7 mm* | *4 mm* | *56%* |

La più equilibrata è la 29 a 110k; la 30 è la più precisa sul piano, ma arriva meno spesso al target. La prima versione della 29 (ε = 0.1, commit `d7b1644`) non è in classifica.

## 4. Rimedi provati offline (senza training)

| Rimedio | Drift mediano, ultimo checkpoint | Esito |
|---|---|---|
| Media dei pesi o delle azioni su 4-8 checkpoint | 2-26 mm | Non affidabile: a volte migliora, a volte peggiora |
| Proiezione dell'azione sul piano | 0.5-0.8 mm | Funziona, costo e ostacoli invariati |
| Proiezione + termine di ritorno | 0.2-0.3 mm | Funziona, 90° percentile circa 1.1 mm |

Proiezione con ritorno: $u = u_\theta - J_z^{+}\,(J_z u_\theta + k\,h)$, con $k = 2$ s⁻¹. Il vincolo però non è più gestito dall'ALM, e i limiti di velocità dopo la correzione non sono stati verificati. L'actor inoltre continua a lasciare il target.

## 5. Letteratura sul problema

Nei lavori consultati (ricerca non esaustiva) **non** ho trovato l'enunciato esplicito "μ resta a zero perché i segni di $h$ si cancellano". Il problema generale, vincolo in media contro vincolo in ogni stato, è invece noto.

- **Feasible Actor-Critic** ([arXiv 2105.10682](https://arxiv.org/abs/2105.10682)): i vincoli in valore atteso possono lasciare violazioni nei singoli stati. Soluzione: moltiplicatore per stato $\lambda(s)$ con una rete. Tratta disuguaglianze.
- **Learning-to-plan, Motion Primitives and Safe RL** ([arXiv 2408.14063](https://arxiv.org/abs/2408.14063)): braccio con EE su un piano (air hockey), il caso più vicino al nostro. Le uguaglianze diventano *violazione ≤ budget* $\bar C$, con penalità quadratica pesata da $\lambda$. L'aggiornamento $\Delta\eta = \alpha\log\frac{c+\beta\bar C}{\bar C}$, $\lambda = e^\eta$, fa salire o scendere $\lambda$. Per alcuni metodi di confronto il piano è una banda di ±2 cm.
- **PECANN-CAPU** ([arXiv 2508.15695](https://arxiv.org/abs/2508.15695)): reti per equazioni differenziali. Migliaia di vincoli puntuali aggregati nel **residuo quadratico medio**, con un moltiplicatore per tipo di vincolo.
- **Learning with Statistical Equality Constraints** ([arXiv 2511.14320](https://arxiv.org/abs/2511.14320)): tratta uguaglianze in valore atteso. Avverte che riscriverle come $(\cdot)^2 \le 0$ invalida le garanzie di dualità, e che una banda con ε molto piccolo può essere mal condizionata.

**Conseguenza:** il vincolo $\mathbb{E}[h^2]\le\delta^2$ con $\delta>0$ è coerente con i lavori 2 e 3; $\delta = 0$ va evitato.

### Altre strategie per le uguaglianze
- **Vincolo per costruzione, spazio tangente** — ATACOM ([CoRL 2021](https://www.ias.informatik.tu-darmstadt.de/uploads/Team/PuzeLiu/CORL_2021_Learning_on_the_Manifold.pdf), [arXiv 2404.09080](https://arxiv.org/abs/2404.09080)): la policy sceglie azioni nello spazio tangente alla varietà del vincolo; in tempo discreto serve una correzione dell'errore. Stessa idea della proiezione con ritorno provata offline.
- **Vincolo per costruzione, completamento** — DC3 ([arXiv 2104.12225](https://arxiv.org/abs/2104.12225)) e RPO per il RL ([arXiv 2310.09574](https://arxiv.org/abs/2310.09574)): la rete predice una parte delle variabili, le altre si ricavano dalle uguaglianze. RPO sostiene che i metodi Safe RL con vincoli soft non sanno gestire le uguaglianze, per gli errori di approssimazione.
- **Moltiplicatori per istante e campione** — Le Lidec et al. ([arXiv 2209.09006](https://arxiv.org/abs/2209.09006)): TO e policy accoppiate con ALM/ADMM. Il vincolo è l'accordo $u_t = \pi_\theta(x_t)$, con un $\lambda_t^{(i)}$ per ogni istante e campione. I campioni restano fissi: ricampionarli farebbe perdere i moltiplicatori.
- **Loss in anello chiuso** — Differentiable Predictive Control ([arXiv 2011.03699](https://arxiv.org/abs/2011.03699)): la loss attraversa il modello in anello chiuso (come il K-step). Tratta disuguaglianze.

### ALM stocastico: moltiplicatori con vincoli stimati a campione
Questi lavori studiano vincoli **in valore atteso**, $\mathbb{E}[c(x,\xi)] = 0$, oppure come smorzare moltiplicatori che oscillano.
- **SAA con uguaglianze** — Lew, Bonalli, Pavone ([arXiv 2206.09963](https://arxiv.org/abs/2206.09963)): imporre esattamente a zero la media campionaria può non dare garanzie, anche con molti campioni. Rimedio: rilassare con una tolleranza $\delta_N$.
- **ALM con uguaglianze in valore atteso** — Bollapragada, Kumar ([arXiv 2609.27329](https://arxiv.org/abs/2609.27329)): garanzie teoriche nel caso non convesso.
- **Dual optimistic ascent = ALM** — Ramirez, Lacoste-Julien ([arXiv 2509.22500](https://arxiv.org/abs/2509.22500)): nel deep learning vincolato la Lagrangiana semplice oscilla; il termine quadratico dell'ALM equivale all'azione proporzionale di un controllo PI e smorza.

**Perché non risolvono il nostro caso**
- Il loro obiettivo è $\mathbb{E}[h]=0$: nel nostro training è già quasi soddisfatto, quindi $\mu\approx0$ è la risposta corretta a quel vincolo. A noi serve $h(s)\approx0$ in ogni stato.
- L'oscillazione di $\bar h$ non nasce da μ: c'è anche nella run 1, dove μ non viene aggiornato ($\eta=0$; $\lvert\bar h\rvert$ medio 0.037 mm, contro 0.030 della run 11).
- Non è soprattutto rumore di campionamento: la deviazione standard di $\bar h$ tra batch è 0.002-0.007 mm.

### Perché le uguaglianze vengono riformulate: i motivi dichiarati
| Motivo | Dove | Nel nostro caso |
|---|---|---|
| La media può essere soddisfatta e i singoli stati no | Feasible Actor-Critic | Osservato: $\bar h\approx0$ ma $\mathbb{E}\lvert h\rvert\approx0.06$ mm |
| La rete ha un errore di approssimazione: l'uguaglianza esatta non è garantita | RPO; DC3 (penalità "soft" → soluzioni non ammissibili) | Osservato: errore a passo piccolo ma mai nullo |
| Con un campione finito il problema con media esattamente nulla può essere inammissibile | Lew et al. | Motiva $\delta>0$ |
| Troppi vincoli puntuali: ottimizzazione inefficiente, niente mini-batch | PECANN-CAPU | Un μ per stato è impraticabile con un buffer che cambia |
| Piccoli errori inevitabili (numerici, parametrizzazione) e conflitto tra compito e vincoli | 2301.04330, su cui si basa 2408.14063 | Tolleranza 2 mm sul rollout |

**Avvertenza** (Barthakur, Chamon, 2511.14320): riformulare cambia il problema. Con il vincolo aggregato $\tfrac12\lVert Xw-y\rVert^2\le\epsilon$ la soluzione duale diverge per $\epsilon\to0$ (App. D.1).

### Opzione D: errore quadratico medio sotto una tolleranza
$$L = L_{\text{compito}} + \nu\left(\mathbb{E}[h^2]-\delta^2\right),\qquad \nu\ge0$$

**Precedenti**
- **GECO** — Rezende, Viola, *Taming VAEs* ([arXiv 1810.00597](https://arxiv.org/abs/1810.00597)): **stessa forma matematica**, $\mathcal C = \lVert x-g(z)\rVert^2-\kappa^2$ in valore atteso, moltiplicatore aggiornato con la media mobile di $\mathcal C$. Contesto diverso: reti generative, vincolo sull'errore di ricostruzione.
- **2408.14063**: violazione ≤ budget su un braccio con EE su un piano; moltiplicatore che sale e scende.
- **SAC** ([arXiv 1812.05905](https://arxiv.org/abs/1812.05905)): stesso meccanismo nel RL, un peso regolato in automatico perché una media (l'entropia) raggiunga un valore obiettivo.

Non ho trovato (ricerca non esaustiva) la D applicata a un'uguaglianza cinematica in un actor-critic con TO.

**Precedente più diretto: CNP-B** — Kicki et al., *Fast Kinodynamic Planning on the Constraint Manifold with Deep Neural Networks*, IEEE T-RO 2023 ([arXiv 2301.04330](https://arxiv.org/abs/2301.04330)), base di CNP3O (2408.14063).
- Piano del tavolo: $\mathcal L_z = \mathrm{Huber}(FK_z(q)-z_t)$, circa quadratica per errori piccoli, integrata sulla traiettoria.
- Disuguaglianze: $\mathrm{Huber}(\mathrm{ReLU}(g))$.
- Vincolo rilassato: $\mathcal L_i \le \bar C_i = \bar c_i^{\,2}$, con $\bar c_i$ violazione accettabile. Motivi dichiarati: piccoli errori inevitabili (numerici, parametrizzazione) e conflitto tra compito e vincoli.
- Peso $e^{\alpha_i}$, con $\Delta\alpha_i = \gamma\log(\mathcal L_i/\bar C_i)$: sale sopra il budget, scende sotto. In CNP3O $\Delta\eta_i=\alpha\log\frac{c_i+\beta\bar C_i}{\bar C_i}$, che limita la discesa.
- **Differenza da noi:** la rete genera l'intera traiettoria (B-spline), quindi la loss vede l'errore su tutto il moto. Il nostro actor decide un passo alla volta e la loss vede solo quello successivo: l'errore si accumula senza essere visto.

**Limite:** resta un vincolo in media; pochi stati possono avere errore grande.

## 6. Da fare
- [ ] Capire perché l'actor lascia il target (salvare critic e buffer).
- [ ] Verificare se l'actor lascia il target anche con altri sistemi (es. single integrator) e senza ALM.
- [ ] Dare all'actor stati fuori dalle TO: stati del warm start nel termine ALM.
- [ ] Training di verifica su μ: uguaglianza, uguaglianza con ρ maggiore, banda con ε = 0. Stampare media con segno e media di $|h|$ ogni 100 update.
- [ ] Provare l'uguaglianza con ρ maggiore, oppure la banda con λ iniziale del piano molto più piccolo (ordine 0.01).
- [ ] Ripetere con almeno 2 seed.
