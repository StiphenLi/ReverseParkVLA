# Stationnement en marche arrière avec imitation et renforcement résiduel

Ce dépôt propose deux parcours qui partagent les unités, les commandes et le verdict de l’épisode. Le **banc CPU** entraîne une politique d’imitation légère et un véritable correcteur Soft Actor-Critic (SAC) sur un modèle bicyclette. Le **parcours visuel** fournit le collecteur de démonstrations CARLA, la conversion LeRobot, l’adaptation de **π0.5 par LoRA**, le serveur d’inférence, l’entraînement du résidu et l’évaluation appariée. Le second parcours requiert une installation CARLA dédiée et une machine Linux équipée pour openpi. Les résultats fournis ont été mesurés sur le banc CPU.

**Commencer par le [guide complet de reproduction](docs/guide-reproduction-fr.md)** : environnements, téléchargement du serveur et des poids, génération/contrôle des données, préparation sans entraînement, apprentissage et affichage des résultats. L’[audit du 9 décembre 2026](docs/audit-2026-12-09.md) distingue les contrôles exécutés des validations GPU/CARLA encore nécessaires. Aucun entraînement n’a été lancé pendant cet audit.

Pour afficher les résultats CPU fournis après installation :

```bash
python replay_reference.py --out runs/reference-replay
python -m parking.report --run runs/reference-replay
```

Ouvrir `runs/reference-replay/report/index.html`. Les PNG, CSV et JSON sont aussi exportés. [Ancien audit du 8 décembre](CORRECTIONS_2026-12-08.md).

## 1. Reproduire le banc CPU

Depuis la racine du clone, installer Python 3.11 ou 3.12, créer et activer un environnement virtuel. Pour l’imitation seule, NumPy suffit. Les dépendances RL ajoutent PyTorch, Gymnasium et Stable-Baselines3.

```bash
python -m pip install -r requirements.txt
python -m unittest discover -s . -p "test_*.py" -v
python -m parking.experiment demos --episodes 32 --seed 0
python -m parking.experiment train-rl --steps 6000 --seed 42
python -m parking.experiment evaluate --episodes 20 --seed 2000000 --compare-rl
```

Par défaut, ces commandes écrivent `runs/parking/imitation.npz`, `residual.zip`, `evaluation.csv` et `evaluation.json`. Les résultats de la campagne de référence figurent dans `reference/`. Les graines de test commencent à 2 000 000, au-delà du domaine des graines générées par l’environnement RL. Une nouvelle campagne d’étude peut utiliser `--steps 30000` ou davantage, avec un dossier distinct et plusieurs graines d’entraînement.

## 2. Géométrie et expert de démonstration

Pour vérifier immédiatement les poids CPU fournis sans refaire l’entraînement, exécuter `python replay_reference.py` depuis le clone. Cette commande écrit aussi `first_episode_trace.csv` avec la pose et les commandes avant et après correction. Les poids de référence concernent le modèle léger et son résidu SAC.

Le repère du parking a son axe longitudinal de place selon +y. Le calcul cinématique utilise le milieu de l’essieu arrière. L’empattement est 2,65 m, l’enveloppe 4,38 × 1,82 m et le centre de carrosserie est situé à 1,17 m devant l’essieu de référence. La place mesure 2,96 × 5,43 m. Deux voitures voisines limitent le dégagement latéral. Les départs sont tirés des deux côtés avec perturbation en position et cap.

**Construction de l’expert.** Partir de la pose garée et simuler une sortie en marche avant. Le tracé est d’abord rectiligne jusqu’au dégagement de l’avant du véhicule, puis décrit un arc de rayon 5 m. Parcourir cette courbe en sens inverse fournit une géométrie de référence réalisable en marche arrière. Un contrôleur de poursuite vise un point plus près de la place sur cette courbe. Il réduit la vitesse à l’approche de la pose finale. Cette méthode traite une famille définie de places et de géométries. Un parking arbitraire demanderait un planificateur capable de choisir d’autres manœuvres.

**Simulation.** Les mises à jour se font à 10 Hz. L’état de la bicyclette comprend position, cap, vitesse et braquage. Le pas utilise un arc de courbure constante avec limites sur les variations de vitesse et de braquage. Le test de collision projette les contours rectangulaires sur les axes séparateurs. Le succès exige l’emprise entière dans la place, une erreur de cap inférieure ou égale à 8°, une vitesse sous 0,055 m/s pendant six pas consécutifs et aucune collision. L’épisode expire après 230 pas. Ces seuils ont été choisis pour cette étude.

## 3. Apprentissage et interfaces

| Bloc | Contrat et justification |
|---|---|
| État court | Sept valeurs : écarts longitudinaux et latéraux vers la cible dans le repère ego divisés par 12 m, sinus et cosinus de l’erreur de cap, vitesse et braquage normalisés, côté d’approche. La pose de la place est supposée connue. |
| Action nominale | Deux valeurs entre −1 et 1. La première commande un angle, amplitude 0,58 rad. La seconde commande une vitesse signée, amplitude 1,35 m/s. Une valeur négative de la deuxième composante correspond à la marche arrière. |
| Imitation CPU | Régression ridge sur des caractéristiques de Fourier aléatoires. Le script collecte les démonstrations qui réussissent, puis interroge l’expert sur les états visités par l’élève pendant trois passes de type DAgger. Cette étape lui apprend à revenir après une petite erreur. |
| Imitation π0.5 | Deux images RGB 224 × 224, les sept valeurs d’état et une consigne de stationnement. L’expert d’action génère dix pas. Les deux canaux automobiles sont supervisés par flow matching ; un filtre limite les mises à jour aux paramètres LoRA. La politique applique le premier pas avant de réobserver. |
| Résidu SAC | L’acteur MLP reçoit les sept valeurs et la commande nominale mise en cache. Il produit deux corrections, bornées à ±0,22 en direction normalisée et ±0,20 en vitesse normalisée. La commande totale est ensuite saturée. Les deux critiques apprennent la valeur du résidu dans cet état. |
| Évaluation | La position du centre et le cap sont mesurés à l’arrêt, au contact ou à l’expiration. L’export conserve toutes les issues, y compris collisions et abandons. |

Le correcteur obtient `2 × progression vers la cible − 0,025 − 0,04 × variation absolue cumulée des deux commandes` par pas. Il reçoit +20 pour la réussite, −24 au contact et −4 à l’expiration. La récompense rend visible une hypothèse réfutable : approcher la place tout en pénalisant les contacts suffit-il à préserver le balayage de l’avant ? Les essais CPU montrent que ce n’est pas acquis. L’entraînement utilise deux couches de 64 unités, taux 0,0003, gamma 0,98, coefficient de mise à jour de la cible 0,005, lots de 128, 256 pas d’exploration initiale et une mémoire de 100 000 transitions. [SAC](https://arxiv.org/abs/1801.01290) · [Implémentation Stable-Baselines3](https://stable-baselines3.readthedocs.io/en/master/modules/sac.html)

## 4. Collecter les démonstrations CARLA

Utiliser un **serveur CARLA 0.9.15 dédié à cette expérience**. À l’initialisation, le backend génère une carte OpenDRIVE plate et remplace la carte du serveur ciblé. Il dessine la place, crée les véhicules, installe deux caméras et un capteur de collision, puis passe en mode synchrone. À la fermeture, il détruit ses acteurs. Le rendu des caméras doit rester actif, même en mode hors écran. Les angles changent de signe entre le repère mathématique et celui de CARLA. Le backend effectue cette conversion dans les deux sens. [Synchronisation CARLA](https://carla.readthedocs.io/en/0.9.15/adv_synchrony_timestep/) · [Capteurs](https://carla.readthedocs.io/en/0.9.15/ref_sensors/)

Dans un environnement client Python **3.10** avec le serveur déjà lancé sur le port 2000 :

```bash
python -m pip install -r requirements-carla.txt
python -m parking.experiment evaluate --backend carla --policy expert --seed 80 --episodes 4 --out runs/carla-check
python -m parking.experiment demos --backend carla --seed 0 --episodes 100 --save-images --out runs/carla-train
```

Vérifier les succès de l’expert avant de collecter à grande échelle. Les fichiers `episode_<graine>.npz` contiennent pour chaque pas `front,rear,state,actions,frame,timestamp` dans l’ordre temporel. Les deux caméras partagent la même frame et le même temps simulé ; chaque image est immédiatement antérieure à sa commande. La conversion refuse les anciennes collectes sans horodatage ainsi que les frames manquantes ou les pas différents de 0,1 s. Le collecteur écarte les échecs des démonstrations supervisées et affiche leur nombre. Un dossier de séquences déjà rempli est refusé pour éviter de mélanger deux collectes. Conserver un jeu de places et de départs réservé à la validation et un troisième au test. La consigne est constante dans cette expérience. Le test mesure l’aptitude à rejoindre la place donnée, et ne qualifie pas la compréhension générale du langage.

## 5. Adapter le véritable π0.5

Sur Linux avec un GPU compatible JAX, installer `uv` et exécuter les commandes depuis la racine de ce dépôt. Le moteur π0.5, son client, les scripts JAX et le fichier `uv.lock` sont fournis dans `vendor/openpi`. Le lanceur crée l’environnement dans ce dossier et réserve `runs/lerobot` au jeu d’entraînement. La première préparation télécharge les dépendances, le tokenizer et les poids à leurs étapes respectives. [Provenance et licences](vendor/ORIGINS.md)

```bash
python scripts/visual_runtime.py setup
python scripts/visual_runtime.py convert --episodes runs/carla-train/episodes
python scripts/visual_runtime.py stats --work runs/pi05
python scripts/visual_runtime.py train --work runs/pi05 --batch 2 --steps 4000
```

Le modèle utilise dix pas par bloc d’action et deux commandes absolues normalisées. La caméra avant et la caméra arrière occupent les deux entrées visuelles actives. Le modèle JAX spécifique au parking supervise la direction et la vitesse signée. Le filtre d’entraînement met à jour les adaptateurs LoRA de l’expert d’action. Les statistiques sont ajustées sur les démonstrations d’entraînement. Pour reprendre une campagne, fournir le même nom d’expérience et `--resume`.

Après l’entraînement, sélectionner un dossier de pas sous `runs/pi05/checkpoints/pi05_central_parking/parking_lora` contenant les paramètres et les statistiques. Démarrer le serveur avec ce chemin. Dans un deuxième terminal, les démonstrations réservées permettent de mesurer l’erreur absolue moyenne et la RMSE de chaque commande au premier pas. Utiliser d’autres graines que pour l’entraînement, par exemple une collecte CARLA démarrant à 100000.

```bash
python scripts/visual_runtime.py serve --checkpoint "$CHECKPOINT"
python scripts/visual_runtime.py offline --episodes runs/carla-heldout/episodes
```


## 6. Apprendre et évaluer le résidu avec π0.5 dans la boucle

Dans l’environnement client Python 3.10 de CARLA, installer aussi le petit client WebSocket depuis le dossier fourni dans ce dépôt. Le serveur de politique écoute sur localhost. Lancer client et serveurs sur la même machine ou établir un accès local aux ports. Sur Windows, remplacer les variables Bash par les chemins correspondants.

```bash
python -m pip install ./vendor/openpi/packages/openpi-client
python -m parking.experiment train-rl --backend carla --policy pi05 --steps 30000 --seed 42 --out runs/carla-sac
python -m parking.experiment evaluate --backend carla --policy pi05 --seed 2000000 --episodes 30 --compare-rl --out runs/carla-sac
```

Les branches nominale et résiduelle reçoivent les mêmes configurations initiales. Le générateur π0.5 peut tirer un bruit différent entre passages. Pour quantifier cette variabilité, répéter l’évaluation sur plusieurs tirages et sur plusieurs graines d’apprentissage. Archiver adresse/version de politique, empreinte du checkpoint, table par épisode et exemples d’échecs. Pour un test d’attribution déterministe, figer également la clé de bruit ou mettre le nominal en cache sur des observations strictement identiques.

## 7. Résultats rejoués et diagnostic

| Banc CPU, 20 graines réservées | Imitation légère | Imitation + SAC, 6 000 pas |
|---|---:|---:|
| Réussites | 20/20 | 0/20 |
| Collisions | 0/20 | 20/20 |
| Erreur moyenne du centre au terme de l’épisode | 0,114 m | 2,153 m |
| Erreur moyenne de cap | 0,429° | 23,085° |

L’expert a fourni 32 démonstrations acceptées. Après agrégation des états de rattrapage, l’imitation a utilisé 12 086 états étiquetés. Dans cette géométrie étroite et sur cette graine, SAC dégrade un nominal déjà solide. Une expérience suivante doit tester une pénalité explicite sur l’amplitude du résidu, différentes bornes et une validation séparée pour choisir le checkpoint. Conserver les vingt graines de test pour le jugement final. Ces résultats CPU ne mesurent pas le transfert visuel de π0.5. Le parcours lourd demande une exécution dédiée avant de lui attribuer un taux de réussite.

**Ordre de diagnostic.** Si l’expert CARLA échoue sur tous les épisodes, vérifier d’abord repère, sens de marche, dimensions et frein de l’interface. Si les images arrivent en décalage, comparer les numéros de frame et l’horloge synchrone. Si l’expert réussit et π0.5 échoue, vérifier ordre avant/arrière, ordre direction/vitesse et dénormalisation, puis comparer quelques commandes en rejeu hors ligne. Si seul le résidu échoue, comparer ses corrections avant saturation au dégagement et à l’instant du premier contact.

**Carte du code.** `parking/core.py` définit la géométrie, l’expert et le banc CPU. `parking/carla_backend.py` implémente la simulation visuelle. `parking/policies.py` réunit l’imitation légère et le client π0.5. `pi05_pipeline.py` gère données, fine-tuning et serveur. `parking/experiment.py` orchestre collecte, optimisation et comparaison. `test_parking.py` vérifie la géométrie, les deux côtés d’approche et la mémorisation d’un contact.
