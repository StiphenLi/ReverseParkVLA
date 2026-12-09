# Reproduire le projet, de l’installation aux résultats

Toutes les commandes partent de la **racine du dépôt**, sauf le lancement du serveur CARLA. Les étapes « entraînement » sont à lancer par l’opérateur. Les autres préparent ou vérifient l’expérience sans optimiser de modèle.

Le scénario est une place fixe, deux obstacles et des départs perturbés à gauche/droite. La pose de la place est connue. Validation et test utilisent de nouvelles graines de ce scénario, pas des géométries inédites. Ce projet ne fournit pas un système de stationnement général.

## 1. Environnements et matériel

| Environnement | Plateforme / Python | Usage |
|---|---|---|
| CPU | Windows ou Linux, Python 3.11/3.12 | Tests, rejeu, graphiques, imitation légère et SAC |
| Client CARLA | Windows ou Linux x86-64, **Python 3.10** | Collecte RGB, contrôle, SAC et évaluation visuelle |
| Runtime π0.5 | **Linux, Python 3.11**, GPU NVIDIA visible dans JAX | LeRobot, statistiques, LoRA et inférence |

CARLA est un programme serveur séparé du package Python `carla`. Les environnements CARLA et π0.5 doivent rester distincts : leurs versions de Python et PyTorch diffèrent.

La révision openpi fournie a été testée en amont sous Ubuntu 22.04 ; elle annonce >22,5 Go de VRAM pour LoRA et >8 Go pour l’inférence. Ce sont des estimations amont, pas une mesure du parking. CARLA nécessite aussi un GPU pour ses caméras : tenir compte de sa consommation si les deux tournent sur la même machine. Prévoir de l’espace pour CUDA, poids de base, checkpoints complets et images. À titre de calcul, 100 épisodes de 130 pas et deux images 224×224×3 représentent environ 4 Go de RGB non compressé, avant conversion et copies. [Exigences openpi](https://github.com/Physical-Intelligence/openpi/tree/215abfb217dbac7d5f1273282331b9b1866c0479#requirements), [installation CARLA](https://carla.readthedocs.io/en/0.9.15/start_quickstart/).

## 2. Installation et vérification CPU

```bash
git clone https://github.com/StiphenLi/pi05-autonomous-parking.git
cd pi05-autonomous-parking
```

Linux :

```bash
python3.11 -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip
# Option CPU seule, pour éviter de télécharger CUDA avec PyTorch :
python -m pip install torch==2.6.0 --index-url https://download.pytorch.org/whl/cpu
python -m pip install -r requirements.txt
```

Windows PowerShell :

```powershell
py -3.11 -m venv .venv
.venv\Scripts\python.exe -m pip install --upgrade pip
.venv\Scripts\python.exe -m pip install -r requirements.txt
```

Sous Windows, remplacer `python` ci-dessous par `.venv\Scripts\python.exe` ou activer l’environnement. Cela évite de modifier la politique d’exécution PowerShell.

```bash
python -m parking.doctor
python -m unittest discover -s . -p "test_*.py" -v
python replay_reference.py --out runs/reference-replay
python -m parking.report --run runs/reference-replay
```

Ouvrir `runs/reference-replay/report/index.html`. Le HTML est autonome ; les PNG, CSV et JSON restent disponibles séparément. Ces commandes **ne réentraînent rien**. Le dossier de rejeu doit être nouveau/vide.

Les poids fournis donnent 20/20 réussites pour l’imitation et 0/20 avec 20 collisions pour SAC. De petites différences numériques entre plateformes sont possibles. Ce sont des résultats CPU, pas π0.5.

## 3. Installer CARLA 0.9.15

Télécharger le paquet serveur pour votre système depuis la [publication officielle 0.9.15](https://github.com/carla-simulator/carla/releases/tag/0.9.15), puis extraire l’archive. Les cartes supplémentaires sont inutiles : le backend construit une carte OpenDRIVE. `pip install carla` n’installe pas ce serveur.

Depuis le dossier extrait, terminal Linux avec un utilisateur non root :

```bash
./CarlaUE4.sh -RenderOffScreen -carla-rpc-port=2000
```

Windows :

```powershell
.\CarlaUE4.exe -RenderOffScreen -carla-rpc-port=2000
```

Garder ce terminal ouvert. Ne pas désactiver le rendu RGB. Le backend **remplace la carte du serveur ciblé**, crée ses acteurs et avance l’horloge synchrone ; réserver cette session à l’expérience. Il restaure les réglages de simulation à la fermeture, mais pas l’ancienne carte.

Dans un deuxième terminal, à la racine du dépôt :

```bash
python3.10 -m venv .venv-carla
source .venv-carla/bin/activate
python -m pip install --upgrade pip
python -m pip install torch==2.6.0 --index-url https://download.pytorch.org/whl/cpu
python -m pip install -r requirements-carla.txt
python -m parking.doctor --carla --out runs/carla-doctor.json
```

Windows : créer avec `py -3.10 -m venv .venv-carla`, puis utiliser `.venv-carla\Scripts\python.exe`. CARLA 0.9.15 ne fournit pas de roue Python 3.11 ; une erreur « No matching distribution » demande de corriger l’interpréteur.

`doctor --carla` se connecte sans changer la carte. Vérifier ensuite réellement l’expert :

```bash
python -m parking.experiment evaluate --backend carla --policy expert --seed 80 --episodes 8 --out runs/carla-expert-check
python -m parking.report --run runs/carla-expert-check
```

**Ne pas collecter massivement si l’expert échoue systématiquement.** Vérifier sens de marche, pose d’essieu et dimensions Tesla ; la physique CARLA diffère du banc bicyclette. Observer des réussites des deux côtés avant d’adapter π0.5.

## 4. Obtenir et contrôler les données

Il n’y a **pas de dataset d’images de parking prêt à télécharger dans ce dépôt**. Les démonstrations sont générées par l’expert CARLA. `reference/` contient des modèles et résultats CPU. Aucun dataset externe comme DLP n’est requis.

Avec le client Python 3.10 et CARLA actif :

```bash
python -m parking.experiment demos --backend carla --seed 0 --episodes 100 --save-images --out runs/carla-train
python -m parking.experiment demos --backend carla --seed 100000 --episodes 20 --save-images --out runs/carla-validation
python -m parking.experiment demos --backend carla --seed 2000000 --episodes 30 --save-images --out runs/carla-test
python -m parking.data_check --train runs/carla-train/episodes --validation runs/carla-validation/episodes --test runs/carla-test/episodes --out runs/data-check
```

`--episodes` compte les tentatives, pas les succès garantis. Les échecs figurent dans `collection.json` et sont exclus des NPZ supervisés. Une collecte avec images n’entraîne aucun modèle. Employer un nouveau dossier pour chaque collecte.

Chaque NPZ contient `front`, `rear` (RGB uint8 224×224), `state` (N×7), `actions` (N×2), `frame`, `timestamp`. L’observation précède sa commande ; frames consécutives, intervalle 0,1 s. Le vérificateur refuse fichiers mal formés, graines répétées et copies identiques entre jeux. Inspecter `runs/data-check/*-cameras.png` : vues avant/arrière distinctes, place/obstacles visibles, pas d’images noires. `manifest.json` conserve les empreintes SHA-256.

Domaines : entraînement SAC `[0, 99999]`, validation à partir de `100000`, test à partir de `2000000`. Garder ces domaines séparés. Ne jamais convertir validation/test dans le dataset d’entraînement, ni ajuster les statistiques dessus. L’évaluation en boucle fermée conserve toutes les graines demandées, même si l’expert a échoué à les collecter.

Sur deux machines, copier `episodes/` et `collection.json` vers la machine GPU en conservant l’arborescence. Les manifestes permettent de vérifier les données transférées.

## 5. Préparer π0.5 sans entraînement

Installer `uv` selon la [documentation officielle](https://docs.astral.sh/uv/getting-started/installation/), puis vérifier `uv --version` et `nvidia-smi`. Le lanceur utilise Python 3.11 et `vendor/openpi/uv.lock`, pas les branches actuelles d’openpi ou LeRobot.

```bash
python3 scripts/visual_runtime.py setup
python3 scripts/visual_runtime.py doctor --work runs/pi05
python3 scripts/visual_runtime.py download
python3 scripts/visual_runtime.py convert --episodes runs/carla-train/episodes
python3 scripts/visual_runtime.py stats --work runs/pi05 --batch 2
python3 scripts/visual_runtime.py check --work runs/pi05 --batch 2
```

`download` télécharge le tokenizer PaliGemma et les paramètres publics **π0.5 base**, sans entraîner ni instancier le modèle. Ce téléchargement peut être volumineux ; les fichiers sont mis en cache.

| Chemin par défaut | Contenu |
|---|---|
| `vendor/openpi/.venv/` | Environnement JAX/Linux |
| `runs/openpi-cache/` | Tokenizer et poids téléchargés |
| `runs/lerobot/local/central_parking/` | Entraînement converti et `source_manifest.json` |
| `runs/pi05/assets/pi05_central_parking/local/central_parking/norm_stats.json` | Statistiques d’entraînement |
| `runs/pi05/check.json` | Appareils JAX, batch et comptage LoRA |

`check` lit un batch transformé et construit les formes abstraites du modèle : horizon 10, padding à 32 canaux, images, filtre LoRA non vide. Il ne charge pas les valeurs du checkpoint de base et ne fait aucune mise à jour d’optimiseur. Il ne prouve ni compatibilité complète des poids ni convergence. `doctor`/`check` échouent si JAX ne voit pas de GPU.

On peut définir `HF_LEROBOT_HOME`/`OPENPI_DATA_HOME` pour employer un autre disque ; conserver les **mêmes valeurs et le même `--work`** à toutes les étapes. La conversion refuse d’écraser un dataset existant. Après une conversion interrompue, choisir un nouvel emplacement ; si les données changent, recalculer les statistiques.

Si GCS échoue, vérifier l’accès réseau et installer `gsutil` via le [Google Cloud CLI](https://cloud.google.com/storage/docs/gsutil_install). Aucun secret ne doit être ajouté au dépôt. Un miroir local peut être passé avec `--weights /chemin/pi05_base/params` à l’entraînement.

**Point d’arrêt avant entraînement :** expert CARLA réussi, images inspectées, jeux disjoints, conversion/statistiques terminées, GPU visible, `check` réussi.

## 6. Entraînement LoRA — à lancer par l’opérateur

```bash
python3 scripts/visual_runtime.py train --work runs/pi05 --experiment parking_lora --seed 42 --batch 2 --steps 4000
```

Les deux premières dimensions de l’action supervisent braquage et vitesse signée normalisés. Les 30 autres sorties ne sont pas supervisées et sont retirées à l’inférence. Seuls les adaptateurs LoRA de l’expert d’action sont entraînables. Ces réglages sont un point de départ expérimental, sans garantie de réussite automobile.

Journaux : `runs/pi05/logs/parking_lora/train.log`, avec métadonnées et empreinte des statistiques. Checkpoints : `runs/pi05/checkpoints/pi05_central_parking/parking_lora/<pas>/`. Les sauvegardes périodiques sont conservées pour le choix sur validation. Prévoir de l’espace : elles contiennent aussi les poids gelés.

Reprise avec les mêmes chemins, graine, batch et configuration :

```bash
python3 scripts/visual_runtime.py train --work runs/pi05 --experiment parking_lora --seed 42 --batch 2 --steps 4000 --resume
```

`--steps` est le total cible. Pour une nouvelle campagne, changer `--experiment`. La reprise restaure modèle et optimiseur, sans garantir le même ordre exact des batchs qu’une exécution ininterrompue. Ne pas changer les données/statistiques entre-temps.

## 7. Servir et valider le modèle

Choisir un **dossier de pas complet**, avec `params/` et `assets/local/central_parking/norm_stats.json`. Après 4 000 étapes, le dernier est normalement `3999` (indexation à zéro), à vérifier sur disque.

Terminal serveur π0.5 :

```bash
CHECKPOINT="$PWD/runs/pi05/checkpoints/pi05_central_parking/parking_lora/3999"
python3 scripts/visual_runtime.py serve --work runs/pi05 --checkpoint "$CHECKPOINT"
```

Deuxième terminal :

```bash
python3 scripts/visual_runtime.py offline --episodes runs/carla-validation/episodes --out runs/pi05/validation-offline.json
```

Le JSON donne MAE/RMSE normalisées et en radians/m/s. Il mesure l’imitation sur images d’expert, pas les réussites en boucle fermée. Choisir les checkpoints sur validation, puis vérifier leur conduite dans CARLA :

```bash
python -m parking.experiment evaluate --backend carla --policy pi05 --seed 100000 --episodes 20 --out runs/pi05-validation-loop
python -m parking.report --run runs/pi05-validation-loop
```

Ces dernières commandes utilisent le client CARLA. Le serveur de politique écoute sur `127.0.0.1:8000`. Pour un GPU distant, ouvrir depuis la machine CARLA un tunnel `ssh -L 8000:127.0.0.1:8000 utilisateur@machine-gpu`. `--host` adresse CARLA ; `--pi-host` permet une adresse de politique distincte. Les attentes de connexion/inférence sont bornées à 60/120 secondes par défaut.

## 8. Entraînement SAC et test final — à lancer par l’opérateur

Dans l’environnement CARLA, avec les deux serveurs actifs :

```bash
python -m parking.experiment train-rl --backend carla --policy pi05 --steps 30000 --seed 42 --out runs/carla-sac
python -m parking.experiment evaluate --backend carla --policy pi05 --seed 100000 --episodes 20 --compare-rl --model-dir runs/carla-sac --out runs/carla-sac-validation
# Après fixation des réglages :
python -m parking.experiment evaluate --backend carla --policy pi05 --seed 2000000 --episodes 30 --compare-rl --model-dir runs/carla-sac --out runs/carla-sac-test
python -m parking.report --run runs/carla-sac-test
```

Conserver le même checkpoint π0.5 pour apprendre et évaluer un résidu. Archiver le checkpoint avec ses résultats. Les métadonnées conservent versions, arguments, révision Git et identité déclarée du serveur. Les modèles CPU ont une empreinte SHA-256 ; pour π0.5, le chemin du checkpoint et l’empreinte des statistiques ne constituent pas une empreinte de tous les poids.

SAC écrit `residual.zip`, `monitor.csv`, `progress.csv` et `training_metadata.json`. Un résidu existant n’est pas écrasé. La reprise SAC n’est pas implémentée ; utiliser un nouveau dossier pour une nouvelle campagne. Les deux branches d’évaluation partagent les graines de départ, mais π0.5 tire un bruit différent : répéter les graines d’apprentissage et les évaluations.

L’évaluation exporte tous les épisodes (`evaluation.csv/json`), trajectoire/commandes du premier (`first_episode_trace.csv`) et métadonnées. Le rapport affiche réussite, contacts, expirations, erreurs finales et succès appariés. La trajectoire est un diagnostic 2D, pas une vidéo CARLA.

## 9. Entraînement CPU facultatif

```bash
python -m parking.experiment demos --episodes 32 --seed 0 --out runs/cpu-new
python -m parking.experiment train-rl --steps 6000 --seed 42 --out runs/cpu-new
python -m parking.experiment evaluate --episodes 20 --seed 2000000 --compare-rl --model-dir runs/cpu-new --out runs/cpu-new-test
python -m parking.report --run runs/cpu-new-test
```

Ici `demos` **entraîne** l’imitation légère et fait les passes DAgger. Ce parcours ne modifie pas π0.5.

## 10. Qualification et remise

L’audit local couvre les tests CPU/interfaces, le rejeu et les rapports. La machine d’audit ne fournit ni serveur CARLA ni runtime Linux GPU utilisable : collecte réelle, conversion LeRobot exécutée, chargement des poids π0.5 et apprentissage restent à valider sur la machine cible. Voir [l’audit](audit-2026-12-09.md).

Transmettre tout le dépôt corrigé avec les licences `vendor/` et ce guide. Exclure `.venv`, `.tools` et les caches. Pour transmettre une expérience, joindre checkpoint, statistiques, manifestes, journaux et résultats. La CI CPU ne remplace pas la qualification GPU/CARLA.
