# Tweet Sentiment API

API REST qui prédit le sentiment (**Positive** / **Negative**) d'un tweet, à partir d'un
modèle Keras entraîné et d'un tokenizer sauvegardé.

- **Framework** : FastAPI + Uvicorn
- **Modèle** : réseau de neurones Keras (TensorFlow 2.15), séquences de 30 tokens
- **Langue analysée** : anglais (stopwords et stemmer NLTK anglais)
- **Python** : 3.10.12

---

## Sommaire

1. [Vue d'ensemble](#1-vue-densemble)
2. [Architecture](#2-architecture)
3. [Le pipeline de prédiction en détail](#3-le-pipeline-de-prédiction-en-détail)
4. [Structure du dépôt](#4-structure-du-dépôt)
5. [Le modèle : où le trouver](#5-le-modèle--où-le-trouver)
6. [Démarrage rapide (local)](#6-démarrage-rapide-local)
7. [Référence de l'API](#7-référence-de-lapi)
8. [Docker](#8-docker)
9. [Tests](#9-tests)
10. [CI/CD (GitHub Actions)](#10-cicd-github-actions)
11. [Qualité de code](#11-qualité-de-code)
12. [Dépannage](#12-dépannage)

---

## 1. Vue d'ensemble

Le client envoie un texte, l'API le nettoie, le transforme en séquence d'entiers,
l'envoie au modèle, et renvoie un sentiment.

```mermaid
flowchart LR
    C["Client<br/>(curl, Postman,<br/>get_tweetsentiment.py)"]
    subgraph API["API FastAPI :8000"]
        direction TB
        EP["POST /predict"]
        PRE["TextPreprocessor<br/>nettoyage + stopwords"]
        TOK["Tokenizer<br/>texte → entiers"]
        MOD["Modèle Keras<br/>score ∈ [0,1]"]
        EP --> PRE --> TOK --> MOD
    end
    C -->|"POST JSON : text"| API
    API -->|"JSON : sentiment"| C

    MF[("model_files/<br/>model.keras<br/>tokenizer.pickle")]
    MF -.chargés au<br/>démarrage.-> API
```

**Point clé** : le modèle et le tokenizer sont chargés **une seule fois au démarrage**
du process, pas à chaque requête. Le premier démarrage est donc lent (quelques
secondes), les prédictions suivantes sont rapides.

---

## 2. Architecture

### Modules et responsabilités

```mermaid
classDiagram
    class app_py {
        <<module src/app.py>>
        +app : FastAPI
        +read_root() dict
        +prediction(Tweet) dict
    }
    class Tweet {
        <<pydantic BaseModel>>
        +text : str [max 280]
    }
    class TextPreprocessor {
        -stop_words : Set~str~
        -stemmer : SnowballStemmer
        -text_cleaning_re : str
        +preprocess(text, stem=False) str
    }
    class ModelLoader {
        -model_path : str
        -tokenizer_path : str
        -model : keras.Model
        -tokenizer : Tokenizer
        -_load_model() Model
        -_load_tokenizer() Tokenizer
        +predict_sentiment(text, preprocessor) dict
    }

    app_py --> Tweet : valide l'entrée
    app_py --> TextPreprocessor : instancie 1x
    app_py --> ModelLoader : instancie 1x
    ModelLoader ..> TextPreprocessor : utilise
```

| Fichier | Rôle |
|---|---|
| `main.py` | Point d'entrée : lance Uvicorn sur `0.0.0.0:8000` |
| `src/app.py` | Déclare l'app FastAPI, le schéma `Tweet`, les endpoints, le CORS |
| `src/text_preprocessing.py` | Nettoyage du texte (regex, stopwords, stemming optionnel) |
| `src/model_loader.py` | Chargement du modèle/tokenizer et inférence |
| `get_tweetsentiment.py` | Client CLI pour interroger l'API |
| `test_api.py` | Test end-to-end contre une API déjà démarrée (utilisé en CI) |
| `tests/` | Tests unitaires Pytest |

### Déploiement local vs conteneur

```mermaid
flowchart TB
    subgraph host["Machine hôte"]
        direction TB
        subgraph ctn["Conteneur Docker"]
            U["Uvicorn :8000"]
            V["/app/_local_model_files<br/>(volume monté)"]
            U --- V
        end
        D["Dossier local<br/>contenant model.keras"]
        D -. "-v (bind mount)" .-> V
        NAV["Navigateur / curl<br/>localhost:8000"]
    end
    NAV -->|"-p 8000:8000"| U
```

---

## 3. Le pipeline de prédiction en détail

```mermaid
sequenceDiagram
    autonumber
    participant Cl as Client
    participant FA as FastAPI
    participant Pyd as Pydantic (Tweet)
    participant Pre as TextPreprocessor
    participant Tk as Tokenizer
    participant Mo as Modèle Keras

    Cl->>FA: POST /predict {"text": "I love this!"}
    FA->>Pyd: validation (str, max_length=280)
    alt texte invalide / > 280 car.
        Pyd-->>Cl: 422 Unprocessable Entity
    else texte valide
        Pyd->>Pre: preprocess("I love this!")
        Note over Pre: lower() → regex de nettoyage<br/>(@mentions, URLs, ponctuation)<br/>→ retrait des stopwords anglais
        Pre->>Tk: "love" (ex.)
        Tk->>Tk: texts_to_sequences → [42]
        Tk->>Mo: pad_sequences(maxlen=30) → [0,...,0,42]
        Mo->>Mo: predict() → score 0.87
        Note over Mo: score > 0.5 → "Positive"<br/>score ≤ 0.5 → "Negative"
        Mo-->>Cl: 200 {"sentiment": "Positive"}
    end
```

### Transformation du texte, étape par étape

Exemple avec `"yeeeees freaking!!$$$ handsome @someone wait till new moon night museum 2!"` :

| Étape | Résultat |
|---|---|
| 1. Entrée brute | `yeeeees freaking!!$$$ handsome @someone wait till new moon night museum 2!` |
| 2. `lower()` + regex `@\S+\|https?:\S+\|[^A-Za-z0-9]+` → espace | `yeeeees freaking handsome wait till new moon night museum 2` |
| 3. Retrait des stopwords anglais | `yeeeees freaking handsome wait till new moon night museum 2` |
| 4. `texts_to_sequences` | `[412, 1893, 2201, 57, 311, 24, 905, 188, 1702, 9]` |
| 5. `pad_sequences(maxlen=30)` | `[0, 0, ..., 0, 412, 1893, ..., 9]` (longueur 30) |
| 6. `model.predict()` | `0.9123` |
| 7. Seuil 0.5 | `"Positive"` |

> **Note** : le stemming (`stem=True`) existe dans `TextPreprocessor.preprocess` mais
> n'est **pas** activé par l'API, car le tokenizer a été entraîné sur du texte non stemmé.
> Ne l'activez pas sans réentraîner le modèle.

---

## 4. Structure du dépôt

```
fastAPI_App_Tweets/
├── .github/
│   └── workflows/
│       ├── test_api.yml         # CI : pytest + tests E2E + Postman/Newman
│       ├── docker-publish.yml   # build + push de l'image sur GHCR (tags v*)
│       ├── gcp_main.yml         # orchestrateur (squelette)
│       └── gcp_infra1.yml       # job appelé (squelette)
├── model_files/
│   ├── tokenizer.pickle         # versionné (~13 Mo)
│   └── model.keras              # ABSENT du dépôt → à télécharger (cf. §5)
├── src/
│   ├── __init__.py
│   ├── app.py                   # app FastAPI + endpoints
│   ├── model_paths.py           # résolution du chemin du modèle
│   ├── model_loader.py          # chargement modèle + inférence
│   └── text_preprocessing.py    # nettoyage du texte
├── tests/
│   ├── __init__.py
│   ├── test_app.py              # endpoints via TestClient
│   ├── test_model_loader.py     # inférence
│   ├── test_model_path.py       # résolution du modèle (sans TensorFlow)
│   └── test_text_preprocessing.py
├── Dockerfile
├── .dockerignore
├── main.py                      # lanceur Uvicorn
├── get_tweetsentiment.py        # client CLI
├── test_api.py                  # test E2E (hors pytest, lancé à la main/CI)
├── requirements.txt
├── pytest.ini                   # testpaths = tests
├── .pre-commit-config.yaml      # ruff + black
└── TweetsSentimentTests_localhost_postman_collection.json
```

---

## 5. Le modèle : où le trouver

`model_files/model.keras` **n'est pas versionné** (trop volumineux). L'application le
cherche dans cet ordre :

```mermaid
flowchart LR
    S["Démarrage"] --> A{"model_files/model.keras<br/>existe ?"}
    A -->|oui| OK["Chargement"]
    A -->|non| B["Repli sur<br/>_local_model_files/model.keras"]
    B --> OK
    OK --> R["API prête"]
```

Source d'origine, toujours référencée par la CI :

```bash
aws s3 cp s3://bucketawstestrl1/test1/model.keras ./model_files/model.keras
```

> ⚠️ **Ce bucket S3 n'existe plus** (`NoSuchBucket`). Le modèle n'est donc plus
> téléchargeable, et l'étape correspondante de `test_api.yml` échouerait. Projet ancien,
> conservé en l'état : aucune autre source n'est prévue.

Sans ce fichier, **l'API ne démarre pas** : `resolve_model_path` (dans
`src/model_paths.py`) lève une `FileNotFoundError` énumérant les chemins testés et
rappelant comment monter le volume.

Le fichier pèse **338 Mo** sur disque et occupe ~350 Mo en RAM une fois chargé : prévoir
au moins 2 Go pour le conteneur.

---

## 6. Démarrage rapide (local)

```bash
# 1. Python 3.10.12 recommandé
python -m venv .venv
source .venv/bin/activate        # Windows : .venv\Scripts\Activate.ps1

# 2. Dépendances
pip install -r requirements.txt
pip install requests             # requis par get_tweetsentiment.py / test_api.py

# 3. Récupérer le modèle (cf. §5) dans model_files/

# 4. Lancer l'API
python main.py
```

- API : <http://localhost:8000>
- Documentation interactive (Swagger UI) : <http://localhost:8000/docs>
- Schéma OpenAPI : <http://localhost:8000/openapi.json>

### Interroger l'API

```bash
# via le client fourni
python get_tweetsentiment.py "I really love this movie"

# via curl
curl -X POST http://localhost:8000/predict \
  -H "Content-Type: application/json" \
  -d '{"text": "I really love this movie"}'
```

---

## 7. Référence de l'API

### `GET /`

Vérification de vie.

```json
{ "Hello": "World.....!!!!" }
```

### `GET /health`

Indique si le modèle est réellement chargé. Utile comme `HEALTHCHECK` de conteneur :
l'API n'accepte les connexions qu'une fois le modèle en mémoire, ce qui prend **environ
une minute à froid** (65 s mesurées sur le poste Docker).

```json
{
  "status": "ok",
  "version": "1.0.0",
  "model_loaded": true,
  "model_path": "_local_model_files/model.keras",
  "tokenizer_path": "model_files/tokenizer.pickle"
}
```

### `POST /predict`

**Corps de la requête**

| Champ | Type | Contrainte | Description |
|---|---|---|---|
| `text` | `string` | obligatoire, ≤ 280 caractères | Texte du tweet à analyser |

```json
{ "text": "nooo danny kicked adam totally going win" }
```

**Réponse `200`**

```json
{ "sentiment": "Negative" }
```

| Valeur | Condition |
|---|---|
| `"Positive"` | score du modèle > 0.5 |
| `"Negative"` | score du modèle ≤ 0.5 |

**Réponse `422`** — texte manquant, de mauvais type, ou de plus de 280 caractères.

> Le score numérique est calculé par `ModelLoader.predict_sentiment` mais **n'est pas
> exposé** dans la réponse HTTP.

---

## 8. Docker

La voie recommandée est de **construire l'image depuis le dépôt** : le `Dockerfile`
fourni est multi-stage, basé sur `python:3.10.12-slim`, tourne en utilisateur non-root
et embarque le corpus NLTK (aucun téléchargement au démarrage).

Une image historique existe sur GHCR (`ghcr.io/lamjoun/tweetsentimentapi`), mais elle est
**privée** : un `docker pull` anonyme renvoie `403 DENIED`. Elle n'est donc utilisable
qu'avec un compte autorisé.

### Construire et lancer l'image (recommandé)

```bash
docker build -t tweetsentimentapi:local .

docker run -p 8000:8000 \
  -v /chemin/local/vers/model_files:/app/_local_model_files \
  tweetsentimentapi:local
```

La construction installe TensorFlow : comptez une dizaine de minutes la première fois.

### Publication automatique sur GHCR

Le workflow `.github/workflows/docker-publish.yml` construit et pousse l'image à chaque
tag `v*` (ou manuellement via *Run workflow*). L'image de 2024 présente sur GHCR, elle,
avait été poussée à la main : rien dans le dépôt ne permettait de la reconstruire.

```bash
git tag v1.0.0 && git push origin v1.0.0
```

### Caractéristiques de l'image GHCR historique

| Propriété | Valeur |
|---|---|
| Base | `python:3.10.12` (image complète) |
| Taille | ~3,7 Go |
| `WorkingDir` | `/app` |
| `Cmd` | `uvicorn src.app:app --host 0.0.0.0 --port 8000` |
| `User` | `root` |
| Port exposé | `8000/tcp` |

```bash
docker run -p 8000:8000 \
  -v /chemin/local/vers/model_files:/app/_local_model_files \
  ghcr.io/lamjoun/tweetsentimentapi
```

> ⚠️ **Piège classique** : les options `-p` et `-v` doivent précéder le nom de l'image.
> Placées après, Docker les interprète comme la commande à exécuter dans le conteneur,
> et le conteneur échoue au démarrage.

Sous PowerShell (Windows) :

```powershell
docker run -p 8000:8000 `
  -v C:\chemin\local\vers\model_files:/app/_local_model_files `
  ghcr.io/lamjoun/tweetsentimentapi
```

| Option | Rôle |
|---|---|
| `-p 8000:8000` | Mappe le port 8000 du conteneur sur le port 8000 de l'hôte |
| `-v ...:/app/_local_model_files` | Monte le dossier contenant `model.keras`, que l'application lit en repli (cf. §5) |

Le dossier monté doit contenir `model.keras`. Vérification :

```bash
curl http://localhost:8000/
```

---

## 9. Tests

```mermaid
flowchart TB
    subgraph U["Tests unitaires — pytest"]
        direction LR
        T1["test_text_preprocessing.py<br/>nettoyage du texte"]
        T2["test_model_loader.py<br/>inférence (modèle requis)"]
        T3["test_app.py<br/>endpoints via TestClient"]
    end
    subgraph E["Tests end-to-end — API démarrée"]
        direction LR
        T4["test_api.py<br/>cas positif / négatif"]
        T5["Newman<br/>collection Postman"]
    end
    U --> E
```

### Tests unitaires

```bash
pytest          # pytest.ini → testpaths = tests
```

`tests/test_model_loader.py` et `tests/test_app.py` nécessitent `model.keras` et
TensorFlow. Les deux autres fichiers s'exécutent sans modèle ni TensorFlow, ce qui permet
un retour rapide :

```bash
pytest tests/test_model_path.py tests/test_text_preprocessing.py -q
```

### Tests end-to-end

Nécessitent une API déjà lancée sur `localhost:8000`.

```bash
python test_api.py      # attend un sentiment "Positive"
python test_api.py N    # attend un sentiment "Negative"
```

### Tests Postman

```bash
npm install -g newman
newman run TweetsSentimentTests_localhost_postman_collection.json \
  --reporters cli,junit --reporter-junit-export newman-results.xml
```

---

## 10. CI/CD (GitHub Actions)

### `test_api.yml` — déclenchement **manuel** (`workflow_dispatch`)

```mermaid
flowchart TB
    A["Checkout"] --> B["Python 3.10.12"]
    B --> C["pip install -r requirements.txt<br/>+ boto3"]
    C --> D["Credentials AWS<br/>(secrets du dépôt)"]
    D --> E["aws s3 cp model.keras<br/>→ model_files/"]
    E --> F["pytest"]
    F --> G["nohup python main.py &<br/>+ attente du port"]
    G --> H["python test_api.py<br/>python test_api.py N"]
    H --> I["Node.js 18 + newman"]
    I --> J["newman run<br/>collection Postman"]
```

Secrets requis : `AWS_ACCESS_KEY_ID`, `AWS_SECRET_ACCESS_KEY` (région `eu-west-3`).

> ⚠️ Ce workflow **ne peut plus aboutir** : le bucket S3 d'où il télécharge le modèle a
> été supprimé (cf. §5). Il est conservé à titre documentaire. Le déclenchement est de
> toute façon manuel (`workflow_dispatch`), il ne casse donc aucun push.

### `gcp_main.yml` / `gcp_infra1.yml`

Squelettes de workflows réutilisables (`workflow_call`) : `gcp_main.yml` appelle
`gcp_infra1.yml`, qui se contente d'un `echo`. Aucune infrastructure GCP n'est
réellement provisionnée à ce stade.

---

## 11. Qualité de code

| Pratique | Outil / référence |
|---|---|
| Annotations de type | `typing` (PEP 484) |
| Validation des entrées | Pydantic (`Tweet`, `max_length=280`) |
| Docstrings | PEP 257 / PEP 287 |
| Lint + format | `ruff`, `black` via `.pre-commit-config.yaml` |
| Tests unitaires | `pytest` |
| Tests end-to-end | Postman + Newman |

```bash
pip install pre-commit
pre-commit install          # active les hooks ruff + black au commit
pre-commit run --all-files
```

---

## 12. Dépannage

| Symptôme | Cause probable | Solution |
|---|---|---|
| Erreur au démarrage sur `load_model` | `model.keras` absent | Récupérer le modèle (§5) dans `model_files/` ou `_local_model_files/` |
| `ModuleNotFoundError: keras.src.preprocessing` au chargement du tokenizer | Pickle produit par une autre version de Keras | Géré par le fallback de `ModelLoader._load_tokenizer`; sinon aligner la version TensorFlow sur `2.15.0` |
| `ModuleNotFoundError: No module named 'requests'` | `requests` absent de `requirements.txt` | `pip install requests` |
| Blocage ou erreur réseau à l'import de `text_preprocessing` | `nltk.download("stopwords")` s'exécute à l'import | Pré-télécharger les données NLTK, ou travailler en réseau disponible |
| `422` sur `/predict` | Champ `text` manquant ou > 280 caractères | Vérifier le corps JSON |
| Conteneur démarre puis s'arrête (`Exited (1)`) avec `OSError: No file or directory found at _local_model_files/model.keras` | Volume non monté, chemin erroné, ou dossier monté sans `model.keras` | Vérifier le chemin passé à `-v` et la présence du fichier |
| Conteneur en statut `Created` qui ne démarre jamais | `-p` / `-v` placés **après** le nom de l'image | Remettre les options avant le nom de l'image (cf. §8) |
| `Allocation of 348690000 exceeds 10% of free system memory` | Le modèle occupe ~350 Mo en RAM | Avertissement sans gravité ; prévoir ≥ 2 Go pour le conteneur |
