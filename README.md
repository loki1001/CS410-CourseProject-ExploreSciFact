# Explore SciFact: Evidence Search for Scientific Claims

CS410 Course Project  
Lokaranjan Munta (`lmunta2`)

Explore SciFact takes a scientific claim, retrieves relevant research abstracts, and highlights sentences for inspection. Users can compare retrieval methods and read selected passages within their full abstracts.

**Live app:** [Explore SciFact](https://cs410-explore-scifact.onrender.com/)

**Video tutorial:** [Illinois Media Space](https://mediaspace.illinois.edu/media/t/1_tic7bx7p) / [YouTube](https://youtu.be/LQTYZNdOZ2E)

The hosted app uses Gemini for cited summaries. Local runs support Gemini and Ollama.

The project includes:

- BM25 and query likelihood with Dirichlet smoothing.
- Semantic retrieval and hybrid BM25–semantic retrieval.
- TF-IDF similarity and logistic regression for sentence selection.
- A Flask interface and command-line search.
- Optional cited summaries using Gemini or a local Ollama model.

Retrieved papers and highlighted sentences are model predictions. The system does not determine whether a claim is true.

## 1. Setup and quickstart

The commands below use a macOS/Linux shell. Windows users can use the WSL2 route below before following the Linux commands.

### Windows through WSL2

Use Ubuntu under WSL2 to follow the Linux setup instructions.

Open **PowerShell as Administrator** and run:

```powershell
wsl --install -d Ubuntu
```

Restart if prompted, open Ubuntu, and complete its initial setup. Then run the project's Linux commands inside the **Ubuntu terminal**, including the optional Ollama setup. See [Microsoft's WSL installation guide](https://learn.microsoft.com/en-us/windows/wsl/install).

This is a suggested Windows route; the project has not yet been tested under WSL2.

### Install uv

On a minimal Ubuntu installation, prepare the OS utilities used by the setup and optional installers:

```bash
sudo apt-get update
sudo apt-get install -y ca-certificates curl bzip2 xz-utils zstd libgomp1
```

If uv is not installed, use its [official installer](https://docs.astral.sh/uv/getting-started/installation/):

```bash
curl -LsSf https://astral.sh/uv/install.sh | sh
source "$HOME/.local/bin/env"
```

uv can download Python when the requested version is not already installed.

### Get the project

Clone the repository with Git, then enter its directory:

```bash
git clone https://github.com/loki1001/CS410-CourseProject-ExploreSciFact.git
cd CS410-CourseProject-ExploreSciFact
```

### Create the environment

```bash
uv venv --python 3.12 --seed .venv
source .venv/bin/activate
python -m pip install -r requirements-ui.txt
```

The UI requirements include the base requirements, so NumPy, scikit-learn, Flask, and their dependencies are installed automatically.

For later terminal sessions, activate the existing environment:

```bash
source .venv/bin/activate
```

### Download the data and start the interface

```bash
python download_data.py
python app.py
```

Open:

```text
http://127.0.0.1:8000
```

Try this claim:

```text
Activation of PPM1D suppresses p53 function.
```

The basic interface supports BM25, Dirichlet retrieval, and both sentence selectors. Semantic retrieval and summaries require the optional setup below.

The project includes selected parameters in `settings.json`, so ordinary searches do not require retuning.

## 2. Using the interface

1. Enter a claim or choose an example.
2. Select a retrieval method or comparison.
3. Choose TF-IDF or logistic regression for sentence selection.
4. Select the number of papers and click **Search evidence**.
5. Open **Full abstract** to inspect the surrounding context.

The interface can compare BM25 with Dirichlet or display all four retrieval methods after the semantic dependencies are installed.

Highlighted sentences are predictions. Relevant evidence can support or contradict a claim. Sentence indices start at zero.

At startup, the application builds the lexical index and sentence vectors and fits logistic regression using the fitting claims. Semantic resources load when first requested.

Press `Ctrl+C` in the terminal to stop the server.

## 3. Command-line search

BM25 with TF-IDF sentence selection:

```bash
python search.py --claim "Activation of PPM1D suppresses p53 function." --top-k 3
```

Dirichlet retrieval with logistic regression:

```bash
python search.py --claim "Activation of PPM1D suppresses p53 function." --method dirichlet --sentence-method logistic --top-k 3
```

View available options:

```bash
python search.py --help
```

Search prints ranked papers and their complete abstracts. `[SELECTED]` marks sentences meeting the selected method's threshold.

Parameters can also be supplied explicitly:

```bash
python search.py --claim "Activation of PPM1D suppresses p53 function." --k1 1.2 --b 0.75 --sentence-threshold 0.35
```

## 4. Semantic and hybrid retrieval

Activate the main environment and install the semantic requirements:

```bash
source .venv/bin/activate
python -m pip install -r requirements-semantic.txt
```

Semantic search:

```bash
python search.py --claim "Activation of PPM1D suppresses p53 function." --method semantic --top-k 3
```

Hybrid search:

```bash
python search.py --claim "Activation of PPM1D suppresses p53 function." --method hybrid --top-k 3
```

These methods use `sentence-transformers/multi-qa-MiniLM-L6-cos-v1`. The first use downloads the encoder from Hugging Face and builds embeddings for the paper titles and abstracts.

Paper embeddings are stored in:

```text
data/scifact/semantic_embeddings.npz
```

Later runs reuse this file. Inputs longer than the encoder's 512-token limit are truncated.

Hybrid retrieval combines BM25 and semantic rankings using reciprocal rank fusion:

```text
RRF score = sum of 1 / (rrf_constant + rank)
```

Ranks start at one. The saved configuration uses candidate depth `10` and RRF constant `20`. Hybrid uses the BM25 parameters recorded during its tuning run.

After installing these dependencies, restart the interface to use Semantic, Hybrid, or the four-method comparison.

With a complete downloaded encoder cache, offline search can use:

```bash
HF_HUB_OFFLINE=1 python search.py --claim "Activation of PPM1D suppresses p53 function." --method hybrid --top-k 3
```

## 5. Optional cited summaries

Summary generation uses the full abstracts from up to the first three papers in one retrieval ranking. It returns up to three statements with sentence citations.

Ordinary search does not call a language model.

### Gemini

Install the optional dependencies:

```bash
python -m pip install -r requirements-synthesis.txt
```

On first setup, copy the configuration template:

```bash
cp .env.example .env
```

Open `.env` and enter your API key:

```dotenv
GEMINI_API_KEY=your-api-key
```

The project loads this file when Gemini is requested. Existing environment variables are not overwritten. Restart the application after changing the key.

The private `.env` file is ignored by Git. `.env.example` contains no key.

Generate a summary:

```bash
python search.py --claim "Activation of PPM1D suppresses p53 function." --top-k 3 --summarize --summary-provider gemini
```

The default Gemini model is `gemini-3.6-flash`.

### Local model with Ollama

Install Ollama using its [official download instructions](https://ollama.com/download).

Start the server if it is not already running:

```bash
ollama serve
```

In another terminal, download the default model:

```bash
ollama pull llama3.2:3b
```

Then run:

```bash
python search.py --claim "Activation of PPM1D suppresses p53 function." --top-k 3 --summarize --summary-provider local
```

Local summaries use Ollama at `http://127.0.0.1:11434` and require no API key.

### Summaries in the interface

Run a search, choose a provider and a retrieval method, then click **Generate cited summary**.

Citations such as `[5956380:5]` refer to a document ID and its zero-based sentence index. Citation links point to the sentence within the full abstract.

The program checks response structure and whether citation addresses exist in the supplied evidence. These checks do not establish that the cited sentences support every generated statement. Generated text can omit qualifications or contain unsupported details.

Summary quality is separate from the retrieval and sentence-selection metrics below.

## 6. Data and implementation

### Data files

The downloader obtains the original SciFact archive and extracts its original JSONL files into `data/scifact/`.

| File | Records | Contents |
| --- | ---: | --- |
| `corpus.jsonl` | 5,183 | Paper titles and abstracts |
| `claims_train.jsonl` | 809 | Original training claims and annotations |
| `claims_dev.jsonl` | 300 | Original development claims and annotations |

Abstracts are already divided into sentences. The project preserves those boundaries and their original indices.

Show dataset and claim-partition counts with:

```bash
python dataset.py
```

### Retrieval

- **BM25:** indexes titles and abstracts using sparse term counts, inverse document frequency, term-frequency saturation, and document-length normalization.
- **Dirichlet query likelihood:** scores query terms using a document language model smoothed with corpus term probabilities.
- **Semantic:** compares normalized claim and paper embeddings using cosine similarity.
- **Hybrid:** combines BM25 and semantic ranks using reciprocal rank fusion.

Lexical tokenization lowercases Unicode letters and numbers, splits punctuation and underscores, retains stopwords, and applies no stemming.

### Sentence selection

TF-IDF vectors are fitted on the original abstract sentences. Claim-to-sentence cosine similarity provides the TF-IDF selection score.

Logistic regression uses four features:

1. TF-IDF cosine similarity.
2. Claim-word coverage.
3. Sentence-word coverage.
4. Claim-bigram coverage.

The classifier uses `LogisticRegression(max_iter=300, class_weight="balanced")`.

A sentence is selected when its score meets the saved threshold. Sentences remain in their original abstract order.

### Claim partitions

Partitions are created reproducibly using seed `410`.

| Partition | Claims | Purpose |
| --- | ---: | --- |
| Fitting | 411 | Train logistic regression |
| Tuning | 105 | Select retrieval parameters and sentence thresholds |
| Evaluation | 300 | Report project results |

The partitions share no cited papers. A total of 293 original training claims are set aside to maintain this separation. The original files are not rewritten.

All 5,183 abstracts remain available for unsupervised indexing. Supervised classifier fitting uses only the fitting claims.

### Code organization

| File | Purpose |
| --- | --- |
| `download_data.py` | Download and extract SciFact |
| `dataset.py` | Load records, annotations, and partitions |
| `retrieval.py` | Tokenization, lexical index, BM25, and Dirichlet |
| `semantic_retrieval.py` | Encoder, paper embeddings, and semantic ranking |
| `hybrid_retrieval.py` | Reciprocal rank fusion |
| `sentences.py` | TF-IDF, sentence features, and logistic regression |
| `settings.py` | Parameter candidates and settings loading/saving |
| `search.py` | Command-line search |
| `app.py` | Flask interface |
| `synthesis.py` | Optional summary providers and citation validation |
| `evaluate.py` | Tuning and evaluation |
| `templates/` and `static/` | Interface template and stylesheet |

Active parameters are stored in `settings.json`. Its `hybrid` section holds the settings selected for hybrid retrieval. Each tuning command updates its own settings section.

## 7. Tuning and evaluation

Use the main environment for the following commands.

Tune the lexical methods and sentence thresholds:

```bash
python evaluate.py --tune
```

Evaluate the saved base settings:

```bash
python evaluate.py
```

After installing semantic dependencies, tune fusion and evaluate all four retrieval methods:

```bash
python evaluate.py --tune-hybrid
python evaluate.py --include-hybrid
```

Tuning and evaluation are separate. Evaluation commands load saved parameters rather than selecting them again.

| Method | Search |
| --- | --- |
| BM25 | 336 combinations of `k1` and `b` |
| Dirichlet | 10 smoothing values from 50 to 5000 |
| Sentence selectors | 101 thresholds per method, from 0 to 1 |
| Hybrid | 16 candidate-depth/RRF-constant combinations |

Selected settings:

| Component | Setting |
| --- | --- |
| BM25 | `k1=3.0`, `b=0.25` |
| Dirichlet | `mu=5000` |
| TF-IDF threshold | `0.23` |
| Logistic threshold | `0.68` |
| Hybrid | Candidate depth `10`, RRF constant `20` |

Reports, candidate trials, and per-claim results are saved under `results/`.

### Document retrieval results

| Method | nDCG@10 | Recall@10 |
| --- | ---: | ---: |
| BM25 | 0.8031 | 0.9100 |
| Dirichlet | 0.7785 | 0.9007 |
| Semantic | 0.7064 | 0.8168 |
| Hybrid | 0.8085 | 0.9395 |

These averages cover 188 evaluation claims with annotated relevant papers. The other 112 claims are skipped for retrieval metrics.

A paper is relevant when it appears in the claim's evidence annotations. Supporting and contradicting evidence both count. Unjudged papers receive zero gain under the available judgments; this does not establish scientific irrelevance.

Hybrid achieved slightly higher nDCG and higher recall than BM25 in this comparison. Semantic retrieval alone scored lower. These results do not establish statistical significance.

### Sentence-selection results

| Method | Precision | Recall | F1 |
| --- | ---: | ---: | ---: |
| TF-IDF | 0.3206 | 0.4372 | 0.3699 |
| Logistic regression | 0.3581 | 0.3689 | 0.3634 |

Sentence metrics pool 3,121 sentences from supplied cited abstracts, including 366 annotated positives. They evaluate the sentence-selection component rather than the complete pipeline after retrieval.

The evaluation claims are the original development set, which was inspected during implementation. They are not a pristine unseen official test set. Parameter selection uses the separate tuning claims.

### Example findings

- **Claim 1241:** semantic retrieval finds an annotated paper missed by the lexical top-ten lists, allowing hybrid to recover it.
- **Claim 1180:** a relevant paper appears in BM25's top ten but is lost during fusion, showing that hybrid can also hurt a query.
- **Claim 239:** differences such as "older appearance" versus "perceived age," and "aging" versus "ageing," illustrate limitations of exact lexical matching and the current sentence features.

## 8. Download requirements

Initial dataset, package, encoder, and Ollama-model downloads require internet access. Semantic and hybrid searches require a complete encoder cache.

If HTTPS certificate verification fails on a managed network or VPN, check the network's supported certificate configuration. Offline mode works only after the required model files have been downloaded.

## 9. Hosting on Render

Create a separate Python web service from the project repository. `.python-version` selects Python 3.12.16.

Build command:

```bash
bash build.sh
```

Start command:

```bash
GUNICORN_CMD_ARGS="" HF_HUB_CACHE="$PWD/data/scifact/model_cache" HF_HUB_OFFLINE=1 OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 gunicorn --workers 1 --timeout 180 --bind 0.0.0.0:$PORT 'app:create_app()'
```

The build installs CPU Torch and prepares SciFact, the encoder cache, and paper embeddings. The start command uses these build artifacts with one server worker.

Leave the Health Check Path empty to use Render's default TCP checks. A slow first search can occupy the worker longer than an HTTP health check allows.

The local interface offers Gemini and Ollama. Render sets `RENDER=true`, which limits the hosted summary selector to Gemini. All retrieval methods, sentence selectors, comparisons, highlights, and full abstracts remain available.

Set `GEMINI_API_KEY` as a secret environment variable on Render for cited summaries. Keep its value outside GitHub.

The free plan was tested with serial searches. Startup and semantic/hybrid comparisons can be slow; some comparisons took over two minutes.

## 10. Acknowledgments and AI Usage

- The majority of the implementation was done by me. Generative AI tools were used to clarify concepts, troubleshoot setup issues similar to those encountered in the MPs, generate initial UI boilerplate, generate and improve the README, add code comments, and assist with debugging and code cleanup.
- This project uses the [SciFact dataset](https://github.com/allenai/scifact) for educational purposes. All original research papers and dataset annotations are attributed to their respective authors and contributors.
