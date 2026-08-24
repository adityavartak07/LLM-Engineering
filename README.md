# LLM Engineering

A collection of hands-on projects exploring large language models, classical deep learning, and applied AI engineering. This repository brings together experiments that range from LLM-powered developer tools to computer-vision classifiers.

---

## 📂 Projects

### 1. 🗄️ SQL Optimiser — `SQL_optimiser/`

An LLM-powered SQL query optimiser with a Gradio chat interface.

- **What it does:** Takes a raw SQL query as input and uses a local LLM (via Ollama — `llama3.2` by default) to walk through the query's logic and return an optimised, more efficient version.
- **How it works:**
  - Connects to a local Ollama server (`http://localhost:11434/v1`) using the OpenAI-compatible API client.
  - Wraps a streaming chat completion in a `sql_optimiser(prompt)` generator function.
  - Exposes the function through a Gradio `Interface` with a multi-line textbox for input and a Markdown panel for streamed output.
  - Supports switching the underlying model in one place (currently `llama3.2`).
- **Files:**
  - `SQL_Optimiser.ipynb` — the interactive notebook (setup, function, Gradio UI).
  - `environment.yml` — Conda environment (Python 3.11, PyTorch, transformers, langchain, openai, anthropic, gradio, ollama, etc.).
  - `pyproject.toml` — pip-managed dependency manifest for the broader LLM toolkit.
- **Run it:**
  ```bash
  # 1. Make sure Ollama is running locally and the model is pulled
  ollama pull llama3.2
  # 2. Launch Jupyter and open SQL_Optimiser.ipynb
  jupyter lab
  # 3. Run all cells — the last cell starts a Gradio app and prints a shareable URL
  ```

### 2. ✍️ Handwritten Digit Recognition — `text_recog/`

A TensorFlow/Keras classifier that recognises handwritten digits (0–9) from the MNIST dataset, with support for predicting on custom images.

- **What it does:** Trains a simple fully-connected neural network on MNIST and then loads any custom digit images from the `digits/` folder to predict the digit drawn.
- **Architecture:**
  - `Flatten` input layer (28×28 → 784)
  - `Dense(128, ReLU)` → `Dense(128, ReLU)` hidden layers
  - `Dense(10, Softmax)` output layer
  - Trained with `adam` optimiser and `sparse_categorical_crossentropy` loss for 3 epochs.
- **Files:**
  - `main.py` — full train + predict pipeline. Trains the model, evaluates on the test set, saves it to `handwritten_digits.model`, then iterates over `digits/digit{}.png` and prints the predicted digit for each.
  - `index.py` — load-and-predict-only variant. Skips training by loading the pre-trained `digit_recog.keras` (which uses a `softmax_v2` custom object) and predicts on `digits/{}.png`.
  - `digit_recog.keras` — saved Keras model.
  - `digits/` — folder of custom handwritten digit images to test against.
  - `requirements.txt` — `numpy`, `opencv-python`, `matplotlib`, `tensorflow`.
- **Run it:**
  ```bash
  pip install -r text_recog/requirements.txt
  # To train from scratch and then predict on custom images:
  python text_recog/main.py
  # To skip training and just predict using the saved model:
  python text_recog/index.py
  ```

---

## 🧰 Tech Stack

| Area | Tools |
|---|---|
| LLM providers | OpenAI, Anthropic, Google Gemini, Groq, Ollama (local) |
| LLM orchestration | LangChain, LiteLLM |
| Vector stores / RAG | ChromaDB, sentence-transformers |
| UIs | Gradio, Jupyter Dash |
| Deep learning | PyTorch, TensorFlow / Keras, Hugging Face Transformers |
| Data / ML | NumPy, pandas, scikit-learn, XGBoost, matplotlib, plotly |
| Utilities | Modal, Weights & Biases, feedparser, BeautifulSoup, pypdf, pydub, python-dotenv |

---

## 🚀 Getting Started

```bash
# Clone the repo
git clone <your-repo-url>
cd AI_projects

# Option A — pip (uses pyproject.toml)
python -m venv .venv
.venv\Scripts\activate          # Windows
# source .venv/bin/activate     # macOS / Linux
pip install -e .

# Option B — conda (uses SQL_optimiser/environment.yml)
conda env create -f SQL_optimiser/environment.yml
conda activate llms
```

Each subproject is self-contained — jump into its folder and follow the **Run it** instructions above.

---

## 📌 Notes

- The `SQL_optimiser` notebook is wired to a local Ollama instance by default; swap in OpenAI / Anthropic / Gemini by uncommenting the relevant client lines in the first cell and pointing `sql_optimiser` at the desired model.
- The digit recogniser is intentionally small and lightweight — a great starter project for learning the end-to-end Keras workflow (load data → build → train → save → predict).
- More projects will be added as the collection grows.

---

## 📄 License

Add a license of your choice (MIT, Apache 2.0, etc.) before publishing.
