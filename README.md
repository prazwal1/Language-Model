# LSTM Language Model for Yoga Wisdom Generation 🧘

[![Python](https://img.shields.io/badge/Python-3.8+-blue.svg)](https://www.python.org/downloads/)
[![PyTorch](https://img.shields.io/badge/PyTorch-2.0+-ee4c2c.svg)](https://pytorch.org/)
[![Flask](https://img.shields.io/badge/Flask-3.1+-000000.svg)](https://flask.palletsprojects.com/)
[![License](https://img.shields.io/badge/License-MIT-green.svg)](LICENSE)

> A deep learning project that trains an LSTM-based language model on classical yoga literature to generate coherent, wisdom-filled quotes in the style of ancient yoga philosophy texts.

**🌐 Live Demo:** [https://gyanavani.redisland-4f8672a1.southeastasia.azurecontainerapps.io/](https://gyanavani.redisland-4f8672a1.southeastasia.azurecontainerapps.io/)

---

## 📋 Table of Contents

- [Overview](#overview)
- [Dataset](#dataset)
- [Solution Architecture](#solution-architecture)
- [Implementation Details](#implementation-details)
- [Results](#results)
- [Web Application](#web-application)
- [Installation & Usage](#installation--usage)
- [Project Structure](#project-structure)
- [Future Improvements](#future-improvements)
- [Acknowledgments](#acknowledgments)

---

## 🎯 Overview

This project implements a **word-level LSTM Language Model** from scratch using PyTorch, trained on a curated corpus of 16 classical yoga books from Project Gutenberg. The model learns the linguistic patterns, philosophical concepts, and writing style of ancient yoga texts to generate text in the style of classical yoga philosophy.

### Key Achievements

✅ **Complete LSTM Language Model** implemented from scratch  
✅ **Comprehensive data preprocessing pipeline** with advanced cleaning  
✅ **49.4M parameter model** trained on 62,886 paragraphs of yoga literature  
✅ **Interactive web application** for real-time text generation  
✅ **Temperature-controlled generation** for creativity vs coherence balance  
✅ **Strong performance** with test perplexity of 44.95

---

##  Dataset

### Source: Project Gutenberg

The dataset consists of **16 classical yoga and philosophy books** downloaded from [Project Gutenberg](https://www.gutenberg.org/), a digital library of free ebooks. These texts represent authoritative works in yoga philosophy and practice.

#### Books Included:

| # | Title | Author |
|---|-------|--------|
| 1 | An Introduction to Yoga | Annie Besant |
| 2 | The Hindu-Yogi Science of Breath | Yogi Ramacharaka |
| 3 | Fourteen Lessons in Yogi Philosophy and Oriental Occultism | Yogi Ramacharaka |
| 4 | The Doctrine and Practice of Yoga | - |
| 5 | Yoga as Philosophy and Religion | - |
| 6 | The Yoga Sutras of Patanjali | Patanjali |
| 7 | Jnâna Yoga, Part II: Seven Lectures | Swami Vivekananda |
| 8 | A Series of Lessons in Gnani Yoga | Yogi Ramacharaka |
| 9 | Autobiography of a Yogi | Paramahansa Yogananda |
| 10-16 | The Yoga-Vasishtha Maharamayana of Valmiki | Valmiki (4 volumes) |

### Dataset Statistics

- **Total Paragraphs:** 62,886 cleaned sentences
- **Total Characters:** 9,617,029 characters
- **Train Split:** 50,308 lines (80%)
- **Validation Split:** 6,288 lines (10%)
- **Test Split:** 6,290 lines (10%)
- **Vocabulary Size:** 15,935 unique tokens (after filtering with min_freq=3)
- **Total Token Occurrences:** 1,480,898
- **File Location:** `data/yogi_dataset.txt`

### Data Cleaning Pipeline

A comprehensive single-stage cleaning process ensures high-quality training data:

**Core Cleaning Steps:**
1. **Remove Gutenberg Metadata:** Strip legal headers/footers and publication information
2. **Content Extraction:** Identify actual book content starting from first chapter/lecture markers
3. **Filter Unwanted Patterns:** Remove table of contents, credits, URLs, and footnote markers
4. **Remove References:** Strip bracketed citations and footnote markers (e.g., `{FN43-7}`, `(BHAGAVAD GITA: VII:4.)`)
5. **Normalize Text:**
   - Convert curly quotes to straight quotes
   - Standardize dashes (em/en → `--`)
   - Collapse repeated whitespace
6. **Sentence Splitting:** Split text into valid sentences using regex
7. **Quality Filtering:**
   - Remove chapter/section headers
   - Filter standalone page numbers
   - Remove lines shorter than 20 characters
   - Keep only sentences ending with proper punctuation

**Impact:** This rigorous cleaning ensures the model learns from actual philosophical content rather than formatting artifacts, resulting in coherent, meaningful generated text.

### Data Credits

All books are sourced from **[Project Gutenberg](https://www.gutenberg.org/)**, a volunteer effort to digitize and archive cultural works. These texts are in the public domain in the United States and most other countries.

---

## 🏗️ Solution Architecture

### Model Architecture

```
LSTM Language Model
├── Embedding Layer (vocab_size → 1024)
├── 2-Layer LSTM (1024 hidden units per layer)
│   ├── Dropout: 0.65 (regularization)
│   └── Batch-first configuration
├── Dropout Layer (0.65)
└── Fully Connected Layer (1024 → vocab_size)

Total Parameters: 68,091,673 (trainable)
```

### Key Design Decisions

| Component | Configuration | Rationale |
|-----------|--------------|-----------|
| **Embedding Dimension** | 1024 | Rich semantic representation for philosophical concepts |
| **Hidden Dimension** | 1024 | Balanced capacity for capturing long-range dependencies |
| **Number of Layers** | 2 | Sufficient depth without overfitting |
| **Dropout Rate** | 0.65 | Aggressive regularization for small dataset |
| **Vocabulary Size** | 15,935 | Filtered with min_freq=3 to reduce noise |
| **Sequence Length** | 50 tokens | Optimal context window for coherent generation |
| **Batch Size** | 256 | Efficient parallel training |

---

## 🔧 Implementation Details

### 1. Tokenization Strategy

**Word-level tokenization** using regex patterns:
- Preserves contractions (e.g., "don't" as single token)
- Keeps punctuation for sentence structure
- Lowercase normalization for vocabulary reduction
- Pattern: `r"[a-zA-Z]+(?:'[a-z]+)?|[0-9]+|[.,;?!]"`

### 2. Vocabulary Building

- **Special Tokens:**
  - `<unk>` (index 0): Unknown/rare words
  - `<eos>` (index 1): End of sequence marker
  
- **Filtering:**
  - Minimum frequency threshold: 3 occurrences
  - Tokens sorted by frequency (descending) then alphabetically
  - Ensures consistent vocabulary ordering across runs

### 3. Training Configuration

```python
# Hyperparameters
emb_dim = 1024           # Embedding dimension
hid_dim = 1024          # Hidden dimension
num_layers = 2          # LSTM layers
dropout_rate = 0.65     # Dropout probability
learning_rate = 1e-3    # Adam optimizer
n_epochs = 100          # Training epochs
batch_size = 256        # Parallel sequences
seq_len = 50            # Context window
clip = 0.25             # Gradient clipping threshold
```

### 4. Training Strategy

- **Optimizer:** Adam with learning rate scheduling
- **Scheduler:** ReduceLROnPlateau (factor=0.5, patience=0)
- **Loss Function:** Cross-Entropy Loss
- **Gradient Clipping:** 0.25 (prevents exploding gradients)
- **TBPTT:** Truncated Backpropagation Through Time
- **Checkpointing:** Save best model based on validation perplexity

### 5. Text Generation

**Autoregressive generation** with temperature control:

```python
def generate(prompt, max_seq_len, temperature):
    1. Tokenize and encode prompt
    2. Initialize LSTM hidden state
    3. For each generation step:
        a. Feed tokens through model
        b. Get probability distribution over vocabulary
        c. Apply temperature scaling
        d. Sample next token from distribution
        e. Append token and continue
    4. Stop at max_length or <eos> token
```

**Temperature Effects:**
- **Low (0.5-0.8):** Conservative, coherent, less creative
- **Medium (0.9-1.0):** Balanced creativity and coherence
- **High (1.1-1.5):** Creative, diverse, potentially less coherent

---

## 📊 Results

### Training Performance

| Metric | Train | Validation | Test |
|--------|-------|------------|------|
| **Perplexity** | 35.765 | 42.287 | 44.953 |
| **Loss** | 3.577 | 3.744 | 3.806 |

**Training Configuration:**
- Epochs: 100 (best model at epoch 45)
- Batch Size: 256
- Sequence Length: 50
- Early stopping applied when validation perplexity plateaued

*Lower perplexity indicates better model performance. The final model achieves strong performance with test perplexity of ~45.*

### Sample Generations

**Prompt:** "the mind"
```
the mind, the lord which are unconscious and quite extinct.
```

**Prompt:** "meditation"
```
meditation to last. " this is the only way for which the will be thought of a person.
```

**Prompt:** "consciousness"
```
consciousness, this intelligence, individuality, etc., in, the wisdom that compared the whole universe.
```

**Prompt:** "yoga is"
```
yoga is here the highest writers of evolution.
```

**Prompt:** "the self"
```
the self.
```

*Generated with temperature: 1.0*

### Temperature Comparison

**Prompt:** "the practice of yoga"

| Temperature | Generated Text |
|------------|----------------|
| **0.7** (Conservative) | the practice of yoga philosophy. |
| **1.0** (Balanced) | the practice of yoga science can be proved to be responsible if you are subject to progress. |
| **1.3** (Creative) | the practice of yoga science can not lead to actions. |

**Observations:**
- Lower temperature (0.7): More focused and repetitive
- Medium temperature (1.0): Good balance of coherence and variety  
- Higher temperature (1.3): More creative but potentially less structured

### Model Evaluation

The model demonstrates:
- ✅ Appropriate use of yoga/philosophy terminology
- ✅ Thematic consistency with source material
- ✅ No reproduction of metadata or artifacts
- ⚠️ Generated text shows learning but with room for grammatical improvement
- ⚠️ Longer sequences may lack complete coherence

**Note:** The model successfully learned the style and vocabulary of yoga texts, though generation quality improves with lower temperatures and shorter sequences.

---

## 🌐 Web Application

An interactive **Flask web application** allows users to generate yoga wisdom quotes in real-time.

### Features

🎨 **Beautiful gradient UI** with responsive design  
🧘 **Interactive quote generation** with custom prompts  
🎲 **Random prompt suggestions** for inspiration  
🌡️ **Adjustable temperature** (0.5-1.5) for creativity control  
📏 **Configurable generation length** (20-200 tokens)  
⚡ **Real-time generation** with loading animations  
📱 **Mobile-friendly** responsive layout

### Screenshots & Demo

![Web Application Interface](output/weapp.png)
*Interactive web interface for generating yoga wisdom quotes*

### Video Demo

[📹 Watch Demo Video](output/Screen%20Recording%202026-01-29%20202325.mp4)

### Application Structure

```
app/
├── app.py                    # Flask application
├── requirements.txt          # Dependencies
├── templates/
│   └── index.html           # Web interface
├── static/
│   └── css/
│       └── style.css        # Styling
└── exports/
    └── best-val-lstm_lm.pt  # Trained model weights
```

### Technology Stack

- **Backend:** Flask 3.1.2
- **Deep Learning:** PyTorch 2.0+
- **Frontend:** HTML5, CSS3, JavaScript
- **Deployment:** Microsoft Azure

### API Endpoints

```
GET  /              # Home page
POST /generate      # Generate text from prompt

Request Body:
{
  "prompt": "the mind",
  "max_length": 100,
  "temperature": 1.0
}

Response:
{
  "generated_text": "the mind is the source of..."
}
```

---

## 🚀 Installation & Usage

### Prerequisites

- Python 3.8 or higher
- CUDA-capable GPU (optional, for faster training)
- 8GB+ RAM recommended

### Setup

1. **Clone the repository**
   ```bash
   git clone https://github.com/prazwal1/Language-Model.git
   cd "A2"
   ```

2. **Create virtual environment** (optional but recommended)
   ```bash
   python -m venv venv
   source venv/bin/activate  # On Windows: venv\Scripts\activate
   ```

3. **Install dependencies**
   ```bash
   pip install -r requirements.txt
   ```

### Training the Model

1. **Open the Jupyter Notebook**
   ```bash
   jupyter notebook "A2.ipynb"
   ```

2. **Run all cells** to:
   - Download and clean the dataset
   - Build vocabulary
   - Train the LSTM model
   - Evaluate performance
   - Generate sample texts

3. **Model checkpoint** will be saved as `best-val-lstm_lm.pt`

### Running the Web Application

1. **Navigate to app directory**
   ```bash
   cd app
   ```

2. **Install app dependencies**
   ```bash
   pip install -r requirements.txt
   ```

3. **Start the Flask server**
   ```bash
   python app.py
   ```

4. **Open browser** and visit: `http://localhost:5000`

### Quick Generation Script

For command-line text generation:

```python
from app.app import load_model, generate_text

# Load trained model
model, vocab, tokenizer = load_model('exports/best-val-lstm_lm.pt')

# Generate text
text = generate_text(
    prompt="the mind",
    max_length=100,
    temperature=1.0
)
print(text)
```

---

## 🙏 Acknowledgments

### Dataset Source
- **[Project Gutenberg](https://www.gutenberg.org/)** - For providing free access to classical texts in the public domain
- All 16 books used in this project are freely available under Project Gutenberg's license

### Books and Authors
Special thanks to the original authors whose wisdom forms the foundation of this model:
- **Annie Besant** - Theosophist and author
- **Yogi Ramacharaka** - Yoga philosophy teacher
- **Swami Vivekananda** - Indian Hindu monk
- **Paramahansa Yogananda** - Indian yogi and guru
- **Patanjali** - Author of the Yoga Sutras
- **Valmiki** - Author of the Ramayana and Yoga-Vasishtha

### Technologies
- **PyTorch** - Deep learning framework
- **Hugging Face Datasets** - Dataset management
- **Flask** - Web framework
- **Jupyter** - Interactive development environment

### Academic Context
This project was completed as Assignment #2 for the Natural Language Understanding course at [Your Institution].

---

## 📄 License

This project is for educational purposes. The dataset is sourced from public domain texts via Project Gutenberg. The code implementation is available under the MIT License.

---

## 📧 Contact

For questions, suggestions, or collaboration:
- **Email:** st125974@ait.asia
- **GitHub:** prazwal1
---

<div align="center">

**Made with ❤️ and 🧘 by Prajwal**

*"Yoga is the journey of the self, through the self, to the self." - Bhagavad Gita*

</div>
