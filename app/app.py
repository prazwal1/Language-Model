"""
Flask Web Application for Yoga Quote Generation
Uses trained LSTM Language Model to generate yoga wisdom quotes
"""

from flask import Flask, render_template, request, jsonify
import torch
import torch.nn as nn
import math
import re
import os
import sys
from collections import Counter

# Add parent directory to path to import model
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

app = Flask(__name__)

# ========================
# Model Definition
# ========================

class LSTMLanguageModel(nn.Module):
    """LSTM-based Language Model for text generation."""
    
    def __init__(self, vocab_size, emb_dim, hid_dim, num_layers, dropout_rate):
        super().__init__()
        self.num_layers = num_layers
        self.hid_dim = hid_dim
        self.emb_dim = emb_dim
        
        self.embedding = nn.Embedding(vocab_size, emb_dim)
        self.lstm = nn.LSTM(emb_dim, hid_dim, num_layers=num_layers, 
                           dropout=dropout_rate, batch_first=True)
        self.dropout = nn.Dropout(dropout_rate)
        self.fc = nn.Linear(hid_dim, vocab_size)
        
        self.init_weights()
    
    def init_weights(self):
        init_range_emb = 0.1
        init_range_other = 1 / math.sqrt(self.hid_dim)
        self.embedding.weight.data.uniform_(-init_range_emb, init_range_emb)
        self.fc.weight.data.uniform_(-init_range_other, init_range_other)
        self.fc.bias.data.zero_()
        for i in range(self.num_layers):
            self.lstm.all_weights[i][0] = torch.FloatTensor(
                self.emb_dim, self.hid_dim
            ).uniform_(-init_range_other, init_range_other)
            self.lstm.all_weights[i][1] = torch.FloatTensor(
                self.hid_dim, self.hid_dim
            ).uniform_(-init_range_other, init_range_other)
    
    def init_hidden(self, batch_size, device):
        hidden = torch.zeros(self.num_layers, batch_size, self.hid_dim).to(device)
        cell = torch.zeros(self.num_layers, batch_size, self.hid_dim).to(device)
        return hidden, cell
    
    def detach_hidden(self, hidden):
        hidden, cell = hidden
        hidden = hidden.detach()
        cell = cell.detach()
        return hidden, cell
    
    def forward(self, src, hidden):
        embedding = self.dropout(self.embedding(src))
        output, hidden = self.lstm(embedding, hidden)
        output = self.dropout(output)
        prediction = self.fc(output)
        return prediction, hidden


class Vocab:
    """Vocabulary class for token<->index conversion."""
    
    def __init__(self, tokens, default_index=0):
        self.itos = list(tokens)
        self.stoi = {tok: i for i, tok in enumerate(self.itos)}
        self.default_index = default_index

    def __len__(self):
        return len(self.itos)

    def __getitem__(self, token):
        return self.stoi.get(token, self.default_index)

    def get_itos(self):
        return self.itos

    def insert_token(self, token, index):
        if token in self.stoi:
            return
        self.itos.insert(index, token)
        self.stoi = {tok: i for i, tok in enumerate(self.itos)}

    def set_default_index(self, index):
        self.default_index = index


# ========================
# Tokenization
# ========================

def advanced_clean(text):
    """
    Apply the same advanced cleaning used during training.
    This ensures vocabulary consistency.
    """
    lines = text.split('\n')
    cleaned_lines = []
    
    for line in lines:
        line = line.strip()
        
        # Skip empty lines
        if not line:
            continue
        
        # Skip lines that are just numbers (page numbers)
        if re.match(r'^\d+$', line):
            continue
        
        # Skip very short lines (less than 10 characters) - likely headers/artifacts
        if len(line) < 10:
            continue
        
        # Skip lines that are mostly uppercase (likely headings)
        if len(line) > 10 and sum(c.isupper() for c in line if c.isalpha()) / max(sum(c.isalpha() for c in line), 1) > 0.7:
            continue
        
        # Skip lines with Roman numerals (chapter markers)
        if re.match(r'^[IVXLCDM]+\.?\s*$', line):
            continue
        
        # Normalize quotes
        line = line.replace('"', '"').replace('"', '"')
        line = line.replace(''', "'").replace(''', "'")
        
        # Normalize dashes
        line = line.replace('—', '-').replace('–', '-')
        
        # Remove multiple spaces
        line = re.sub(r'\s+', ' ', line)
        
        cleaned_lines.append(line)
    
    return '\n'.join(cleaned_lines)


def custom_tokenize(text):
    """Custom tokenizer for yoga texts."""
    text = text.lower()
    text = text.replace("'", "'").replace(""", '"').replace(""", '"')
    tokens = re.findall(
        r"""
        \b\d+(?:\.\d+)?\b        |
        \b\w+(?:'\w+)?\b         |
        [.!?;,:"()\-\—]
        """,
        text,
        re.VERBOSE
    )
    return tokens


# ========================
# Generation Function
# ========================

def generate(prompt, max_seq_len, temperature, model, tokenizer, vocab, device, seed=None):
    """
    Generate text autoregressively from a prompt.
    
    Process:
    1. Tokenize and encode the prompt
    2. Feed through model to get next token probabilities
    3. Sample from the probability distribution
    4. Append sampled token and repeat
    5. Stop at max_seq_len or when <eos> is generated
    6. Filter out special characters, keeping only words and punctuation
    
    Args:
        prompt: Starting text for generation
        max_seq_len: Maximum number of tokens to generate
        temperature: Controls randomness (higher = more random)
        model: Trained LSTM Language Model
        tokenizer: Function to tokenize text
        vocab: Vocabulary for token<->index conversion
        device: CPU or CUDA
        seed: Random seed for reproducibility
        
    Returns:
        List of generated tokens (words and punctuation only)
    """
    if seed is not None:
        torch.manual_seed(seed)
    
    # Set model to evaluation mode
    model.eval()
    
    # Tokenize and encode the prompt
    tokens = tokenizer(prompt)
    indices = [vocab[t] for t in tokens]
    
    # Initialize hidden state
    batch_size = 1
    hidden = model.init_hidden(batch_size, device)
    
    # Define unwanted special characters to filter out
    unwanted_chars = {'_', '-', '—', '–', '*', '#', '@', '/', '\\', '|', '~', '^', '`'}
    
    # Get vocab for token lookup
    itos = vocab.get_itos()
    
    # Generate tokens one at a time
    with torch.no_grad():
        for i in range(max_seq_len):
            # Convert current sequence to tensor
            src = torch.LongTensor([indices]).to(device)
            
            # Get model predictions
            prediction, hidden = model(src, hidden)
            
            # prediction: [batch_size, seq_len, vocab_size]
            # We want the prediction for the last token: prediction[:, -1]
            # This gives us the probability distribution for the next token
            
            # Apply temperature scaling to logits
            # Higher temperature = flatter distribution = more randomness
            # Lower temperature = sharper distribution = more conservative
            probs = torch.softmax(prediction[:, -1] / temperature, dim=-1)
            
            # Sample from the probability distribution
            prediction = torch.multinomial(probs, num_samples=1).item()
            
            # Skip unwanted tokens: <unk>, <eos>, and special characters
            max_attempts = 50  # Prevent infinite loops
            attempts = 0
            while attempts < max_attempts:
                token = itos[prediction]
                
                # Skip <unk> tokens
                if token == '<unk>':
                    prediction = torch.multinomial(probs, num_samples=1).item()
                    attempts += 1
                    continue
                
                # Stop generation if <eos> is sampled
                if token == '<eos>':
                    # Return tokens collected so far
                    return [itos[i] for i in indices]
                
                # Skip special character tokens
                if token in unwanted_chars:
                    prediction = torch.multinomial(probs, num_samples=1).item()
                    attempts += 1
                    continue
                
                # Token is acceptable, break the loop
                break
            
            # Append the sampled token (autoregressive: output becomes input)
            indices.append(prediction)
    
    # Convert indices back to tokens
    tokens = [itos[i] for i in indices]
    
    return tokens


def format_text(tokens):
    """Format generated tokens into readable text."""
    text = ' '.join(tokens)
    text = re.sub(r'\s+([.!?,;:])', r'\1', text)
    text = re.sub(r'\(\s+', r'(', text)
    text = re.sub(r'\s+\)', r')', text)
    return text


# ========================
# Model Loading
# ========================

def load_model_and_vocab():
    """Load the trained model and vocabulary."""
    device = torch.device('cpu')  # Use CPU for web app
    
    # Load vocabulary from pickle file (saved during training)
    vocab_path = "model/vocab.pkl" 
    print("Loading vocabulary from vocab.pkl...")
    import pickle
    with open(vocab_path, 'rb') as f:
        vocab = pickle.load(f)
    
    # Initialize model with correct vocab size
    vocab_size = len(vocab)
    print(f"Vocabulary size: {vocab_size}")
    
    emb_dim = 1024
    hid_dim = 1024
    num_layers = 2
    dropout_rate = 0.65
    
    model = LSTMLanguageModel(vocab_size, emb_dim, hid_dim, num_layers, dropout_rate).to(device)
    
    # Load trained weights
    model_path = "model/best-val-lstm_lm.pt"
    
    if os.path.exists(model_path):
        model.load_state_dict(torch.load(model_path, map_location=device))
        print("Model loaded successfully!")
    else:
        print("Warning: Model weights not found. Using untrained model.")
    
    model.eval()
    return model, vocab, device


# Load model at startup
print("Loading model...")
model, vocab, device = load_model_and_vocab()
print("Model ready!")


# ========================
# Flask Routes
# ========================

@app.route('/')
def index():
    """Render the main page."""
    return render_template('index.html')


@app.route('/generate', methods=['POST'])
def generate_quote():
    """Generate a yoga quote based on user input."""
    try:
        data = request.json
        prompt = data.get('prompt', 'yoga').strip()
        max_length = int(data.get('max_length', 100))
        temperature = float(data.get('temperature', 1.0))
        
        # Validate inputs
        if not prompt:
            prompt = "yoga"
        max_length = min(max(max_length, 20), 200)
        temperature = min(max(temperature, 0.1), 2.0)
        
        # Generate text
        tokens = generate(prompt, max_length, temperature, model, 
                         custom_tokenize, vocab, device)
        generated_text = format_text(tokens)
        
        return jsonify({
            'success': True,
            'text': generated_text,
            'prompt': prompt,
            'temperature': temperature,
            'length': len(tokens)
        })
    
    except Exception as e:
        return jsonify({
            'success': False,
            'error': str(e)
        }), 500


@app.route('/random-prompt', methods=['GET'])
def random_prompt():
    """Get a random prompt suggestion."""
    import random
    prompts = [
        'the mind',
        'meditation',
        'consciousness',
        'yoga is',
        'the self',
        'breath',
        'enlightenment',
        'the soul',
        'peace',
        'wisdom',
        'spiritual',
        'practice',
        'awareness',
        'truth',
        'harmony'
    ]
    return jsonify({'prompt': random.choice(prompts)})


if __name__ == '__main__':
    app.run(debug=True, host='0.0.0.0', port=5000)
