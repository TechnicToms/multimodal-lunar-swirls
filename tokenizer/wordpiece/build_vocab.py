import json
from collections import Counter
import polars
import re


# --- Configuration ---
CORPUS_FILE = "/media/hdds/tsa/data/global100m/captions/lunar_single_prompts_gemma3_img512_s256.parquet"  # 1. Your raw text file
SAVE_FILE = "pos_vocabulary.json"     # 2. Where to save the result
TARGET_VOCAB_SIZE = 800               # 3. Your desired smaller vocab size

# 4. Define your special tokens
PAD_TOKEN = "[PAD]"
UNK_TOKEN = "[UNK]"
EOS_TOKEN = "[EOS]"
SOS_TOKEN = "[SOS]"
SPACE_TOKEN = " "
# Add any other special tokens you might need (e.g., [CLS], [SEP])
SPECIAL_TOKENS = [PAD_TOKEN, UNK_TOKEN, EOS_TOKEN, SOS_TOKEN, SPACE_TOKEN]
# For long/lat vocab
pattern = r"long=(\d+)°(\d+)'(\d+)\.(\d+)\"([NSEW]), lat=(\d+)°(\d+)'(\d+)\.(\d+)\"([NSEW])"
# Special tokens for long/lat could be added here if needed
LONG_TOKEN = "long"
LAT_TOKEN = "lat"
EQUAL_TOKEN = "="
DEG_TOKEN = "°"
MINUTE_TOKEN = "'"
SECOND_TOKEN = "\""
DOT_TOKEN = "."
DIRECTION_TOKENS = ["N", "S", "E", "W"]
SPECIAL_TOKENS.extend([LONG_TOKEN, LAT_TOKEN, EQUAL_TOKEN, DEG_TOKEN, MINUTE_TOKEN, SECOND_TOKEN, DOT_TOKEN] + DIRECTION_TOKENS)
# ---------------------


def build_vocabulary(corpus_path, save_path, vocab_size, special_tokens):
    """
    Reads a text corpus, builds a frequency-based vocabulary,
    and saves it to a JSON file.
    """
    print(f"Starting vocabulary build from: {corpus_path}")
    df = polars.read_parquet(corpus_path)
    print(f"Loaded {df.height} rows from the corpus.")

    # 1. Count word frequencies
    word_counts = Counter()
    try:
        for caption in df['position']:
            match = re.search(pattern, caption)
            if match:
                groups = match.groups()
                # Tokenize each group as individual digits
                for group in groups:
                    for char in str(group):
                        word_counts[char] += 1
    except FileNotFoundError:
        print(f"Error: Corpus file not found at {corpus_path}")
        return

    print(f"Found {len(word_counts)} unique words.")

    # 2. Get the most common words
    # We subtract the number of special tokens to make room for them
    num_words_to_keep = vocab_size - len(special_tokens)
    if num_words_to_keep <= 0:
        print(f"Error: Target vocab size ({vocab_size}) is too small "
              f"to even hold special tokens ({len(special_tokens)}).")
        return
        
    most_common_words = word_counts.most_common(num_words_to_keep)

    # 3. Create the vocabulary (token-to-ID mapping)
    # Start with special tokens. [PAD] is almost always ID 0.
    vocab = {}
    for i, token in enumerate(special_tokens):
        vocab[token] = i

    # 4. Add the most common words to the vocab
    for word, _ in most_common_words:
        if word not in vocab:
            # Add the word with the next available ID
            vocab[word] = len(vocab)

    # 4. Add positional tokens if needed
    # (In this case, we assume positional tokens are part of the corpus words)
    for i in range(1, 40):  # Assuming a maximum sequence length of 40
        pos_token = f"[POS{i:02d}]"
        if pos_token not in vocab:
            vocab[pos_token] = len(vocab)

    # 5. Create the reverse mapping (ID-to-token) for convenience
    inverse_vocab = {i: token for token, i in vocab.items()}

    # 6. Prepare the final JSON data
    vocab_data = {
        "model_type": "simple_whitespace",
        "vocab_size": len(vocab),
        "pad_token": PAD_TOKEN,
        "unk_token": UNK_TOKEN,
        "special_tokens": special_tokens,
        "token_to_id": vocab,
        "id_to_token": inverse_vocab
    }
    
    # 7. Save the vocabulary to the file
    try:
        with open(save_path, 'w', encoding='utf-8') as f:
            json.dump(vocab_data, f, ensure_ascii=False, indent=2)
        print(f"\nSuccessfully built and saved vocabulary!")
        print(f"Total vocab size: {len(vocab)}")
        print(f"Saved to: {save_path}")
    except IOError as e:
        print(f"Error saving vocabulary file: {e}")


# --- Run the script ---
if __name__ == "__main__":
    build_vocabulary(
        corpus_path=CORPUS_FILE,
        save_path=SAVE_FILE,
        vocab_size=TARGET_VOCAB_SIZE,
        special_tokens=SPECIAL_TOKENS
    )