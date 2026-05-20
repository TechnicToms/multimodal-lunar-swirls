import re
import json

## Function 1: For Normal Text
def tokenize_text(text, vocab):
    """
    Tokenizes a normal text string, preserving spaces as tokens.

    Args:
        text (str): The input string (e.g., "this is a sentence").
        vocab (dict): A dictionary mapping string tokens to integer IDs. Must contain an '[UNK]' key.

    Returns:
        list[int]: A list of token IDs.
    """
    if '[UNK]' not in vocab:
        raise ValueError("Vocabulary must contain an '[UNK]' key.")
        
    unk_id = vocab['[UNK]']
    token_ids = []
    
    # Tokenize words and spaces separately
    pattern = r"\S+| "
    tokens = re.findall(pattern, text)
    
    for token in tokens:
        token_id = vocab.get(token, unk_id)
        token_ids.append(token_id)
        
    return token_ids

## Function 2: For Position Information
def tokenize_position(text, vocab):
    """
    Tokenizes a structured position string (e.g., "long=... lat=...").

    This uses a regular expression to split the string into numbers, words, and special coordinate characters.
    Adds [SOS] at the start and [EOS] at the end of the token sequence.

    Args:
        text (str): The input string (e.g., "long=136°56'38.57''W").
        vocab (dict): A dictionary mapping string tokens to integer IDs. Must contain '[UNK]', '[SOS]', and '[EOS]' keys.

    Returns:
        list[int]: A list of token IDs with [SOS] at start and [EOS] at end.
    """
    required_tokens = ['[UNK]', '[SOS]', '[EOS]']
    for token in required_tokens:
        if token not in vocab:
            raise ValueError(f"Vocabulary must contain a '{token}' key.")

    unk_id = vocab['[UNK]']
    sos_id = vocab['[SOS]']
    eos_id = vocab['[EOS]']
    
    # Regex to find numbers (as single digits), words, spaces, and special delimiters
    # Note: '' (double quote) must come before ' (single quote) in the pattern
    pattern = r"\d|[a-zA-Z]+| |°|'|\"|=|,|\."
    
    string_tokens = re.findall(pattern, text)
    
    token_ids = [sos_id]  # Start with [SOS]
    for token in string_tokens:
        token_id = vocab.get(token, unk_id)
        token_ids.append(token_id)
    token_ids.append(eos_id)  # End with [EOS]
        
    return token_ids


if __name__ == "__main__":
    # Example: Load vocabulary from a JSON file
    with open('tokenizer/wordpiece/pos_vocabulary.json', 'r') as f:
        vocab_pos = json.load(f)

    # Example usage
    position_example = "long=136°56'38.57\"W lat=35°12'45.23\"N"

    print("Position tokens:", tokenize_position(position_example, vocab_pos['token_to_id']))
    print("length of sequence:", len(tokenize_position(position_example, vocab_pos['token_to_id'])))