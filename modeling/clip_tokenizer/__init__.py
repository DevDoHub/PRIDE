import torch
from .simple_tokenizer import SimpleTokenizer

_TOKENIZER = SimpleTokenizer()


def tokenize(texts, context_length=77):
    if isinstance(texts, str):
        texts = [texts]
    sot_token = _TOKENIZER.encoder["<|startoftext|>"]
    eot_token = _TOKENIZER.encoder["<|endoftext|>"]
    all_tokens = [[sot_token] + _TOKENIZER.encode(text) + [eot_token] for text in texts]
    result = torch.zeros(len(all_tokens), context_length, dtype=torch.long)
    for i, tokens in enumerate(all_tokens):
        if len(tokens) > context_length:
            tokens = tokens[:context_length]
            tokens[-1] = eot_token
        result[i, : len(tokens)] = torch.tensor(tokens, dtype=torch.long)
    return result
