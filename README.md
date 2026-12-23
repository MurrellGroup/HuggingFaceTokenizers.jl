# HuggingFaceTokenizers.jl

[![Build Status](https://github.com/MurrellGroup/HuggingFaceTokenizers.jl/actions/workflows/CI.yml/badge.svg?branch=main)](https://github.com/MurrellGroup/HuggingFaceTokenizers.jl/actions/workflows/CI.yml?query=branch%3Amain)
[![Coverage](https://codecov.io/gh/MurrellGroup/HuggingFaceTokenizers.jl/branch/main/graph/badge.svg)](https://codecov.io/gh/MurrellGroup/HuggingFaceTokenizers.jl)

Rudimentary Julia bindings for [🤗 Tokenizers](https://github.com/huggingface/tokenizers), providing fast and easy-to-use tokenization through Python interop.

## Installation

From the Julia REPL, enter Pkg mode with `]` and add the package:

```
add HuggingFaceTokenizers
```

This installs the Python `tokenizers` library, version 1.0 or later. If you need `tokenizers` < 1, use version 0.1.2 of this package:

```
add HuggingFaceTokenizers@0.1.2
compat HuggingFaceTokenizers 0.1.2
```

You need it to use the Python `transformers` library in the same environment, until it supports `tokenizers` 1.0, and for features that `tokenizers` 1.0 [doesn't have yet](https://github.com/huggingface/tokenizers/blob/main/docs/source-doc-builder/roadmap.mdx), such as offsets and training.

## Usage

### Loading a Tokenizer

You can load a tokenizer either from a pre-trained model or from a saved file:

```julia
using HuggingFaceTokenizers

# Load a pre-trained tokenizer
tokenizer = from_pretrained(Tokenizer, "bert-base-uncased")

# Alternatively specify revision and auth token
tokenizer = from_pretrained(Tokenizer, "bert-base-uncased", "main", nothing)

# Or load from a file
tokenizer = from_file(Tokenizer, "path/to/tokenizer.json")
```

### Basic Operations

#### Single Text Processing

```julia
# Encode a single text
text = "Hello, how are you?"
result = encode(tokenizer, text)
println("Tokens: ", result.tokens)
println("IDs: ", result.ids)

# Decode back to text
decoded_text = decode(tokenizer, result.ids)
println("Decoded: ", decoded_text)
```

The result is a `HuggingFaceTokenizers.Encoding`, which also has the `type_ids` and the `attention_mask` of the tokens. A pair of texts is encoded with `encode(tokenizer, text, pair)`.

#### Batch Processing

```julia
# Encode multiple texts at once
texts = ["Hello, how are you?", "I'm doing great!"]
batch_results = encode_batch(tokenizer, texts)

# Each result has the same fields as that of `encode`
for (i, result) in enumerate(batch_results)
    println("Text $i:")
    println("  Tokens: ", result.tokens)
    println("  IDs: ", result.ids)
end

# Decode multiple sequences at once
ids_batch = [result.ids for result in batch_results]
decoded_texts = decode_batch(tokenizer, ids_batch)
```

#### Fast Batch Encoding of IDs

To tokenize a large corpus, use `encode_batch_ids`, which returns only the token IDs and is much faster and lighter on memory than `encode_batch`:

```julia
ids_batch = encode_batch_ids(tokenizer, texts; T=UInt16)  # one view per text
all_ids = parent(ids_batch[1])                            # the IDs of all texts, concatenated
```

### Vocabulary

```julia
token_to_id(tokenizer, "hello")  # 7592, or `nothing` if the token is not in the vocabulary
id_to_token(tokenizer, 7592)     # "hello"
get_vocab(tokenizer)             # Dict{String, Int} from tokens to IDs
get_vocab_size(tokenizer)        # 30522
```

### Padding and Truncation

Pass the Python `Padding` and `Truncation` objects to `encode`, `encode_batch` or `encode_batch_ids`:

```julia
using PythonCall
tokenizers = pyimport("tokenizers")
encode_batch(tokenizer, texts; padding=tokenizers.Padding(), truncation=tokenizers.Truncation(max_length=512))
```

`Padding()` pads with ID 0, which is right for BERT. For other tokenizers pass theirs, e.g. `tokenizers.Padding(pad_id=token_to_id(tokenizer, "<pad>"), pad_token="<pad>")`.

To change the defaults, or any other setting, edit the Python tokenizer and wrap it again. Edits have no effect until then:

```julia
tokenizer.py_tokenizer.padding = tokenizers.Padding()
tokenizer = Tokenizer(tokenizer.py_tokenizer)
```

### Python Interop

A `Tokenizer` can be passed directly to Python functions called through PythonCall. They receive the Python `CompiledTokenizer`, which encodes and decodes and is also returned by `Py(tokenizer)`:

```julia
using PythonCall
get_ids = pyeval("lambda tokenizer, text: tokenizer.encode(text).ids", Main)
get_ids(tokenizer, "Hello, how are you?")
```

### Saving a Tokenizer

```julia
# Save the tokenizer to a file
save(tokenizer, "path/to/save/tokenizer.json")
```

The saved file can't be read by Python `tokenizers` < 1.
