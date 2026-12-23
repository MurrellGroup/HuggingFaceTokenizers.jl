"""
    Tokenizer(py_tokenizer::Py)

A wrapper around a Python tokenizer, loaded with [`from_pretrained`](@ref) or [`from_file`](@ref).

It holds two Python objects:
- `py_tokenizer`, the `tokenizers.Tokenizer` with the editable settings, written by [`save`](@ref);
- `py_compiled`, the read-only `tokenizers.CompiledTokenizer` built from it, which encodes and decodes.

Edits to `py_tokenizer` have no effect on encoding and decoding until it is wrapped again:

```julia
tokenizer.py_tokenizer.add_tokens(["<new>"])
tokenizer = Tokenizer(tokenizer.py_tokenizer)
```

A `Tokenizer` can be passed directly to Python functions called through PythonCall,
which receive `py_compiled`, as returned by `Py(tokenizer)`.
"""
struct Tokenizer
    py_tokenizer::Py
    py_compiled::Py

    Tokenizer(py_tokenizer::Py) = new(py_tokenizer, py_tokenizer.compile())
end

PythonCall.ispy(::Tokenizer) = true
PythonCall.Py(tokenizer::Tokenizer) = tokenizer.py_compiled

function Base.show(io::IO, tokenizer::Tokenizer)
    model = pyconvert(String, pytype(tokenizer.py_tokenizer.model).__name__)
    print(io, "Tokenizer(", model, ", vocab_size = ", get_vocab_size(tokenizer), ")")
end

"""
    Encoding

The result of encoding a text with [`encode`](@ref) or [`encode_batch`](@ref).

# Fields
- `ids::Vector{Int}`: the token IDs, starting at 0.
- `tokens::Vector{String}`: the token of each ID, as it appears in the vocabulary, or `""` if the ID
  is not in it. Padding tokens are thus shown as the token of the `pad_id`, not as the `pad_token`.
- `type_ids::Vector{Int}`: the segment each token belongs to, for models that take pairs of texts.
- `attention_mask::Vector{Int}`: 0 for padding tokens and 1 for the others.

`length(encoding)` is the number of tokens.
"""
struct Encoding
    ids::Vector{Int}
    tokens::Vector{String}
    type_ids::Vector{Int}
    attention_mask::Vector{Int}
end

function Encoding(tokenizer::Tokenizer, encoding::Py)
    ids = pyconvert(Vector{Int}, encoding.ids)
    tokens = pyconvert(Vector{String}, tokenizer.py_compiled.decode_tokens(encoding))
    if length(tokens) != length(ids)
        # `decode_tokens` skips the IDs that are not in the vocabulary, which a `pad_id` can be
        tokens = String[something(id_to_token(tokenizer, id), "") for id in ids]
    end
    return Encoding(ids, tokens,
        pyconvert(Vector{Int}, encoding.type_ids),
        pyconvert(Vector{Int}, encoding.attention_mask))
end

Base.length(encoding::Encoding) = length(encoding.ids)
Base.:(==)(a::Encoding, b::Encoding) = all(f -> getfield(a, f) == getfield(b, f), fieldnames(Encoding))
Base.hash(encoding::Encoding, h::UInt) = foldl((h, f) -> hash(getfield(encoding, f), h), fieldnames(Encoding); init=hash(Encoding, h))

"""
    from_file(::Type{Tokenizer}, path) -> Tokenizer

Create a tokenizer from a saved tokenizer file.

```julia
tokenizer = from_file(Tokenizer, "path/to/tokenizer.json")
```
"""
from_file(::Type{Tokenizer}, args...; kwargs...) = Tokenizer(tokenizers.Tokenizer.from_file(args...; kwargs...))

"""
    from_pretrained(::Type{Tokenizer}, name::String, revision="main", token=nothing) -> Tokenizer

Create a tokenizer from a pretrained tokenizer.

```julia
tokenizer = from_pretrained(Tokenizer, "bert-base-uncased")
```
"""
from_pretrained(::Type{Tokenizer}, args...; kwargs...) = Tokenizer(tokenizers.Tokenizer.from_pretrained(args...; kwargs...))

"""
    save(tokenizer::Tokenizer, path::String, pretty=true) -> Nothing

Save the tokenizer to a file.

The file is in version 2.0 of the `tokenizer.json` format, which Python `tokenizers` before 1.0 can't read.
"""
function save(tokenizer::Tokenizer, args...; kwargs...)
    pycall(tokenizer.py_tokenizer.save, args...; kwargs...)
    return nothing
end

"""
    encode(tokenizer::Tokenizer, text; kwargs...) -> Encoding
    encode(tokenizer::Tokenizer, text, pair; kwargs...) -> Encoding

Encode a text, or a pair of texts, into an [`Encoding`](@ref) with its tokens and their IDs.

Keyword arguments are passed to the Python tokenizer's `encode`: `add_special_tokens`,
`encode_special_tokens`, `padding` and `truncation`.

```julia
encoding = encode(tokenizer, "Hello, how are you?"; add_special_tokens=false)
encoding.tokens
encoding.ids
```
"""
encode(tokenizer::Tokenizer, text; kwargs...) = Encoding(tokenizer, tokenizer.py_compiled.encode(text; kwargs...))
encode(tokenizer::Tokenizer, text, pair; kwargs...) = encode(tokenizer, (text, pair); kwargs...)

"""
    decode(tokenizer::Tokenizer, ids; skip_special_tokens=true) -> String

Decode a sequence of token IDs back into text.
"""
function decode(tokenizer::Tokenizer, ids, args...; kwargs...)
    # Python reads a list much faster than a wrapped Julia array
    py_ids = ids isa AbstractVector ? pylist(ids) : ids
    return pyconvert(String, tokenizer.py_compiled.decode(py_ids, args...; kwargs...))
end

"""
    encode_batch(tokenizer::Tokenizer, text_batch; kwargs...) -> Vector{Encoding}

Encode multiple texts, or pairs of texts given as tuples, in batch.

It takes the same keyword arguments as [`encode`](@ref).
"""
function encode_batch(tokenizer::Tokenizer, text_batch; kwargs...)
    encodings = tokenizer.py_compiled.encode_batch(text_batch; kwargs...)
    return Encoding[Encoding(tokenizer, encoding) for encoding in encodings]
end

"""
    encode_batch_ids(tokenizer::Tokenizer, text_batch; T=UInt32, kwargs...) -> Vector{<:SubArray{T}}

Encode multiple texts in batch, returning only the token IDs of each text.

The IDs of all texts are stored contiguously in a single `Vector{T}`, available as
`parent(ids_batch[1])`, and the result holds a view into it for each text.
This is much faster and uses much less memory than `encode_batch`,
which makes it suited to tokenizing large corpora.
`T=UInt16` is enough for vocabularies of up to 65536 tokens, such as GPT-2's,
and an error is thrown if an ID does not fit in `T`.

It takes the same keyword arguments as [`encode`](@ref), in addition to `T`.

```julia
ids_batch = encode_batch_ids(tokenizer, ["Hello, how are you?", "I'm doing great!"]; T=UInt16)
```
"""
function encode_batch_ids(tokenizer::Tokenizer, text_batch;
        T::Type{<:Union{Int8,Int16,Int32,Int64,UInt8,UInt16,UInt32,UInt64}}=UInt32, kwargs...)
    encodings = tokenizer.py_compiled.encode_batch(text_batch; kwargs...)
    lengths = Vector{Int}(undef, pylen(encodings))
    write_lengths(encodings, lengths)
    ids = Vector{T}(undef, sum(lengths))
    write_ids(encodings, ids)
    PythonCall.pydel!(encodings)
    stops = cumsum(lengths)
    return [view(ids, stop-len+1:stop) for (len, stop) in zip(lengths, stops)]
end

"""
    decode_batch(tokenizer::Tokenizer, ids_batch; skip_special_tokens=true) -> Vector{String}

Decode multiple sequences of token IDs.
"""
function decode_batch(tokenizer::Tokenizer, ids_batch, args...; kwargs...)
    return String[decode(tokenizer, ids, args...; kwargs...) for ids in ids_batch]
end

"""
    token_to_id(tokenizer::Tokenizer, token) -> Union{Int, Nothing}

The ID of a token, or `nothing` if it is not in the vocabulary.

The token is written as in the vocabulary, e.g. `"Ġhe"` for GPT-2's `" he"`.
"""
token_to_id(tokenizer::Tokenizer, token) = pyconvert(Union{Int, Nothing}, tokenizer.py_compiled.token_to_id(token))

"""
    id_to_token(tokenizer::Tokenizer, id::Integer) -> Union{String, Nothing}

The token with the given ID, or `nothing` if the ID is not in the vocabulary.
"""
function id_to_token(tokenizer::Tokenizer, id::Integer)
    0 <= id <= typemax(UInt32) || return nothing
    return pyconvert(Union{String, Nothing}, tokenizer.py_compiled.id_to_token(id))
end

"""
    get_vocab(tokenizer::Tokenizer; with_added_tokens=true) -> Dict{String, Int}

The vocabulary, as a dictionary from tokens to IDs.
"""
get_vocab(tokenizer::Tokenizer; kwargs...) = pyconvert(Dict{String, Int}, tokenizer.py_compiled.get_vocab(; kwargs...))

"""
    get_vocab_size(tokenizer::Tokenizer; with_added_tokens=true) -> Int

The number of tokens in the vocabulary.
"""
get_vocab_size(tokenizer::Tokenizer; kwargs...) = pyconvert(Int, tokenizer.py_compiled.get_vocab_size(; kwargs...))
