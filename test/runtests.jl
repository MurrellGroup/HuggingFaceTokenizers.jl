using HuggingFaceTokenizers
using Test

@testset "HuggingFaceTokenizers.jl" begin

    @testset "Basic Operations" begin
        # Load pretrained tokenizer
        tokenizer = from_pretrained(Tokenizer, "bert-base-uncased")
        
        # Test single text encoding/decoding
        text = "Hello, how are you?"
        result = encode(tokenizer, text)
        
        @test result.tokens isa Vector{String}
        @test result.ids isa Vector{Int}
        @test !isempty(result.tokens)
        @test !isempty(result.ids)
        @test length(result.tokens) == length(result.ids)
        
        decoded_text = decode(tokenizer, result.ids)
        @test decoded_text isa String
        @test !isempty(decoded_text)
        # Note: The decoded text might not match exactly due to tokenizer behavior
        @test lowercase(decoded_text) == lowercase(text)
        
        # Test batch processing
        texts = ["Hello, how are you?", "I'm doing great!"]
        batch_results = encode_batch(tokenizer, texts)
        
        @test batch_results isa Vector
        @test length(batch_results) == length(texts)
        
        for result in batch_results
            @test result.tokens isa Vector{String}
            @test result.ids isa Vector{Int}
            @test !isempty(result.tokens)
            @test !isempty(result.ids)
            @test length(result.tokens) == length(result.ids)
        end
        
        # Test batch decoding
        ids_batch = [result.ids for result in batch_results]
        decoded_texts = decode_batch(tokenizer, ids_batch)
        
        @test decoded_texts isa Vector{String}
        @test length(decoded_texts) == length(texts)
        @test all(!isempty, decoded_texts)
    end

    @testset "encode_batch_ids" begin
        tokenizer = from_pretrained(Tokenizer, "bert-base-uncased")
        texts = ["Hello, how are you?", "", "I'm doing great!"]

        ids_batch = encode_batch_ids(tokenizer, texts)
        @test ids_batch isa Vector{<:SubArray{UInt32}}
        @test ids_batch == [result.ids for result in encode_batch(tokenizer, texts)]
        @test parent(ids_batch[1]) == reduce(vcat, ids_batch)
        @test all(ids -> parent(ids) === parent(ids_batch[1]), ids_batch)

        @test encode_batch_ids(tokenizer, texts; T=UInt16) isa Vector{<:SubArray{UInt16}}
        @test encode_batch_ids(tokenizer, texts; T=Int) == ids_batch
        @test encode_batch_ids(tokenizer, texts; add_special_tokens=false) ==
            [result.ids for result in encode_batch(tokenizer, texts; add_special_tokens=false)]
        @test isempty(encode_batch_ids(tokenizer, String[]))
        @test_throws HuggingFaceTokenizers.PythonCall.PyException encode_batch_ids(tokenizer, texts; T=Int8)

        @test decode_batch(tokenizer, ids_batch) == decode_batch(tokenizer, [result.ids for result in encode_batch(tokenizer, texts)])
    end

    @testset "Encoding" begin
        Padding = HuggingFaceTokenizers.tokenizers.Padding
        tokenizer = from_pretrained(Tokenizer, "bert-base-uncased")

        pair = encode(tokenizer, "a", "b")
        @test pair isa HuggingFaceTokenizers.Encoding
        VERSION >= v"1.11" && @test Base.ispublic(HuggingFaceTokenizers, :Encoding)
        @test !Base.isexported(HuggingFaceTokenizers, :Encoding)
        @test pair.tokens == ["[CLS]", "a", "[SEP]", "b", "[SEP]"]
        @test pair.type_ids == [0, 0, 0, 1, 1]
        @test pair.attention_mask == ones(5)
        @test length(pair) == 5
        @test encode_batch(tokenizer, ["a", ("a", "b")]) == [encode(tokenizer, "a"), pair]
        @test hash(encode(tokenizer, "a", "b")) == hash(pair)
        @test encode_batch(tokenizer, String[]) == []

        (; tokens, ids) = encode(tokenizer, "Hello"; add_special_tokens=false)
        @test tokens == ["hello"]
        @test ids == [7592]

        padded = encode(tokenizer, "Hello"; padding=Padding(length=5))
        @test padded.tokens == ["[CLS]", "hello", "[SEP]", "[PAD]", "[PAD]"]
        @test padded.attention_mask == [1, 1, 1, 0, 0]

        padded = encode(tokenizer, "Hello"; padding=Padding(length=5, pad_id=10^6))
        @test padded.ids == [101, 7592, 102, 10^6, 10^6]
        @test padded.tokens == ["[CLS]", "hello", "[SEP]", "", ""]

        # edits to the Python tokenizer apply once it is wrapped again
        tokenizer.py_tokenizer.padding = Padding(length=5)
        @test length(encode(tokenizer, "Hello")) == 3
        @test encode(Tokenizer(tokenizer.py_tokenizer), "Hello").attention_mask == [1, 1, 1, 0, 0]
    end

    @testset "decode special tokens" begin
        tokenizer = from_pretrained(Tokenizer, "bert-base-uncased")
        ids = [101, 7592, 102]
        @test decode(tokenizer, ids) == "hello"
        @test decode(tokenizer, UInt16.(ids)) == decode(tokenizer, view(ids, 1:3)) == decode(tokenizer, (101, 7592)) == "hello"
        @test decode(tokenizer, Int[]) == ""
        @test decode(tokenizer, 7592:7593) == decode(tokenizer, [7592, 7593])
        @test decode(tokenizer, ids; skip_special_tokens=false) == "[CLS] hello [SEP]"
        @test decode_batch(tokenizer, [ids]; skip_special_tokens=false) == ["[CLS] hello [SEP]"]
    end

    @testset "Vocabulary" begin
        tokenizer = from_pretrained(Tokenizer, "bert-base-uncased")
        @test token_to_id(tokenizer, "hello") === 7592
        @test token_to_id(tokenizer, "not a token") === nothing
        @test id_to_token(tokenizer, 7592) == "hello"
        @test all(id -> id_to_token(tokenizer, id) === nothing, (10^6, -1, 2^32))
        vocab = get_vocab(tokenizer)
        @test vocab isa Dict{String, Int}
        @test vocab["hello"] == 7592
        @test length(vocab) == get_vocab_size(tokenizer) == 30522
        @test get_vocab_size(tokenizer; with_added_tokens=false) isa Int
        @test repr(tokenizer) == "Tokenizer(WordPiece, vocab_size = 30522)"
    end

    @testset "Python interop" begin
        PythonCall = HuggingFaceTokenizers.PythonCall
        tokenizer = from_pretrained(Tokenizer, "bert-base-uncased")
        @test PythonCall.ispy(tokenizer)
        @test PythonCall.Py(tokenizer) === tokenizer.py_compiled
        f = PythonCall.pyeval("lambda tokenizer, text: tokenizer.encode(text).ids", Main)
        @test PythonCall.pyconvert(Vector{Int}, f(tokenizer, "Hello")) == encode(tokenizer, "Hello").ids
    end

    @testset "File Operations" begin
        tokenizer = from_pretrained(Tokenizer, "bert-base-uncased")
        
        mktempdir() do temp_dir
            # Test save and load
            temp_path = joinpath(temp_dir, "tokenizer.json")
            
            # Test saving
            save(tokenizer, temp_path)
            @test isfile(temp_path)
            
            # Test loading from file
            loaded_tokenizer = from_file(Tokenizer, temp_path)
            @test loaded_tokenizer isa Tokenizer
            
            # Verify the loaded tokenizer works
            text = "Hello, world!"
            result1 = encode(tokenizer, text)
            result2 = encode(loaded_tokenizer, text)
            
            @test result1.tokens == result2.tokens
            @test result1.ids == result2.ids
        end
        # No need for explicit cleanup - mktempdir handles it
    end

end
