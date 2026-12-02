> Project setup history, development commands, and tooling notes are in
> [IMPLEMENTATION_NOTES.md](IMPLEMENTATION_NOTES.md).

## Application flow

```mermaid
flowchart TD
    Start(["Start<br/>python -m src"]) --> Args["Parse CLI arguments<br/>and configure logging"]
    Args --> Load["Load function definitions<br/>and prompts from JSON"]
    Load --> InitOK{"Inputs loaded<br/>successfully?"}
    InitOK -- No --> InitError["Log initialization error"]
    InitError --> ExitInit(["Exit with status 1"])
    InitOK -- Yes --> Model["Load language model"]
    Model --> Codec["Create TokenCodec<br/>from model tokenizer"]
    Codec --> EachPrompt{"More prompts<br/>to process?"}
    EachPrompt -- Yes --> Select["Select function<br/>with constrained decoding"]
    Select --> Params["Generate declared parameters<br/>with constrained decoding"]
    Params --> Validate["Validate function name,<br/>parameter keys, and value types"]
    Validate --> Valid{"Function call<br/>valid?"}
    Valid -- Yes --> Collect["Add result to output list"]
    Valid -- No --> Skip["Log failure and skip prompt"]
    Select -. "generation error" .-> Skip
    Params -. "generation error" .-> Skip
    Collect --> EachPrompt
    Skip --> EachPrompt
    EachPrompt -- No --> Write["Write results to output JSON"]
    Write --> Complete{"All prompts<br/>produced results?"}
    Complete -- No --> Missed["Report missed prompts"]
    Complete -- Yes --> Success(["Exit with status 0"])
    Missed --> Success
    Model -. "startup or runtime error" .-> AppError["Log application error"]
    Write -. "write error" .-> AppError
    AppError --> ExitApp(["Exit with status 1"])
```

### Function selection with constrained decoding

For each prompt, the generator includes the available function names and their
parameters in the prompt. The decoder masks tokens that cannot continue a
valid function name. Selection normally returns after the name and its newline
terminator; if the 10-token limit is reached first, the generated text is
instead accepted only if it exactly matches an available function name.

```mermaid
flowchart TD
    Start(["Start function selection"]) --> Build["Build prompt with function names,<br/>parameters, and user request"]
    Build --> Init["Create ConstrainedDecoder,<br/>initial snapshot, and empty progress"]
    Init --> Budget{"Fewer than 10<br/>tokens generated?"}
    Budget -- Yes --> Step["Encode prompt plus generated text"]
    Step --> Logits["Ask model for next-token logits"]
    Logits --> Allowed["Get token IDs allowed by<br/>current decoder state"]
    Allowed --> Mask["Mask disallowed logits<br/>with negative infinity"]
    Mask --> Choose["Select highest-scoring<br/>legal token"]
    Choose --> Decode["Decode token, append to progress,<br/>and advance snapshot"]
    Decode --> State{"Check decoder state<br/>after this token"}
    State -- "PARAMETER_KEY" --> Return["Return selected function name"]
    State -- "FUNCTION_TERMINATOR" --> Terminator["Name is complete;<br/>newline still needs generation"]
    State -- "FUNCTION_NAME" --> Continue["Name is still being generated"]
    Terminator --> Budget
    Continue --> Budget
    Budget -- No --> Check["Validate progress against<br/>available function names"]
    Check --> Match{"Exact function<br/>name found?"}
    Match -- Yes --> FallbackReturn["Return exact matching name"]
    Match -- No --> Failed(["Selection fails"])
    Return --> Done(["Function selected"])
    FallbackReturn --> Done
    Mask -. "No legal IDs or invalid logits" .-> Failed
```

In `FUNCTION_NAME`, allowed IDs are token-prefix continuations of the available
names. A complete name moves to `FUNCTION_TERMINATOR` only when no longer
function name shares that token prefix. The terminator state allows a token
containing a newline; consuming it moves the decoder to `PARAMETER_KEY`, which
signals normal completion. If the step limit is reached before that transition,
the fallback checks only whether the accumulated text exactly matches a name;
it can therefore accept a name without consuming the newline. Since this
fallback does not repeat the decoder's longer-prefix check, it can also accept
a shorter exact name that shares a prefix with a longer available name.

### Constrained decoder state machine

The decoder restricts the model to tokens that are valid for the current
state. Function selection returns when the decoder reaches `PARAMETER_KEY`;
parameter generation then continues from a `PARAMETER_VALUE` snapshot.
If a state has no legal continuation, the decoder raises `DecoderError` rather
than transitioning to `INVALID`.

```mermaid
stateDiagram-v2
    [*] --> FUNCTION_NAME

    FUNCTION_NAME --> FUNCTION_NAME: Consume partial function-name token
    FUNCTION_NAME --> FUNCTION_TERMINATOR: Function name is complete
    FUNCTION_TERMINATOR --> PARAMETER_KEY: Consume newline

    PARAMETER_KEY --> PARAMETER_KEY: Consume partial parameter-name token
    PARAMETER_KEY --> PARAMETER_VALUE: Parameter name is complete

    PARAMETER_VALUE --> PARAMETER_VALUE: Consume value token without newline
    PARAMETER_VALUE --> SEPARATOR: Newline and more parameters remain
    PARAMETER_VALUE --> OBJECT_TERMINATION: Newline and last parameter

    SEPARATOR --> OBJECT_TERMINATION: Consume comma
    OBJECT_TERMINATION --> COMPLETE: Consume closing brace
    COMPLETE --> [*]

    FUNCTION_NAME --> [*]: No legal continuation (DecoderError)
    PARAMETER_KEY --> [*]: No legal continuation (DecoderError)
    PARAMETER_VALUE --> [*]: No legal continuation (DecoderError)
```

### What enables constrained decoding?

```mermaid
flowchart LR
    subgraph Before["Before: unconstrained generation"]
        U1["Prompt"] --> U2["Model logits<br/>all vocabulary tokens"]
        U2 --> U3["Select highest-scoring token"]
        U3 --> U4["Possible invalid<br/>function call"]
    end

    subgraph After["After: constrained generation"]
        A1["Prompt and current output"] --> A2["TokenCodec"]
        A2 --> A3["Stable token IDs<br/>cached encoding and vocabulary lookup"]
        A3 --> A4["ConstrainedDecoder"]
        A4 --> A5["Current decoder state<br/>and function definitions"]
        A5 --> A6["Allowed token IDs"]
        A6 --> A7["mask_logits()"]
        A8["Model logits<br/>all vocabulary tokens"] --> A7
        A7 --> A9["Disallowed tokens = -infinity"]
        A9 --> A10["Select highest-scoring<br/>legal token"]
        A10 --> A11["TokenCodec.decode()"]
        A11 --> A12["Advance immutable snapshot"]
        A12 --> A5
        A12 --> A13["Complete valid<br/>function call"]
    end

    U4 -. "replaced by" .-> A13
```

The token-selection step works like this:

```text
Model
  ↓
Raw logits for every vocabulary token
  ↓
ConstrainedDecoder.allowed_token_ids(snapshot)
  ↓
mask_logits()
  ├─ legal token scores remain unchanged
  └─ illegal token scores become -infinity
  ↓
Highest-scoring legal token
```

The main changes are:

- `TokenCodec` centralizes encoding, decoding, one-token validation, and
  read-only token-to-ID and ID-to-token vocabulary mappings.
- Encoded sequences are cached, so repeated function and parameter prefix
  checks do not repeatedly tokenize the same text.
- `ConstrainedDecoder` tracks the grammar state and computes only legal token
  continuations for that state.
- `mask_logits()` preserves scores for legal tokens and assigns negative
  infinity to every other vocabulary token before the model selects one.
- Immutable `DecoderSnapshot` values make each transition explicit and allow
  function names, parameter keys, values, separators, and object termination
  to be validated independently.

## Design Patterns and Related Techniques

- **Adapter:** [`SdkModelAdapter`](src/model.py) and
  [`SdkTokenizerAdapter`](src/model.py) translate the SDK model API into the
  application-facing `Model` and `Tokenizer` protocols.
- **Finite-state machine:** [`ConstrainedDecoder`](src/decoder.py) uses
  `DecoderState` to determine legal token continuations and advances by
  returning immutable [`DecoderSnapshot`](src/decoder.py) values. This is a
  centralized state machine rather than the classic State pattern with a
  separate class for each state.
- **Dependency injection (strategy-like model abstraction):** generation
  functions receive a `Model` and `TokenCodec` instead of constructing the SDK
  model themselves. This lets tests provide substitutes such as `_FakeModel`
  in [`test_generators.py`](tests/test_generators.py).
- **Simple factory:** [`create_codec`](src/model.py) assembles the SDK-backed
  tokenizer adapter and `TokenCodec`.
- **Validated data models:** [`PromptInput`, `FuncDef`, and `DataStore`](src/models.py)
  provide structured data between input loading and application processing.

The project also uses caching as an implementation technique: `TokenCodec`
caches text encodings, and `load_model` caches the loaded model per process.
These are useful optimizations, rather than separate design patterns.

### Tokens, token IDs, and the model interface

Token IDs are assigned by the model's tokenizer vocabulary. They are not
generated randomly during decoding and are stable for that tokenizer version.
The tokenizer and model must use the same vocabulary because model embedding
rows and output-logit positions correspond to these IDs.

The application does not send the entire vocabulary to the model for every
request. It sends the token IDs representing the current prompt and generated
context. The model then returns a logit score for every token ID in its
vocabulary:

```text
User prompt as text
        ↓
Tokenizer / TokenCodec.encode()
        ↓
Token IDs, for example: [42, 817, 105]
        ↓
Model receives the token IDs
        ↓
Model returns logits for every token ID in its vocabulary
        ↓
ConstrainedDecoder masks invalid token IDs
        ↓
One legal token ID is selected
        ↓
TokenCodec.decode()
        ↓
Generated text token
```

The `TokenCodec` obtains the existing tokenizer vocabulary and provides
lookups in both directions:

```text
Token text  → token ID
Token ID    → token text
```

The numeric IDs are implementation identifiers rather than universal meanings.
For example, token ID `817` can represent different text in another model's
tokenizer. A single word can also be split into several tokens.

### Hugging Face model caching and authentication

The model weights are cached by Hugging Face on disk after the first
download. The application also caches the loaded model once per Python
process, so multiple application calls in the same process reuse it. A new
CLI process still has to load the cached weights into memory.

The Hugging Face Hub warning about unauthenticated requests is not an
application failure. To use authenticated Hub requests, log in with the
`hf` CLI or set `HF_TOKEN` in the environment before running the application:

```powershell
hf auth login
# Or for the current PowerShell session:
$env:HF_TOKEN = "hf_your_token_here"
```

Do not commit the token or place it in project files. If all required model
files are already cached, offline mode prevents network requests:

```powershell
$env:HF_HUB_OFFLINE = "1"
uv run python -m src
```
