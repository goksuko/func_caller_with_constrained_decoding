## How I initiated the project?

```bash
uv init func_caller_with_constrained_decoding
cd func_caller_with_constrained_decoding
```

This created pyproject.toml, a src/ (or flat) layout, README.md, and a .python-version file.

```bash
uv sync
```

`uv` creates/manages .venv automatically the first time when we run `uv sync` or `uv add`, using the Python version pinned in .python-version. No need to manually run `python -m venv`.

This created uv.lock.

```bash
uv add pydantic
uv add --dev flake8
```

This updated pyproject.toml (dependencies and [dependency-groups] dev), regenerated uv.lock, and installed into .venv.

Because flake8 doesn't read pyproject.toml, I added a .flake8 file with settings.

```bash
[flake8]
max-line-length = 100
exclude = .venv,.git,__pycache__
```

Also added a pre-commit hook by:

```bash
uv add --dev pre-commit
```

and added rules to .pre-commit-config.yaml file. Later installed the hook by:

```bash
uv run pre-commit install
```

Later, I added this directory to git:

```bash
git init
git add .
git commit -m "Initial commit"
git branch -M main
git remote add origin https://github.com/goksuko/func_caller_with_constrained_decoding.git
git push -u origin main
```

I found out that I need to add numpy. Solution:

```bash
uv add numpy
```

## Some Commands I used

```bash
uv run python -m src
uv sync; uv run python -m src
make run
make run-offline
make help
make test
make lint
uv run src
uv run func-caller-with-constrained-decoding
uv run pre-commit install
uv run pre-commit run --all-files
uv run pre-commit run pydocstyle --all-files
```

## Application flow

```mermaid
flowchart TD
    A["Start<br/>python -m src or console script"] --> B["Parse CLI arguments"]
    B --> C["Configure logging"]
    C --> D["Load function definitions and input prompts"]
    D --> E{"Initialization successful?"}
    E -- No --> X["Log error and exit with status 1"]
    E -- Yes --> F["Load the language model"]
    F --> G["Create token codec"]
    G --> H["Process each input prompt"]

    H --> I["Build constrained decoding context"]
    I --> J["Generate function name<br/>token by token"]
    J --> K["Generate parameter values<br/>using constrained decoding"]
    K --> L["Build function call"]
    L --> M{"Function call valid?"}
    M -- No --> N["Log failure and skip prompt"]
    M -- Yes --> O["Add result to output list"]
    N --> P{"More prompts?"}
    O --> P
    P -- Yes --> H
    P -- No --> Q["Write results to output JSON"]
    Q --> R["Report missed prompts if any"]
    R --> S["Exit with status 0"]
```

### Constrained decoder state machine

The decoder restricts the model to tokens that are valid for the current
state. Function selection returns when the decoder reaches `PARAMETER_KEY`;
parameter generation then continues from a `PARAMETER_VALUE` snapshot.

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

    FUNCTION_NAME --> INVALID: No legal continuation
    PARAMETER_KEY --> INVALID: No legal continuation
    PARAMETER_VALUE --> INVALID: Invalid value continuation
    INVALID --> [*]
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

## I added isort in the prehook by the commands below

```bash
uv add --dev isort
uv run pre-commit install
uv run pre-commit run --all-files
```

#### added inside .pre-commit-config.yaml

```bash
  - repo: https://github.com/pycqa/isort
    rev: 6.0.1
    hooks:
      - id: isort
        name: Sort imports with isort
```

##### and then run

```bash
uv sync
uv run pre-commit install
uv run pre-commit run --all-files
```