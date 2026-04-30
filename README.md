# ASI Broca Lab

This is the fourth iteration of the experimental ASI scaffold. The architectural change is:

> Treat the language model as a Broca-style language interface, not as the whole mind.

The substrate computes. The language module verbalizes.

## What is inside

The package keeps the previous runnable faculties:

- persistent activation memory grafts
- active-inference POMDP policy selection
- finite Pearl-style structural causal models
- residual-stream grafting into a small frozen transformer host, or (optionally) into a frozen Llama checkpoint via `LlamaBrocaHost`

It adds a new `asi_broca_core.broca` module with:

- `PersistentSemanticMemory`: SQLite-backed semantic memory for the cognitive substrate
- `GlobalWorkspace`: a small blackboard for latent cognitive frames
- `CognitiveFrame`: nonlinguistic packets of computed content
- `LexicalPlanGraft`: writes a planned next lexical token into the host residual stream
- `TrainableBrocaGraft`: learns to map latent cognitive-frame vectors into hidden activations
- `BrocaMind`: routes user utterances to memory, active inference, or causality, then asks the Broca interface to speak

The key idea is that the host transformer is frozen. It does not know facts, choose actions, or compute interventions by itself. Those faculties publish latent frames, and the Broca module turns the frames into language by grafting into the frozen residual stream.

## Run

```bash
pip install -r requirements.txt
python -m asi_broca_core.demo --mode broca --seed 0
pytest -q
```

### Benchmarks (`make benchmark`)

Each run writes two different comparisons so the interpretation is explicit:

1. **lm-eval host parity (same splits):** the [Eleuther harness](https://github.com/EleutherAI/lm-evaluation-harness) runs twice on Llama checkpoints: first **vanilla** `HFLM` logits, then the same model through an empty **`LlamaBrocaHost`** shell. Results live in **`lm_eval_pair.json`** (`baseline_lm_eval_pure_hf`, `broca_host_parity_lm_eval`, `delta_host_parity_minus_baseline`). This is expected to be near zero delta; it only checks that the wrapper preserves normal leaderboard logits.

2. **Scored Broca architecture eval:** **`BrocaMind(..., backend=llama)`** runs the actual enhanced stack against a bare language-host baseline on substrate tasks. Results live in **`broca_architecture_eval.json`** with `baseline_bare_language_host`, `enhanced_broca_architecture`, and `delta_enhanced_minus_baseline` metrics.

See **`benchmark_summary.txt`** and **`benchmark_suite_manifest.json`** per run folder.

Defaults target **`meta-llama/Llama-3.2-1B-Instruct`** (set **`HF_TOKEN`**). For CI without gated access:

```bash
BENCHMARK_MODEL=gpt2 make benchmark   # skips Broca architecture eval; lm-eval baseline only
```

```bash
pip install -r requirements-benchmark.txt
make benchmark
BENCHMARK_PRESET=standard HF_TOKEN=… make benchmark
```

### Llama 3.2 1B Instruct (`meta-llama/Llama-3.2-1B-Instruct`)

The gated Meta checkpoint requires a Hugging Face token with access approval. Export `HF_TOKEN` (or log in via `huggingface-cli login`). By default, `pick_torch_device` prefers **Apple MPS**, then CUDA, then CPU:

```bash
export HF_TOKEN=…
python -m asi_broca_core.demo --mode broca --broca-backend llama --broca-model-id meta-llama/Llama-3.2-1B-Instruct
```

Use `--broca-device cpu` or `mps` to force a device. `--no-train-bridge` skips the small trainable graft demo after loading the LM.

You can also run the whole previous faculty stack plus the Broca experiment:

```bash
python -m asi_broca_core.demo --mode all --seed 0
```

## Expected Broca experiment output

A representative run:

```text
=== 6) LLM-as-Broca architecture ===
The language host is treated as a speech/planning interface. Memory, action selection, and causality live outside it and publish latent frames.
frozen Broca host params=161,760; trainable host params before trainable bridge=0
persistent semantic memory records=8; db=runs/broca_semantic_memory.sqlite

Language host with no Broca/faculty state:
  speak : -> : : : : :

Cognitive substrate -> Broca verbalization:
query                            intent            latent     speech
-------------------------------- ----------------- ---------- ----------------------------------
where is ada ?                   memory_location   rome       ada is in rome .
what action should i take ?      active_action     listen     i should listen first .
does treatment help ?            causal_effect     helps      intervention says treatment helps .

Persistence check after fresh substrate reload:
  query='where is hopper ?' latent=lisbon speech='hopper is in lisbon .' records=8

Broca lesion check:
  substrate still has latent answer=rome; speech without graft=': : : : :'

Trainable Broca bridge:
  frozen host + trainable frame-to-residual graft, trained by teacher forcing on semantic frames
  bridge params=23,812; trainable total=23,812
  teacher-forced token accuracy before=0.000; after=1.000
```

## Why this matters

The old framing was "LLM plus tools." This version is closer to:

```text
world/cognitive substrate
    -> persistent memory
    -> active inference
    -> causal intervention/counterfactual reasoning
    -> global workspace latent frames
    -> Broca-style language interface
    -> user-facing utterance
```

That makes the LLM-like component a speech/composition surface. It can still be a real LLM in a larger version, but it should be coupled to deeper faculties through trained layer grafts rather than asked to hallucinate faculties through prompting.
