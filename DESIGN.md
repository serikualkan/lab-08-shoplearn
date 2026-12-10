# Design notes

## 1. What the program remembers, and what it recomputes

| Information | Saved in the checkpoint, or recomputed? | Why |
|---|---|---|
| Q table | Saved | Contains all learned action values. |
| Visit counts | Saved | Needed to continue the per-pair step-size schedule exactly. |
| Environment stock, episode day, demand RNG state | Saved | Prevents replay and preserves the next demand and episode boundary. |
| Agent RNG state | Saved | Preserves the next exploration decision. |
| Fee, seed, alpha, half-life, epsilon, total days | Saved | Validates resume settings and reports training metadata. |
| Legal-action mask and shop parameters | Recomputed from fee and fixed shop defaults | Deterministic, small, and defined by the unchanged core module. |
| Greedy policy, score, optimum, regret, SHA-256 | Recomputed by evaluate | Derived from the saved Q table and fixed model; avoids stale derived values. |

The program does not replay from the seed because replay would cost time proportional to all previous days and would defeat the requirement to continue without replay. It would also depend on the exact same implementation and random-number consumption remaining unchanged. Saving both RNG states and the environment state makes the next step continue directly.

## 2. Tools and storage

- **Checkpoint format:** versioned JSON; considered pickle, but JSON is inspectable and avoids loading executable serialized objects. Illegal Q entries are represented as `null` and reconstructed as negative infinity.
- **Command line library:** Python standard-library `argparse`; considered Click, but the small fixed CLI does not need another dependency.
- **Test tool:** pytest; considered `unittest`, but pytest gives concise fixtures and assertions. Tests include the instructor checks and split-run equivalence.
- **Dependency pinning:** `requirements.txt` with exact versions and editable local install; considered uv lock, but pip is already available in the course environment.
- **CI:** GitHub Actions on push and pull request; considered running tests manually only, but CI catches regressions after each push.

## 3. Failure behaviour

| Failure | What the program does | Which test covers it |
|---|---|---|
| Truncated or malformed checkpoint | Exits non-zero with a concise stderr message and no traceback | `test_truncated_checkpoint_has_clean_error` |
| Resume settings mismatch | Rejects resume before writing output | `test_invalid_resume_does_not_write_output` |
| Missing or unsupported checkpoint data | Rejects checkpoint validation | Checkpoint validation paths in `_load_checkpoint` |
| Invalid CLI values | `argparse` rejects the value and exits non-zero | CLI parser validation |

A sudden power loss during the atomic replace operation is not recoverable if the filesystem itself loses or corrupts both the old and temporary files; stronger durability would require filesystem-specific directory syncing and backup copies.

## 4. AI-use declaration

OpenAI ChatGPT was used to assist with this assignment: it helped analyze the requirements, served as a translation tool, and provided theoretical background and formulas. I personally studied and executed all the code provided; I can explain every single line and verify all the program's outputs locally.