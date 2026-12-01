# Data card

## Sources

| dataset | what | license | use here |
|---|---|---|---|
| [SciFact](https://github.com/allenai/scifact) (Wadden et al., 2020) | 1.4K expert-written scientific claims, 5,183 abstracts, labels and rationale sentences | CC BY-NC 2.0 | train, dev, test; the corpus for retrieval |
| [HealthVer](https://github.com/sarrouti/HealthVer) (Sarrouti et al., 2021) | COVID-19 health claims, each paired with ~8 evidence passages from scientific articles | CC BY 4.0 | train, dev, test |

Because SciFact is CC BY-NC, the fine-tuned verifier and the Turkish translations of SciFact claims are for **non-commercial research use**.

## Splits

SciFact test labels are not public, so the official SciFact dev set is used as test and a dev set is carved from train. HealthVer keeps its official splits.

| | train | dev | test |
|---|---|---|---|
| SciFact pairs (claims) | 824 (726) | 95 (81) | 340 (300) |
| HealthVer pairs (claims) | 10,590 (1,392) | 1,917 (230) | 1,823 (230) |

- **HealthVer splits are claim-disjoint but not topic-disjoint:** every dev and test topic also appears in train.
- **Test sets were used once,** for the final evaluation, after every setting was frozen on dev.
- **Statistics:** [`reports/data_stats.md`](../reports/data_stats.md).

## Unified schema

Every example becomes one claim–evidence pair:

| field | content |
|---|---|
| `claim` | the claim text |
| `evidence` | sentences of the abstract or passage |
| `rationale_ids` | gold evidence sentences, where the dataset provides them (SciFact) |
| `label` | `SUPPORTS`, `REFUTES` or `NEI` |
| `source`, `split` | dataset and split |
| `lang` | claim language |

SciFact's `SUPPORT` / `CONTRADICT` and HealthVer's `Supports` / `Refutes` / `Neutral` map to `SUPPORTS` / `REFUTES` / `NEI` (a SciFact abstract cited without a label is NEI). A claim-level label is derived from all of a claim's pairs: supporting and refuting evidence both present means `CONFLICTING`.

## Turkish claims (EN → TR, evidence stays English)

1,370 unique claims were translated: 841 dev/test claims in full and 529 train claims (25% of train claims, by claim text, for Run B).

1. **Translator:** TranslateGemma 12B (local, via Ollama). It comes from a different model family than the verifier (Qwen), so the verifier is not evaluated on its own phrasing.
2. **Automatic checks:** hedges, numbers and length, with Turkish-aware patterns. These flagged 26.6% of translations, mostly facts softened into possibilities ("increases" → "artırabilir").
3. **Modality-preserving second pass:** an explicit instruction to keep the claim's modality. A re-translation was accepted only if it fixed the flag without adding a new one. Flags fell to 9.1%.
4. **Review:** every Turkish dev and test claim was reviewed by an LLM, Claude, a third model family. **No human annotator reviewed them.** There were 133 corrections, including negation flips that would have reversed gold labels. The review sheets are in [`annotations/`](../annotations/), each row marked `prefilled_by=llm`.
5. **Train subset:** only partly reviewed. About 15% residual noise, estimated from a random sample.

Translations are cached in [`resources/translations/`](../resources/translations/); `scripts/translate_claims.py --build-only` rebuilds the Turkish splits from the cache without calling a model.

## Known issues

- **The Turkish data is machine-translated.** Real user Turkish (colloquial, misspelt, code-switched) is not represented.
- **HealthVer is COVID-19 specific,** and SciFact's corpus is small (5,183 abstracts): many real health claims have no relevant evidence in it.
- **NEI in HealthVer means the evidence is relevant but inconclusive;** in the open-domain pipeline NEI also covers "nothing relevant was retrieved".
