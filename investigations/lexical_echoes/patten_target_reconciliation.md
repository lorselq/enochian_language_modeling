# Patten comparison-target reconciliation

The Patten null experiments (`02`, `03`, and `03b`) and the multisource
experiment use two intentionally different, versioned comparison views over
the same 6,419 clean `ExternalLexeme` records.

| Experiment | View | Transformation | Unique strings |
| --- | --- | --- | ---: |
| Patten nulls 02/03/03b | `casefold` v1 | Unicode casefold only | 5,968 |
| Multisource Milestone 3 | `latin_alphabetic_casefold` v1 | NFC, Unicode casefold, retain alphabetic characters | 5,965 |

The three-count reduction is caused by three punctuation-removal collisions.
No source entry was dropped, and damage eligibility, Unicode handling,
segmentation, and casefolding did not cause the difference.

| Raw source form | ExternalLexeme / TCP locator | Earlier view | Multisource view | Result |
| --- | --- | --- | --- | --- |
| `Baal-meon` | `...:001097:02`; `body/div[@type='text']/div[@type='entry'][23]/div[@type='subentry'][13]` | `baal-meon` | `baalmeon` | merges with existing `Baalmeon` (`...:000952:01`) at entry 22/subentry 15 |
| `Baal-pharasim` | `...:000954:01`; `body/div[@type='text']/div[@type='entry'][22]/div[@type='subentry'][17]` | `baal-pharasim` | `baalpharasim` | merges with existing `Baalpharasim` (`...:000943:01`) at entry 22/subentry 6 |
| `Hauoth-iair` | `...:001068:03`; `body/div[@type='text']/div[@type='entry'][22]/div[@type='subentry'][131]` | `hauoth-iair` | `hauothiair` | merges with existing `Hauothiair` (`...:002731:01`) at entry 77/subentry 116 |

The multisource records retain both raw forms and all source-record locators
after each merge. The 5,968-string target remains the correct frozen target
for the earlier Patten nulls; the 5,965-string target remains the correct
frozen generalized Latin view for Milestone 3. Neither experiment requires
correction or rerunning. Future work must cite the view ID/version rather than
using “the Patten target” without qualification.
