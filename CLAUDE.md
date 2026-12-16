# Project guidance

- This repository is for Hackathon 3 Problem 1.10, “Distinguishing Real Features from Artifacts: Sample, Instrument or Beam?”
- Keep this project separate from the older `sem-defect-hunt` repository. Do not edit files outside this project unless asked.
- The target is the TEM series classification task. No SEM API is needed.
- The three output labels are `sample`, `instrument`, and `beam`.
- Use only the 30 development labels while developing. Keep the 60 test cases unlabeled; do not search for, infer, or fabricate hidden test truth.
- Treat specimen identity as metadata, not a substitute for image/stage evidence; some specimens appear in all three classes.
- Prefer reproducible, interpretable features and report uncertainty when evidence is ambiguous.
- Keep downloaded challenge data, credentials, and local run outputs out of Git unless the project owner explicitly changes that policy.
- Before changing the method, document the baseline, evaluation split, and the reason for the change.

