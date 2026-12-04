# LaTeX Manuscript Files for GitHub

This folder contains the corrected LaTeX source files for Paper 2 (GenAI_DT_Decline), ready for GitHub submission.

## Files
- `main.tex` - Main LaTeX manuscript with sections and citations
- `full_check2.py` - LaTeX error checking script

## Fixes Applied
- Removed duplicate `Lutsker2024` bibitem (keep Gluformer2025 which exists)
- Line 938: Updated `\cite{Lutsker2024}` → `\cite{Gluformer2025}`
- Updated `full_check2.py` trending_refs to use Gluformer2025 instead of Lutsker2024

## Verification
Run `python full_check2.py` to verify LaTeX integrity before build.

## All checks pass ✅
- 111/111 citations defined
- 17 trending references present