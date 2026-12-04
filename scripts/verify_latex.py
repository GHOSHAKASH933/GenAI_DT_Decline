#!/usr/bin/env python3
r"""
LaTeX Manuscript Verification Script

This script performs comprehensive validation of LaTeX manuscript files,
checking for environment balance, citation integrity, and reference validity.

Usage:
    python verify_latex.py <path-to-main.tex>
    python verify_latex.py --both

Exit codes:
    0 - All checks pass
    1 - Errors found (environment mismatches, undefined citations)
"""

import re
import sys
import io
from collections import Counter
from pathlib import Path

# Force UTF-8 output on Windows consoles
sys.stdout = io.TextIOWrapper(sys.stdout.buffer, encoding='utf-8', errors='replace')
sys.stderr = io.TextIOWrapper(sys.stderr.buffer, encoding='utf-8', errors='replace')

PASS = "[PASS]"
FAIL = "[FAIL]"
WARN = "[WARN]"


def find_env_pairs(text):
    r"""Find all begin/end environment pairs in LaTeX text."""
    begins = re.findall(r'\\begin\{([^}]*)\}', text)
    ends = re.findall(r'\\end\{([^}]*)\}', text)
    return begins, ends


def check_citations(text):
    r"""Check citation integrity: all \cite keys must exist in \bibitem."""
    bibitems = re.findall(r'\\bibitem\{([^}]*)\}', text)
    cites = re.findall(r'\\cite\{([^}]*)\}', text)

    cited_keys = []
    for grp in cites:
        for k in grp.split(','):
            k = k.strip()
            if k:
                cited_keys.append(k)

    unique_cited = list(dict.fromkeys(cited_keys))
    undefined = [k for k in unique_cited if k not in bibitems]
    orphaned = [k for k in bibitems if k not in unique_cited]

    # Duplicate bibitems (same key defined twice) also break compilation
    duplicates = [k for k, n in Counter(bibitems).items() if n > 1]

    return {
        'bibitems': bibitems,
        'cited_keys': unique_cited,
        'undefined': undefined,
        'orphaned': orphaned,
        'duplicates': duplicates,
        'counts': (len(bibitems), len(unique_cited))
    }


def check_labels(text):
    r"""Check that all \ref have matching \label."""
    labels = re.findall(r'\\label\{([^}]*)\}', text)
    refs = re.findall(r'\\ref\{([^}]*)\}', text)

    defined = set(labels)
    referenced = set(refs)
    undefined = referenced - defined

    # Duplicate labels are an error in LaTeX too
    duplicates = [k for k, n in Counter(labels).items() if n > 1]

    return {
        'labels': labels,
        'refs': refs,
        'undefined': list(referenced - defined),
        'duplicates': duplicates
    }


def check_braces(text):
    r"""Check brace balance (outside comments)."""
    # Strip comments: % to end of line, but not \% escapes
    stripped = re.sub(r'(?<!\\)%.*', '', text)
    return stripped.count('{') - stripped.count('}')


def check_document_structure(text, filename):
    r"""Check for required document structure."""
    # Every figure environment should carry a caption
    n_fig = len(re.findall(r'\\begin\{figure\}', text))
    n_cap = len(re.findall(r'\\caption\{', text))
    return {
        'has_begin_document': '\\begin{document}' in text,
        'has_end_document': '\\end{document}' in text,
        'figures_all_captioned': n_cap >= n_fig,
    }


def check_graphics(text, tex_dir):
    r"""Check that every \includegraphics file exists, honouring \graphicspath."""
    graphics = re.findall(r'\\includegraphics(?:\[[^\]]*\])?\{([^}]*)\}', text)

    # Collect search dirs from \graphicspath{{dir1}{dir2}...}
    search_dirs = [tex_dir]
    for gp in re.findall(r'\\graphicspath\{((?:\{[^}]*\})+)\}', text):
        for d in re.findall(r'\{([^}]*)\}', gp):
            search_dirs.append(tex_dir / d)

    missing = []
    found = []
    for g in graphics:
        if any((d / g).exists() for d in search_dirs):
            found.append(g)
        else:
            missing.append(g)
    return graphics, found, missing


def verify_manuscript(filepath, paper_name):
    """Run all verification checks on a manuscript."""
    print(f"\n{'='*60}")
    print(f"Verification Report: {paper_name}")
    print(f"File: {filepath}")
    print(f"{'='*60}\n")

    filepath = Path(filepath)

    # Read file
    try:
        with open(filepath, 'r', encoding='utf-8') as f:
            content = f.read()
    except FileNotFoundError:
        print(f"ERROR: File not found: {filepath}")
        return False
    except Exception as e:
        print(f"ERROR reading file: {e}")
        return False

    all_passed = True

    # 1. Check document structure
    print("1. Document Structure Check")
    print("-" * 40)
    doc_checks = check_document_structure(content, filepath.name)
    for check, passed in doc_checks.items():
        status = PASS if passed else FAIL
        print(f"   {check}: {status}")
        if not passed:
            all_passed = False
    print()

    # 2. Check environment balance
    print("2. Environment Balance Check")
    print("-" * 40)
    begins, ends = find_env_pairs(content)
    begin_count = Counter(begins)
    end_count = Counter(ends)

    if set(begin_count.keys()) != set(end_count.keys()):
        print(f"{FAIL} - Mismatched environments")
        for env in sorted(set(list(begin_count.keys()) + list(end_count.keys()))):
            b = begin_count.get(env, 0)
            e = end_count.get(env, 0)
            status = PASS if b == e else FAIL
            print(f"   {status} {env}: begin={b}, end={e}")
        all_passed = False
    else:
        print(f"{PASS} - {len(begins)} environment pairs balanced")
    print()

    # 3. Check citations
    print("3. Citation Integrity Check")
    print("-" * 40)
    cit_info = check_citations(content)
    bib_count, cite_count = cit_info['counts']

    print(f"   Bibitems: {bib_count}, Cited keys: {cite_count}")

    if cit_info['undefined']:
        print(f"{FAIL} - {len(cit_info['undefined'])} undefined citations:")
        for k in cit_info['undefined'][:10]:
            print(f"      - {k}")
        all_passed = False
    else:
        print(f"   {PASS} - All citations defined")

    if cit_info['duplicates']:
        print(f"{FAIL} - {len(cit_info['duplicates'])} duplicate bibitems:")
        for k in cit_info['duplicates'][:10]:
            print(f"      - {k}")
        all_passed = False
    else:
        print(f"   {PASS} - No duplicate bibitems")

    if cit_info['orphaned']:
        print(f"   {WARN} - {len(cit_info['orphaned'])} orphaned bibitems (not cited):")
        for k in cit_info['orphaned'][:5]:
            print(f"      - {k}")
    print()

    # 4. Check label/ref consistency
    print("4. Reference Consistency Check")
    print("-" * 40)
    lab_info = check_labels(content)

    if lab_info['undefined']:
        print(f"{FAIL} - {len(lab_info['undefined'])} undefined references:")
        for r in lab_info['undefined'][:10]:
            print(f"      - {r}")
        all_passed = False
    else:
        print(f"   {PASS} - {len(lab_info['labels'])} labels, "
              f"{len(set(lab_info['refs']))} unique refs all defined")

    if lab_info['duplicates']:
        print(f"{FAIL} - {len(lab_info['duplicates'])} duplicate labels:")
        for k in lab_info['duplicates'][:10]:
            print(f"      - {k}")
        all_passed = False
    else:
        print(f"   {PASS} - No duplicate labels")
    print()

    # 5. Check for ?? (undefined references in output)
    print("5. Undefined Reference Placeholder Check")
    print("-" * 40)
    if '??' in content:
        print(f"{FAIL} - Found ?? placeholders (undefined references)")
        all_passed = False
    else:
        print(f"   {PASS} - No ?? placeholders found")
    print()

    # 6. Brace balance
    print("6. Brace Balance Check")
    print("-" * 40)
    brace_diff = check_braces(content)
    if brace_diff != 0:
        print(f"{FAIL} - Unbalanced braces (diff={brace_diff:+d})")
        all_passed = False
    else:
        print(f"   {PASS} - Braces balanced (0 difference)")
    print()

    # 7. Check for \end{document} at the very end
    print("7. Document Termination Check")
    print("-" * 40)
    if content.rstrip().endswith(r'\end{document}'):
        print(f"   {PASS} - Properly terminated with \\end{{document}}")
    else:
        print(f"{FAIL} - File does not end with \\end{{document}}")
        all_passed = False
    print()

    # 8. Check graphics files exist
    print("8. Graphics Files Check")
    print("-" * 40)
    graphics, found, missing = check_graphics(content, filepath.parent)
    if missing:
        print(f"{FAIL} - {len(missing)} missing figure files:")
        for g in missing:
            print(f"      - {g}")
        all_passed = False
    else:
        print(f"   {PASS} - All {len(graphics)} graphics files exist")
    print()

    # 9. Trending references check
    print("9. Trending References Check")
    print("-" * 40)
    trending_refs = ['Ansari2024', 'Gluformer2025', 'Prioleau2025', 'Karagoz2025',
                     'Cappon2023', 'Cappon2025', 'Roquemen2026', 'Zou2024', 'Cauchois2022',
                     'Angelopoulos2023conformalpid', 'Zhang2024privacy', 'Piao2024',
                     'Piao2024federated', 'Gibbs2021', 'Gibbs2023']

    bibitems = cit_info['bibitems']
    found_refs = [r for r in trending_refs if r in bibitems]
    missing_refs = [r for r in trending_refs if r not in bibitems]

    print(f"   Found: {len(found_refs)}/{len(trending_refs)} trending references")
    if missing_refs:
        print(f"   {WARN} - Missing trending refs: {missing_refs}")
    else:
        print(f"   {PASS} - All trending references present")
    print()

    # Summary
    print("=" * 60)
    if all_passed:
        print(f"{PASS} ALL CHECKS PASSED - {paper_name} is ready for submission")
    else:
        print(f"{FAIL} ERRORS FOUND - {paper_name} needs fixes before submission")
    print("=" * 60)

    return all_passed


def main():
    if len(sys.argv) < 2:
        print("Usage: python verify_latex.py <path-to-main.tex>")
        print("       python verify_latex.py --both")
        sys.exit(1)

    if sys.argv[1] == '--both':
        # Verify both papers (paths relative to this script's repo layout)
        glucose_path = r"C:\Users\ghosh\repos\GenAI_DT_Glucose\latex\main.tex"
        decline_path = Path(__file__).resolve().parents[1] / "latex" / "main.tex"

        glucose_passed = verify_manuscript(glucose_path, "Paper 1: GenAI_DT_Glucose")
        decline_passed = verify_manuscript(decline_path, "Paper 2: GenAI_DT_Decline")

        print("\n" + "=" * 60)
        print("OVERALL RESULT")
        print("=" * 60)
        print(f"   Paper 1 (GenAI_DT_Glucose): {PASS if glucose_passed else FAIL}")
        print(f"   Paper 2 (GenAI_DT_Decline): {PASS if decline_passed else FAIL}")

        if glucose_passed and decline_passed:
            sys.exit(0)
        else:
            sys.exit(1)
    else:
        filepath = sys.argv[1]
        passed = verify_manuscript(filepath, Path(filepath).parent.name)
        sys.exit(0 if passed else 1)


if __name__ == "__main__":
    main()
