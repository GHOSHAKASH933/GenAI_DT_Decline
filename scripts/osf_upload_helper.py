#!/usr/bin/env python3
"""
OSF Upload Helper Script

This script generates a summary of manuscript files for manual OSF upload.
It lists all required files with their sizes and verifies the figures exist.

Note: This script does NOT interact with OSF directly. OSF requires web UI
interactions or their API with proper authentication tokens.

Usage:
    python osf_upload_helper.py

Output:
    - Lists all files to upload with sizes
    - Generates OSF-ready markdown with DOI badge
    - Summary for submission checklist
"""

import os
import sys
from pathlib import Path
from datetime import datetime


def get_file_info(filepath):
    """Get file size and modification time."""
    try:
        stat = os.stat(filepath)
        return {
            'size': stat.st_size,
            'modified': datetime.fromtimestamp(stat.st_mtime).strftime('%Y-%m-%d %H:%M'),
            'exists': True
        }
    except FileNotFoundError:
        return {'exists': False}


def format_size(size_bytes):
    """Format bytes to human readable size."""
    for unit in ['B', 'KB', 'MB', 'GB']:
        if size_bytes < 1024.0:
            return f"{size_bytes:.1f} {unit}"
        size_bytes /= 1024.0
    return f"{size_bytes:.1f} TB"


def check_paper1():
    """Check Paper 1 files."""
    base_dir = Path("/c/Users/ghosh/repos/GenAI_DT_Glucose/latex")

    print("\n" + "="*60)
    print("PAPER 1: GenAI_DT_Glucose (MDPI Computers)")
    print("="*60)

    # Main tex file
    main_tex = base_dir / "main.tex"
    info = get_file_info(main_tex)
    if info['exists']:
        print(f"\n✅ main.tex: {format_size(info['size'])}, modified: {info['modified']}")
    else:
        print(f"\n❌ main.tex: NOT FOUND")

    # Figures
    figures = [
        "fig1_pipeline.png", "fig2_accuracy.png", "fig3_scenarios.png",
        "fig4_personalisation.png", "fig5_federated.png", "fig6_tradeoff.png"
    ]

    print("\nFigures to upload:")
    all_figures_exist = True
    total_size = 0
    for fig in figures:
        fig_path = base_dir / "figures" / fig
        info = get_file_info(fig_path)
        if info['exists']:
            print(f"  ✅ {fig}: {format_size(info['size'])}")
            total_size += info['size']
        else:
            print(f"  ❌ {fig}: NOT FOUND")
            all_figures_exist = False

    print(f"\nTotal figures size: {format_size(total_size)}")

    return all_figures_exist


def check_paper2():
    """Check Paper 2 files."""
    base_dir = Path("/c/Users/ghosh/repos/GenAI_DT_Decline/latex")

    print("\n" + "="*60)
    print("PAPER 2: GenAI_DT_Decline (AIIM/Elsevier)")
    print("="*60)

    # Main tex file
    main_tex = base_dir / "main.tex"
    info = get_file_info(main_tex)
    if info['exists']:
        print(f"\n✅ main.tex: {format_size(info['size'])}, modified: {info['modified']}")
    else:
        print(f"\n❌ main.tex: NOT FOUND")

    # Figures - note: fig7_generality.png should be unique
    figures = [
        "fig1_treatment_effect.png", "fig2_calibration.png", "fig3_closed_loop.png",
        "fig4_prediction_edge.png", "fig5_action_support.png", "fig6_real_data.png",
        "fig7_generality_uva.png", "fig8_mechanism.png", "fig9_sensitivity.png",
        "fig10_mixing.png", "fig11_gates.png", "fig7_generality.png"
    ]

    print("\nFigures to upload:")
    all_figures_exist = True
    total_size = 0
    fig7_count = 0

    for fig in figures:
        fig_path = base_dir / "figures" / fig
        info = get_file_info(fig_path)
        if info['exists']:
            if fig.startswith("fig7_"):
                fig7_count += 1
            print(f"  ✅ {fig}: {format_size(info['size'])}")
            total_size += info['size']
        else:
            print(f"  ❌ {fig}: NOT FOUND")
            all_figures_exist = False

    if fig7_count > 1:
        print(f"\n  ⚠️  WARNING: Found {fig7_count} fig7_*.png files. Ensure only fig7_generality.png exists (duplicate was removed)")

    print(f"\nTotal figures size: {format_size(total_size)}")

    return all_figures_exist


def generate_osf_markdown():
    """Generate OSF-ready markdown with DOI badge."""
    markdown = f"""# OSF Submission Summary

Generated: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}

## DOI Badge

```markdown
[![OSF](https://static.oss.global.ssl.fastly.net/img/osf-icon.svg)](https://osf.io/4nkr3)
```

## Citation

```bibtex
@unpublished{{ghosh2026stage1,
  title  = {{When a Digital Twin Should Decline to Answer: Treatment-Effect Validity, Positivity and Calibrated Abstention in Generative Digital Twins}},
  author = {{Ghosh, Akash}},
  note   = {{Stage 1 preprint, OSF Preprints}},
  year   = {{2026}},
  doi    = {{10.31219/osf.io/4nkr3}}
}}
```

## Submission Links

- **OSF Project**: https://osf.io/4nkr3
- **Paper 1**: https://github.com/GHOSHAKASH933/GenAI_DT_Glucose
- **Paper 2**: https://github.com/GHOSHAKASH933/GenAI_DT_Decline
"""
    return markdown


def main():
    print("OSF Upload Helper - Manuscript File Summary")
    print("="*60)
    print("\nChecking file availability for OSF Stage 1 submission...")

    paper1_ok = check_paper1()
    paper2_ok = check_paper2()

    print("\n" + "="*60)
    print("SUMMARY")
    print("="*60)

    if paper1_ok and paper2_ok:
        print("\n✅ All files present for OSF submission")
        print("\nNext steps:")
        print("  1. Log into OSF: https://osf.io/4nkr3")
        print("  2. Upload files from each paper's latex/ directory")
        print("  3. Set privacy: Public (for preprint)")
        print("  4. Add DOI badge to READMEs")
        print("\n" + "="*60)
        print("\nGenerated OSF Markdown:")
        print("="*60)
        print(generate_osf_markdown())
        return 0
    else:
        print("\n❌ Some files are missing - check output above")
        return 1


if __name__ == "__main__":
    sys.exit(main())