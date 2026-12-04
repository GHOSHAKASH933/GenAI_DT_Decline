# Overleaf Project Sync Guide

This guide provides step-by-step instructions for syncing Paper 1 (GenAI_DT_Glucose) and Paper 2 (GenAI_DT_Decline) to Overleaf.

## Paper 1 (GenAI_DT_Glucose - MDPI Computers Template)

### Overleaf Project Information
- **Project Name**: GenAI_DT_Glucose_manuscript
- **Project ID**: `6b0b17f6c63ce502d87b4049`
- **Template**: MDPI Computers (https://www.mdpi.com/authors/latex)

### Sync Instructions

#### Option A: Manual GitHub Integration (Recommended)

1. **Log into Overleaf** and open the project: https://www.overleaf.com/read/6b0b17f6c63ce502d87b4049

2. **Set up GitHub Sync**:
   - Click "Menu" → "GitHub"
   - Connect your GitHub account if not already connected
   - Select repository: `GHOSHAKASH933/GenAI_DT_Glucose`
   - Set branch: `main`
   - Set root folder: `/build` (contains the LaTeX files)
   - Enable "Automatically sync with GitHub"

3. **Verify the Sync**:
   - The project should reflect the contents of `C:/Users/ghosh/repos/GenAI_DT_Glucose/build/`
   - Run a compile to verify everything works

#### Option B: Manual Upload

1. Navigate to `C:/Users/ghosh/repos/GenAI_DT_Glucose/build/`

2. Select all files:
   ```
   main.tex
   figures/ (entire directory)
   ```

3. In Overleaf: "Menu" → "Upload" → "Project files"

## Paper 2 (GenAI_DT_Decline - AIIM/Elsevier Template)

### Status: Requires Overleaf Project Creation

**CRITICAL**: Paper 2 does NOT have an Overleaf project yet. The previously configured `overleaf` remote in the Decline repository incorrectly pointed to Paper 1's project and was removed to prevent data clobbering.

### Steps to Create and Sync Paper 2

#### Step 1: Create New Overleaf Project

1. Log into Overleaf (https://www.overleaf.com)
2. Click "New Project" → "Create Blank Project"
3. Name it: `GenAI_DT_Decline_manuscript`
4. Select template: Elsevier (or upload AIIM template if custom)

#### Step 2: Get Project ID

1. After creation, note the project ID from the URL
2. It will look like: `https://www.overleaf.com/read/xxxxxxxxxxxxxxxxx`

#### Step 3: Add as Git Remote

```powershell
cd C:\Users\ghosh\repos\GenAI_DT_Decline
git remote add overleaf https://git.overleaf.com/<YOUR_PROJECT_ID>
```

#### Step 4: Push to Overleaf

```powershell
git push -u overleaf main
```

Or manually upload files from `C:/Users/ghosh/repos/GenAI_DT_Decline/latex/`:
- `main.tex`
- `figures/` directory (12 figures)

## Troubleshooting

### Common Issues

1. **Authentication Error**: Use "Menu" → "GitHub" → "Reconnect" if sync fails
2. **Missing Figures**: Ensure `figures/` directory exists with all 12 PNG files
3. **Compilation Errors**: Check that all bibitem keys in the bibliography are properly escaped

### Verify Compilation

After sync, compile the document:
- Open the Overleaf project
- Click "Recompile"
- Check for errors in the log

### Files to Verify After Sync

**Paper 1** (`build/`):
- main.tex (lines 1152-1197: figures appendix)
- fig1_pipeline.png through fig6_tradeoff.png

**Paper 2** (`latex/`):
- main.tex (lines 1303-1394: figures appendix)
- fig1_treatment_effect.png through fig11_gates.png
- fig7_generality_uva.png (not duplicate fig7_generality.png)

## Git Backup

Both repositories are backed up on GitHub:
- Paper 1: https://github.com/GHOSHAKASH933/GenAI_DT_Glucose
- Paper 2: https://github.com/GHOSHAKASH933/GenAI_DT_Decline