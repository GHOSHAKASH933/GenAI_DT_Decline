# OSF Stage 1 Manuscript Submission Checklist

This checklist guides the submission of Stage 1 manuscripts (preprints) for Paper 1 and Paper 2 to OSF.

## OSF Project Information

- **Stage 1 Manuscript DOI**: https://osf.io/4nkr3
- **Personal Access Token**: Available locally (do not share in GitHub or code)

## Prerequisites

Before submission, ensure:

- [ ] Manuscripts compile without LaTeX errors
- [ ] All figures are properly referenced
- [ ] All citations resolve (no ?? or missing bibitems)
- [ ] Abstract and title are finalized
- [ ] Author information is complete

---

## Paper 1: GenAI_DT_Glucose

### Manuscript Location
- **Files Directory**: `C:/Users/ghosh/repos/GenAI_DT_Glucose/latex/`
- **Main File**: `main.tex`
- **Figures Directory**: `figures/` (6 PNG files)

### Submission Steps

1. **Log into OSF**
   - Direct link: https://osf.io/4nkr3
   - Or navigate to: https://osf.io and search for "4nkr3"

2. **Upload Manuscript Files**

   Option A: Upload entire directory
   ```
   Upload → Choose Files → Select entire folder: latex/
   ```
   
   Option B: Upload individual files
   - `main.tex`
   - All figures: `fig1_pipeline.png`, `fig2_accuracy.png`, `fig3_scenarios.png`, `fig4_personalisation.png`, `fig5_federated.png`, `fig6_tradeoff.png`

3. **Set File Metadata**
   - **Title**: "When a Generative Digital Twin Should Decline to Answer: Treatment-Effect Validity, Positivity and Calibrated Abstention in Generative Digital Twins"
   - **Description**: Preprint manuscript for MDPI Computers journal submission
   - **Keywords**: digital twin, generative AI, diabetes, glucose prediction, clinical decision support

4. **Configure Privacy Settings**
   - [ ] Set to "Public" (for preprint)
   - [ ] Or keep "Private" until journal submission

5. **Add Version Information**
   - Version: 1.0.0 (Stage 1)
   - Date: 2026-12-05
   - DOI: https://doi.org/10.31219/osf.io/4nkr3

---

## Paper 2: GenAI_DT_Decline

### Manuscript Location
- **Files Directory**: `C:/Users/ghosh/repos/GenAI_DT_Decline/latex/`
- **Main File**: `main.tex`
- **Figures Directory**: `figures/` (12 PNG files)

### Submission Steps

1. **Log into OSF Project** at https://osf.io/4nkr3

2. **Create Project Folder (if not exists)**
   - Click "New folder" → Name: `GenAI_DT_Decline_stage1`

3. **Upload Manuscript Files**
   - `main.tex`
   - All figures:
     - `fig1_treatment_effect.png`
     - `fig2_calibration.png`
     - `fig3_closed_loop.png`
     - `fig4_prediction_edge.png`
     - `fig5_action_support.png`
     - `fig6_real_data.png`
     - `fig7_generality_uva.png`
     - `fig8_mechanism.png`
     - `fig9_sensitivity.png`
     - `fig10_mixing.png`
     - `fig11_gates.png`
     - `fig7_generality.png` (note: there should only be one fig7_generality file - the duplicate was removed)

4. **Set File Metadata**
   - **Title**: "When a Digital Twin Should Decline to Answer: Treatment-Effect Validity, Positivity and Calibrated Abstention in Generative Digital Twins"
   - **Description**: Preprint manuscript for AIIM/Elsevier journal submission (companion paper to GenAI_DT_Glucose)
   - **Keywords**: digital twin, treatment effect, abstention, diabetes, generative models

5. **Configure Privacy Settings**
   - [ ] Set to "Public" (for preprint)
   - [ ] Or keep "Private" until journal submission

6. **Add Version Information**
   - Version: 1.0.0 (Stage 1)
   - Date: 2026-12-05
   - DOI: https://doi.org/10.31219/osf.io/4nkr3

---

## Post-Submission Steps

### For Both Papers

1. **Generate DOI Badge**
   ```markdown
   [![OSF](https://static.oss.global.ssl.fastly.net/img/osf-icon.svg)](https://osf.io/4nkr3)
   ```

2. **Update GitHub READMEs** with DOI badge

3. **Notify Overleaf** (if using GitHub sync):
   - Add citation to README with DOI
   - Add badge to LaTeX README

4. **Submit to Journals** (after OSF Stage 1)

---

## Citation Information

### BibTeX Entry

```bibtex
@unpublished{ghosh2026decline_stage1,
  title  = {When a Digital Twin Should Decline to Answer: Treatment-Effect Validity, Positivity and Calibrated Abstention in Generative Digital Twins},
  author = {Ghosh, Akash},
  note   = {Stage 1 preprint, OSF Preprints},
  year   = {2026},
  doi    = {10.31219/osf.io/4nkr3}
}

@unpublished{ghosh2026glucose_stage1,
  title  = {Generative Digital Twins for Glucose Forecasting: A Reproducible Benchmark against Transformer and Diffusion Models on Real Patient Data},
  author = {Ghosh, Akash},
  note   = {Stage 1 preprint, OSF Preprints},
  year   = {2026},
  doi    = {10.31219/osf.io/4nkr3}
}
```

---

## Verification Checklist

After submission, verify:

- [ ] DOI resolves to OSF page
- [ ] Manuscript files are downloadable
- [ ] PDF version is visible (if created)
- [ ] License is set (CC BY 4.0 recommended)
- [ ] Citation metadata is correct

---

## Support Resources

- OSF Preprints: https://www.osf.io/preprints/
- OSF Help: https://help.osf.io/
- MDPI Computers: https://www.mdpi.com/journals/computers
- AIIM/Elsevier: https://www.journals.elsevier.com/articles-on-internet-methodology-in-healthcare