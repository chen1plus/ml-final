Team 22 report skeleton (Overleaf)

1. Overleaf -> New Project -> Upload Project -> choose this zip.
2. Compiler: pdfLaTeX. Main document: main.tex.
3. Search for "TODO" (red text in the PDF) to find what is left to fill.
4. Put figures in figures/ with these names (a missing file shows a grey box):
     apples_motivation.png     motivating example (SD1.5, 7 apples asked, 5 drawn)
     generated_examples.png    exact / too few / too many (FLUX, fixed rule;
                               python -m scripts.make_examples_figure)
     judge_bias_by_n.png       detector bias by N
     response_curve.png        number-response curve
     icc_by_n.png              ICC by N
     success_at_k.png          in-sample and held-out success@k
     cost_of_remedies.png      images per success: retry vs alternatives
     interventions_exact_rate.png
     flux_judge_bias_by_n.png  FLUX detector bias by N (section 4.1)
   The analysis figures already exist in the repo under docs/figures/.
5. references.bib: the three benchmark entries are frameworks only; fill the
   TODO fields from the original papers. The other entries should be
   double-checked against their sources.
6. Fill Team Contributions only after the whole team has agreed on it.
