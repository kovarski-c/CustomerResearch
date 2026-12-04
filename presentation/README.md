# Presentation (10-min talk, ~8 min target)

- `customer_research_vmm.pptx` — the deck (14 main slides + 5 backup slides for Q&A).
  Every slide has English **speaker notes**: `[SPEAKER n]` tag, target time, what to say,
  what to cut when running late, and handover lines. Read the notes on slide 1 first —
  they contain the team timing plan.
- `make_pptx.py` — the generator. The deck is code on purpose:
  **to change a slide, edit the script and re-run**, do not hand-edit the pptx
  (the next run would overwrite it).

```bash
# from the project root, venv active:
pip install python-pptx pillow     # once
python3 presentation/make_pptx.py  # -> presentation/customer_research_vmm.pptx
```

Figures are pulled live from `results/figures/`, so after re-running
`customer_research.py` you can just re-run the generator and the deck updates.

Placeholders to fill before presenting (slide 1): real names, lecture, date.
Speaker split assumed 4 presenters (S1: slide 1, S2: 2–4, S3: 5–7 + 9–10, S4: 8 + 11–14);
notes mark every handover — adjust to your actual lineup in rehearsal.
Slide 8 is marked optional — how to cut to ~8 minutes is spelled out in slide 1's notes.
