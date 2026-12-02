# Notebooks

`original_submissions/` contains the two notebooks uploaded for this project, retained unchanged for traceability. They use Google Colab's interactive upload API and include a repeated evaluation cell in the final-model notebook.

For a reproducible, local run, use the cleaned Python pipeline from the repository root:

```bash
pip install -r requirements.txt
python train.py --data data/FINAL_CLEANED_ENCODED_DATASET.xlsx
```

The cleaned pipeline keeps identical timestamps in the same split and calculates historical features using strictly earlier timestamps.
