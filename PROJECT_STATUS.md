# Project completion and dataset note

The source notebooks were refactored into a reusable Python project with:
- validated CSV/XLSX input
- chronological split on unique timestamps
- historical-stop feature engineering based only on earlier timestamps
- six regression estimators and common evaluation metrics
- CSV predictions, JSON run summary, saved model and evaluation plots
- a prediction CLI, requirements and smoke tests

The two notebooks supplied in the conversation did not include the original Excel dataset as a separate file. Therefore, the ZIP includes a clearly labelled synthetic sample solely for testing the code. To reproduce academic results, place the approved original dataset at `data/FINAL_CLEANED_ENCODED_DATASET.xlsx` and run the command in README.md.

The historical notebook outputs are preserved in the original notebooks. Metrics from those notebooks should not be presented as outputs of the refactored pipeline until it has been run against the actual final dataset.
