# Phishing detection under adversarial attack: thesis dashboard

Streamlit dashboard for a thesis comparing Random Forest (TF-IDF), BERT-base and RoBERTa-base phishing email detectors
(Enron + Nazario data), attacked with a BERT-Attack-style word-substitution attack and defended with adversarial training.

- `app.py`: the dashboard (11 pages: overview, data, clean performance, attack, defence, defence checks, reliability,
  model comparison, attack explorer, live demo, all figures)
- `email_datasets/`: result tables, attack files, figures, the test set and the two Random Forest models

On Streamlit Community Cloud the live demo uses the two Random Forest models. BERT and RoBERTa (about 440 MB each) run only
when the dashboard is started from the Colab notebook `13_dashboard_streamlit`.
