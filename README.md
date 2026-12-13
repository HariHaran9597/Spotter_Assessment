# Freight rate prediction

Spotter's assessment asks for a posted rate in dollars for each of 12,000
loads in November and December 2025. The model trains on 48,000 labelled
loads from January through October.

- [Solution and run instructions](freight-rate-prediction/README.md)
- [Validation predictions CSV](freight-rate-prediction/validation_predictions.csv)

On three chronological backtests, the model averaged **3.95% MAPE** across
all held-out rows. An equipment and distance baseline averaged **6.89%**.
Spotter holds the November and December labels.
