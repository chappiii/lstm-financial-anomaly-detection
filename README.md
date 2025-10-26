# Anomaly Detection in Financial Transactions Using LSTM Autoencoders


## Overview
This project explores unsupervised anomaly detection in financial transaction data using three different models: K-Means clustering, an LSTM-based autoencoder, and a Variational Autoencoder (VAE). The goal is to identify irregular or potentially fraudulent transactions in a large, unlabeled dataset.

## Dataset
- Sourced from Kaggle, containing 217,441 transaction records.
- Features: `Timestamp`, `TransactionID`, `AccountID`, `Amount`, `Merchant`, `TransactionType`, `Location`.
- 481 rows with missing values were removed.
- The dataset is multimodal, with both categorical and numerical features, and no labeled anomalies.

## Methodology

### 1. Exploratory Data Analysis (EDA)
- Analyzed transaction patterns by AccountID, Merchant, TransactionType, and Location.
- Identified accounts and merchants with high skew and outlier transactions.
- Noted that some locations and transaction types are more prone to anomalies.

### 2. Data Preprocessing
- Removed missing values and irrelevant columns (`Timestamp`, `TransactionID`).
- Encoded categorical features numerically.
- Normalized the `Amount` feature using StandardScaler.
- Created sequential windows (size 60) for LSTM models to capture temporal dependencies.

### 3. Modeling Approaches

#### a. K-Means Clustering (Baseline)
- Applied directly to the encoded and normalized data.
- Used the elbow method to select 2 clusters.
- Anomalies flagged based on distance to cluster centers (99.8th percentile threshold).

#### b. LSTM Autoencoder
- Sequence-to-sequence model trained to reconstruct normal transaction sequences.
- Architecture: Two LSTM layers (128 and 64 units), Dropout, RepeatVector, Decoder LSTMs, and TimeDistributed Dense output.
- Anomalies detected by high reconstruction error (above 99.8th percentile).

#### c. LSTM Variational Autoencoder (VAE)
- Encodes sequences into a probabilistic latent space.
- Combines reconstruction loss and KL divergence for training.
- Anomalies identified by high reconstruction error.

## Results

- All models used the same anomaly threshold, detecting 434 anomalies each.
- Anomalies were split into high-value (above 90,000) and low-value (below 90,000) groups.
- The LSTM Autoencoder detected the most high-value anomalies, showing strong sensitivity to large, impactful deviations.
- The VAE and K-Means models primarily detected low-value anomalies, with VAE excelling at subtle irregularities.
- K-Means struggled to capture temporal and contextual patterns, making it less effective for this task.

| Model         | High-Value | Low-Value |
|---------------|------------|-----------|
| K-Means       | 83         | 351       |
| Autoencoder   | 251        | 183       |
| VAE           | 113        | 321       |

## Conclusion

- The LSTM Autoencoder was the most effective model, capturing both high-value and contextually rare low-value anomalies.
- The VAE was best at detecting subtle, low-magnitude irregularities.
- K-Means provided a simple baseline but lacked the ability to model temporal dependencies.
- The project highlights the importance of domain knowledge and careful preprocessing in unsupervised anomaly detection.
- Future work could include semi-supervised methods or synthetic labeling for better evaluation.
