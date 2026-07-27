```markdown
# Amazon Price Prediction

This repository contains a machine learning pipeline designed to predict the price of products on Amazon based on their textual catalog descriptions and available metadata. It utilizes a combination of Natural Language Processing (NLP), extensive feature engineering, and an ensemble of gradient boosting models.

## Project Structure

```text
amazon-price-prediction/
├── data/                   # Directory for datasets and outputs
│   ├── train.csv           # Training dataset (must be placed here)
│   ├── test.csv            # Test dataset (must be placed here)
│   └── test_out.csv        # Generated predictions (output)
├── src/                    # Source code directory
│   └── main.py             # Main execution script
├── .gitignore              # Ignored files and directories
├── requirements.txt        # Python dependencies
└── README.md               # Project documentation

```

## Features and Methodology

### 1. Advanced Feature Engineering

The pipeline extracts highly specific structured data from unstructured text (`catalog_content`):

* **Item Package Quantity (IPQ):** Regex-based extraction of pack sizes, bundles, and item counts.
* **Numerical Specifications:** Extraction of storage capacity (GB/TB), screen sizes, physical dimensions, weight, volume, voltage, and wattage.
* **Brand and Category Detection:** Keyword matching to identify premium brands and categorize products (e.g., electronics, clothing, home, tools).
* **Text Statistics:** Calculation of text length, unique word ratio, uppercase ratio, presence of special characters, and price mentions.

### 2. Natural Language Processing (NLP)

* Text cleaning, stopword removal, and lemmatization using `nltk`.
* TF-IDF (Term Frequency-Inverse Document Frequency) vectorization restricted to the top 5,000 features using unigrams and bigrams.

### 3. Data Transformation

* **Log Transformation:** Applied to highly skewed numerical features to stabilize variance.
* **Standardization:** Numerical features are scaled using `StandardScaler`.

### 4. Ensemble Modeling

The final predictions are generated using a weighted ensemble of three distinct gradient boosting models:

* **XGBoost Model 1** (Weight: 45%): Deeper trees, slower learning rate.
* **XGBoost Model 2** (Weight: 45%): Shallower trees, faster learning rate, different regularization parameters.
* **Gradient Boosting Regressor (Scikit-Learn)** (Weight: 10%): Baseline gradient boosting implementation for ensemble diversity.

### 5. Evaluation

The model employs 5-Fold Cross-Validation and evaluates performance using:

* **SMAPE:** Symmetric Mean Absolute Percentage Error.
* **MAE:** Mean Absolute Error.

## Setup and Installation

1. **Clone the repository:**
```bash
git clone [https://github.com/YOUR_USERNAME/amazon-price-prediction.git](https://github.com/YOUR_USERNAME/amazon-price-prediction.git)
cd amazon-price-prediction

```


2. **Create a virtual environment (recommended):**
```bash
python -m venv venv
source venv/bin/activate  # On Windows use: venv\Scripts\activate

```


3. **Install the dependencies:**
```bash
pip install -r requirements.txt

```


4. **Prepare the data:**
Create a `data/` directory in the root folder and place your `train.csv` and `test.csv` files inside it.
```bash
mkdir data
# Move your datasets into the 'data' folder

```



## Usage

Run the main script from the root directory:

```bash
python src/main.py

```

The script will:

1. Load and process the datasets.
2. Engineer features and vectorize the text.
3. Train the ensemble model using 5-fold cross-validation.
4. Output performance metrics to the console.
5. Generate the final predictions and save them to `data/test_out.csv`.

```

```