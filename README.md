# Linear-Regression


This project estimates the price of a used car from details such as its brand, age, distance driven and engine. It uses **multiple linear regression** (one target predicted from several inputs), built with scikit-learn and served as a web app with Flask.

It covers the path from raw data to a working application: exploring the data, encoding text columns, training and testing a model, saving it, and using it to answer requests from a browser.

## Dataset

The data is the [second-hand car price prediction dataset](https://www.kaggle.com/datasets/sujithmandala/second-hand-car-price-prediction) from Kaggle, which the notebook downloads with `kagglehub`. It has 100 rows and 13 columns, with no missing values or duplicate rows.

| Type | Columns |
|---|---|
| Target | `Price` (shown in rupees by the app) |
| Text inputs | `Brand`, `Model`, `Fuel_Type`, `Transmission`, `Owner_Type` |
| Numeric inputs | `Year`, `Kilometers_Driven`, `Mileage`, `Engine`, `Power`, `Seats` |
| Dropped | `Car_ID` (an identifier) |

## How the model is built

1. Load the data and check it for missing values and duplicates.
2. Convert the five text columns to numbers with `LabelEncoder`.
3. Check how each column correlates with price.
4. Split the data into 80% for training and 20% for testing (`random_state=42`).
5. Fit `LinearRegression` on the 11 input columns.
6. Score the model on the test set and save it as `MultipleRegression.pkl`.

## Results

The model's **R² score on the test set is about 0.73**, meaning it explains roughly 73% of the variation in price across the test cars.

`Power` (0.86) and `Engine` (0.71) have the strongest positive correlations with price. `Transmission` (-0.68) and `Mileage` (-0.60) have the strongest negative ones. The sign for `Transmission` depends on the encoding: automatic is 0 and manual is 1.

## Web app

`app.py` loads the saved model and provides two routes:

| Route | Method | Purpose |
|---|---|---|
| `/` | GET | The estimator page |
| `/predict` | POST | Takes the 11 inputs as JSON and returns `{"price": ...}` |

On the page, a 3D sketch of a car is drawn as you fill in the details. When you select **Find price**, the estimate appears with a rotating view of the car.

Text values must be sent to `/predict` as their encoded numbers. The page does this conversion for you.

## Project files

| File | Contents |
|---|---|
| `MultipleRegression.ipynb` | Data exploration, training and evaluation |
| `MultipleRegression.pkl` | The trained model |
| `app.py` | Flask server and web page |
| `requirements.txt` | Packages needed to run the app |
| `README.md` | Project title |

## Running it locally

```bash
git clone https://github.com/ATHARVA9777/Linear-Regression.git
cd Linear-Regression
pip install -r requirements.txt
python app.py
```

Then open <http://127.0.0.1:5000>. The page loads its libraries and fonts from the internet, so your browser needs a connection.

The model was saved with scikit-learn 1.10.0. `requirements.txt` does not fix a version, so install that one if loading the model gives a warning or error.

To rerun the notebook, you also need `jupyter`, `matplotlib`, `seaborn` and `kagglehub`.

## Limitations

- The dataset is small. The test score comes from only 20 cars, so it could change a lot with a different split.
- `LabelEncoder` gives brands and models arbitrary numbers, which linear regression treats as if their order and spacing mean something. One-hot encoding avoids this.
- The encodings are not saved with the model. They are written into `app.py` by hand and must be updated if the model is retrained on different data.
- A linear model can return zero or negative prices for unusual combinations. The page rejects these.
- The estimates are for learning and demonstration, not for real buying or selling decisions.
