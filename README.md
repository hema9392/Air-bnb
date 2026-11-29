#  Airbnb NYC Price Prediction

> **Predicting Airbnb listing prices in New York City using Machine Learning and an interactive Streamlit dashboard.**

##  Project Overview

This project explores Airbnb listings in New York City using the **Airbnb NYC 2019 dataset** and develops a machine learning model to estimate the nightly price of a listing based on its location, room type, availability, review statistics and other listing characteristics.

The project follows a complete machine learning workflow, including data exploration, preprocessing, visualization, model training, evaluation and deployment through an interactive web application built with Streamlit.

The project implements **Multivariable Linear Regression** as a baseline and explores **Degree-2 Polynomial Regression** to capture nonlinear relationships between numerical features.

---

##  Objectives

- Explore and analyze Airbnb listings in New York City.
- Understand the factors associated with Airbnb listing prices.
- Perform data cleaning and preprocessing.
- Visualize pricing distributions and location-based patterns.
- Build a Multivariable Linear Regression baseline.
- Experiment with Polynomial Regression.
- Evaluate model performance using regression metrics.
- Develop an interactive web application for price prediction.

---

##  Dataset

**Dataset:** Airbnb NYC 2019

The dataset contains Airbnb listing information for New York City, including location, room type, reviews, availability and price.

### Selected Features

| Feature | Description |
|---|---|
| `neighbourhood_group` | Borough of the Airbnb listing |
| `neighbourhood` | Neighbourhood where the listing is located |
| `latitude` | Geographic latitude |
| `longitude` | Geographic longitude |
| `room_type` | Type of accommodation |
| `minimum_nights` | Minimum number of nights required |
| `number_of_reviews` | Total number of reviews |
| `reviews_per_month` | Average reviews received per month |
| `calculated_host_listings_count` | Number of listings associated with the host |
| `availability_365` | Availability throughout the year |
| `price` | Listing price per night in USD |

### Target Variable

`price`

The model predicts the nightly listing price in USD.

---

##  Data Preprocessing

The following preprocessing steps were performed:

- Selected relevant features from the original dataset.
- Removed unnecessary columns such as listing IDs, host IDs, names and last review dates.
- Handled missing values in `reviews_per_month` by replacing them with `0`.
- Removed listings with zero prices.
- Examined duplicate records.
- Investigated price distributions and outliers.
- Separated input features and target variable.
- Split the dataset into training and testing sets.

### Train-Test Split

- **Training set:** 80%
- **Testing set:** 20%
- **Random state:** 42

---

##  Exploratory Data Analysis

Exploratory Data Analysis was performed to understand the dataset and identify patterns in Airbnb pricing.

The analysis included:

- Price distribution histogram.
- Price boxplot and outlier analysis.
- Price analysis across room types.
- Borough-wise pricing analysis.
- Median price comparison across boroughs.
- Correlation analysis of numerical variables.
- Geographic distribution of listings.
- Percentile-based price analysis.

---

##  Machine Learning Models

### 1. Multivariable Linear Regression

Linear Regression was used as the baseline model to estimate Airbnb prices based on multiple input features.

The model uses both numerical and categorical features.

#### Numerical preprocessing

- StandardScaler

#### Categorical preprocessing

- OneHotEncoder

The preprocessing steps and regression estimator were combined using a Scikit-learn Pipeline and ColumnTransformer.

### 2. Polynomial Regression — Degree 2

Polynomial Regression was implemented as an experiment to capture nonlinear relationships between numerical features.

The numerical features were transformed using:

`PolynomialFeatures(degree=2, include_bias=False)`

The expanded numerical features were subsequently scaled using StandardScaler.

Categorical variables continued to use OneHotEncoder.

The complete preprocessing and regression process was integrated into a single Scikit-learn pipeline.

---

##  Model Evaluation

The Degree-2 Polynomial Regression model was evaluated using the test dataset.

| Metric | Value |
|---|---:|
| MAE | 71.1163 |
| MSE | 34,490.0016 |
| RMSE | 185.7148 |
| R² Score | 0.1385 |

### Understanding the Results

**Mean Absolute Error (MAE):** Approximately $71.12. This represents the average absolute difference between the actual and predicted prices.

**Mean Squared Error (MSE):** 34,490.0016. It penalizes larger prediction errors more heavily because errors are squared.

**Root Mean Squared Error (RMSE):** Approximately $185.71. This metric represents the square root of the MSE and is expressed in the same unit as the target variable.

**R² Score:** 0.1385. The model explains approximately 13.85% of the variance in the test-set prices.

The results indicate that the model has limited predictive explanatory performance and that further feature engineering, model experimentation and improvements may be required.

---

##  Streamlit Web Application

The project includes an interactive web application developed using **Streamlit**.

### Application Features

####  Overview

- Project introduction.
- Dataset overview.
- Machine learning workflow.
- Model information.

####  Prediction Studio

- Select borough.
- Select neighbourhood.
- Select room type.
- Enter latitude and longitude.
- Configure minimum nights.
- Enter total reviews.
- Enter reviews per month.
- Configure host listing count.
- Set availability.
- Generate predicted nightly prices.

####  Data Explorer

- Dataset preview.
- Dataset statistics.
- Borough filtering.
- Listing exploration.
- Download filtered data as CSV.

####  Visualization

- Price distribution.
- Price by room type.
- Price across boroughs.
- Median price by borough.
- Room type distribution.
- Geographic listing visualization.

####  Model Insights

- Model evaluation metrics.
- Explanation of regression metrics.
- Model preprocessing pipeline.
- Machine learning workflow.

---

##  Technologies Used

| Technology | Purpose |
|---|---|
| Python | Programming language |
| Pandas | Data manipulation |
| NumPy | Numerical computing |
| Matplotlib | Data visualization |
| Seaborn | Exploratory data visualization |
| Plotly | Interactive visualization |
| Scikit-learn | Machine learning and preprocessing |
| Streamlit | Web application |
| Joblib | Model serialization |
| Jupyter Notebook | Model development and analysis |

---

##  Project Structure

```text
Airbnb-NYC-Price-Prediction/
│
├── app.py
├── AB_NYC_2019.csv
├── airbnb_price_model.pkl
├── requirements.txt
├── README.md
│
└── notebooks/
    └── Airbnb_Price_Prediction.ipynb
```

---

##  Installation and Setup

### 1. Clone the repository

```bash
git clone https://github.com/YOUR-USERNAME/Airbnb-NYC-Price-Prediction.git
```

### 2. Navigate to the project directory

```bash
cd Airbnb-NYC-Price-Prediction
```

### 3. Install dependencies

```bash
pip install -r requirements.txt
```

### 4. Run the Streamlit application

```bash
streamlit run app.py
```

The application will open in your browser.

---

##  Requirements

```text
streamlit
pandas
numpy
scikit-learn
joblib
plotly
matplotlib
seaborn
```

---

##  Saved Model

The trained Polynomial Regression model is saved as:

```text
airbnb_price_model.pkl
```

The saved model contains the complete Scikit-learn pipeline, including:

- Polynomial feature transformation.
- StandardScaler.
- OneHotEncoder.
- ColumnTransformer.
- Linear Regression estimator.

This allows the web application to process new listing inputs using the same preprocessing operations applied during training.

---

##  Future Improvements

- Experiment with advanced regression models.
- Improve prediction performance.
- Perform feature selection.
- Investigate the impact of price outliers.
- Explore logarithmic transformation of the target variable.
- Implement cross-validation for more reliable model selection.
- Add more location-based features.
- Improve the prediction interface.
- Deploy the application online.

---

##  Disclaimer

This project is intended for educational and machine learning experimentation purposes.

Predicted Airbnb prices are estimates generated by the trained model and should not be interpreted as guaranteed market prices.

---

##  Author

Developed as a Machine Learning project exploring data analysis, regression modeling and interactive web application development.

---

If you find this project interesting, feel free to explore the repository and its implementation.