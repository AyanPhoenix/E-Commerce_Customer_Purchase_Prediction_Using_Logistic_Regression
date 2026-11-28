# E-Commerce Customer Purchase Prediction Using Logistic Regression

## Project Overview
This project builds a supervised binary classification model using **Logistic Regression** for **ShopSmart**, an e-commerce platform, to predict whether a customer completes a purchase (`1`) or leaves without purchasing (`0`) during a browsing session. The dataset contains **10,000 customer records** and **19 columns** (18 feature/identifier columns and the `Purchase` target column), including customer demographics, browsing engagement, shopping cart metrics, discount exposure, and past order history.

## Project Objectives
- Explore the dataset structure, feature distributions, missing values, outliers, and target class balance (`6,480` purchases vs. `3,520` non-purchases).
- Preprocess the data by dropping `Customer_ID`, handling numerical outliers via IQR clipping, imputing missing values, encoding categorical features, scaling numerical features, and splitting into training and testing sets.
- Train a Logistic Regression model inside a scikit-learn pipeline.
- Evaluate model performance using **Accuracy**, **Precision**, **Recall**, **F1-score**, **Confusion Matrix**, and **ROC-AUC**, and generate predictions for new customer profiles.

## Dataset Features
- **Identifier:** `Customer_ID`
- **Demographics & Account:** `Age`, `Gender`, `Membership_Type`, `Payment_Method`
- **Traffic & Session Behavior:** `Device_Type`, `Traffic_Source`, `Session_Duration_Min`, `Pages_Viewed`, `Products_Viewed`, `Days_Since_Last_Visit`, `Email_Open_Rate`
- **Cart & Purchase History:** `Cart_Items`, `Cart_Value_INR`, `Discount_Percent`, `Previous_Orders`, `Customer_Rating`, `Returns_Last_Year`
- **Target Variable:** `Purchase` (`0` = No Purchase, `1` = Purchase)

## Workflow & Implementation
1. **Exploratory Data Analysis (EDA):** Checked dataset dimensions, data types, missing value counts across 11 columns, summary statistics, target distribution, numerical boxplots, and categorical count plots against `Purchase`.
2. **Data Preprocessing:** Removed `Customer_ID`, clipped extreme numerical values using IQR bounds, stratified the train/test split (`80%` train / `20%` test), applied median imputation + `StandardScaler` to numerical columns, and applied most-frequent imputation + `OneHotEncoder` to categorical columns.
3. **Model Training & Evaluation:** Fitted a `LogisticRegression` classifier and evaluated predictions using Accuracy, Precision, Recall, F1-score, Confusion Matrix, and ROC-AUC.
4. **Inference on New Customers:** Scored sample new customer records with predicted class labels and purchase probabilities.

## Business Value
- Helps identify high-intent shoppers likely to complete a purchase during a session.
- Clarifies how browsing activity, cart engagement, and purchase history relate to conversion.
- Supports targeted marketing campaigns, promotional offers, and checkout conversion strategies.

## How to Run in Google Colab
1. Open a new notebook in **Google Colab**.
2. Paste the Markdown and code cells in order.
3. Upload `Ecommerce_Purchase_Prediction_DataSet.csv` when prompted in the dataset loading cell.
4. Run all cells sequentially from top to bottom.
