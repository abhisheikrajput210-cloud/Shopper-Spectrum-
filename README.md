# 🛍️ Shopper Spectrum
## Customer Segmentation & Product Recommendation System

Shopper Spectrum is a data science and machine learning project designed to analyze customer purchasing behaviour, segment customers based on their shopping patterns, and recommend similar products using collaborative filtering techniques.

The project uses an online retail transaction dataset to identify valuable customer groups and discover relationships between products. It combines two machine learning approaches into a single application:

1. **Customer Segmentation:** RFM Analysis with K-Means Clustering.
2. **Product Recommendation:** Item-Based Collaborative Filtering using Cosine Similarity.

The final system is designed to provide useful insights for customer relationship management, targeted marketing, and personalized product discovery.

---

## 1. Project Objectives

- Analyze retail transaction data to understand customer purchasing behaviour.
- Perform data cleaning and exploratory data analysis (EDA).
- Identify customer purchasing patterns using RFM analysis.
- Group customers into meaningful segments using K-Means clustering.
- Recommend similar products using item-based collaborative filtering.
- Evaluate the performance of both machine learning approaches.
- Develop an interactive application using Streamlit.

## 2. Technologies Used

| Technology | Purpose |
|---|---|
| Python | Core programming language |
| Pandas | Data manipulation and analysis |
| NumPy | Numerical operations |
| Matplotlib | Data visualization |
| Seaborn | Statistical visualization |
| Scikit-learn | Machine learning algorithms and evaluation |
| SciPy | Scientific computing |
| Joblib | Saving and loading trained models |
| Jupyter Notebook | Model development and experimentation |
| Streamlit | Interactive web application |

## 3. Dataset Description

The project uses an Online Retail transaction dataset containing historical retail purchase information.

The dataset includes the following columns:

| Column | Description |
|---|---|
| InvoiceNo | Unique transaction or invoice number |
| StockCode | Product identification code |
| Description | Product name or description |
| Quantity | Number of products purchased |
| InvoiceDate | Date and time of transaction |
| UnitPrice | Price per unit |
| CustomerID | Unique customer identification number |
| Country | Customer's country |

### Data Preprocessing

The following preprocessing operations were performed:

- Identification and removal of duplicate records.
- Removal of transactions with missing CustomerID.
- Exclusion of cancelled invoices.
- Removal of transactions with non-positive quantities.
- Removal of transactions with non-positive unit prices.
- Recovery of missing product descriptions using StockCode wherever possible.
- Conversion of date and numerical columns into appropriate data types.
- Calculation of total transaction value using Quantity × UnitPrice.

The cleaned dataset is stored in:

`data/processed/cleaned_retail.csv`

## 4. Exploratory Data Analysis (EDA)

Exploratory Data Analysis was performed to understand the dataset and identify important customer and product purchasing patterns.

The analysis includes 15 business-oriented visualizations covering:

- Monthly revenue trends.
- Top products based on revenue.
- Top products based on quantity sold.
- Country-wise revenue analysis.
- Countries with the highest order activity.
- Customer purchase frequency.
- Customer monetary distribution.
- Customer recency distribution.
- RFM feature correlation.
- Average order value distribution.
- Hourly sales distribution.
- Day-wise revenue analysis.
- Monthly order volume.
- Quantity versus unit price relationship.
- Customer revenue concentration.

These visualizations help identify sales patterns, customer behaviour, product performance, and potential business opportunities.

## 5. Machine Learning Models

### Model 1: Customer Segmentation using RFM and K-Means

RFM analysis is used to represent customer purchasing behaviour through three important features:

- **Recency:** Number of days since the customer's most recent purchase.
- **Frequency:** Total number of unique orders placed by the customer.
- **Monetary:** Total amount spent by the customer.

The RFM features are transformed using logarithmic transformation and standardized using StandardScaler.

K-Means clustering is then applied to group customers with similar purchasing behaviour.

#### Cluster Selection

The optimal number of clusters was investigated using:

- Elbow Method (WCSS).
- Silhouette Score.
- Davies-Bouldin Index.

K=2 and K=4 were compared using clustering metrics, customer distribution, and average RFM profiles.

Although K=2 achieved stronger internal clustering scores, K=4 was selected for the final application because it provided more detailed and actionable customer segments.

#### Final Customer Segments

| Cluster | Customer Segment | Characteristics |
|---|---|---|
| 0 | High-Value Loyal Customers | Recent purchases, high frequency, and high spending |
| 1 | At-Risk / Inactive Customers | Longer purchase gaps, low frequency, and low spending |
| 2 | Recent Low-Spending Customers | Recent purchases but relatively low frequency and spending |
| 3 | Regular / Potential Loyal Customers | Moderate recency, frequency, and monetary value |

These segment names are business interpretations of the resulting RFM profiles.

#### Evaluation Metrics

- Silhouette Score.
- Davies-Bouldin Index.
- Within-Cluster Sum of Squares (WCSS).

### Model 2: Product Recommendation using Item-Based Collaborative Filtering

The second model recommends products based on similarities in customer purchasing patterns.

The recommendation system follows these steps:

1. Create a customer-product interaction matrix.
2. Represent products using their customer purchase patterns.
3. Calculate product similarity using Cosine Similarity.
4. Train a Nearest Neighbors model using cosine distance.
5. Identify products with similar purchasing behaviour.
6. Generate product recommendations based on the selected product.

The system returns similar products along with their descriptions and similarity scores.

#### Evaluation Metrics

- **Precision@5:** Measures the proportion of the top five recommended products that are relevant.
- **Recall@5:** Measures the proportion of relevant products successfully retrieved in the top five recommendations.

## 6. Project Structure

```text
Shopper Spectrum/
│
├── .github/
│
├── .venv/
│
├── data/
│   ├── raw/
│   │   └── online_retail.csv
│   │
│   └── processed/
│       └── cleaned_retail.csv
│
├── notebooks/
│   ├── EDA.ipynb
│   └── ML.ipynb
│
├── outputs/
│   ├── charts/
│   │
│   ├── models/
│   │   ├── kmeans_model.pkl
│   │   ├── rfm_scaler.pkl
│   │   ├── recommendation_model.pkl
│   │   ├── product_customer_matrix.pkl
│   │   └── product_descriptions.pkl
│   │
│   ├── cluster_summary.csv
│   └── customer_segments.csv
│
├── app.py
│
├── requirements.txt
│
└── README.md
```

## 7. Installation and Setup

### Step 1: Clone the Repository

```bash
git clone <repository-url>
cd Shopper-Spectrum
```

### Step 2: Create a Virtual Environment

```bash
python -m venv .venv
```

### Step 3: Activate the Environment

For Windows:

```bash
.venv\Scripts\activate
```

### Step 4: Install Dependencies

```bash
pip install -r requirements.txt
```

## 8. Running the Project

### Step 1: Exploratory Data Analysis

Open the EDA notebook:

```bash
jupyter notebook notebooks/EDA.ipynb
```

Run the notebook to inspect, clean, and explore the retail dataset.

### Step 2: Machine Learning Model Development

Open the ML notebook:

```bash
jupyter notebook notebooks/ML.ipynb
```

This notebook contains the implementation, comparison, evaluation, and saving of both machine learning models.

### Step 3: Launch the Application

Run the Streamlit application:

```bash
streamlit run app.py
```

The application will open in your default browser.

**Note:** The trained model files and processed dataset must be available at their expected paths before launching the application.

## 9. Saved Model Artifacts

The following trained model files are stored in `outputs/models/`:

| File | Purpose |
|---|---|
| kmeans_model.pkl | Trained K-Means customer segmentation model |
| rfm_scaler.pkl | StandardScaler used for RFM preprocessing |
| recommendation_model.pkl | Trained product recommendation model |
| product_customer_matrix.pkl | Product-customer interaction matrix |
| product_descriptions.pkl | Mapping between product codes and descriptions |

Additional outputs:

- `customer_segments.csv` – Customer-level RFM information with assigned cluster labels.
- `cluster_summary.csv` – Summary of customer characteristics for each cluster.

These artifacts allow the application to reuse trained models without performing model training every time it runs.

## 10. Key Features

- Retail transaction data analysis.
- Customer purchasing behaviour analysis.
- RFM-based customer segmentation.
- K-Means clustering with model comparison.
- Customer segment profiling.
- Item-based product recommendations.
- Cosine similarity-based product matching.
- Recommendation performance evaluation.
- Reusable trained machine learning models.
- Interactive Streamlit application.

## 11. Future Enhancements

- Personalized recommendations based on individual customer purchase history.
- Real-time recommendation updates.
- Advanced customer behaviour prediction.
- Integration of additional recommendation algorithms.
- Interactive customer analytics dashboards.
- Improved recommendation evaluation using time-based validation.
- Deployment through a cloud hosting platform.

## 12. Conclusion

Shopper Spectrum combines customer segmentation and product recommendation techniques to extract meaningful insights from retail transaction data.

RFM analysis and K-Means clustering help identify different customer groups, while item-based collaborative filtering identifies products with similar purchasing patterns.

By integrating both models into an interactive application, the project demonstrates how machine learning can support customer understanding, targeted marketing strategies, and product discovery in retail businesses.

---
## 🚀 Live Application

**Try the deployed application here:**

[🌐 Open Shopper Spectrum – Live Demo](https://riavjwntmoig4pr7uymga8.streamlit.app/)

The application is deployed using **Streamlit Community Cloud**.

### Application Preview

Explore customer segmentation, customer insights, and personalized product recommendations through the interactive application.

**Project Name:** Shopper Spectrum  
**Domain:** Data Science | Machine Learning | Retail Analytics  
**Models:** K-Means Clustering and Item-Based Collaborative Filtering  
**Application Framework:** Streamlit  
**Programming Language:** Python
