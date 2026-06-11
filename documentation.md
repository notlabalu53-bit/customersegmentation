# Customer Segmentation Project Documentation

## Project Overview
This project performs **Customer Segmentation** using the **K-Means Clustering** algorithm. It analyzes customer data from a mall to identify distinct customer groups based on their annual income and spending behavior. This segmentation helps businesses tailor marketing strategies and services to different customer groups.

---

## Dataset: Mall_Customers.csv

### File Description
Contains data of 200 customers from a mall with the following attributes:

### Columns
1. **CustomerID** - Unique identifier for each customer (1-200)
2. **Gender** - Male or Female
3. **Age** - Age of the customer
4. **Annual Income (k$)** - Annual income in thousands of dollars (Range: 15-250k)
5. **Spending Score (1-100)** - Score assigned based on customer's shopping behavior and spending patterns

### Data Characteristics
- **Total Records**: 200 customers
- **Features Used for Clustering**: Annual Income and Spending Score
- **Features Not Used**: CustomerID, Gender, Age (only income and spending score are relevant for segmentation)

---

## Project Workflow

### Step 1: Import Required Libraries
**File**: Cell 1 of cs.ipynb

```python
import pandas as pd
import matplotlib.pyplot as plt
from sklearn.cluster import KMeans
from sklearn.preprocessing import StandardScaler
```

**Libraries Used**:
- **pandas**: Data manipulation, reading CSV files, and creating DataFrames
- **matplotlib.pyplot**: Creating visualizations (plots and charts)
- **sklearn.cluster.KMeans**: Machine learning algorithm for clustering
- **sklearn.preprocessing.StandardScaler**: Normalizes/scales numerical features

---

### Step 2: Load Dataset
**File**: Cell 2 of cs.ipynb

```python
df = pd.read_csv("Mall_Customers.csv")
```

- Reads the CSV file and creates a pandas DataFrame
- Contains all 200 customers and 5 columns of data

---

### Step 3: Select Features for Clustering
**File**: Cell 3 of cs.ipynb

```python
X = df[['Annual Income (k$)', 'Spending Score (1-100)']]
```

**Why These Features?**
- **Annual Income**: Represents customer's financial capacity
- **Spending Score**: Represents customer's purchasing behavior
- These two features together help identify meaningful customer segments

**Features NOT Used**:
- CustomerID: Just an identifier, not predictive
- Gender & Age: Added complexity without improving segmentation quality for this business use case

---

### Step 4: Verify Data Type
**File**: Cell 4 of cs.ipynb

```python
type(X)
```

- Confirms X is a pandas DataFrame (2D array with 200 rows and 2 columns)
- Output: `<class 'pandas.core.frame.DataFrame'>`

---

### Step 5: Normalize/Scale the Data
**File**: Cell 5 of cs.ipynb

```python
scaler = StandardScaler()
X_scaled = scaler.fit_transform(X)
```

**Why Scale the Data?**
- Annual Income ranges: 15-250 (spread of 235)
- Spending Score ranges: 1-100 (spread of 99)
- Without scaling, Annual Income would dominate clustering due to its larger numerical range
- StandardScaler normalizes both features to have:
  - Mean (average) = 0
  - Standard Deviation = 1
  - This puts both features on equal footing

**Result**: X_scaled contains normalized data suitable for K-Means

---

### Step 6: Initialize WCSS List
**File**: Cell 6 of cs.ipynb

```python
wcss = []
```

- **WCSS** = Within-Cluster Sum of Squares
- Measures how tightly packed clusters are (lower values = better clusters)
- We'll calculate this for 1-10 clusters to find the optimal number

---

### Step 7: Elbow Method - Calculate WCSS
**File**: Cell 7 of cs.ipynb

```python
for i in range(1, 11):
    kmeans = KMeans(n_clusters=i, random_state=42, n_init=10)
    kmeans.fit(X_scaled)
    wcss.append(kmeans.inertia_)
```

**What This Does**:
1. Loops through cluster numbers 1 to 10
2. For each iteration:
   - Creates a KMeans model with i clusters
   - **random_state=42**: Ensures reproducible results (same random seed)
   - **n_init=10**: Runs KMeans 10 times with different initializations, picks the best
   - Trains the model on scaled data
   - Stores the inertia (WCSS) value

**Parameters Explained**:
- **n_clusters**: Number of clusters to create
- **random_state**: Seed for random number generation
- **n_init**: Number of times the algorithm runs with different initializations

**Result**: wcss contains 10 WCSS values, one for each cluster count (1-10)

---

### Step 8: Display KMeans Model
**File**: Cell 8 of cs.ipynb

```python
kmeans
```

- Shows the configuration of the last KMeans model created (with 10 clusters)
- Useful for verification

---

### Step 9: Visualize Elbow Method
**File**: Cell 9 of cs.ipynb

```python
plt.figure(figsize=(8, 5))
plt.plot(range(1, 11), wcss, marker='o')
plt.title('Elbow Method')
plt.xlabel('Number of Clusters')
plt.ylabel('WCSS')
plt.show()
```

**How to Interpret**:
- **Y-axis (WCSS)**: How well points fit in their clusters (lower is better)
- **X-axis (Number of Clusters)**: Cluster count (1-10)
- **The Elbow**: Point where the curve bends sharply
  - After this point, adding more clusters provides little improvement
  - This is the "sweet spot" for optimal clustering
  - In this dataset, the elbow appears around **5 clusters**

**Why Elbow Method?**
- Too few clusters: Groups dissimilar customers together
- Too many clusters: Overfits and loses meaningful segmentation
- Elbow method helps find the balance

---

### Step 10: Train Final KMeans Model (5 Clusters)
**File**: Cell 10 of cs.ipynb

```python
kmeans = KMeans(n_clusters=5, random_state=42, n_init=10)
clusters = kmeans.fit_predict(X_scaled)
```

**Process**:
1. Creates a final KMeans model with **5 clusters** (determined from elbow method)
2. Trains the model using fit_predict()
3. Returns cluster labels (0, 1, 2, 3, or 4) for each customer

**Output**: 
- `clusters` array with 200 elements, each containing a cluster label (0-4)
- Example: [1, 4, 2, 3, 0, ...] means customer 1 is in cluster 1, customer 2 in cluster 4, etc.

---

### Step 11: Display Cluster Assignments
**File**: Cell 11 of cs.ipynb

```python
clusters
```

- Shows the array of cluster labels (0-4) assigned to each customer
- Verification that clustering is complete

---

### Step 12: Add Cluster Column to DataFrame
**File**: Cell 12 of cs.ipynb

```python
df['Cluster'] = clusters
```

- Adds a new column named 'Cluster' to the original dataframe
- Each row now shows which segment (0-4) that customer belongs to
- Enriches the original data with clustering results

---

### Step 13: Display Final Dataset
**File**: Cell 13 of cs.ipynb

```python
print(df)
```

- Prints the complete dataframe with all original columns plus the new 'Cluster' column
- Shows CustomerID, Gender, Age, Annual Income, Spending Score, and Cluster assignment
- Allows verification that all customers are assigned to a cluster

---

### Step 14: Visualize Customer Segments
**File**: Cell 14 of cs.ipynb

```python
plt.figure(figsize=(10, 6))

for cluster in range(5):
    plt.scatter(
        df[df['Cluster'] == cluster]['Annual Income (k$)'],
        df[df['Cluster'] == cluster]['Spending Score (1-100)'],
        label=f'Cluster {cluster}'
    )

plt.title('Customer Segmentation')
plt.xlabel('Annual Income (k$)')
plt.ylabel('Spending Score (1-100)')
plt.legend()
plt.show()
```

**What This Visualization Shows**:
- **X-axis**: Annual Income (in thousands of dollars)
- **Y-axis**: Spending Score (1-100)
- **Colors**: Different colors represent different clusters
- **Pattern**: Shows where different customer segments are positioned

**Interpretation of the 5 Clusters**:

| Cluster | Income Level | Spending Level | Customer Profile | Business Strategy |
|---------|--------------|-----------------|------------------|-------------------|
| Cluster 0 | Low | Low | Budget-conscious, low engagement | Discounts, basic offerings |
| Cluster 1 | Low | High | High spenders despite low income | Payment plans, financing options |
| Cluster 2 | Medium | Medium | Average customers | Standard marketing |
| Cluster 3 | High | Low | Wealthy but cautious spenders | Premium quality focus, value proposition |
| Cluster 4 | High | High | VIP customers, high value | Premium services, loyalty programs, special treatment |

---

## K-Means Algorithm Explanation

### How K-Means Works

1. **Initialization**: Randomly selects K initial cluster centers (K=5 in our case)

2. **Assignment Step**: 
   - Calculates distance from each customer to all 5 cluster centers
   - Assigns each customer to the nearest cluster center

3. **Update Step**:
   - Recalculates cluster centers as the average of all points in that cluster
   - New centers may be different from the old positions

4. **Iteration**: 
   - Repeats assignment and update steps until cluster centers stop moving
   - Algorithm converges when points are optimally assigned

5. **Output**: Final cluster assignments and center locations

### Advantages of K-Means
✓ Fast and efficient
✓ Scales well with large datasets
✓ Easy to interpret results
✓ Works well for this type of segmentation

### Limitations of K-Means
✗ Must specify K in advance (requires elbow method)
✗ Sensitive to initial centroid placement (solved with n_init=10)
✗ Assumes spherical clusters of similar sizes

---

## Key Parameters Explained

### StandardScaler Parameters
- **mean = 0**: Shifts data so average is 0
- **std = 1**: Scales data so spread is consistent

### KMeans Parameters
- **n_clusters**: Number of clusters (5 in final model)
- **random_state=42**: Reproducibility seed
- **n_init=10**: Runs algorithm 10 times, picks best result

### Elbow Method
- Tests K values from 1 to 10
- Finds "elbow point" where improvements plateau
- Optimal K balances accuracy and simplicity

---

## Business Applications

### 1. Targeted Marketing
- Send different marketing messages to different segments
- Cluster 4 (high income, high spending): Premium services
- Cluster 1 (low income, high spending): Financing options

### 2. Customer Service
- Customize service levels by segment
- Priority support for Cluster 4
- Self-service options for cost-conscious segments

### 3. Product Development
- Develop products aligned with segment needs
- Premium products for Cluster 3 & 4
- Budget options for Cluster 0

### 4. Pricing Strategy
- Dynamic pricing based on segment purchasing power
- Different discount structures for different segments
- Premium pricing for high-value segments

### 5. Inventory Management
- Stock products based on segment preferences
- More inventory for segments that buy frequently
- Optimize inventory costs

---

## Files Generated

1. **cs.ipynb** - Main Jupyter notebook with all code and visualizations
2. **Mall_Customers.csv** - Input dataset with customer information
3. **DOCUMENTATION.md** - This documentation file

---

## How to Run the Project

### Prerequisites
```bash
pip install pandas matplotlib scikit-learn jupyter
```

### Execution Steps
1. Place `Mall_Customers.csv` in the same directory as `cs.ipynb`
2. Open Jupyter Notebook: `jupyter notebook`
3. Open `cs.ipynb`
4. Run cells in order from top to bottom
5. View visualizations and results

### Expected Output
1. Elbow Method plot showing optimal cluster number (5)
2. Final scatter plot showing 5 customer segments in different colors
3. DataFrame with cluster assignments for each customer

---

## Summary

This customer segmentation project successfully:

✓ **Loaded and explored** customer data from Mall_Customers.csv
✓ **Preprocessed data** by scaling features to equal importance
✓ **Determined optimal clusters** using the Elbow Method (result: 5 clusters)
✓ **Applied K-Means** algorithm to segment customers
✓ **Visualized results** showing distinct customer profiles
✓ **Enabled actionable insights** for business decision-making

The resulting 5 customer segments can be used for targeted marketing, personalized services, and improved business strategy.

---

## Author Information
- **Project Type**: Customer Segmentation Analysis
- **Algorithm**: K-Means Clustering
- **Dataset**: Mall Customer Data
- **Language**: Python
- **Libraries**: pandas, scikit-learn, matplotlib

---

## Version History
- **v1.0** - Initial project with 5-cluster segmentation
