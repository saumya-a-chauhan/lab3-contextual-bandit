# Lab 3: Contextual Bandit-Based News Article Recommendation System

**Course:** Reinforcement Learning Fundamentals  
**Student Name:** Saumya  
**Roll Number:** U20230016  
**Date:** 12 February 2026  

---

## 1. Project Overview

This project implements a **Contextual Multi-Armed Bandit (CMAB)** system designed to recommend news articles to users to maximize engagement (Click-Through Rate). Unlike standard Multi-Armed Bandits (MAB) that treat all users identically, this system uses **User Categories** (User1, User2, User3) as "contexts" to select the optimal "arm" (News Category).

The system consists of two main stages:
1.  **Context Detection:** A supervised machine learning model classifies a user into a specific category based on demographic features.
2.  **Bandit Recommendation:** A reinforcement learning agent uses the predicted user category to select the best news category (Entertainment, Education, Tech, or Crime).

---

## 2. Environment & Dataset

### 2.1 Datasets
* **`train_users.csv`**: Used to train the User Classification model.
* **`test_users.csv`**: Used for the final recommendation simulation.
* **`news_articles.csv`**: Contains the pool of articles to be recommended.

### 2.2 Reward Sampler
* **Library:** `rlcmab_sampler`
* **Initialization:** The sampler was initialized with **Roll Number: 16**.
* **Mechanism:** The sampler provides a stochastic reward (`0` or `1`) indicating if a user clicked the recommended article.

### 2.3 Arm Definitions
The system has **12 Arms** in total, mapped as follows:

| Arm Index ($j$) | User Context | News Category |
| :--- | :--- | :--- |
| **0, 1, 2, 3** | User 1 | Entertainment, Education, Tech, Crime |
| **4, 5, 6, 7** | User 2 | Entertainment, Education, Tech, Crime |
| **8, 9, 10, 11** | User 3 | Entertainment, Education, Tech, Crime |

---

## 3. Methodology & Implementation

### 3.1 Data Preprocessing
* **Missing Values:** Rows with missing values were dropped from user and article datasets.
* **Feature Encoding:** Categorical features in the user dataset were converted using One-Hot Encoding (`pd.get_dummies`).
* **Target:** The label column (User 1, User 2, User 3) was encoded using `LabelEncoder`.

### 3.2 Stage 1: User Classification (Context Detector)
A **Random Forest Classifier** was trained to predict the User Category.
* **Split:** 80% Training / 20% Validation.
* **Overall Accuracy:** 90.42%

**Class-wise Performance:**
* **User 1:** Precision 0.86, Recall 0.98.
* **User 2:** Precision 0.95, Recall 0.95 (Best performance).
* **User 3:** Precision 0.83, Recall 0.23.

> **Note:** The model struggles significantly with **User 3**, frequently misclassifying them as User 1. This significantly impacts bandit performance for this specific group.

### 3.3 Stage 2: Contextual Bandit Algorithms
Three algorithms were simulated for a horizon of $T=10,000$ steps.

#### A. Epsilon-Greedy
* **Logic:** Selects a random arm with probability $\epsilon$, otherwise selects the arm with the highest estimated mean reward.
* **Results:**
    * $\epsilon = 0.01$: **9.89** (Best for this method)
    * $\epsilon = 0.1$: 9.24
    * $\epsilon = 0.2$: 8.40

#### B. Upper Confidence Bound (UCB)
* **Logic:** Selects the arm that maximizes $\hat{Q}(a) + c \sqrt{\frac{\ln t}{N(a)}}$.
* **Results:**
    * $C = 1.0$: 10.12
    * $C = 2.0$: 10.11
    * $C = 4.0$: **10.13 (Overall Best Performance)**

#### C. Softmax
* **Logic:** Selects arms probabilistically based on a Boltzmann distribution.
* **Hyperparameters:** Temperature $\tau = 1.0$.
* **Result:** 10.11 (Avg Reward).

---

## 4. Key Observations & Analysis

1.  **Algorithm Comparison:**
    * **UCB** consistently outperformed Epsilon-Greedy. It achieved the highest average reward (~10.13) and was stable across different $C$ values.
    * Epsilon-Greedy performance degraded as $\epsilon$ increased, confirming that excessive exploration hurts performance once the optimal arm is found.

2.  **The "User 3" Anomaly:**
    * The average reward for User 3 was significantly lower than Users 1 and 2.
    * **Cause:** This is a direct result of the **Classifier Error**. Since the Random Forest only recalls 23% of User 3s correctly, the Bandit system is often given the wrong context (usually "User 1") and applies the wrong policy.

---

## 5. Conclusion

The **Upper Confidence Bound (UCB)** algorithm with **$C=4.0$** is the recommended strategy for this system, delivering the highest and most robust rewards.

However, the overall system effectiveness for specific user groups (User 3) is currently limited by the classification model. Future improvements should focus on **Retraining the Classifier** with techniques like **SMOTE (oversampling)** to fix the class imbalance and improve detection of User 3.

---

## 6. How to Run

1.  **Install Dependencies:**
    ```bash
    pip install numpy pandas matplotlib scikit-learn rlcmab-sampler
    ```

2.  **Clone Repository:**
    ```bash
    git clone <repo-url>
    cd <repo-folder>
    ```

3.  **Run the Notebook:**
    ```bash
    jupyter notebook lab3_results_U20230016.ipynb
    ```








