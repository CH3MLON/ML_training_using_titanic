# 🚢 Titanic Survival Prediction - Machine Learning Project

A complete machine learning pipeline to predict passenger survival on the Titanic disaster using Logistic Regression.

![Python](https://img.shields.io/badge/Python-3.8+-blue.svg)
![scikit-learn](https://img.shields.io/badge/scikit--learn-1.3.0-orange.svg)
![Status](https://img.shields.io/badge/Status-Complete-success.svg)

## 📋 Table of Contents
- [Project Overview](#project-overview)
- [Dataset](#dataset)
- [Installation](#installation)
- [Project Structure](#project-structure)
- [Methodology](#methodology)
- [Results](#results)
- [Key Learnings](#key-learnings)
- [Future Improvements](#future-improvements)
- [Author](#author)

## 🎯 Project Overview

This project demonstrates a complete end-to-end machine learning workflow:
- Data preprocessing and cleaning
- Feature engineering and encoding
- Feature scaling and normalization
- Model training and evaluation
- Performance analysis

**Goal:** Predict whether a passenger survived the Titanic disaster based on features like age, sex, class, and fare.

## 📊 Dataset

**Source:** Titanic dataset (891 passengers)

**Features:**
- `PassengerId`: Unique identifier
- `Pclass`: Passenger class (1st, 2nd, 3rd)
- `Sex`: Gender (male/female)
- `Age`: Age in years
- `SibSp`: Number of siblings/spouses aboard
- `Parch`: Number of parents/children aboard
- `Fare`: Ticket fare
- `Embarked`: Port of embarkation (C=Cherbourg, Q=Queenstown, S=Southampton)

**Target Variable:**
- `Survived`: 0 = Did not survive, 1 = Survived

**Class Distribution:**
- Died (0): 549 passengers (61.6%)
- Survived (1): 342 passengers (38.4%)

## 🛠️ Installation

### Prerequisites
- Python 3.8 or higher
- pip package manager

### Setup

1. **Clone the repository:**
```bash
git clone https://github.com/yourusername/titanic-ml-project.git
cd titanic-ml-project
```

2. **Install dependencies:**
```bash
pip install -r requirements.txt
```

3. **Run the notebook:**
```bash
jupyter notebook notebooks/titanic_analysis.ipynb
```

## 📁 Project Structure
```
titanic-ml-project/
│
├── data/
│   └── titanic.csv              # Dataset
│
├── notebooks/
│   └── titanic_analysis.ipynb   # Main Jupyter notebook
│
├── models/
│   ├── logistic_regression_model.pkl  # Trained model
│   └── scaler.pkl                     # Feature scaler
│
├── README.md                    # Project documentation
├── requirements.txt             # Python dependencies
└── .gitignore                  # Git ignore file
```

## 🔬 Methodology

### 1. Data Preprocessing
- **Handled missing values** using median imputation
- **Dropped unnecessary columns**: PassengerId, Ticket, Name
- **Log transformation** on skewed features (Fare)

### 2. Feature Engineering
- **Label Encoding** for binary categorical variables (Sex: male=0, female=1)
- **One-Hot Encoding** for multi-class categorical variables (Embarked)
- Created `Fare_1` feature using log transformation

### 3. Feature Scaling
- Applied **MinMaxScaler** to normalize all features to [0, 1] range
- Ensures equal importance for all features in the model

### 4. Model Training
- **Algorithm:** Logistic Regression
- **Train-Test Split:** 80-20 split (712 training, 179 test samples)
- **Random State:** 42 (for reproducibility)

### 5. Model Evaluation
- Evaluated using multiple metrics: Accuracy, Precision, Recall, F1-Score
- Checked for overfitting by comparing training and test performance

## 📈 Results

### Overall Performance

| Metric | Training Set | Test Set |
|--------|--------------|----------|
| **Accuracy** | 80.06% | 80.45% |
| **Precision (Died)** | 83% | 82% |
| **Recall (Died)** | 86% | 86% |
| **F1-Score (Died)** | 84% | 84% |
| **Precision (Survived)** | 75% | 78% |
| **Recall (Survived)** | 70% | 73% |
| **F1-Score (Survived)** | 73% | 76% |

### Model Status
✅ **Well-generalized** - Difference between training and test accuracy is only 0.39%  
✅ **No overfitting** - Model performs consistently on unseen data  
✅ **Balanced performance** - Good results on both classes

### Confusion Matrix (Test Set)
```
                Predicted
                Died  Survived
Actual  Died     92      13
        Survived 22      52
```

**Interpretation:**
- ✅ True Negatives: 92 (correctly predicted deaths)
- ❌ False Positives: 13 (wrongly predicted survived)
- ❌ False Negatives: 22 (wrongly predicted died)
- ✅ True Positives: 52 (correctly predicted survivors)

### Feature Importance (Coefficients)

| Feature | Coefficient | Impact | Interpretation |
|---------|-------------|--------|----------------|
| **Sex** | +2.52 | ⭐⭐⭐ Very Strong | Being female greatly increases survival |
| **Age** | -1.60 | ⭐⭐ Strong | Older age decreases survival |
| **SibSp** | -1.45 | ⭐⭐ Strong | More siblings/spouses decreases survival |
| **Pclass** | -0.86 | ⭐ Moderate | Higher class number (3rd class) decreases survival |
| **Fare_1** | +0.73 | ⭐ Moderate | Higher fare increases survival |
| **Parch** | -0.57 | Weak | More parents/children slightly decreases survival |
| **Embarked_S** | -0.45 | Weak | Southampton embarkation slightly decreases survival |
| **Fare** | +0.19 | Weak | Original fare has minimal impact |
| **Embarked_Q** | -0.13 | Very Weak | Queenstown embarkation has minimal impact |

### Key Insights

1. **Gender is the strongest predictor** - Women had a 2.5x higher chance of survival (coefficient: +2.52)
2. **"Women and children first" policy** - Age negatively impacts survival (coefficient: -1.60)
3. **Social class matters** - 1st class passengers had better survival rates
4. **Family size affects survival** - Traveling with many family members decreased survival chances
5. **Economic status** - Higher fare (wealthier passengers) correlates with survival

## 🎓 Key Learnings

### Technical Skills Acquired
✅ Complete ML preprocessing pipeline  
✅ Categorical encoding (Label Encoding & One-Hot Encoding)  
✅ Feature scaling using MinMaxScaler  
✅ Train-test split methodology  
✅ Model training with scikit-learn  
✅ Comprehensive model evaluation  
✅ Understanding overfitting vs underfitting  
✅ Interpreting classification metrics  
✅ Feature importance analysis  

### Data Science Concepts
- Handling imbalanced datasets
- Feature engineering techniques
- Model generalization
- Coefficient interpretation in linear models
- Trade-offs between Precision and Recall

## 🔮 Future Improvements

### Model Enhancements
- [ ] Try ensemble models (Random Forest, XGBoost, Gradient Boosting)
- [ ] Implement cross-validation for robust evaluation
- [ ] Hyperparameter tuning using GridSearchCV
- [ ] Handle class imbalance with SMOTE or class weights

### Feature Engineering
- [ ] Extract titles from names (Mr., Mrs., Miss., etc.)
- [ ] Create family size feature (SibSp + Parch + 1)
- [ ] Engineer cabin deck feature from Cabin column
- [ ] Create age groups (child, adult, elderly)

### Analysis
- [ ] Exploratory Data Analysis (EDA) with visualizations
- [ ] Feature correlation heatmap
- [ ] ROC-AUC curve analysis
- [ ] Learning curves to diagnose bias-variance tradeoff

### Deployment
- [ ] Create a Flask/Streamlit web app
- [ ] Deploy model as REST API
- [ ] Build interactive prediction interface

## 📚 Technologies Used

- **Python 3.8+** - Programming language
- **pandas** - Data manipulation and analysis
- **NumPy** - Numerical computing
- **scikit-learn** - Machine learning library
- **Matplotlib** - Data visualization
- **Seaborn** - Statistical data visualization
- **Jupyter Notebook** - Interactive development environment

## 👨‍💻 Author

**Your Name**

- GitHub: [@yourusername](https://github.com/yourusername)
- LinkedIn: [Your LinkedIn](https://linkedin.com/in/yourprofile)
- Email: your.email@example.com

## 📝 License

This project is open source and available under the [MIT License](LICENSE).

## 🙏 Acknowledgments

- Dataset provided by Kaggle's Titanic competition
- Inspired by the classic machine learning problem
- Thanks to the data science community for valuable resources

## 📞 Contact

For questions, suggestions, or collaboration opportunities, feel free to reach out!

---

⭐ **If you found this project helpful, please consider giving it a star!** ⭐