<div align="center">

# Predicting Marital Status from Health Records

**Logistic regression vs. random forest on 29,000 patient records, plus a 2026 re-check of my own results**

![Python](https://img.shields.io/badge/Python-scikit--learn-F7931E?logo=scikitlearn&logoColor=white)
![Models](https://img.shields.io/badge/models-logistic%20regression%20%C2%B7%20random%20forest-555555)
![Context](https://img.shields.io/badge/built-2019-555555)

</div>

Can basic health data (age, blood pressure, heart disease, glucose, BMI and smoking) tell you whether someone has ever been married? This notebook cleans a public Kaggle healthcare dataset, splits it into training, test and validation sets, and compares a random forest with logistic regression. Logistic regression won and was confirmed on the held-out validation set at **86.3% accuracy, against a 74.3% baseline** from always guessing "married."

An AI-assisted re-check of the notebook in 2026 (Claude, reviewed by me) found that the 2019 write-up got two things wrong: it described the classes backwards, and it quoted "near 95%" as if it were overall accuracy. The notebook's code and numbers are unchanged. The [second look](#a-second-look-2026) below explains what the numbers actually say.

## At a glance
| | |
|---|---|
| **Problem** | Predict `ever_married` (yes or no) from six health features. |
| **Data** | Kaggle's [healthcare dataset](https://www.kaggle.com/asaumya/healthcare-data) (`train_2v.csv`, 43,400 rows). After dropping rows with missing values, 29,072 remain. The separate `test_2v.csv` file isn't used. |
| **Approach** | Drop ID, gender, work type, residence and stroke. Encode the categorical columns. Make a random split of about 50% training, 26% test and 24% validation. Fit a 10-tree random forest and a logistic regression, pick the better one on the test set, and confirm it on validation. |
| **Result** | Logistic regression: 86.3% accuracy on validation (5,987 of 6,939), versus 74.3% for always predicting the majority class. |
| **Stack** | Python, pandas, NumPy, scikit-learn, Jupyter |
| **Context** | Built in May 2019 as the final project for the Big Data seminar at Hunter College, taught by Professor Lei Xie. It was my first supervised learning project. |

## How this repo was made
I built this in May 2019 as the final project for the Big Data seminar at Hunter College, taught by Professor Lei Xie, and the code is unchanged since. I updated this README from the original, which is available below, with Claude. The "second look" findings came from a re-check of the notebook that Claude ran and I reviewed.

## Results
Married is the majority class: about three in four records.

| Model and split | Accuracy | Married: recall | Married: precision | Not married: recall | Not married: precision |
|---|---|---|---|---|---|
| Random forest, test | 84.9% | 94.9% | 86.3% | 55.6% | 78.7% |
| Logistic regression, test | 86.1% | 93.8% | 88.4% | 63.8% | 77.7% |
| **Logistic regression, validation** | **86.3%** | **93.6%** | **88.6%** | **65.2%** | **77.9%** |

Logistic regression is the better model because it catches far more of the minority class (64% vs. 56% of not-married people on the test set) while giving up only about one point of recall on married people. The validation numbers match the test numbers closely, so the result wasn't a lucky split.

## A second look (2026)
- **The classes were described backwards.** `pd.factorize` assigns codes in order of first appearance. The first remaining record is married, so married became 0. The 2019 write-up treated 0 as "not married." Read the right way round, the model is strong at recognizing married people (94% recall) and weaker at recognizing people who were never married (65%).
- **"Near 95%" wasn't accuracy.** That figure is the recall for the majority class. Overall accuracy is 86%, and the honest comparison is with the 74% you'd get by always guessing "married."
- **Age does most of the work.** Its correlation with the label (−0.55) is several times larger than any other feature's. An age-only model would be the right second baseline.
- **What I'd change:** a stratified split; one-hot encoding for smoking status instead of integer codes; precision, recall and a ROC curve reported from the start; and a check on how much the other five features add beyond age.

## Run it
```bash
git clone https://github.com/Shane-Lester100/Predicting-Marital-Status-Machine-Learning.git
cd Predicting-Marital-Status-Machine-Learning
pip install numpy pandas scipy scikit-learn jupyter
mkdir healthcare-data && cp train_2v.csv test_2v.csv healthcare-data/
jupyter notebook "Predicting Marital Status .ipynb"
```
The notebook reads from `healthcare-data/`. The CSVs are the dataset as published on Kaggle; credit to its publisher, Saumya Agarwal.

---
<sub>Built by <b>Shane Lester</b>, data analytics director building AI products for pricing, billing and data quality. <a href="https://www.linkedin.com/in/shane-l">LinkedIn</a> · <a href="https://github.com/Shane-Lester100">GitHub</a></sub>

<details>
<summary><b>Original README (2019)</b></summary>

# Predicting-Marital-Status-Machine-Learning

Jupyter notebook using scikit-learn to develop a model that can identify that an individual is married given health care data with a near 95% accuracy. This is a binary classification problem that uses the logistic regression model for training. Random forest is also tested but is worse in performance. The two datasets were found on Kaggle and posted by user SaumyaAgarwal and is titled healthcare data.

</details>
