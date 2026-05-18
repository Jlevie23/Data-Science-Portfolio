# Project 4

__Joshua Levie__



## Project Summary

We used Machine Learning to classify whether homes were built before or after 1980. This was done to determine which homes still potentially contained asbetos. We used data from home sales (in Denver, Colorado) to train our Machine Learning model.

## Technical Details



#### Grand Question 1: Create 2-3 charts that evaluate potential relationships between the house variables and the variable before1980 Explain what you learn from the charts that could help a machine learning algorithm.
![](p4_c1.png)
- In the chart above, we can see the price of the homes sold beginning to increase in price after 1980.
- With that information, we can use the Net Price of homes sold as a strong determiner for our algorithm.

![](p4_c2.png)
- In the chart above, we can see garage capacity for the homes sold. There seems to be far more outliers for the newer homes. 
- This may not be as strong of determiner for our algortithm, but could still have some use.
#### Grand Question 2: Build a classification model labeling houses as being built “before 1980” or “during or after 1980”. Your goal is to reach 90% accuracy. Explain your final model choice (algorithm, tuning parameters, etc) and describe what other models you tried.
- I chose the Random Forrest Classifier for my final model and set the n_estimators equal to 100. This gave me an accuracy just above 92%. 
- In an earlier attempt, I used the Random Forrest Classifier model and set the estimators equal to 10. This yielded a good accuracy as well, but ulitmately raised the n_estimators to get a better accuracy.
#### Grand Question 3: Justify your classification model by discussing the most important features selected by your model. This discussion should include a chart and a description of the features.
![](p4_c3.png)
- In the graph above, we have a list of the features used in our model and the significance at which they influenced our model. The 'arcstyle_ONE-STORY' held the second highest level of importance in our model. This feature is just the amount of stories a home has. 
#### Grand Question 4: Describe the quality of your classification model using 2-3 different evaluation metrics. You also need to explain how to interpret each of the evaluation metrics you use.
_Precision_: 
- Our model had 94% precision. Precision in this case, considers all of the predictions of homes built before 1980, both correctly predicted and incorrectly predicted. The model correctly predicted 4076 homes as being built before 1980, and incorrectly predicted 275 homes as being built before 1980. 

_Recall_:
- Our model had 95% recall. Recall considers all of the homes built before 1980 in the dataset, there are 4293 homes built before 1980 in the dataset. Our model correctly classified 4076 of the homes as being built prior to 1980.

## Appendix A

```python
from os import utime
import pandas as pd
import altair as alt
import numpy as np
from pandas.io.formats import style
from sklearn.model_selection import train_test_split
from sklearn.naive_bayes import GaussianNB
from sklearn.tree import DecisionTreeClassifier
from sklearn import metrics
from sklearn.ensemble import RandomForestClassifier
from sklearn import tree
from sklearn.ensemble import GradientBoostingClassifier

alt.data_transformers.enable('data_server')

url1 = "https://raw.githubusercontent.com/byuidatascience/data4dwellings/master/data-raw/dwellings_denver/dwellings_denver.csv"
dwellings_denver = pd.read_csv(url1)

url2 = "https://raw.githubusercontent.com/byuidatascience/data4dwellings/master/data-raw/dwellings_ml/dwellings_ml.csv"
dwellings_ml = pd.read_csv(url2)

url3 = "https://raw.githubusercontent.com/byuidatascience/data4dwellings/master/data-raw/dwellings_neighborhoods_ml/dwellings_neighborhoods_ml.csv"
dwellings_neighborhood_ml = pd.read_csv(url3)
```

```python
#GQ1
p4_c1 = (alt.Chart(dwellings_denver)
    .mark_circle()
    .encode(
        x=alt.X('yrbuilt', axis = alt.Axis(format = 'd', title = 'Year Built'), scale = alt.Scale(zero=False)),
        y=alt.Y('netprice', axis = alt.Axis(title = 'Net Price'))
    )
    .properties(title = {'text': "Net Price of Home VS Year Built"})
)
p4_c1.save("p4_c1.png")
p4_c1
```

```python
#GQ1
p4_c2 = (alt.Chart(dwellings_denver)
    .mark_circle()
    .encode(
        x=alt.X('yrbuilt', axis = alt.Axis(format = 'd', title = 'Year Built'), scale = alt.Scale(zero=False)),
        y=alt.Y('nocars', axis = alt.Axis(title = 'Garage Vehicle Capacity'))
    )
    .properties(title = {'text': "Garage Capacity VS Year Built"})
)
p4_c2.save("p4_c2.png")
p4_c2
```

```python
#GQ2
targets = dwellings_ml.before1980
features = dwellings_ml.drop(columns =['before1980','yrbuilt', 'parcel'])

x_train, x_test, y_train, y_test = train_test_split(
    features, 
    targets, 
    test_size = .3, 
    random_state = 24601)  
```

```python
#GQ2
classifier_RF = RandomForestClassifier(n_estimators=100)

classifier_RF.fit(x_train, y_train)

y_predicted = classifier_RF.predict(x_test)

metrics.accuracy_score(y_test, y_predicted)
```

```python
#GQ3
classifier_RF.feature_importances_

feature_df = pd.DataFrame({'features':features.columns, 'importance':classifier_RF.feature_importances_})
feature_1_df = feature_df.sort_values(by=['importance'], ascending = False).head(10)
```

```python
#GQ3
p4_c3 = (alt.Chart(feature_1_df)
    .mark_bar()
    .encode(x = 'importance', y = alt.Y('features', sort='-x'))
    .properties(title = "Feature Importance from RF Model")
)
p4_c3.save("p4_c3.png")
p4_c3
```

```python
#GQ4
print(classification_report(y_test, y_predicted))
```