# Facebook Ads - Click Prediction App
# Run with:  streamlit run app.py

import os
import pickle
import pandas as pd
import plotly.express as px
import streamlit as st

# ------------------------------------------------------------
# 0) Check that the notebook was run first (it creates the .pkl files)
# ------------------------------------------------------------
if not os.path.exists("best_model.pkl"):
    st.error("best_model.pkl not found. Run facebook_project.ipynb first (Run All) in this same folder.")
    st.stop()

# ------------------------------------------------------------
# 1) Load the data and the saved files from the notebook
# ------------------------------------------------------------
df = pd.read_csv("facebook_ads.csv", encoding="ISO-8859-1")

model = pickle.load(open("best_model.pkl", "rb"))
scaler = pickle.load(open("scaler.pkl", "rb"))
results = pd.read_csv("model_results.csv")

# Text version of Clicked, only for nicer colors in the charts
df["Clicked Text"] = df["Clicked"].map({0: "No", 1: "Yes"})

# ------------------------------------------------------------
# 2) Sidebar menu
# ------------------------------------------------------------
st.sidebar.title("Facebook Ads Project")
page = st.sidebar.radio("Choose a page", ["Data", "Charts", "Models", "Prediction"])

# ------------------------------------------------------------
# Page 1: Data
# ------------------------------------------------------------
if page == "Data":
    st.title("The Data")

    st.write("Number of users:", len(df))
    st.write("Click rate:", round(df["Clicked"].mean() * 100, 1), "%")

    st.dataframe(df.head(20))

# ------------------------------------------------------------
# Page 2: Charts
# ------------------------------------------------------------
if page == "Charts":
    st.title("Charts")

    # Chart 1: how many clicked and how many did not
    fig1 = px.pie(df, names="Clicked Text", title="Clicked or Not")
    st.plotly_chart(fig1)

    # Chart 2: choose a column and see its histogram
    column = st.selectbox("Choose a column", ["Time Spent on Site", "Salary"])
    fig2 = px.histogram(df, x=column, color="Clicked Text", title=column + " by Clicked")
    st.plotly_chart(fig2)

    # Chart 3: time vs salary
    fig3 = px.scatter(df, x="Time Spent on Site", y="Salary", color="Clicked Text",
                      title="Time Spent on Site vs Salary")
    st.plotly_chart(fig3)

# ------------------------------------------------------------
# Page 3: Models
# ------------------------------------------------------------
if page == "Models":
    st.title("Model Comparison")

    st.dataframe(results)

    fig4 = px.bar(results, x="Model", y="Test Accuracy", title="Test Accuracy of Each Model")
    st.plotly_chart(fig4)

    st.success("Best model: " + results["Model"][0])

# ------------------------------------------------------------
# Page 4: Prediction
# ------------------------------------------------------------
if page == "Prediction":
    st.title("Will the user click the ad?")

    # Step 1: get the user's values
    time = st.slider("Time Spent on Site (minutes)", 0, 65, 35)
    salary = st.slider("Salary", 0, 100000, 55000)

    # Step 2: put them in a table with the same column names as training
    new_user = pd.DataFrame([[time, salary]], columns=["Time Spent on Site", "Salary"])

    # Step 3: scale them the same way as the notebook
    new_user_scaled = scaler.transform(new_user)

    # Step 4: predict
    prediction = model.predict(new_user_scaled)[0]
    probability = model.predict_proba(new_user_scaled)[0][1]

    # Step 5: show the result
    if prediction == 1:
        st.success("YES - this user will click the ad")
    else:
        st.error("NO - this user will not click the ad")

    st.write("Probability of click:", round(probability * 100, 1), "%")

    # Step 6: show the new user as a big point on the chart
    fig5 = px.scatter(df, x="Time Spent on Site", y="Salary", color="Clicked Text",
                      title="Where is the new user?")
    fig5.add_scatter(x=[time], y=[salary], mode="markers", name="New User",
                     marker=dict(size=20, color="black", symbol="star"))
    st.plotly_chart(fig5)
