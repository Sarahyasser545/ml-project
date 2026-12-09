
import pandas as pd
import streamlit as st
from PIL import Image

import img_features
import num_features
import txt_features


st.set_page_config(page_title="ML Project", layout="centered")
st.title("Machine Learning Project")


@st.cache_resource
def get_image_models():
    return img_features.load_models()


@st.cache_resource
def get_numerical_models():
    return num_features.load_numerical_models()

@st.cache_resource
def get_text_models():
    return txt_features.load_text_models()


tab_numbers, tab_image, tab_text = st.tabs(
    ["Numbers", "Image", "Text"]
)


# ---------- Part A: Numerical ----------
with tab_numbers:
    st.header("Used Car Price Prediction")
    st.write("Enter the car details to predict its estimated price.")

    try:
        models_num = get_numerical_models()
        meta = models_num["meta"]

        with st.form("car_prediction_form"):

            st.subheader("Car Information")

            col1, col2 = st.columns(2)

            with col1:
                model_year = st.number_input(
                    "Model Year",
                    min_value=1974,
                    max_value=2024,
                    value=2020,
                    step=1
                )

                milage = st.number_input(
                    "Mileage (miles)",
                    min_value=0,
                    max_value=405000,
                    value=50000,
                    step=1000
                )

                horsepower = st.number_input(
                    "Horsepower",
                    min_value=0.0,
                    max_value=1020.0,
                    value=300.0,
                    step=10.0
                )

                engine_size_L = st.number_input(
                    "Engine Size (L)",
                    min_value=0.0,
                    max_value=8.4,
                    value=3.5,
                    step=0.1
                )

            with col2:
                binary_values = {}

                for column, label in [
                    ("is_turbo", "Turbo"),
                    ("is_electric", "Electric"),
                    ("clean_title_bin", "Clean Title"),
                ]:
                    binary_values[column] = st.selectbox(
                        label,
                        options=[0, 1],
                        format_func=lambda x: "Yes" if x == 1 else "No",
                        key=f"num_{column}"
                    )

            st.subheader("Additional Information")

            categorical_values = {}

            for column in meta["categorical_features"]:
                options = meta["categories"][column]

                if not options:
                    st.warning(f"No available categories for {column}.")
                    continue

                categorical_values[column] = st.selectbox(
                    column.replace("_", " ").title(),
                    options=options,
                    key=f"num_{column}"
                )

            submitted = st.form_submit_button("Predict Car Price")

        if submitted:
            car = {
                "milage": milage,
                "model_year": model_year,
                "horsepower": horsepower,
                "engine_size_L": engine_size_L,
                **binary_values,
                **categorical_values,
            }

            with st.spinner("Predicting car price..."):
                results = num_features.predict_car_price(
                    car,
                    models_num
                )

            st.subheader("Prediction Results")

            results_df = pd.DataFrame({
                "Model": list(results.keys()),
                "Predicted Price (USD)": [
                    f"${price:,.2f}" for price in results.values()
                ]
            })

            st.table(results_df)

    except Exception as e:
        st.error(f"Could not load or run Numerical models: {e}")


# ---------- Part B: Images ----------
with tab_image:
    st.header("Flower Classification")
    st.write("Upload a photo of a daisy, sunflower, or tulip.")

    uploaded = st.file_uploader(
        "Choose an image",
        type=["jpg", "jpeg", "png"]
    )

    if uploaded is not None:
        try:
            image = Image.open(uploaded)
            image.load()
        except Exception:
            st.error("Could not read this file as an image.")
            st.stop()

        st.image(image, caption="Your image", width=300)

        models = get_image_models()

        with st.spinner("Analyzing the image..."):
            results = img_features.predict_image(image, models)

        st.table(pd.DataFrame({
            "Model": list(results.keys()),
            "Prediction": list(results.values()),
        }))



# ---------- Part C: Text ----------
with tab_text:
    st.header("Spam Message Classification")
    st.write("Enter a message to check whether it is Spam or Ham.")

    text_input = st.text_area(
        "Enter your message",
        placeholder="Type your message here..."
    )

    if st.button("Classify Message"):
        if not text_input.strip():
            st.warning("Please enter a message first.")

        else:
            try:
                models_text = get_text_models()

                lr_model, svm_model, vectorizer, metadata = models_text

                with st.spinner("Classifying the message..."):
                    lr_prediction, svm_prediction = txt_features.predict_text(
                        text_input,
                        lr_model,
                        svm_model,
                        vectorizer
                    )

                st.subheader("Prediction Results")

                results_df = pd.DataFrame({
                    "Model": ["Logistic Regression", "Linear SVM"],
                    "Prediction": [lr_prediction, svm_prediction]
                })

                st.table(results_df)

            except Exception as e:
                st.error(f"Could not load or run Text models: {e}")
