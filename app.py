import gradio as gr
from src.predict import make_prediction

def predict_gradio(feature1, feature2, model_name):
    data = {
        'feature1': feature1,
        'feature2': feature2
    }
    return make_prediction(data, model_name)

interface = gr.Interface(
    fn=predict_gradio,
    inputs=[
        gr.Number(label='Feature 1'),
        gr.Number(label='Feature 2'),
        gr.Dropdown(['LinearRegression', 'RandomForest', 'XGBoost'], label='Choose Model')
    ],
    outputs=gr.Number(label='Predicted Value'),
    title="Financial Prediction App",
    description="Predict target value using Linear Regression, Random Forest, or XGBoost"
)

if __name__ == "__main__":
    interface.launch(share=True)
