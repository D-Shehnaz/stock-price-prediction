from flask import Flask, render_template, request
import plotly.graph_objs as go
import plotly
import json

from model import *

app = Flask(__name__)


@app.route('/')
def home():
    return render_template("index.html")


@app.route('/predict', methods=['POST'])
def predict():

    try:

        ticker = request.form['ticker']
        start = request.form['start']
        end = request.form['end']
        days = int(request.form['days'])

        data = get_stock_data(ticker,start,end)

        data = feature_engineering(data)

        model, X_test, y_test, predictions, metrics = train_models(data)

        future = predict_future(model,data,days)

        # Historical chart
        fig = go.Figure()

        fig.add_trace(go.Scatter(
    x=data.index,
    y=data['Close'],
    mode='lines',
    name='Historical Price'
))

        graphJSON = json.dumps(fig, cls=plotly.utils.PlotlyJSONEncoder)

        return render_template(
            'result.html',
            graphJSON=graphJSON,
            future=future,
            metrics=metrics
        )

    except Exception as e:

        return f"<h2>Error: {str(e)}</h2><br><a href='/'>Go Back</a>"


if __name__ == "__main__":
    app.run(debug=True)